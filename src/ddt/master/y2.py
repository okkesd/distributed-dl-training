"""Y2 yıldız akışı — F7.1, K-056."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import httpx
from ddt.net.client import HTTPClient
import torch

from ddt.model import ops
from ddt.model.split import Y2Shard, plan_y2, split_y2, merge_y2, tanh_after
from ddt.net.serialize import encode, decode, decode_params
from ddt.net.worker_setup import load_worker_weights


class Y2Backend:
    name = "y2"

    def __init__(self, cfg, params, momentum, workers, run="y2", threads=4,
                 fetch=None, on_close=None, checkpoint=None):
        self.cfg = cfg
        self.plan = plan_y2(cfg, len(workers) + 1)
        self.p, shards = split_y2(self.plan, params)
        self.local = Y2Shard(self.plan, shards[0], momentum)
        self.opt = ops.SGD(momentum)
        self.workers = [w.rstrip("/") for w in workers]
        self.fetch = fetch
        self.on_close = on_close
        self.step_id = 0
        self.eval_id = 0
        if checkpoint:
            self.opt.load_state(checkpoint["master_momentum"])
            self.local.opt.load_state(checkpoint["part_momentum"][0])
            self.step_id = checkpoint["step"]
        self.run = run
        self.client = HTTPClient()
        self.pool = ThreadPoolExecutor(max_workers=max(1, len(workers)))

        try:
            for i, (url, shard) in enumerate(zip(self.workers, shards[1:]), 1):
                settings = {
                    "run": run,
                    "method": "y2",
                    "model": cfg.name,
                    "index": i,
                    "plan": asdict(self.plan),
                    "momentum": momentum,
                    "threads": threads,
                }
                state = checkpoint["part_momentum"][i] if checkpoint else None
                load_worker_weights(self.client, url, settings, {**shard, "emb": self.p["emb"]},
                                    state, resume=checkpoint is not None)

        except Exception:
            self.close()
            raise

    def _remote(self, url, path, body, headers):
        r = self.client.post_training(
            url + path,
            content=body,
            headers=headers,
        )
        r.raise_for_status()
        return decode(r.content, r.headers)

    def _parallel(self, path, j, tensor, local_fn, train, request_step):
        body, headers = encode(tensor, "none")

        headers.update({
            "X-Pair": str(j),
            "X-Step": str(request_step),
            "X-Micro": "0",
            "X-Run": self.run,
            "X-Mode": "train" if train else "eval",
        })

        jobs = [
            self.pool.submit(
                self._remote, url, path, body, headers
            )
            for url in self.workers
        ]

        own = local_fn()

        return torch.stack(
            [own] + [job.result() for job in jobs]
        ).sum(0)

    def _forward(self, x, train, request_step):
        key = request_step if train else None
        h = ops.embedding_forward(self.p["emb"], x)
        hs = [h]

        for j, (_, b) in enumerate(self.plan.pairs):
            inp = h
            wire = x.to(torch.uint8) if j == 0 else inp

            z = self._parallel(
                "/forward",
                j,
                wire,
                lambda: self.local.forward(j, inp, key),
                train,
                request_step,
            )

            z = z + self.p[f"b{b}"]

            h = (
                ops.tanh_forward(z)
                if self.plan.tanh_after_pair(j)
                else z
            )

            hs.append(h)

        for k in self.plan.tail:
            z = ops.linear_forward(
                h,
                self.p[f"W{k}"],
                self.p[f"b{k}"],
            )

            h = (
                ops.tanh_forward(z)
                if tanh_after(self.cfg, k)
                else z
            )

            hs.append(h)

        return h, hs

    @torch.no_grad()
    def train_step(self, x, y, lr):
        logits, hs = self._forward(x, True, self.step_id)
        loss, d = ops.cross_entropy_backward(logits, y)

        g = {}
        n = len(self.plan.pairs)

        for t, k in reversed(list(enumerate(self.plan.tail))):
            dz = (
                ops.tanh_backward(hs[n + t + 1], d)
                if tanh_after(self.cfg, k)
                else d
            )

            d, g[f"W{k}"], g[f"b{k}"] = ops.linear_backward(
                hs[n + t],
                self.p[f"W{k}"],
                dz,
            )

        for j in reversed(range(n)):
            b = self.plan.pairs[j][1]

            dz = (
                ops.tanh_backward(hs[j + 1], d)
                if self.plan.tanh_after_pair(j)
                else d
            )

            g[f"b{b}"] = dz.sum(0)

            def local_backward():
                dx = self.local.backward(
                    j, dz, self.step_id
                )

                if j == 0:
                    return ops.embedding_backward(
                        self.p["emb"].shape, x, dx
                    )

                return dx

            d = self._parallel(
                "/backward",
                j,
                dz,
                local_backward,
                True,
                self.step_id,
            )

        g["emb"] = d

        self.opt.step(self.p, g, lr)
        self.local.step(lr)

        raw, _ = encode(self.p["emb"], "none")

        payload = {
            "step": self.step_id,
            "lr": lr,
            "embedding": base64.b64encode(raw).decode("ascii"),
        }

        jobs = [
            self.pool.submit(
                self.client.post_training,
                url + "/step",
                json=payload,
                headers={
                    "X-Run": self.run,
                    "X-Step": str(self.step_id),
                    "X-Micro": "0",
                    "X-Mode": "train",
                },
            )
            for url in self.workers
        ]

        for job in jobs:
            job.result().raise_for_status()

        self.step_id += 1

        return loss.item()

    @torch.no_grad()
    def logits(self, x):
        request_step = self.eval_id
        self.eval_id += 1
        return self._forward(x, False, request_step)[0]

    @torch.no_grad()
    def eval_loss(self, x, y):
        return ops.cross_entropy(
            self.logits(x), y
        ).item()

    def params(self):
        shards = [self.local.p]

        for i, url in enumerate(self.workers, 1):
            if self.fetch is not None:
                p = self.fetch(i, url)
            else:
                r = self.client.get(url + "/weights")
                r.raise_for_status()
                p, _ = decode_params(r.content, r.headers)

            shards.append({
                k: v for k, v in p.items()
                if k != "emb"
            })

        return merge_y2(self.plan, self.p, shards)

    def close(self):
        self.pool.shutdown(wait=True)
        self.client.close()

        if self.on_close is not None:
            self.on_close()
