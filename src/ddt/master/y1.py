"""Y1 dağıtık eğitim, ana düğüm tarafı — F6 (Ökkeş). K-009, K-026, K-049, K-050.

Stage 0 (embedding + ilk Linear'lar) ana düğümde. Akış (bir adım):
1. Her micro-batch için stage 0 forward → stage 1'e POST /forward (202 hemen döner, beklenmez).
2. Zincir çıktıyı iletir; son stage logits'i ana düğümün /result'ına gönderir.
3. Ana düğüm durmaz (K-051): her logits gelince loss, dlogits hemen son stage'e /backward;
   arada sıradaki micro'yu zincire verir. Zincir gradyanı geri iletir.
4. Stage 1'in gradyanları /result'a gelir → stage 0 backward.
5. Tüm gradyanlar geldiyse herkes bitirmiştir (bariyer): /step hepsine paralel, yük raporu toplanır.

train.py arayüzü (K-042): train_step, eval_loss, logits, params.
Parça yükleme (`setup`) ve çekme (`fetch`) F4'ün işi; gelene kadar `local_cluster` aynı süreçte
worker açar ve `load_part`/`export_part`'ı doğrudan çağırır.
"""
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx
import torch

from ddt.master.results import Aborted, ResultBox, result_key
from ddt.model import ops
from ddt.model.config import MLPConfig
from ddt.model.params import Params
from ddt.model.split import NodeProfile, Y1Plan, Y1Stage, merge_y1, plan_y1, split_y1
from ddt.net.serialize import encode

# S-010 kararına kadar geçici
RESULT_TIMEOUT_S = 30.0

# setup(stage, adres, parça, next_url, prev_url, alert_url) ; fetch(stage, adres) -> parça
SetupFn = Callable[[int, str, Params, str, str, str], None]
FetchFn = Callable[[int, str], Params]


class Y1Backend:
    def __init__(self, cfg: MLPConfig, params: Params, momentum: float, workers: list[str],
                 master_url: str, box: ResultBox, setup: SetupFn, fetch: FetchFn | None = None,
                 micro: int = 4, profiles: list[NodeProfile] | None = None,
                 timeout: float = RESULT_TIMEOUT_S):
        self.name = "y1"
        self.cfg, self.micro, self.box, self.timeout, self.fetch = cfg, micro, box, timeout, fetch
        self.plan: Y1Plan = plan_y1(cfg, len(workers) + 1, profiles)
        assert self.plan.node(0) == 0, "stage 0 ana düğümde olmalı (K-026)"
        n = self.plan.n
        # addr[s]: stage s'in worker adresi (s >= 1). Düğüm 0 ana düğüm, workers[i] düğüm i+1
        self.addr = [""] + [workers[self.plan.node(s) - 1].rstrip("/") for s in range(1, n)]
        master_url = master_url.rstrip("/")
        parts = split_y1(self.plan, params)
        self.stage0 = Y1Stage(cfg, self.plan, 0, parts[0], momentum)
        for s in range(1, n):
            nxt = f"{self.addr[s + 1]}/forward" if s < n - 1 else f"{master_url}/result"
            prv = f"{self.addr[s - 1]}/backward" if s > 1 else f"{master_url}/result"
            setup(s, self.addr[s], parts[s], nxt, prv, f"{master_url}/alert")
        self.client = httpx.Client(timeout=timeout)
        self.pool = ThreadPoolExecutor(max(1, n - 1))
        self.step_no = 0
        self.eval_no = 0
        self.stats: list[dict] = []  # adım başı yük raporu (K-050, F6.5)
        self.on_close: Callable[[], None] | None = None

    # --- iletişim ------------------------------------------------------------

    def _send(self, url: str, t: torch.Tensor, mode: str, step: int, micro: int) -> int:
        body, h = encode(t)
        h.update({"X-Mode": mode, "X-Step": str(step), "X-Micro": str(micro)})
        try:
            r = self.client.post(url, content=body, headers=h)
        except httpx.HTTPError as e:
            raise Aborted(f"gönderilemedi: {url}: {e!r}") from e
        if r.status_code != 202:
            raise Aborted(f"202 gelmedi: {url}: {r.status_code} {r.text[:200]}")
        return int(r.headers.get("X-Queue", 0))

    def _wait(self, kind: str, mode: str, step: int, micro: int) -> torch.Tensor:
        return self.box.get(result_key(kind, mode, step, micro), self.timeout)

    # --- eğitim ----------------------------------------------------------------

    def train_step(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
        """Ana düğüm durmaz (K-051): gelen sonuç varsa önce onu işler (logits → loss → backward
        hemen son stage'e; gradyan → stage 0 backward), yoksa sıradaki micro'yu zincire verir."""
        step, first, last = self.step_no, self.addr[1], self.addr[-1]
        B = x.shape[0]
        xs, ys = x.chunk(self.micro), y.chunk(self.micro)
        M = len(xs)
        pending = {result_key(k, "train", step, m) for k in ("fwd", "bwd") for m in range(M)}
        loss, q, sent, done = 0.0, 0, 0, 0
        while done < M:
            got = self.box.take_any(pending, 0 if sent < M else self.timeout)
            if got is None:  # sonuç yok: sıradaki girdiyi ver
                h = self.stage0.forward(xs[sent], (step, sent))
                q = max(q, self._send(f"{first}/forward", h, "train", step, sent))
                sent += 1
                continue
            key, t = got
            pending.discard(key)
            kind, m = key[0], key[3]
            if kind == "fwd":
                lm, d = ops.cross_entropy_backward(t, ys[m])
                w = ys[m].shape[0] / B
                loss += lm.item() * w
                q = max(q, self._send(f"{last}/backward", d.mul_(w), "train", step, m))
            else:
                self.stage0.backward(t, (step, m))
                done += 1
        # bariyer: stage 0'a tüm gradyanlar geldiyse zincirdeki herkes backward'ı bitirdi
        futs = [self.pool.submit(self.client.post, f"{a}/step", json={"step": step, "lr": lr})
                for a in self.addr[1:]]
        self.stage0.step(lr)
        rep = {"step": step, "master_queue_seen": q, "nodes": []}
        for s, f in enumerate(futs, start=1):
            r = f.result()
            if r.status_code != 200:
                raise Aborted(f"/step başarısız: {self.addr[s]}: {r.status_code} {r.text[:200]}")
            rep["nodes"].append({"stage": s, "addr": self.addr[s], **r.json()})
        self.stats.append(rep)
        self.step_no += 1
        return loss

    # --- değerlendirme ---------------------------------------------------------

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        i = self.eval_no
        self.eval_no += 1
        self._send(f"{self.addr[1]}/forward", self.stage0.forward(x), "eval", i, 0)
        return self._wait("fwd", "eval", i, 0)

    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return ops.cross_entropy(self.logits(x), y).item()

    def params(self) -> Params:
        if self.fetch is None:
            raise NotImplementedError("worker ağırlıklarını çekmek F4.3'te (GET /weights)")
        parts = [self.stage0.p] + [self.fetch(s, self.addr[s]) for s in range(1, self.plan.n)]
        return merge_y1(parts)

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        self.client.close()
        if self.on_close:
            self.on_close()


# =====================================================================
# Yerel küme: F4 gelene kadar aynı süreçte, gerçek HTTP ile (localhost)
# =====================================================================

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalCluster:
    """Ana düğüm sunucusu + n-1 worker, hepsi 127.0.0.1'de ayrı portta, ayrı uvicorn thread'inde.
    Parçalar `load_part` ile doğrudan yüklenir (F4.1/F4.2 yerine)."""

    def __init__(self, n: int):
        from ddt.master.app import create_master_app, start_server
        from ddt.worker.app import create_app

        self.master_app = create_master_app()
        mp = free_port()
        self.servers = [start_server(self.master_app, "127.0.0.1", mp)]
        self.master_url = f"http://127.0.0.1:{mp}"
        self.apps, self.workers = {}, []
        for i in range(1, n):
            app = create_app(f"w{i}")
            p = free_port()
            self.servers.append(start_server(app, "127.0.0.1", p))
            url = f"http://127.0.0.1:{p}"
            self.apps[url] = app
            self.workers.append(url)
        self.box = self.master_app.state.box

    def setup_fn(self, cfg: MLPConfig, plan_holder: dict, momentum: float, micro: int) -> SetupFn:
        from ddt.worker.part import load_part

        def setup(s, addr, params, nxt, prv, alert):
            load_part(self.apps[addr], "y1", cfg, plan_holder["plan"], s, params, momentum,
                      next_url=nxt, prev_url=prv, alert_url=alert, micro=micro)
        return setup

    def fetch(self, s: int, addr: str) -> Params:
        from ddt.worker.part import export_part

        return export_part(self.apps[addr])[0]

    def backend(self, cfg: MLPConfig, params: Params, momentum: float, micro: int = 4,
                profiles=None, timeout: float = RESULT_TIMEOUT_S) -> Y1Backend:
        plan_holder = {"plan": plan_y1(cfg, len(self.workers) + 1, profiles)}
        be = Y1Backend(cfg, params, momentum, self.workers, self.master_url, self.box,
                       self.setup_fn(cfg, plan_holder, momentum, micro), self.fetch,
                       micro, profiles, timeout)
        be.on_close = self.close
        return be

    def close(self) -> None:
        from ddt.master.app import stop_server
        from ddt.worker.part import close_part

        for app in self.apps.values():
            close_part(app)
        for s in self.servers:
            stop_server(s)
