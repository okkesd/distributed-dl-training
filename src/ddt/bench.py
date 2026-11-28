"""Mikro benchmark — lokal m ölçümü (F10.6, K-045).

layer: tek Linear + tanh, 1 forward + 1 backward pass, N tekrar.
       --splits ile çıktı boyutu H/s olan dilim ölçülür = Y2'de bir düğümün hesap payı.
model: tam model train_step (B0 veya B1), veri yüklemesi yok, N tekrar.

Kullanım:
    uv run ddt-bench layer --sizes 1024,4096 --splits 1,4 --threads 4 --reps 1000 --out runs/bench/x.jsonl
    uv run ddt-bench model --models kucuk,xl --methods b0,b1 --threads 4 --reps 1000 --out runs/bench/x.jsonl
Her ölçüm JSONL'a bir satır: süre istatistikleri (ms) + makine bilgisi.
"""
import argparse
import json
import os
import platform
import socket
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch

from ddt.model import ops
from ddt.model.config import MODELS
from ddt.model.params import init_params


def stats(ns: list[int]) -> dict:
    ms = sorted(t / 1e6 for t in ns)
    q = lambda p: ms[min(len(ms) - 1, int(p * len(ms)))]
    return {"mean": statistics.fmean(ms), "std": statistics.pstdev(ms), "min": ms[0],
            "p50": q(0.5), "p95": q(0.95), "max": ms[-1], "n": len(ms)}


def meta(threads: int, tag: str) -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               platform.processor()) if os.path.exists("/proc/cpuinfo") else platform.processor()
    return {"date": datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
            "cpu": cpu, "threads": threads, "affinity": sorted(os.sched_getaffinity(0)),
            "torch": torch.__version__, "tag": tag}


def time_reps(fn, reps: int, warmup: int) -> list[int]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append(time.perf_counter_ns() - t0)
    return out


def bench_layer(B: int, H: int, split: int, reps: int, warmup: int) -> dict:
    """(B,H) @ (H, H/split) + tanh, forward + backward (dx, dW, db)."""
    out = H // split
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, H, generator=g)
    W = torch.randn(H, out, generator=g) / H ** 0.5
    b = torch.zeros(out)
    dh = torch.randn(B, out, generator=g)

    def step():
        h = ops.tanh_forward(ops.linear_forward(x, W, b))
        dz = ops.tanh_backward(h, dh)
        ops.linear_backward(x, W, dz)

    ns = time_reps(step, reps, warmup)
    flops = 6 * B * H * out  # ileri 2BHo, geri 4BHo
    s = stats(ns)
    return {"kind": "layer", "batch": B, "H": H, "split": split, "out": out,
            "gflops": flops / (s["mean"] / 1e3) / 1e9, "ms": s}


def bench_model(name: str, method: str, B: int, reps: int, warmup: int) -> dict:
    cfg = MODELS[name]
    params = init_params(cfg, 42)
    if method == "b0":
        from ddt.model.reference import B0Backend as Backend
    else:
        from ddt.model.manual import B1Backend as Backend
    be = Backend(cfg, params, 0.9)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, cfg.vocab_size, (B, cfg.block_size), generator=g)
    y = torch.randint(0, cfg.vocab_size, (B,), generator=g)
    ns = time_reps(lambda: be.train_step(x, y, 0.0), reps, warmup)
    flops = 3 * B * cfg.flops_per_sample()
    s = stats(ns)
    return {"kind": "model", "model": name, "method": method, "batch": B,
            "gflops": flops / (s["mean"] / 1e3) / 1e9, "ms": s}


def ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",")]


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-bench", description="Lokal m ölçümü (K-045)")
    p.add_argument("kind", choices=["layer", "model"])
    p.add_argument("--sizes", default="256,512,1024,2048,3584,4096,6144,8192")
    p.add_argument("--splits", default="1,2,3,4")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--methods", default="b0,b1")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = meta(a.threads, a.tag)
    if a.kind == "layer":
        jobs = [lambda H=H, s=s: bench_layer(a.batch, H, s, a.reps, a.warmup)
                for H in ints(a.sizes) for s in ints(a.splits)]
    else:
        jobs = [lambda n=n, me=me: bench_model(n, me, a.batch, a.reps, a.warmup)
                for n in a.models.split(",") for me in a.methods.split(",")]
    for job in jobs:
        r = {**job(), **m}
        with open(out, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        key = f"H={r['H']} /{r['split']}" if r["kind"] == "layer" else f"{r['model']} {r['method']}"
        print(f"[{a.tag} t={a.threads}] {key:<14} mean={r['ms']['mean']:9.3f} ms  "
              f"p50={r['ms']['p50']:9.3f}  p95={r['ms']['p95']:9.3f}  {r['gflops']:6.0f} GFLOPS", flush=True)


if __name__ == "__main__":
    main()
