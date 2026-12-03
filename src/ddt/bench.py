"""Mikro benchmark — lokal m ölçümü (F10.6, K-045).

layer: tek Linear + tanh, 1 forward + 1 backward pass, N tekrar.
       --splits ile çıktı boyutu H/s olan dilim ölçülür = Y2'de bir düğümün hesap payı.
model: tam model train_step (B0 veya B1), veri yüklemesi yok, N tekrar.
compress: F8.2. Eğitilmiş modelin (runs/*-<model>-s5000-*/final.pt, yoksa init) gerçek veriyle
          aktivasyon/gradyan tensörleri; sıkıştırma oranı, sıkıştırma/açma süresi.

Kullanım:
    uv run ddt-bench layer --sizes 1024,4096 --splits 1,4 --threads 4 --reps 1000 --out runs/bench/x.jsonl
    uv run ddt-bench model --models kucuk,xl --methods b0,b1 --threads 4 --reps 1000 --out runs/bench/x.jsonl
    uv run ddt-bench compress --models kucuk,orta,buyuk,xl --reps 20 --out runs/bench/compress.jsonl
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


def trained_params(name: str):
    """5000 adım eğitilmiş ağırlıklar (gerçekçi aktivasyon için); yoksa init."""
    found = sorted(Path("runs").glob(f"*-{name}-s5000-*/final.pt"))
    if found:
        return torch.load(found[0]), str(found[0])
    return init_params(MODELS[name], 42), "init"


def boundary_tensors(name: str, B: int, data_dir: str = "data", split: int = 3) -> dict:
    """Ağda giden tensör türleri, gerçek veriyle (valid). Y1 micro sınırı ve Y2 için temsilî.
    akt: tanh çıktısı (Y1 ileri, Y2 yayın x) · emb: embedding çıktısı (Y2 ilk çift x)
    grad: katman girdisinin gradyanı (Y1 geri, Y2 kısmi dx_i) · dz: tanh öncesi gradyan (Y2 yayın)
    kismi_z: Y2 B katmanı kısmi toplamı h_i·W_B,i (1/split) · logits."""
    from ddt import data
    from ddt.model.split import tanh_after

    cfg = MODELS[name]
    p, src = trained_params(name)
    _, _, valid = data.load(data_dir)
    x, y = data.get_batch(valid, cfg.block_size, B, torch.Generator().manual_seed(0))
    h = ops.embedding_forward(p["emb"], x)
    hs, out = [h], {"emb": h}
    n = cfg.n_linear
    for k in range(n):
        z = ops.linear_forward(h, p[f"W{k}"], p[f"b{k}"])
        h = ops.tanh_forward(z) if tanh_after(cfg, k) else z
        hs.append(h)
    out["akt"] = hs[1]
    out["logits"] = hs[-1]
    if n >= 2:  # Y2 çift (L0, L1): parça 0'ın kısmi toplamı
        w = p["W0"].shape[1] // split
        out["kismi_z"] = hs[1][:, :w] @ p["W1"][:w, :]
    _, d = ops.cross_entropy_backward(hs[-1], y)
    for k in reversed(range(1, n)):
        dh, _, _ = ops.linear_backward(hs[k], p[f"W{k}"], d)
        d = ops.tanh_backward(hs[k], dh)
        if k == 1:
            out["grad"], out["dz"] = dh, d
    out["_src"] = src
    return out


def bench_compress(name: str, B: int, reps: int, nthreads: list[int]) -> list[dict]:
    from ddt.net import compress as C

    ts = boundary_tensors(name, B)
    src = ts.pop("_src")
    rows = []
    for kind, t in ts.items():
        raw = t.contiguous().numpy()
        mb = raw.nbytes / 1e6
        for method in C.METHODS:
            for nt in nthreads:
                comp = C.compress(raw, method, nthreads=nt)
                assert bytes(C.decompress(comp, nthreads=nt)) == raw.tobytes()
                c = stats(time_reps(lambda: C.compress(raw, method, nthreads=nt), reps, 2))
                d = stats(time_reps(lambda: C.decompress(comp, nthreads=nt), reps, 2))
                cd = (c["p50"] + d["p50"]) / 1e3  # sn
                saved = mb - len(comp) / 1e6
                rows.append({"kind": "compress", "model": name, "tensor": kind, "batch": B,
                             "shape": list(t.shape), "mb": mb, "ratio": mb * 1e6 / len(comp),
                             "method": method, "nthreads": nt, "comp_ms": c["p50"],
                             "decomp_ms": d["p50"], "comp_mb_s": mb / (c["p50"] / 1e3),
                             # bu hızdan yavaş linkte sıkıştırma kazandırır (MB/s)
                             "breakeven_mb_s": saved / cd if saved > 0 else 0.0,
                             "params": src})
    return rows


def ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",")]


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-bench", description="Lokal m ölçümü (K-045)")
    p.add_argument("kind", choices=["layer", "model", "compress"])
    p.add_argument("--nthreads", default="1,4", help="compress: blosc2 thread sayıları")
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
    if a.kind == "compress":
        for n in a.models.split(","):
            for r in bench_compress(n, a.batch, a.reps, ints(a.nthreads)):
                with open(out, "a") as f:
                    f.write(json.dumps({**r, **m}, ensure_ascii=False) + "\n")
                print(f"{n:<6} {r['tensor']:<8} {r['mb']:6.2f} MB {r['method']:<16} t={r['nthreads']} "
                      f"oran={r['ratio']:5.2f}  sık={r['comp_ms']:7.2f} ms  aç={r['decomp_ms']:6.2f} ms  "
                      f"eşik={r['breakeven_mb_s']:6.1f} MB/s", flush=True)
        return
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
