"""Ağ ölçümü — F1.8 (Selin).

Düğüm çiftleri arası RTT ve bant genişliği. Gerçek iletim yolu ölçülür: aynı HTTP sunucusu
(worker/ana düğüm uygulaması), `serialize.encode` ile tensör gövdesi, keep-alive bağlantı.

- `measure_link(target)`: bu süreçten target'a. RTT (`/net/ping` medyanı) ve farklı boyutlarda
  `POST /net/sink` süresi. Fit: `ms = latency_ms + bayt / verim` (en küçük kareler).
- `measure_cluster(nodes)`: çiftleri sırayla ölçer (aynı anda iki ölçüm olmaz). Çift a→b için
  a'nın `POST /net/measure`'ı çağrılır, ölçümü a yapar. Her bağlantı loga `net` olayı.
- `link_mb_s(res, master)`: düğüm başı ağ hızı, `NodeProfile.mb_s` için (F4.5, S-026).

Kullanım (her düğümde `ddt --role worker` açıkken, herhangi bir makineden):
    uv run ddt-net --nodes okkes=http://10.10.0.1:8000 rabia=http://10.10.0.2:8000 \\
                   --out runs/net/lan.json [--pairs star] [--full]

Not: `ddt-lan` (F0.6) kendi ajanıyla ham TCP + HTTP ölçer, LAN kurulumu için tek seferlik.
Bu modül deney öncesi otomatik ölçüm içindir (F10.1 çağırır).
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx
import torch

from ddt.net.serialize import encode
from ddt.obs import NULL, Logger

# Varsayılan: deney öncesi hızlı ölçüm. Gerçek aktivasyon boyutları: batch 256 × 2048 fp32 = 2 MB,
# XL (3584) = 3.5 MB. --full 16 MB ekler.
SIZES = [4 << 10, 64 << 10, 1 << 20, 4 << 20]
FULL_SIZES = SIZES + [16 << 20]
REPS = 5
WARMUP = 1
PINGS = 20
LINK_TIMEOUT_S = 60.0


def _body(size: int) -> tuple[bytes, dict]:
    body, h = encode(torch.zeros(size // 4, dtype=torch.float32))
    h["Content-Type"] = "application/octet-stream"
    return body, h


def fit(points: list[dict]) -> dict:
    """En küçük kareler: ms = a + b·bayt. latency_ms = a (≥0), mb_s = 1/b. Tek nokta: None."""
    if len(points) < 2:
        return {"latency_ms": points[0]["ms"] if points else None, "mb_s": None}
    xs = [p["bytes"] for p in points]
    ys = [p["ms"] for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    return {"latency_ms": round(max(a, 0.0), 3),
            "mb_s": round(1e3 / b / 1e6, 1) if b > 0 else None}


def ping(client: httpx.Client, url: str, n: int = PINGS, warmup: int = 3) -> dict:
    ts = []
    for i in range(n + warmup):
        t0 = time.perf_counter_ns()
        client.get(f"{url}/net/ping").raise_for_status()
        if i >= warmup:
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    return {"rtt_ms": round(statistics.median(ts), 3), "rtt_min_ms": round(min(ts), 3)}


def upload(client: httpx.Client, url: str, sizes: list[int] = SIZES, reps: int = REPS,
           warmup: int = WARMUP) -> list[dict]:
    """Her boyut için `reps` gönderimin medyanı. ms: istek gönderildi → yanıt alındı."""
    out = []
    for size in sizes:
        body, h = _body(size)
        ts = []
        for i in range(reps + warmup):
            t0 = time.perf_counter_ns()
            r = client.post(f"{url}/net/sink", content=body, headers=h)
            r.raise_for_status()
            if i >= warmup:
                ts.append((time.perf_counter_ns() - t0) / 1e6)
        if r.json().get("bytes") != len(body):
            raise RuntimeError(f"eksik gövde: {url} {r.json()} != {len(body)}")
        ms = statistics.median(ts)
        out.append({"bytes": len(body), "ms": round(ms, 3),
                    "mb_s": round(len(body) / 1e6 / (ms / 1e3), 1)})
    return out


def measure_link(target: str, sizes: list[int] = SIZES, reps: int = REPS,
                 pings: int = PINGS, timeout: float = LINK_TIMEOUT_S) -> dict:
    """Bu süreçten target'a (worker'da `/net/measure` bunu çağırır)."""
    target = target.rstrip("/")
    with httpx.Client(timeout=timeout) as c:
        res = ping(c, target, pings)
        pts = upload(c, target, sizes, reps)
    return {**res, **fit(pts), "points": pts}


def pairs_of(names: list[str], mode: str = "all") -> list[tuple[str, str]]:
    """all: tüm sıralı çiftler. star: names[0] (ana düğüm) ↔ diğerleri, iki yön."""
    if mode == "all":
        return [(a, b) for a in names for b in names if a != b]
    if mode == "star":
        m = names[0]
        return [p for w in names[1:] for p in ((m, w), (w, m))]
    raise ValueError(f"bilinmeyen çift modu: {mode}")


def measure_cluster(nodes: dict[str, str], pairs: str = "all", sizes: list[int] = SIZES,
                    reps: int = REPS, log=NULL, progress=print) -> dict:
    """nodes: ad → URL, ilki ana düğüm. Sonuç: {"nodes", "links": {"a>b": {...}}}.
    Ulaşılamayan bağlantı `{"error": ...}` olur, ölçüm devam eder."""
    names = list(nodes)
    todo = pairs_of(names, pairs)
    links = {}
    with httpx.Client(timeout=LINK_TIMEOUT_S * (len(sizes) + 2)) as c:
        for i, (a, b) in enumerate(todo, 1):
            key = f"{a}>{b}"
            t0 = time.perf_counter_ns()
            try:
                r = c.post(f"{nodes[a].rstrip('/')}/net/measure",
                           json={"target": nodes[b], "sizes": sizes, "reps": reps})
                res = r.json() if r.status_code == 200 else {"error": f"{r.status_code}: {r.text[:300]}"}
            except (httpx.HTTPError, ValueError) as e:
                res = {"error": f"{type(e).__name__}: {e}"}
            links[key] = res
            log.event("net", dur_ns=time.perf_counter_ns() - t0, peer=b, src=a, dst=b, **res)
            if "error" in res:
                progress(f"  [{i}/{len(todo)}] {key}: HATA {res['error']}")
            else:
                progress(f"  [{i}/{len(todo)}] {key}: RTT {res['rtt_ms']:.2f} ms, "
                         f"sabit {res['latency_ms']:.2f} ms, {res['mb_s']} MB/s")
    return {"nodes": nodes, "pairs": pairs, "sizes": sizes, "reps": reps, "links": links}


def link_mb_s(res: dict, master: str | None = None) -> dict[str, float | None]:
    """Düğüm başı ağ hızı (MB/s): ana düğümle iki yönün yavaşı. NodeProfile.mb_s (F4.5).
    Ana düğümün kendisi: worker'larla bağlantılarının en yavaşı."""
    names = list(res["nodes"])
    master = master or names[0]
    links = res["links"]

    def rate(a, b):
        return links.get(f"{a}>{b}", {}).get("mb_s")

    out = {}
    for w in names:
        if w == master:
            continue
        vals = [v for v in (rate(master, w), rate(w, master)) if v]
        out[w] = min(vals) if vals else None
    ws = [v for v in out.values() if v]
    out[master] = min(ws) if ws else None
    return out


def render(res: dict) -> str:
    """Markdown tablo (memory/08 düğüm tablosuna veya rapora)."""
    sizes = res["sizes"]
    head = ("| Yön | RTT ms | Sabit ms | Verim MB/s | "
            + " | ".join(f"{s >> 10} KB ms" for s in sizes) + " |")
    L = [head, "|" + "---|" * (4 + len(sizes))]
    for k, v in res["links"].items():
        if "error" in v:
            L.append(f"| {k} | hata: {v['error']} |" + " |" * (2 + len(sizes)))
            continue
        pts = " | ".join(f"{p['ms']:.2f}" for p in v["points"])
        L.append(f"| {k} | {v['rtt_ms']:.2f} | {v['latency_ms']:.2f} | {v['mb_s']} | {pts} |")
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-net", description="Düğümler arası RTT ve bant genişliği (F1.8)")
    p.add_argument("--nodes", nargs="+", required=True,
                   help="ad=URL, ilki ana düğüm. Ör. okkes=http://10.10.0.1:8000")
    p.add_argument("--pairs", choices=["all", "star"], default="all")
    p.add_argument("--full", action="store_true", help="16 MB boyutunu da ölç")
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--out", default=None, help="sonuç JSON dosyası")
    p.add_argument("--run", default=None, help="run adı verilirse logs/<run>/net.jsonl'e yazılır")
    a = p.parse_args()

    nodes = {}
    for item in a.nodes:
        name, sep, url = item.partition("=")
        if not sep:
            p.error(f"ad=URL bekleniyordu: {item}")
        nodes[name] = url.rstrip("/")
    sizes = FULL_SIZES if a.full else SIZES
    n_pairs = len(pairs_of(list(nodes), a.pairs))
    print(f"[ddt-net] {len(nodes)} düğüm, {n_pairs} bağlantı, boyutlar "
          f"{[s >> 10 for s in sizes]} KB, {a.reps} tekrar")
    log = Logger(a.run, "net", "master") if a.run else NULL
    try:
        res = measure_cluster(nodes, a.pairs, sizes, a.reps, log)
    finally:
        log.close()
    print()
    print(render(res))
    print("\nDüğüm ağ hızı (MB/s, ana düğümle yavaş yön):", link_mb_s(res))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"→ {a.out}")


if __name__ == "__main__":
    main()
