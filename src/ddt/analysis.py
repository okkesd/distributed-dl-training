"""Analiz — F10.5 (Selin). Deney klasöründeki koşuları birleştirir, tablolar ve rapor üretir.

    uv run ddt-analyze runs/matrix            # → runs/matrix/analysis/{*.csv, report.md, *.png}
    uv run ddt-analyze runs/matrix --no-plots

Girdi (koşu başına, `train.py` çıktısı): `summary.json`, `history.csv`, varsa `load.jsonl` (Y1 yük
raporu). Varsa JSONL olay logları (`08` log şeması, F2.3): `<koşu>/logs/*.jsonl` veya
`logs/<koşu>/*.jsonl`. Loglar yoksa süre dağılımı ve p50/p95 boş kalır, geri kalan çalışır.

Çıktı:
- `runs.csv`      : koşu başı satır (tekrarlar ayrı)
- `summary.csv`   : (yöntem, model, düğüm, topoloji) başı ortalama ± std, B1'e göre hız, B0'a göre val farkı
- `breakdown.csv` : loglardan adım başı süre dağılımı (hesap / serileştirme / sıkıştırma / iletişim / bekleme)
- `report.md`     : tablolar (grafiklerin tablo görünümü)
"""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

# 08 log şeması → süre dağılımı kategorileri
CATEGORIES = {
    "compute": ("fwd_compute", "bwd_compute", "update"),
    "serialize": ("serialize", "deserialize"),
    "compress": ("compress", "decompress"),
    "comm": ("send",),
    "wait": ("wait",),
}
CATEGORY_TR = {"compute": "hesap", "serialize": "serileştirme", "compress": "sıkıştırma",
               "comm": "iletişim", "wait": "bekleme"}
METHOD_ORDER = ["b0", "b1", "y1", "y2", "y1sim", "y2sim"]
MODEL_ORDER = ["kucuk", "orta", "buyuk", "xl"]
LOCAL = {"b0", "b1"}


def _order(seq, key):
    return lambda v: (seq.index(v[key]) if v[key] in seq else len(seq), str(v[key]))


# --- okuma -------------------------------------------------------------------------

def read_history(run_dir: Path) -> list[dict]:
    p = run_dir / "history.csv"
    if not p.exists():
        return []
    out = []
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            out.append({k: (float(v) if v not in ("", "None") else None) for k, v in r.items()})
    return out


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # çökmede yarım kalan satır
                continue
    return out


def read_events(run_dir: Path, logs_root: Path | None) -> list[dict]:
    files = sorted((run_dir / "logs").glob("*.jsonl"))
    if not files and logs_root is not None:
        files = sorted((logs_root / run_dir.name).glob("*.jsonl"))
    events = []
    for p in files:
        events.extend(read_jsonl(p))
    return events


def run_row(run_dir: Path) -> dict | None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        return None
    s = json.loads(sp.read_text())
    c = s.get("config", {})
    m = re.search(r"-r(\d+)$", run_dir.name)
    method = c.get("method", "?")
    row = {
        "run": run_dir.name,
        "method": method,
        "model": c.get("model", "?"),
        "nodes": 1 if method in LOCAL else c.get("nodes"),
        "topology": c.get("topology", "star") if method.startswith("y2") else "",
        "micro": c.get("micro") if method.startswith("y1") else None,
        "repeat": int(m.group(1)) if m else 1,
        "steps": c.get("steps"),
        "batch": c.get("batch"),
        "n_params": s.get("n_params"),
        "val_loss": s.get("val_loss"),
        "train_s": s.get("train_s"),
        "ms_per_step": s.get("ms_per_step"),
    }
    load = s.get("load") or {}
    if load:  # Y1 yük raporu (F6.5): stage başı adım ortalaması
        row["stage_compute_ms"] = round(sum(v["compute_ms"] for v in load.values()), 3)
        row["stage_idle_ms"] = round(sum(v["idle_ms"] for v in load.values()), 3)
        row["max_queue"] = max(v["max_queue"] for v in load.values())
    return row


def breakdown(events: list[dict], steps: int | None) -> dict:
    """Loglardan adım başı süre dağılımı (ms), aktarılan bayt, adım süresi p50/p95.

    - Kategori süresi: tüm düğümlerde toplam / adım. Düğüm başı ayrıca `nodes` altında.
    - Adım süresi: ana düğüm olaylarının adım içi kapsadığı aralık (`t_ns` varsa). Sadece aynı
      düğümün zaman damgaları karşılaştırılır (K-011).
    """
    if not events:
        return {}
    n_steps = steps or len({e.get("step") for e in events if e.get("step") is not None}) or 1
    cat_of = {ev: cat for cat, evs in CATEGORIES.items() for ev in evs}
    total = defaultdict(int)
    per_node = defaultdict(lambda: defaultdict(int))
    sent = 0
    spans = defaultdict(lambda: [None, None])
    for e in events:
        cat = cat_of.get(e.get("event"))
        dur = int(e.get("dur_ns") or 0)
        if cat:
            total[cat] += dur
            per_node[e.get("node", "?")][cat] += dur
        if e.get("event") == "send":
            sent += int(e.get("bytes") or 0)
        if e.get("role") == "master" and e.get("step") is not None and "t_ns" in e and cat:
            sp = spans[e["step"]]
            t0, t1 = e["t_ns"] - dur, e["t_ns"]  # t_ns olay yazıldığı an (bitiş)
            sp[0] = t0 if sp[0] is None else min(sp[0], t0)
            sp[1] = t1 if sp[1] is None else max(sp[1], t1)
    out = {f"{c}_ms": round(total[c] / 1e6 / n_steps, 3) for c in CATEGORIES}
    out["sent_mb_per_step"] = round(sent / 1e6 / n_steps, 3)
    out["sent_mb_total"] = round(sent / 1e6, 3)
    durs = sorted((b - a) / 1e6 for a, b in spans.values() if a is not None)
    if durs:
        out["step_p50_ms"] = round(statistics.median(durs), 3)
        out["step_p95_ms"] = round(durs[min(len(durs) - 1, int(0.95 * len(durs)))], 3)
    out["nodes"] = {n: {f"{c}_ms": round(v[c] / 1e6 / n_steps, 3) for c in CATEGORIES}
                    for n, v in per_node.items()}
    return out


# --- birleştirme ---------------------------------------------------------------------

def collect(exp_dir: str | Path, logs_root: str | Path | None = "logs") -> dict:
    """Deney klasörü → {"runs": [...], "histories": {koşu: [...]}, "breakdowns": {koşu: {...}}}."""
    exp_dir = Path(exp_dir)
    logs_root = Path(logs_root) if logs_root else None
    status = {}
    man = exp_dir / "manifest.jsonl"
    if man.exists():
        for r in read_jsonl(man):
            status[r["run"]] = r
    runs, hist, brk = [], {}, {}
    for d in sorted(p for p in exp_dir.iterdir() if p.is_dir() and p.name != "analysis"):
        row = run_row(d)
        if row is None:
            continue
        runs.append(row)
        hist[d.name] = read_history(d)
        b = breakdown(read_events(d, logs_root), row["steps"])
        if b:
            brk[d.name] = b
            row.update({k: v for k, v in b.items() if k != "nodes"})
    failed = [r for name, r in status.items() if r.get("status") == "fail"
              and name not in {x["run"] for x in runs}]
    runs.sort(key=lambda r: (_order(MODEL_ORDER, "model")(r), _order(METHOD_ORDER, "method")(r),
                             r["nodes"] or 0, r["topology"], r["repeat"]))
    return {"name": exp_dir.name, "runs": runs, "histories": hist, "breakdowns": brk,
            "failed": failed}


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def aggregate(runs: list[dict]) -> list[dict]:
    """Tekrarları birleştirir. Hız: B1 ms/adım ÷ bu ms/adım (aynı model; B1 yoksa B0).
    val_diff_b0: bu val − B0 val (doğruluk; K-012 gereği ~0 olmalı)."""
    groups = defaultdict(list)
    for r in runs:
        groups[(r["method"], r["model"], r["nodes"], r["topology"])].append(r)
    out = []
    for (method, model, nodes, topo), rs in groups.items():
        ms, ms_sd = _mean_std([r["ms_per_step"] for r in rs])
        val, val_sd = _mean_std([r["val_loss"] for r in rs])
        tr, _ = _mean_std([r["train_s"] for r in rs])
        row = {"method": method, "model": model, "nodes": nodes, "topology": topo, "reps": len(rs),
               "n_params": rs[0]["n_params"], "steps": rs[0]["steps"],
               "ms_per_step": ms, "ms_per_step_sd": ms_sd, "train_s": tr,
               "val_loss": val, "val_loss_sd": val_sd}
        for k in [f"{c}_ms" for c in CATEGORIES] + ["sent_mb_per_step", "step_p50_ms", "step_p95_ms"]:
            v, _ = _mean_std([r.get(k) for r in rs])
            if v is not None:
                row[k] = v
        out.append(row)
    ref = {}
    for r in out:
        if r["method"] in LOCAL and r["ms_per_step"]:
            # B1 öncelikli (K-004: dağıtık kod elle yazılmış hesabı kullanır)
            if r["model"] not in ref or r["method"] == "b1":
                ref[r["model"]] = r
    b0 = {r["model"]: r for r in out if r["method"] == "b0"}
    for r in out:
        base = ref.get(r["model"])
        r["speedup"] = (base["ms_per_step"] / r["ms_per_step"]
                        if base and r["ms_per_step"] else None)
        r["speedup_ref"] = base["method"] if base else None
        r["val_diff_b0"] = (r["val_loss"] - b0[r["model"]]["val_loss"]
                            if r["model"] in b0 and r["val_loss"] is not None else None)
    out.sort(key=lambda r: (_order(MODEL_ORDER, "model")(r), _order(METHOD_ORDER, "method")(r),
                            r["nodes"] or 0, r["topology"]))
    return out


# --- çıktı ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def _fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def label(r: dict) -> str:
    """b1, y1 n3, y2 n4 a2a."""
    s = r["method"].upper().replace("SIM", "sim")
    if r["method"] not in LOCAL:
        s += f" n{r['nodes']}"
    if r.get("topology") not in ("", "star", None):
        s += f" {r['topology']}"
    return s


def report_md(res: dict, summary: list[dict], plots: list[str]) -> str:
    L = [f"# Deney analizi: {res['name']}", "",
         f"{len(res['runs'])} koşu, {len(summary)} kombinasyon. Kaynak: `ddt-analyze` (F10.5).", ""]
    if res["failed"]:
        L += ["**Hatalı koşular:** " + ", ".join(f"`{r['run']}` ({r.get('error', '?')})"
                                                  for r in res["failed"]), ""]
    L += ["## Süre ve doğruluk", "",
          "Hız: referans (B1, yoksa B0) ms/adım ÷ bu ms/adım; >1 kazanç. "
          "Val farkı: bu − B0 (aynı seed ve batch'te ~0 olmalı, K-012).", "",
          "| Model | Yöntem | Tekrar | ms/adım | ± | Hız | Toplam sn | Val loss | Val farkı (B0) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        L.append(f"| {r['model']} | {label(r)} | {r['reps']} | {_fmt(r['ms_per_step'])} | "
                 f"{_fmt(r['ms_per_step_sd'])} | {_fmt(r['speedup'])} | {_fmt(r['train_s'], 1)} | "
                 f"{_fmt(r['val_loss'], 4)} | {_fmt(r['val_diff_b0'], 5)} |")
    if res["breakdowns"]:
        cats = list(CATEGORIES)
        L += ["", "## Süre dağılımı (adım başı ms, tüm düğümler toplamı, loglardan)", "",
              "İletişim ≈ `send` süresi; senkron isteklerde karşı tarafın hesabını da içerir (`08`).", "",
              "| Model | Yöntem | " + " | ".join(CATEGORY_TR[c] for c in cats)
              + " | Gönderilen MB/adım | Adım p50 | Adım p95 |",
              "|---|---|" + "---|" * (len(cats) + 3)]
        for r in summary:
            if not any(f"{c}_ms" in r for c in cats):
                continue
            L.append(f"| {r['model']} | {label(r)} | "
                     + " | ".join(_fmt(r.get(f"{c}_ms")) for c in cats)
                     + f" | {_fmt(r.get('sent_mb_per_step'))} | {_fmt(r.get('step_p50_ms'))} | "
                       f"{_fmt(r.get('step_p95_ms'))} |")
    else:
        L += ["", "Süre dağılımı yok: koşularda JSONL olay logu bulunamadı (F2.3 eğitim koduna "
                  "bağlanınca dolar)."]
    y1 = [r for r in res["runs"] if "stage_compute_ms" in r]
    if y1:
        L += ["", "## Y1 yük raporu (F6.5, stage toplamı, adım başı ms)", "",
              "| Koşu | Hesap | Boşta | En büyük kuyruk |", "|---|---|---|---|"]
        L += [f"| {r['run']} | {_fmt(r['stage_compute_ms'])} | {_fmt(r['stage_idle_ms'])} | "
              f"{r['max_queue']} |" for r in y1]
    if plots:
        L += ["", "## Grafikler", ""] + [f"![{p}]({p})" for p in plots]
    return "\n".join(L) + "\n"


def analyze(exp_dir: str | Path, logs_root: str | Path | None = "logs", plots: bool = True,
            progress=print) -> dict:
    res = collect(exp_dir, logs_root)
    if not res["runs"]:
        raise SystemExit(f"koşu bulunamadı: {exp_dir} (summary.json yok)")
    out = Path(exp_dir) / "analysis"
    out.mkdir(exist_ok=True)
    summary = aggregate(res["runs"])
    write_csv(out / "runs.csv", res["runs"])
    write_csv(out / "summary.csv", summary)
    brk_rows = [{"run": k, "node": n, **v} for k, b in res["breakdowns"].items()
                for n, v in b["nodes"].items()]
    write_csv(out / "breakdown.csv", brk_rows)
    made = []
    if plots:
        from ddt import plots as P

        made = P.make_all(res, summary, out)
    (out / "report.md").write_text(report_md(res, summary, made), encoding="utf-8")
    progress(f"[ddt-analyze] {len(res['runs'])} koşu, {len(summary)} kombinasyon, "
             f"{len(made)} grafik → {out}")
    return {"res": res, "summary": summary, "plots": made, "out": out}


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-analyze", description="Deney analizi ve grafikler (F10.5, F11.1)")
    p.add_argument("exp_dir", help="deney klasörü, ör. runs/matrix")
    p.add_argument("--logs", default="logs", help="JSONL log kökü (logs/<koşu>/*.jsonl)")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    analyze(a.exp_dir, a.logs, plots=not a.no_plots)


if __name__ == "__main__":
    main()
