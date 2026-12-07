"""Deney koşturucu — F10.1 (Selin).

Config (model, yöntem, düğüm sayısı, tekrar, ...) → koşu listesi → her koşu `train.run` ile
sırayla → sonuçlar `runs/<deney>/<koşu>/`. Run başında worker `/info` ve ağ ölçümü (F1.8).

    uv run ddt-exp experiments/matrix.toml            # çalıştır
    uv run ddt-exp experiments/matrix.toml --dry-run  # sadece listele
    uv run ddt-exp --preset matrix --steps 1000 --name lan-1207

Config (TOML):

    name = "lan-1207"          # deney adı → runs/lan-1207/
    steps = 1000               # TrainConfig alanları (hepsi opsiyonel, varsayılan train.py'den)
    repeats = 1                # K-016
    workers = "local"          # y1: "local" veya worker adresleri (F4 gelince)

    [[grid]]                   # her blok kartezyen çarpım; bloklar birleşir
    method = ["b1"]
    model = ["kucuk", "orta", "buyuk", "xl"]

    [[grid]]
    method = ["y1"]
    model = ["orta", "buyuk", "xl"]
    nodes = [2, 3, 4]

    [pre]                      # run başı ölçümler
    nodes = { okkes = "http://10.10.0.1:8000", rabia = "http://10.10.0.2:8000" }  # ilki ana düğüm
    info = true                # her koşu başında GET /info → <koşu>/info.json
    net = "once"               # "once" (deney başında), "run" (her koşu), "off" → net.json

- Yeniden başlatılabilir: `summary.json`'ı olan koşu atlanır (`--force` tekrar koşar).
- Hata koşuyu durdurur, deneyi durdurmaz; durum `runs/<deney>/manifest.jsonl`'e yazılır.
- Ağ ölçümü `ddt.net.measure` modülü varsa yapılır (F1.8); yoksa veya düğüm verilmediyse atlanır.
"""
import argparse
import itertools
import json
import re
import time
import tomllib
import traceback
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import httpx

from ddt.train import TrainConfig

# 09 "Deney matrisi": B1 + Y1 + Y2 = 4 + 10 + 12 = 26 koşu (tekrar hariç). B0 doğruluk referansı.
MATRIX = {
    "grid": [
        {"method": ["b1"], "model": ["kucuk", "orta", "buyuk", "xl"]},
        {"method": ["y1"], "model": ["kucuk"], "nodes": [2]},
        {"method": ["y1"], "model": ["orta", "buyuk", "xl"], "nodes": [2, 3, 4]},
        {"method": ["y2"], "model": ["kucuk", "orta", "buyuk", "xl"], "nodes": [2, 3, 4]},
    ],
}
PRESETS = {"matrix": MATRIX}

_TC_FIELDS = {f.name for f in fields(TrainConfig)}
_LOCAL_METHODS = {"b0", "b1"}  # tek makine: düğüm sayısı anlamsız


@dataclass
class Run:
    name: str
    repeat: int
    tc: dict  # TrainConfig alanları

    def train_config(self, exp_dir: Path) -> TrainConfig:
        return TrainConfig(**{**self.tc, "out_dir": str(exp_dir), "name": self.name})


@dataclass
class Experiment:
    name: str
    runs: list[Run]
    pre: dict = field(default_factory=dict)
    out_dir: str = "runs"

    @property
    def dir(self) -> Path:
        return Path(self.out_dir) / self.name


def run_name(tc: dict, repeat: int) -> str:
    """b1-kucuk-r1, y1-orta-n3-r1, y2-xl-n4-a2a-r2 (09 isimlendirmesi: yöntem-model-düğüm-tekrar)."""
    parts = [tc["method"], tc["model"]]
    if tc["method"] not in _LOCAL_METHODS:
        parts.append(f"n{tc.get('nodes', TrainConfig.nodes)}")
        if tc.get("topology", "star") != "star":
            parts.append(tc["topology"])
    return "-".join(parts) + f"-r{repeat}"


def expand(cfg: dict) -> list[Run]:
    """Config → koşu listesi. Üst düzey TrainConfig alanları her koşuya, grid blokları çarpımla."""
    # name, out_dir deneyin; koşu adı ve klasörü koşturucu verir
    base = {k: v for k, v in cfg.items() if k in _TC_FIELDS - {"name", "out_dir"}}
    unknown = set(cfg) - _TC_FIELDS - {"name", "grid", "pre", "repeats", "out_dir", "preset"}
    if unknown:
        raise ValueError(f"bilinmeyen config alanı: {sorted(unknown)}")
    repeats = int(cfg.get("repeats", 1))
    runs, seen = [], set()
    for block in cfg.get("grid", [{}]):
        bad = set(block) - (_TC_FIELDS - {"name", "out_dir"})
        if bad:
            raise ValueError(f"grid'de bilinmeyen alan: {sorted(bad)}")
        keys = list(block)
        vals = [v if isinstance(v, list) else [v] for v in block.values()]
        for combo in itertools.product(*vals):
            tc = {**base, **dict(zip(keys, combo))}
            tc.setdefault("method", TrainConfig.method)
            tc.setdefault("model", TrainConfig.model)
            if tc["method"] in _LOCAL_METHODS:
                tc.pop("nodes", None)
            for r in range(1, repeats + 1):
                name = run_name(tc, r)
                if name in seen:
                    continue
                seen.add(name)
                runs.append(Run(name, r, {**tc, "seed": tc.get("seed", TrainConfig.seed)}))
    return runs


def load(path: str | None = None, preset: str | None = None, overrides: dict | None = None) -> Experiment:
    cfg: dict = {}
    if preset:
        cfg.update(json.loads(json.dumps(PRESETS[preset])))
    if path:
        with open(path, "rb") as f:
            cfg.update(tomllib.load(f))
        cfg.setdefault("name", Path(path).stem)
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    name = cfg.get("name") or preset or datetime.now().strftime("exp-%Y%m%d-%H%M")
    return Experiment(name, expand(cfg), cfg.get("pre", {}), cfg.get("out_dir", "runs"))


# --- run başı ölçümler -------------------------------------------------------------

def collect_info(nodes: dict[str, str], timeout: float = 15.0) -> dict[str, dict]:
    """Her düğümden GET /info (F1.5). Ulaşılamayan veya endpoint'i olmayan düğüm `{"error": ...}`."""
    out = {}
    with httpx.Client(timeout=timeout) as c:
        for name, url in nodes.items():
            try:
                r = c.get(f"{url.rstrip('/')}/info")
                r.raise_for_status()
                out[name] = r.json()
            except (httpx.HTTPError, ValueError) as e:
                out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def measure_net(nodes: dict[str, str], progress=print) -> dict | None:
    """F1.8 ağ ölçümü. `ddt.net.measure` yoksa None."""
    try:
        from ddt.net import measure
    except ImportError:
        progress("  ağ ölçümü atlandı: ddt.net.measure yok (F1.8)")
        return None
    return measure.measure_cluster(nodes, progress=progress)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def _log_manifest(exp: Experiment, rec: dict) -> None:
    exp.dir.mkdir(parents=True, exist_ok=True)
    with open(exp.dir / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --- koşturma ------------------------------------------------------------------------

def execute(exp: Experiment, train_fn=None, force: bool = False, only: str | None = None,
            progress=print) -> list[dict]:
    """Koşuları sırayla çalıştırır. train_fn(TrainConfig) -> summary (test için değiştirilebilir)."""
    if train_fn is None:
        from ddt.train import run as train_fn
    runs = [r for r in exp.runs if not only or re.search(only, r.name)]
    nodes = exp.pre.get("nodes") or {}
    net_mode = exp.pre.get("net", "once") if nodes else "off"
    want_info = bool(exp.pre.get("info", True)) and bool(nodes)

    exp.dir.mkdir(parents=True, exist_ok=True)
    _write_json(exp.dir / "experiment.json",
                {"name": exp.name, "date": datetime.now().isoformat(timespec="seconds"),
                 "pre": exp.pre, "runs": [asdict(r) for r in exp.runs]})
    progress(f"[ddt-exp] {exp.name}: {len(runs)} koşu → {exp.dir}")
    if net_mode == "once":
        net = measure_net(nodes, progress)
        if net is not None:
            _write_json(exp.dir / "net.json", net)

    results = []
    for i, run in enumerate(runs, 1):
        out = exp.dir / run.name
        if (out / "summary.json").exists() and not force:
            progress(f"[{i}/{len(runs)}] {run.name}: zaten var, atlandı")
            results.append({"run": run.name, "status": "skipped"})
            continue
        progress(f"[{i}/{len(runs)}] {run.name}")
        out.mkdir(parents=True, exist_ok=True)
        if want_info:
            _write_json(out / "info.json", collect_info(nodes))
        if net_mode == "run":
            net = measure_net(nodes, progress)
            if net is not None:
                _write_json(out / "net.json", net)
        t0 = time.perf_counter_ns()
        rec = {"run": run.name, "repeat": run.repeat, "config": run.tc,
               "start": datetime.now().isoformat(timespec="seconds")}
        try:
            summary = train_fn(run.train_config(exp.dir))
            rec.update(status="ok", val_loss=summary.get("val_loss"),
                       ms_per_step=summary.get("ms_per_step"))
        except Exception as e:  # noqa: BLE001 — bir koşunun hatası deneyi durdurmaz
            rec.update(status="fail", error=f"{type(e).__name__}: {e}")
            (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            progress(f"  HATA: {rec['error']}")
        rec["wall_s"] = round((time.perf_counter_ns() - t0) / 1e9, 3)
        _log_manifest(exp, rec)
        results.append(rec)
    ok = sum(r["status"] == "ok" for r in results)
    fail = sum(r["status"] == "fail" for r in results)
    progress(f"[ddt-exp] bitti: {ok} başarılı, {fail} hatalı, "
             f"{len(results) - ok - fail} atlandı → {exp.dir}/manifest.jsonl")
    return results


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-exp", description="Deney koşturucu (F10.1)")
    p.add_argument("config", nargs="?", help="TOML config dosyası")
    p.add_argument("--preset", choices=list(PRESETS), help="hazır config (matrix: 09 deney matrisi)")
    p.add_argument("--name", help="deney adı (runs/<ad>/)")
    p.add_argument("--steps", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--only", help="sadece adı bu regex'e uyan koşular, ör. 'y1-orta'")
    p.add_argument("--force", action="store_true", help="biten koşuları da tekrar koş")
    p.add_argument("--dry-run", action="store_true", help="koşu listesini yaz, çalıştırma")
    a = p.parse_args()
    if not a.config and not a.preset:
        p.error("config dosyası veya --preset gerekli")
    exp = load(a.config, a.preset, {"name": a.name, "steps": a.steps, "repeats": a.repeats})
    if a.dry_run:
        runs = [r for r in exp.runs if not a.only or re.search(a.only, r.name)]
        print(f"{exp.name}: {len(runs)} koşu → {exp.dir}")
        for r in runs:
            extra = {k: v for k, v in r.tc.items() if k not in ("method", "model", "nodes", "seed")}
            print(f"  {r.name:<24} {extra if extra else ''}")
        return
    execute(exp, force=a.force, only=a.only)


if __name__ == "__main__":
    main()
