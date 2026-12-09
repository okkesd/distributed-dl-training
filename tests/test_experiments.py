"""F10.1 — deney koşturucu. Eğitim sahte fonksiyonla; veri varsa gerçek kısa B1 koşusu."""
import json

import pytest
from fastapi import FastAPI

from ddt import experiments as ex
from ddt.master.app import start_server, stop_server
from ddt.master.y1 import free_port
from ddt.train import TrainConfig
from test_split import HAS_DATA


def fake_train(calls, fail_on=None):
    def run(tc: TrainConfig) -> dict:
        calls.append(tc)
        if fail_on and fail_on in tc.name:
            raise RuntimeError("patladı")
        out = __import__("pathlib").Path(tc.out_dir) / tc.name
        out.mkdir(parents=True, exist_ok=True)
        s = {"run": tc.name, "val_loss": 1.5, "ms_per_step": 2.0}
        (out / "summary.json").write_text(json.dumps(s))
        return s
    return run


def test_matrix_preset_is_26_runs():
    exp = ex.load(preset="matrix")
    assert len(exp.runs) == 26
    names = [r.name for r in exp.runs]
    assert "b1-kucuk-r1" in names and "y1-orta-n3-r1" in names and "y2-xl-n4-r1" in names
    assert "y1-kucuk-n3-r1" not in names  # Küçük Y1 en fazla 2 stage (K-015)


def test_expand_grid_repeats_and_dedupe():
    runs = ex.expand({"steps": 10, "repeats": 2, "grid": [
        {"method": "b1", "model": ["kucuk", "orta"], "nodes": [2, 3]},  # b1'de nodes yok sayılır
        {"method": ["y2sim"], "model": "kucuk", "nodes": [2], "topology": ["star", "a2a"]},
    ]})
    assert [r.name for r in runs] == [
        "b1-kucuk-r1", "b1-kucuk-r2", "b1-orta-r1", "b1-orta-r2",
        "y2sim-kucuk-n2-r1", "y2sim-kucuk-n2-r2", "y2sim-kucuk-n2-a2a-r1", "y2sim-kucuk-n2-a2a-r2"]
    assert all(r.tc["steps"] == 10 and "nodes" not in r.tc for r in runs[:4])


def test_expand_rejects_unknown():
    with pytest.raises(ValueError):
        ex.expand({"stepz": 10})
    with pytest.raises(ValueError):
        ex.expand({"grid": [{"modell": ["kucuk"]}]})


def test_load_toml_and_overrides(tmp_path):
    p = tmp_path / "e.toml"
    p.write_text('steps = 5\n[[grid]]\nmethod = ["b0", "b1"]\nmodel = ["kucuk"]\n')
    exp = ex.load(str(p), overrides={"steps": 7, "name": None})
    assert exp.name == "e" and [r.tc["steps"] for r in exp.runs] == [7, 7]
    tc = exp.runs[0].train_config(exp.dir)
    assert tc.name == "b0-kucuk-r1" and tc.out_dir == "runs/e" and tc.steps == 7


def test_example_config_parses():
    exp = ex.load("experiments/matrix.toml")
    assert len(exp.runs) == 26


def test_execute_resume_and_failures(tmp_path):
    exp = ex.Experiment("e", ex.expand({"steps": 3, "grid": [
        {"method": ["b0", "b1"], "model": ["kucuk", "orta"]}]}), out_dir=str(tmp_path))
    calls = []
    res = ex.execute(exp, fake_train(calls, fail_on="b1-orta"), progress=lambda s: None)
    assert [r["status"] for r in res] == ["ok", "ok", "ok", "fail"]
    assert (exp.dir / "b1-orta-r1" / "error.txt").read_text().count("patladı")
    man = [json.loads(ln) for ln in (exp.dir / "manifest.jsonl").read_text().splitlines()]
    assert [m["status"] for m in man] == ["ok", "ok", "ok", "fail"]
    assert json.loads((exp.dir / "experiment.json").read_text())["name"] == "e"

    calls.clear()  # tekrar: bitenler atlanır, hatalı tekrar denenir
    res = ex.execute(exp, fake_train(calls), progress=lambda s: None)
    assert [r["status"] for r in res] == ["skipped"] * 3 + ["ok"]
    assert [c.name for c in calls] == ["b1-orta-r1"]

    calls.clear()
    ex.execute(exp, fake_train(calls), force=True, only="kucuk", progress=lambda s: None)
    assert [c.name for c in calls] == ["b0-kucuk-r1", "b1-kucuk-r1"]


def test_pre_info_and_net(tmp_path, monkeypatch):
    """Run başı /info ve ağ ölçümü. /info'su olmayan düğüm hata olarak kaydedilir, koşu sürer."""
    app = FastAPI()
    app.get("/info")(lambda: {"cpu": "x", "cores": 4})
    port = free_port()
    srv = start_server(app, "127.0.0.1", port)
    nodes = {"m": f"http://127.0.0.1:{port}", "yok": f"http://127.0.0.1:{free_port()}"}
    nets = []
    monkeypatch.setattr(ex, "measure_net", lambda n, progress=print: nets.append(n) or {"links": {}})
    try:
        exp = ex.Experiment("e", ex.expand({"grid": [{"method": "b1", "model": ["kucuk", "orta"]}]}),
                            pre={"nodes": nodes, "net": "run"}, out_dir=str(tmp_path))
        ex.execute(exp, fake_train([]), progress=lambda s: None)
    finally:
        stop_server(srv)
    info = json.loads((exp.dir / "b1-kucuk-r1" / "info.json").read_text())
    assert info["m"] == {"cpu": "x", "cores": 4} and "error" in info["yok"]
    assert len(nets) == 2 and (exp.dir / "b1-orta-r1" / "net.json").exists()


def test_no_nodes_skips_pre(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "measure_net", lambda *a, **k: pytest.fail("çağrılmamalı"))
    exp = ex.Experiment("e", ex.expand({"grid": [{"method": "b1"}]}), out_dir=str(tmp_path))
    ex.execute(exp, fake_train([]), progress=lambda s: None)
    assert not (exp.dir / "b1-kucuk-r1" / "info.json").exists()


@pytest.mark.skipif(not HAS_DATA, reason="veri yok (uv run ddt-data)")
def test_real_short_run(tmp_path):
    exp = ex.Experiment("e", ex.expand({"steps": 4, "eval_every": 2, "eval_windows": 256,
                                        "grid": [{"method": ["b1"], "model": "kucuk"}]}),
                        out_dir=str(tmp_path))
    (res,) = ex.execute(exp, progress=lambda s: None)
    assert res["status"] == "ok"
    assert (exp.dir / "b1-kucuk-r1" / "history.csv").exists()
