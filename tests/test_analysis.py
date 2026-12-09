"""F10.5, F11.1 — analiz ve grafikler. Sentetik deney klasörü (train.py çıktı formatı + 08 JSONL)."""
import csv
import json

import pytest

from ddt import analysis as an

MS = {("b0", "kucuk"): 3.0, ("b1", "kucuk"): 2.5, ("b1", "orta"): 20.0, ("b0", "orta"): 21.0,
      ("y1", "orta", 2): 30.0, ("y1", "orta", 3): 25.0, ("y2", "orta", 2): 18.0,
      ("y2", "orta", 3): 15.0, ("y1", "kucuk", 2): 10.0}
PARAMS = {"kucuk": 550_554, "orta": 4_292_506}


def make_run(root, method, model, nodes=None, rep=1, ms=10.0, val=1.5, events=None, steps=4):
    name = f"{method}-{model}" + (f"-n{nodes}" if nodes else "") + f"-r{rep}"
    d = root / name
    d.mkdir(parents=True)
    cfg = {"method": method, "model": model, "steps": steps, "batch": 256, "nodes": nodes or 2,
           "micro": 4, "topology": "star"}
    s = {"run": name, "config": cfg, "n_params": PARAMS[model], "val_loss": val,
         "train_s": ms * steps / 1e3, "ms_per_step": ms}
    if method == "y1":
        s["load"] = {"stage1": {"compute_ms": 4.0, "idle_ms": 1.0, "max_queue": 2}}
    (d / "summary.json").write_text(json.dumps(s))
    with open(d / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "train_loss", "val_loss", "train_s"])
        w.writerow([0, 0.03, None, 4.5, 0.0])
        w.writerow([steps, 0.003, 2.0, val, ms * steps / 1e3])
    if events:
        (d / "logs").mkdir()
        with open(d / "logs" / "m.jsonl", "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in events)
            f.write('{"yarım')  # çökmede yarım satır atlanmalı
    return name


def ev(event, step, dur_ms, t_ms, role="master", node="m", nbytes=0):
    return {"run": "x", "node": node, "role": role, "step": step, "micro": 0, "event": event,
            "dur_ns": int(dur_ms * 1e6), "bytes": nbytes, "peer": None, "t_ns": int(t_ms * 1e6)}


@pytest.fixture
def exp(tmp_path):
    root = tmp_path / "e"
    for k, ms in MS.items():
        make_run(root, k[0], k[1], k[2] if len(k) > 2 else None, ms=ms)
    make_run(root, "b1", "orta", rep=2, ms=22.0)
    # y2 n3: loglu; adım başı: hesap 6 ms, iletişim 8 ms (2 MB), serileştirme 1 ms
    events = []
    for s in range(4):
        t = s * 100
        events += [ev("fwd_compute", s, 2, t + 2), ev("serialize", s, 1, t + 3),
                   ev("send", s, 8, t + 11, nbytes=2_000_000), ev("bwd_compute", s, 4, t + 15),
                   ev("fwd_compute", s, 5, t + 5, role="worker", node="w1")]
    make_run(root, "y2", "orta", 4, ms=14.0, events=events)
    (root / "manifest.jsonl").write_text(json.dumps({"run": "y2-xl-n4-r1", "status": "fail",
                                                     "error": "ValueError: x"}) + "\n")
    return root


def test_breakdown_values(exp):
    res = an.collect(exp, logs_root=None)
    b = res["breakdowns"]["y2-orta-n4-r1"]
    assert b["compute_ms"] == pytest.approx(11.0)  # ana düğüm 6 + worker 5
    assert b["comm_ms"] == pytest.approx(8.0) and b["serialize_ms"] == pytest.approx(1.0)
    assert b["sent_mb_per_step"] == pytest.approx(2.0)
    assert b["step_p50_ms"] == pytest.approx(15.0)  # ana düğüm olayları 0→15 ms
    assert b["nodes"]["w1"]["compute_ms"] == pytest.approx(5.0)
    assert [r["run"] for r in res["failed"]] == ["y2-xl-n4-r1"]


def test_aggregate_speedup_and_accuracy(exp):
    summ = an.aggregate(an.collect(exp, None)["runs"])
    key = {(r["method"], r["model"], r["nodes"]): r for r in summ}
    b1 = key[("b1", "orta", 1)]
    assert b1["reps"] == 2 and b1["ms_per_step"] == pytest.approx(21.0)
    assert b1["ms_per_step_sd"] == pytest.approx(1.414, abs=1e-3)
    assert key[("y2", "orta", 3)]["speedup"] == pytest.approx(21.0 / 15.0)
    assert key[("y2", "orta", 3)]["speedup_ref"] == "b1"
    assert key[("y1", "orta", 2)]["val_diff_b0"] == pytest.approx(0.0)
    assert key[("b0", "kucuk", 1)]["ms_per_step_sd"] is None  # tek tekrar
    # sıra: model, yöntem, düğüm
    assert [(r["model"], r["method"]) for r in summ][:3] == [("kucuk", "b0"), ("kucuk", "b1"),
                                                             ("kucuk", "y1")]


def test_logs_root_fallback(tmp_path):
    root = tmp_path / "e"
    name = make_run(root, "y1", "orta", 2)
    (tmp_path / "logs" / name).mkdir(parents=True)
    (tmp_path / "logs" / name / "m.jsonl").write_text(json.dumps(ev("send", 0, 3, 3)) + "\n")
    res = an.collect(root, tmp_path / "logs")
    assert res["breakdowns"][name]["comm_ms"] == pytest.approx(3 / 4)


def test_analyze_outputs_and_plots(exp):
    out = an.analyze(exp, logs_root=None, progress=lambda s: None)
    d = out["out"]
    for f in ("runs.csv", "summary.csv", "breakdown.csv", "report.md"):
        assert (d / f).exists(), f
    assert set(out["plots"]) == {"time_by_model.png", "breakdown.png", "size_vs_time.png",
                                 "loss_curves.png", "nodes_effect.png"}
    assert all((d / p).stat().st_size > 5000 for p in out["plots"])
    md = (d / "report.md").read_text()
    assert "Y2 n3" in md and "y2-xl-n4-r1" in md and "Süre dağılımı" in md
    assert "Y1 yük raporu" in md
    with open(d / "runs.csv") as f:
        assert len(list(csv.DictReader(f))) == len(MS) + 2


def test_analyze_without_logs_or_plots(tmp_path):
    root = tmp_path / "e"
    make_run(root, "b1", "kucuk", ms=2.0)
    out = an.analyze(root, logs_root=None, plots=False, progress=lambda s: None)
    assert out["plots"] == [] and not (out["out"] / "breakdown.csv").exists()
    assert "JSONL olay logu bulunamadı" in (out["out"] / "report.md").read_text()


def test_empty_dir_errors(tmp_path):
    (tmp_path / "e").mkdir()
    with pytest.raises(SystemExit):
        an.analyze(tmp_path / "e", progress=lambda s: None)
