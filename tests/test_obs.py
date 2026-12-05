"""F2.3 — JSONL logger."""
import json
import threading
import time

import pytest

from ddt.obs import FIELDS, NULL, Logger, read_jsonl, read_run


def test_event_schema(tmp_path):
    with Logger("r1", "selin", "worker", tmp_path) as log:
        log.event("send", step=3, micro=1, dur_ns=1500, bytes=64, peer="okkes")
        log.event("loss", step=3, value=2.5)
    assert log.path == tmp_path / "r1" / "selin.jsonl"
    a, b = read_jsonl(log.path)
    assert tuple(a) == FIELDS
    assert a["event"] == "send" and a["step"] == 3 and a["micro"] == 1
    assert a["dur_ns"] == 1500 and a["bytes"] == 64 and a["peer"] == "okkes"
    assert a["run"] == "r1" and a["node"] == "selin" and a["role"] == "worker"
    assert b["value"] == 2.5 and b["micro"] is None
    assert 0 <= a["t_ns"] <= b["t_ns"]


def test_timer_measures(tmp_path):
    with Logger("r1", "m", "master", tmp_path) as log:
        with log.timer("fwd_compute", step=0) as f:
            time.sleep(0.02)
            f["bytes"] = 10
    (r,) = read_jsonl(log.path)
    assert r["event"] == "fwd_compute" and r["bytes"] == 10
    assert 15_000_000 < r["dur_ns"] < 500_000_000


def test_timer_logs_on_exception(tmp_path):
    with Logger("r1", "m", "master", tmp_path) as log:
        with pytest.raises(RuntimeError), log.timer("send", step=1):
            raise RuntimeError("x")
    assert read_jsonl(log.path)[0]["event"] == "send"


def test_rejects_unknown_event_and_field(tmp_path):
    with Logger("r1", "m", "master", tmp_path) as log:
        with pytest.raises(ValueError):
            log.event("fwd_compte")
        with pytest.raises(ValueError):
            log.event("loss", run="baska")
    with pytest.raises(ValueError):
        Logger("r1", "m", "ana", tmp_path)


def test_thread_safe(tmp_path):
    log = Logger("r1", "w", "worker", tmp_path)

    def work(k):
        for i in range(500):
            log.event("send", step=i, micro=k, bytes=1000)
    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log.close()
    lines = log.path.read_text().splitlines()
    assert len(lines) == 4000
    assert all(json.loads(ln)["bytes"] == 1000 for ln in lines)


def test_write_after_close_ignored(tmp_path):
    log = Logger("r1", "w", "worker", tmp_path)
    log.close()
    log.event("send")  # gönderme thread'i kapanıştan sonra yazabilir; hata vermemeli
    assert read_jsonl(log.path) == []


def test_null_logger():
    assert not NULL
    NULL.event("send", step=1)
    with NULL.timer("send") as f:
        f["bytes"] = 1


def test_read_run_skips_partial_line(tmp_path):
    for node in ("a", "b"):
        with Logger("r1", node, "worker", tmp_path) as log:
            log.event("send", step=0)
            log.event("send", step=1)
    with open(tmp_path / "r1" / "b.jsonl", "a") as f:
        f.write('{"run": "r1", "eve')  # çökme sırasında yarım satır
    recs = read_run(tmp_path / "r1")
    assert [(r["node"], r["step"]) for r in recs] == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
