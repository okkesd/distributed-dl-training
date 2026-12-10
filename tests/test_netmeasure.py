"""F1.8 — ağ ölçümü. Localhost, gerçek HTTP (worker ve ana düğüm uygulamaları)."""
import json

import pytest
from fastapi.testclient import TestClient

from ddt.master.app import create_master_app, start_server, stop_server
from ddt.master.y1 import free_port
from ddt.net import measure
from ddt.obs import Logger, read_jsonl
from ddt.worker.app import create_app

SMALL = [4 << 10, 64 << 10, 256 << 10]


@pytest.fixture
def cluster():
    """Ana düğüm + 2 worker, 127.0.0.1. nodes: ad → URL (ilki ana düğüm)."""
    apps = {"m": create_master_app("m"), "w1": create_app("w1"), "w2": create_app("w2")}
    nodes, servers = {}, []
    for name, app in apps.items():
        p = free_port()
        servers.append(start_server(app, "127.0.0.1", p))
        nodes[name] = f"http://127.0.0.1:{p}"
    yield nodes
    for s in servers:
        stop_server(s)


def test_fit_exact():
    # 1 ms sabit + 100 MB/s
    pts = [{"bytes": b, "ms": 1.0 + b / 100e6 * 1e3} for b in (1e4, 1e6, 4e6)]
    f = measure.fit(pts)
    assert f["latency_ms"] == pytest.approx(1.0, abs=1e-3)
    assert f["mb_s"] == pytest.approx(100.0, abs=0.1)
    assert measure.fit(pts[:1])["mb_s"] is None


def test_pairs():
    assert measure.pairs_of(["m", "a", "b"]) == [("m", "a"), ("m", "b"), ("a", "m"), ("a", "b"),
                                                ("b", "m"), ("b", "a")]
    assert measure.pairs_of(["m", "a", "b"], "star") == [("m", "a"), ("a", "m"), ("m", "b"),
                                                         ("b", "m")]


def test_sink_and_ping():
    c = TestClient(create_app("w1"))
    assert c.get("/net/ping").json() == {"ok": True}
    assert c.post("/net/sink", content=b"x" * 1000).json() == {"bytes": 1000}
    assert c.post("/net/measure", json={"target": "http://x", "sizes": [], "reps": 1}).status_code == 422


def test_measure_link(cluster):
    r = measure.measure_link(cluster["w1"], SMALL, reps=2, pings=3)
    assert r["rtt_ms"] > 0 and r["rtt_min_ms"] <= r["rtt_ms"]
    assert [p["bytes"] for p in r["points"]] == SMALL
    assert r["mb_s"] is None or r["mb_s"] > 0


def test_measure_cluster_logs(cluster, tmp_path):
    log = Logger("r", "m", "master", tmp_path)
    res = measure.measure_cluster(cluster, "all", SMALL, reps=2, log=log, progress=lambda s: None)
    log.close()
    assert set(res["links"]) == {f"{a}>{b}" for a, b in measure.pairs_of(list(cluster))}
    assert all("error" not in v for v in res["links"].values())
    recs = read_jsonl(log.path)
    assert len(recs) == 6 and all(r["event"] == "net" for r in recs)
    assert {(r["src"], r["dst"]) for r in recs} == set(measure.pairs_of(list(cluster)))
    json.dumps(res)  # --out için serileşebilir
    md = measure.render(res)
    assert md.count("\n") == 1 + 6
    sp = measure.link_mb_s(res)
    assert set(sp) == {"m", "w1", "w2"}


def test_measure_cluster_unreachable(cluster):
    nodes = {**cluster, "yok": f"http://127.0.0.1:{free_port()}"}
    res = measure.measure_cluster(nodes, "star", SMALL, reps=1, progress=lambda s: None)
    assert "error" in res["links"]["m>yok"] and "error" in res["links"]["yok>m"]
    assert "error" not in res["links"]["m>w1"]
    assert "yok" in measure.render(res)
