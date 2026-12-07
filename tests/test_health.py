"""F1.5, F1.6, F1.7 — /info, /health, /register, periyodik health check. Localhost, gerçek HTTP."""
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from ddt.master.app import create_master_app, start_server, stop_server
from ddt.master.registry import HealthMonitor, Registry, collect_info, start_monitor
from ddt.master.y1 import free_port
from ddt.obs import Logger, read_jsonl
from ddt.worker.app import create_app
from ddt.worker.health import advertise_url, start_register, stop_register


def wait_until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def servers():
    """start(app, port=None) -> (url, server). Testten sonra hepsi kapanır."""
    made = []

    def start(app, port=None):
        p = port or free_port()
        srv = start_server(app, "127.0.0.1", p)
        made.append((app, srv))
        return f"http://127.0.0.1:{p}", srv
    yield start
    for app, srv in made:
        stop_register(app)
        mon = getattr(app.state, "monitor", None)
        if mon:
            mon.stop()
        stop_server(srv)


# --- worker endpointleri ---------------------------------------------------------

def test_worker_health():
    c = TestClient(create_app("w1"))
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["node"] == "w1" and h["role"] == "worker"
    assert h["part"] is False and h["busy"] is False and h["queue"] == 0


def test_worker_info():
    c = TestClient(create_app("w1", url="http://127.0.0.1:8000"))
    i = c.get("/info").json()
    for k in ("cpu", "cores", "ram_gib", "threads", "os", "python", "torch", "ip", "tailnet_ip",
              "git"):
        assert k in i, k
    assert i["name"] == "w1" and i["ip"] == "127.0.0.1" and i["threads"] >= 1
    assert c.get("/info").json() == i  # önbellek


def test_advertise_url():
    assert advertise_url("10.10.0.4", 8000, None) == "http://10.10.0.4:8000"
    assert advertise_url("0.0.0.0", 8001, "http://127.0.0.1:8000") == "http://127.0.0.1:8001"
    assert advertise_url("0.0.0.0", 8000, "http://10.0.0.1:8000").startswith("http://")


# --- ana düğüm endpointleri ------------------------------------------------------

def test_register_and_master_health():
    app = create_master_app("m")
    c = TestClient(app)
    r = c.post("/register", json={"name": "w1", "url": "http://a:1/", "info": {"cpu": "x"}}).json()
    assert r["ok"] and r["new"] and r["workers"] == 1
    r = c.post("/register", json={"name": "w1", "url": "http://b:1"}).json()
    assert not r["new"] and r["workers"] == 1
    w = app.state.registry.get("w1")
    assert w.url == "http://b:1" and w.joined == 2 and w.info == {"cpu": "x"}
    c.post("/register", json={"name": "w2", "url": "http://c:1"})
    assert app.state.registry.urls() == ["http://b:1", "http://c:1"]
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["role"] == "master" and h["workers"] == 2
    assert [w["name"] for w in c.get("/workers").json()] == ["w1", "w2"]


def test_registry_dead_after_max_fails(tmp_path):
    log = Logger("r", "m", "master", tmp_path)
    reg = Registry(log)
    dead = []
    reg.on_dead.append(lambda w: dead.append(w.name))
    reg.add("w1", "http://a:1")
    assert not reg.mark_fail("w1", "x", 3)
    reg.mark_ok("w1", {})  # başarı sayacı sıfırlar
    assert not reg.mark_fail("w1", "x", 3) and not reg.mark_fail("w1", "x", 3)
    assert reg.mark_fail("w1", "x", 3)
    assert dead == ["w1"] and reg.alive() == []
    assert not reg.mark_fail("w1", "x", 3)  # ölüye tekrar sayılmaz
    reg.add("w1", "http://a:1")  # yeniden katılma
    assert [w.name for w in reg.alive()] == ["w1"]
    log.close()
    ev = [r["event"] for r in read_jsonl(log.path)]
    assert ev == ["join", "health_fail", "health_fail", "health_fail", "health_fail", "join"]


def test_wait_for():
    reg = Registry()
    with pytest.raises(TimeoutError):
        reg.wait_for(1, timeout=0.05)
    reg.add("w1", "http://a:1")
    assert len(reg.wait_for(1, timeout=0.05)) == 1


# --- uçtan uca: kayıt, health check, kopma, info -----------------------------------

def test_register_monitor_end_to_end(servers, tmp_path):
    mp = free_port()
    master_url = f"http://127.0.0.1:{mp}"
    # Worker'lar ana düğümden önce açılır: kayıt thread'i ana düğüm gelene kadar dener.
    wapps, wsrv = [], []
    for i in (1, 2):
        wp = free_port()
        app = create_app(f"w{i}")
        app.state.master, app.state.url = master_url, f"http://127.0.0.1:{wp}"
        start_register(app, retry_s=0.05)
        wsrv.append(servers(app, wp)[1])
        wapps.append(app)
    time.sleep(0.15)  # ana düğüm yok, birkaç deneme başarısız
    assert not any(a.state.registered.is_set() for a in wapps)

    m = create_master_app("m")
    log = Logger("r", "m", "master", tmp_path)
    m.state.registry.log = log
    servers(m, mp)
    reg = m.state.registry
    assert len(reg.wait_for(2, timeout=5)) == 2
    assert wait_until(lambda: all(a.state.registered.is_set() for a in wapps))

    dead = []
    reg.on_dead.append(lambda w: dead.append(w.name))
    mon = start_monitor(m, interval=0.05, timeout=0.5, max_fails=3)
    assert wait_until(lambda: mon.rounds >= 2)
    assert all(w.alive and w.last_health.get("status") == "ok" for w in reg.all())

    infos = collect_info(reg, log)
    assert set(infos) == {"w1", "w2"} and infos["w1"]["name"] == "w1"

    stop_server(wsrv[1])  # w2 kopar → max_fails sonra ölü
    assert wait_until(lambda: dead == ["w2"], timeout=10)
    assert reg.urls() == [wapps[0].state.url]
    mon.stop()
    log.close()
    ev = [r["event"] for r in read_jsonl(log.path)]
    assert ev.count("join") == 2 and ev.count("info") == 2 and "health_fail" in ev


def test_monitor_check_once_unreachable():
    reg = Registry()
    reg.add("w1", f"http://127.0.0.1:{free_port()}")  # kimse dinlemiyor
    mon = HealthMonitor(reg, interval=1, timeout=0.2, max_fails=2)
    with httpx.Client() as c:
        mon.check_once(c)
        assert reg.get("w1").alive and reg.get("w1").fails == 1
        mon.check_once(c)
    assert not reg.get("w1").alive
