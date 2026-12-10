"""F9.3-F9.5: otomatik kurtarma, yedek worker, ana düğüm kaybı."""
from contextlib import contextmanager
from dataclasses import replace
import json
import subprocess
import sys
import time

import httpx
import pytest
import torch

from ddt import train
from ddt.master import checkpoint
from ddt.master.app import create_master_app, start_server, stop_server
from ddt.master.recovery import NoSpareWorker, WorkerPool, resolve_resume
from ddt.master.registry import Registry
from ddt.master.y1 import free_port
from ddt.worker.app import create_app
from ddt.worker.health import start_register, stop_register
from test_b1 import assert_close
from test_worker_recovery import fake_training_data


# --- WorkerPool ----------------------------------------------------------------

def test_pool_replaces_dead_with_first_healthy_spare():
    up = {"http://a": False, "http://s1": False, "http://s2": True}
    pool = WorkerPool(["http://a", "http://b"], ["http://s1", "http://s2"],
                      probe_fn=lambda u: up.get(u, True))
    assert pool.recover(wait_s=0) == [("http://a", "http://s2")]
    assert pool.active == ["http://s2", "http://b"]  # sıra korunur (K-034)
    assert "http://a" in pool.dead


def test_pool_transient_failure_keeps_workers():
    pool = WorkerPool(["http://a"], probe_fn=lambda u: True)
    assert pool.recover(wait_s=0) == []
    assert pool.active == ["http://a"]


def test_pool_waits_for_restart_then_gives_up():
    calls = {"n": 0}

    def probe(u):  # a, 3. yoklamadan sonra geri gelir
        calls["n"] += 1
        return calls["n"] > 3

    pool = WorkerPool(["http://a"], probe_fn=probe)
    assert pool.recover(wait_s=5, poll_s=0.01) == []
    assert pool.active == ["http://a"]

    with pytest.raises(NoSpareWorker):
        WorkerPool(["http://a"], probe_fn=lambda u: False).recover(wait_s=0.05, poll_s=0.01)


def test_pool_uses_registered_workers_as_spares():
    reg = Registry()
    reg.add("w9", "http://w9/")
    pool = WorkerPool(["http://a"], registry=reg, probe_fn=lambda u: u != "http://a")
    assert pool.candidates() == ["http://w9"]
    assert pool.recover(wait_s=0) == [("http://a", "http://w9")]


def test_resolve_resume_auto(tmp_path):
    assert resolve_resume("auto", tmp_path, "r") is None
    assert resolve_resume("x.pt", tmp_path, "r") == "x.pt"
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "checkpoint.pt").write_bytes(b"")
    assert resolve_resume("auto", tmp_path, "r") == str(tmp_path / "r" / "checkpoint.pt")


# --- uçtan uca: worker süreci ölür, yedek devralır ---------------------------------

@contextmanager
def worker_proc(port, *extra):
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen([sys.executable, "-m", "ddt.cli", "--role", "worker",
                           "--host", "127.0.0.1", "--port", str(port), "--threads", "2",
                           *extra]) as p:
        try:
            end = time.monotonic() + 15
            with httpx.Client(timeout=0.25, trust_env=False) as c:
                while time.monotonic() < end and p.poll() is None:
                    try:
                        c.get(url + "/health").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(0.05)
                else:
                    pytest.fail("worker hazır olmadı")
            yield p
        finally:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=5)


def ports(n):
    out = set()
    while len(out) < n:
        out.add(free_port())
    return list(out)


@pytest.fixture
def base(tmp_path, monkeypatch):
    fake_training_data(monkeypatch)
    monkeypatch.chdir(tmp_path)  # logs/<run>/master.jsonl buraya
    wp, sp, mp = ports(3)

    def config(method, **kw):
        return train.TrainConfig(**{
            "method": method, "name": f"{method}-rec", "out_dir": str(tmp_path), "micro": 2,
            "steps": 4, "batch": 8, "eval_windows": 8, "eval_every": 2, "threads": 2,
            "checkpoint_every": 2, "workers": f"http://127.0.0.1:{wp}",
            "master_host": "127.0.0.1", "master_port": mp,
            "master_url": f"http://127.0.0.1:{mp}", "recover": 1, "recover_wait": 20, **kw})

    train.run(replace(config("b0"), name="b0", checkpoint_every=0, recover=0))
    baseline = torch.load(tmp_path / "b0" / "final.pt", weights_only=True)
    return config, wp, sp, mp, baseline


def kill_after_first_checkpoint(monkeypatch, process):
    save = checkpoint.save_checkpoint

    def save_and_kill(path, backend, tc, gen):
        out = save(path, backend, tc, gen)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        return out

    monkeypatch.setattr(checkpoint, "save_checkpoint", save_and_kill)


@pytest.mark.parametrize("method", ["y1", "y2"])
@pytest.mark.parametrize("source", ["spares", "register"])
def test_worker_death_recovers_on_spare(tmp_path, monkeypatch, base, method, source):
    """F9.3 + F9.4: worker checkpoint'ten sonra ölür; yedek (sabit liste veya /register ile
    katılan) parçayı son checkpoint'ten alır, eğitim biter, sonuç B0 ile aynı."""
    config, wp, sp, mp, baseline = base
    spare_url = f"http://127.0.0.1:{sp}"
    if source == "spares":
        tc, spare_args = config(method, spares=spare_url), ()
    else:  # yedek ana düğüme kendisi kaydolur
        tc, spare_args = config(method), ("--master", f"http://127.0.0.1:{mp}",
                                          "--advertise", spare_url)

    with worker_proc(wp) as active, worker_proc(sp, *spare_args):
        kill_after_first_checkpoint(monkeypatch, active)
        summary = train.run(tc)

    rec = summary["recovery"]
    assert len(rec) == 1
    assert rec[0]["swaps"] == [[f"http://127.0.0.1:{wp}", spare_url]]
    assert rec[0]["resumed_step"] == 2
    final = torch.load(tmp_path / tc.run_name / "final.pt", weights_only=True)
    assert_close(baseline, final)
    hist = (tmp_path / tc.run_name / "history.csv").read_text().splitlines()
    assert [r.split(",")[0] for r in hist[1:]] == ["0", "2", "4"]  # geçmiş korunur
    events = [json.loads(line)["event"] for line in
              open(f"logs/{tc.run_name}/master.jsonl")]
    assert "reassign" in events and "retry" in events


def test_no_spare_fails_after_wait(tmp_path, monkeypatch, base):
    config, wp, sp, mp, baseline = base
    tc = config("y2", recover_wait=0.5)
    with worker_proc(wp) as active:
        kill_after_first_checkpoint(monkeypatch, active)
        with pytest.raises(NoSpareWorker):
            train.run(tc)


def test_recover_off_keeps_old_behavior(tmp_path, monkeypatch, base):
    config, wp, sp, mp, baseline = base
    tc = config("y2", recover=0)
    with worker_proc(wp) as active:
        kill_after_first_checkpoint(monkeypatch, active)
        with pytest.raises(httpx.TransportError):
            train.run(tc)


# --- F9.5: ana düğüm kaybı ------------------------------------------------------------

def wait_until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_worker_stops_and_reregisters_when_master_returns():
    mp, wport = ports(2)
    master_url = f"http://127.0.0.1:{mp}"
    m1 = create_master_app()
    s1 = start_server(m1, "127.0.0.1", mp)
    w = create_app("w1")  # kayıt elle, kısa aralıklarla
    w.state.master, w.state.url = master_url, f"http://127.0.0.1:{wport}"
    ws = start_server(w, "127.0.0.1", wport)
    start_register(w, retry_s=0.05, watch_s=0.05, max_fails=3)
    try:
        assert w.state.registered.wait(5)
        assert [x.name for x in m1.state.registry.all()] == ["w1"]

        stop_server(s1)  # ana düğüm çöktü
        assert wait_until(lambda: w.state.master_lost)
        assert w.state.pipe is None
        r = httpx.get(f"http://127.0.0.1:{wport}/health", trust_env=False).json()
        assert r["master_lost"] is True

        m2 = create_master_app()  # ana düğüm yeniden açıldı, kayıt defteri boş
        s2 = start_server(m2, "127.0.0.1", mp)
        try:
            assert wait_until(lambda: m2.state.registry.get("w1") is not None)
            assert wait_until(lambda: not w.state.master_lost)
        finally:
            stop_server(s2)
    finally:
        stop_register(w)
        stop_server(ws)


def test_worker_reregisters_after_fast_master_restart():
    """Ana düğüm kayıp sayılmadan geri gelirse de (yeni boot id) yeniden kayıt olur."""
    mp, wport = ports(2)
    m1 = create_master_app()
    s1 = start_server(m1, "127.0.0.1", mp)
    w = create_app("w1")
    w.state.master, w.state.url = f"http://127.0.0.1:{mp}", f"http://127.0.0.1:{wport}"
    start_register(w, retry_s=0.05, watch_s=0.05, max_fails=1000)
    try:
        assert w.state.registered.wait(5)
        time.sleep(0.2)  # boot id görülsün
        stop_server(s1)
        time.sleep(0.3)
        m2 = create_master_app()
        s2 = start_server(m2, "127.0.0.1", mp)
        try:
            assert wait_until(lambda: m2.state.registry.get("w1") is not None)
            assert not w.state.master_lost
        finally:
            stop_server(s2)
    finally:
        stop_register(w)


def test_resume_auto_after_master_crash(tmp_path, monkeypatch):
    """F9.5: ana düğüm checkpoint'ten sonra çöker; `--resume auto` ile aynı komut kaldığı
    yerden devam eder, sonuç B0 ile aynı. Checkpoint yoksa baştan başlar."""
    fake_training_data(monkeypatch)
    tc = train.TrainConfig(method="y1", name="crash", out_dir=str(tmp_path), micro=2, steps=4,
                           batch=8, eval_windows=8, threads=2, checkpoint_every=2,
                           resume="auto")
    train.run(replace(tc, method="b0", name="b0", checkpoint_every=0, resume=None))
    baseline = torch.load(tmp_path / "b0" / "final.pt", weights_only=True)

    save = checkpoint.save_checkpoint

    def save_and_crash(path, backend, cfg, gen):
        save(path, backend, cfg, gen)
        raise SystemExit("ana düğüm çöktü")

    with monkeypatch.context() as p:
        p.setattr(checkpoint, "save_checkpoint", save_and_crash)
        with pytest.raises(SystemExit):
            train.run(tc)  # checkpoint yok → baştan, adım 2'de çöker
    assert checkpoint.load_checkpoint(tmp_path / "crash" / "checkpoint.pt")["step"] == 2

    summary = train.run(tc)  # aynı komut
    assert summary["config"]["resume"].endswith("checkpoint.pt")
    assert_close(baseline, torch.load(tmp_path / "crash" / "final.pt", weights_only=True))


# --- F9.6: kesinti simülasyonu, otomatik kurtarma ile ------------------------------------

@contextmanager
def fault_proxy(worker_port, delay_s=0.0, drop_step=None):
    """Ara sunucu: her isteği `delay_s` geciktirir (ağ gecikmesi); `drop_step` verilirse o
    adımın ilk eğitim /forward yanıtını worker işledikten sonra keser (kaybolan yanıt)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import socket
    from threading import Thread

    dropped = []

    target = f"http://127.0.0.1:{worker_port}"
    with httpx.Client(timeout=30, trust_env=False) as up:
        class Proxy(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def relay(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                time.sleep(delay_s)
                r = up.request(self.command, target + self.path, content=body,
                               headers={k: v for k, v in self.headers.items()
                                        if k.lower() not in {"host", "connection",
                                                             "content-length"}})
                if (drop_step is not None and not dropped and self.path == "/forward"
                        and self.headers.get("X-Mode") == "train"
                        and self.headers.get("X-Step") == str(drop_step) and r.is_success):
                    dropped.append(r.status_code)
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.send_response(r.status_code)
                for k, v in r.headers.items():
                    if k.startswith("x-") or k == "content-type":
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(r.content)))
                self.end_headers()
                self.wfile.write(r.content)

            do_GET = do_POST = relay

            def log_message(self, *a):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as srv:
            Thread(target=srv.serve_forever, daemon=True).start()
            try:
                yield f"http://127.0.0.1:{srv.server_port}", dropped
            finally:
                srv.shutdown()


@pytest.mark.parametrize("method", ["y1", "y2"])
@pytest.mark.parametrize("fault", ["connect_failure", "lost_response", "latency"])
def test_fault_simulation_recovers_automatically(tmp_path, monkeypatch, base, method, fault):
    """F9.6: bağlantı kesintisi (retry de başarısız), aktarımda kaybolan yanıt ve gecikmeli ağ.
    Worker ölmediği için aynı worker'larla son checkpoint'ten devam; sonuç B0 ile aynı."""
    from ddt.net.client import HTTPClient

    config, wp, sp, mp, baseline = base
    tc = config(method)
    send, fired = HTTPClient.send, []

    def fail_step2_once(client, request, **kw):
        if (request.url.path == "/forward" and request.headers.get("X-Mode") == "train"
                and request.headers.get("X-Step") == "2" and len(fired) < 2):
            fired.append(1)  # K-060: ilk deneme + 1 retry
            raise httpx.ConnectError("simüle bağlantı kesintisi", request=request)
        return send(client, request, **kw)

    with worker_proc(wp):
        if fault == "connect_failure":
            monkeypatch.setattr(HTTPClient, "send", fail_step2_once)
            summary = train.run(tc)
            assert len(fired) == 2
        elif fault == "lost_response":
            with fault_proxy(wp, drop_step=2) as (proxy, dropped):
                summary = train.run(replace(tc, workers=proxy))
            assert dropped == [202 if method == "y1" else 200]
        else:
            with fault_proxy(wp, delay_s=0.01) as (proxy, _):
                summary = train.run(replace(tc, workers=proxy))

    if fault == "latency":
        assert "recovery" not in summary
    else:
        assert summary["recovery"][0]["swaps"] == []
        assert summary["recovery"][0]["resumed_step"] == 2
    assert_close(baseline, torch.load(tmp_path / tc.run_name / "final.pt", weights_only=True))
