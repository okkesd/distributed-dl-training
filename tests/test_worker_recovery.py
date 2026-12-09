"""F9.6: kesinti sonrası elle checkpoint kurtarması."""
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
import socket
import subprocess
import sys
from threading import Event, Thread
import time

import httpx
import pytest
import torch

from ddt import train
from ddt.master import checkpoint
from ddt.master.results import Aborted
from ddt.master.y1 import free_port
from ddt.model.params import init_params
from ddt.net.client import HTTPClient
from test_b1 import assert_close


@contextmanager
def worker(port):
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen([
        sys.executable, "-m", "ddt.cli", "--role", "worker",
        "--host", "127.0.0.1", "--port", str(port), "--threads", "2",
    ]) as process:
        try:
            deadline = time.monotonic() + 15
            with httpx.Client(timeout=0.25, trust_env=False) as client:
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        client.get(url + "/ping").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(0.05)
                else:
                    pytest.fail("worker süreci HTTP isteklerine hazır olmadı")
            yield process
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


@contextmanager
def drop_training_response(worker_port):
    dropped = []
    target = f"http://127.0.0.1:{worker_port}"

    with httpx.Client(timeout=10, trust_env=False) as upstream:
        class Proxy(BaseHTTPRequestHandler):
            def relay(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                response = upstream.request(
                    self.command, target + self.path, content=body,
                    headers={key: value for key, value in self.headers.items()
                             if key.lower() not in {"host", "connection", "content-length"}},
                )
                if (self.path == "/forward" and self.headers.get("X-Mode") == "train"
                        and self.headers.get("X-Step") == "2" and response.is_success):
                    dropped.append(response.status_code)
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return

                self.send_response(response.status_code)
                for key, value in response.headers.items():
                    if key.startswith("x-") or key == "content-type":
                        self.send_header(key, value)
                self.send_header("Content-Length", str(len(response.content)))
                self.end_headers()
                self.wfile.write(response.content)

            do_GET = relay
            do_POST = relay

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}", dropped
            finally:
                server.shutdown()
                thread.join(timeout=5)


def fake_training_data(patch):
    cfg = train.MODELS["kucuk"]
    tokens = torch.randint(cfg.vocab_size, (2048,), generator=torch.Generator().manual_seed(17))
    patch.setattr(train.data, "load", lambda _: ([], tokens, tokens))
    patch.setattr(train, "get_init", lambda cfg, seed, _: init_params(cfg, seed))
    patch.setattr(train, "sample", lambda *args, **kwargs: "")


@pytest.fixture
def recovery_run(tmp_path, monkeypatch):
    fake_training_data(monkeypatch)
    worker_port, master_port = free_port(), free_port()
    while master_port == worker_port:
        master_port = free_port()

    def config(method):
        return train.TrainConfig(
            method=method, name="interrupted", out_dir=str(tmp_path),
            workers=f"http://127.0.0.1:{worker_port}", micro=2, steps=4, batch=8,
            eval_windows=8, threads=2, checkpoint_every=2, master_host="127.0.0.1",
            master_port=master_port, master_url=f"http://127.0.0.1:{master_port}",
        )

    train.run(replace(config("b0"), name="b0", checkpoint_every=0))
    baseline = torch.load(tmp_path / "b0" / "final.pt", weights_only=True)
    return config, worker_port, baseline


@pytest.mark.parametrize("method", ["y1", "y2"])
@pytest.mark.parametrize("fault", ["worker_exit", "connect_failure", "lost_response"])
def test_manual_checkpoint_recovery_after_interruption(tmp_path, monkeypatch, recovery_run, method, fault):
    config, worker_port, baseline = recovery_run
    tc = config(method)
    saved = tmp_path / tc.run_name / "checkpoint.pt"
    save_checkpoint = checkpoint.save_checkpoint
    send = HTTPClient.send
    attempts = 0

    def inject_network_failure(client, request, **kwargs):
        nonlocal attempts
        if (request.url.path != "/forward" or request.headers.get("X-Mode") != "train"
                or request.headers.get("X-Step") != "2"):
            return send(client, request, **kwargs)
        attempts += 1
        raise httpx.ConnectError("simüle bağlantı kesintisi", request=request)

    with worker(worker_port) as process:
        def save_and_kill(path, backend, config, generator):
            result = save_checkpoint(path, backend, config, generator)
            process.kill()
            process.wait(timeout=5)
            return result

        expected_error = Aborted if method == "y1" else httpx.TransportError
        if fault == "lost_response":
            with drop_training_response(worker_port) as (proxy, dropped):
                with pytest.raises(expected_error):
                    train.run(replace(tc, workers=proxy))
                assert dropped == [202 if method == "y1" else 200]
        else:
            with monkeypatch.context() as patch:
                if fault == "worker_exit":
                    patch.setattr(checkpoint, "save_checkpoint", save_and_kill)
                else:
                    patch.setattr(HTTPClient, "send", inject_network_failure)
                with pytest.raises(expected_error):
                    train.run(tc)

    if fault == "connect_failure":
        assert attempts == 2
    assert checkpoint.load_checkpoint(saved)["step"] == 2

    recovered = replace(tc, name="recovered", resume=str(saved), master_port=free_port())
    recovered = replace(recovered, master_url=f"http://127.0.0.1:{recovered.master_port}")
    with worker(worker_port):
        train.run(recovered)

    final_checkpoint = checkpoint.load_checkpoint(tmp_path / recovered.run_name / "checkpoint.pt")
    assert final_checkpoint["step"] == tc.steps
    assert_close(baseline, final_checkpoint["params"])



def master_wait_at_checkpoint(config, ready):
    save_checkpoint = checkpoint.save_checkpoint

    def save_and_wait(path, backend, tc, generator):
        save_checkpoint(path, backend, tc, generator)
        ready.set()
        Event().wait(30)
        raise RuntimeError("test ana düğüm sürecini kapatmadı")

    with pytest.MonkeyPatch.context() as patch:
        fake_training_data(patch)
        patch.setattr(checkpoint, "save_checkpoint", save_and_wait)
        train.run(config)


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_master_process_loss_keeps_worker_for_manual_recovery(tmp_path, monkeypatch, recovery_run, method):
    config, worker_port, baseline = recovery_run
    tc = config(method)
    saved = tmp_path / tc.run_name / "checkpoint.pt"
    context = get_context("spawn")
    ready = context.Event()
    master = context.Process(target=master_wait_at_checkpoint, args=(tc, ready))

    with worker(worker_port) as worker_process:
        master.start()
        try:
            assert ready.wait(20), "ana düğüm checkpoint kaydetmedi"
            assert master.is_alive()
        finally:
            if master.is_alive():
                master.kill()
            master.join(timeout=5)
        assert master.exitcode is not None and master.exitcode < 0
        assert checkpoint.load_checkpoint(saved)["step"] == 2

        setup_requests = []
        send = HTTPClient.send

        def record_setup(client, request, **kwargs):
            if request.url.path in ("/setup", "/weights") and request.method == "POST":
                setup_requests.append(request.url.path)
            return send(client, request, **kwargs)

        monkeypatch.setattr(HTTPClient, "send", record_setup)
        resumed = replace(tc, out_dir=str(tmp_path / "restart"), resume=str(saved))
        train.run(resumed)
        assert worker_process.poll() is None
        assert setup_requests == ["/weights"]

    final_path = tmp_path / "restart" / tc.run_name / "checkpoint.pt"
    final_checkpoint = checkpoint.load_checkpoint(final_path)
    assert final_checkpoint["step"] == tc.steps
    assert_close(baseline, final_checkpoint["params"])
