"""F9.2: eğitim isteklerinde koşu ve adım kimliği HTTP üzerinden taşınır."""
import pytest

from ddt.model.config import MODELS
from ddt.model.params import init_params
from ddt.net.client import HTTPClient
from ddt.train import TrainConfig, make_backend
from test_b1 import batch


@pytest.mark.parametrize("method,last_path", [("y1", "/result"), ("y2", "/step")])
def test_training_requests_carry_identity(monkeypatch, method, last_path):
    requests = []
    send = HTTPClient.send

    def record(client, request, **kwargs):
        if request.url.path in {"/forward", "/backward", "/result", "/step"}:
            requests.append((request.url.path, request.headers))
        return send(client, request, **kwargs)

    monkeypatch.setattr(HTTPClient, "send", record)
    cfg = MODELS["orta"]
    tc = TrainConfig(method=method, name="kimlik-testi", nodes=3, micro=2, threads=2)
    backend = make_backend(tc, cfg, init_params(cfg, tc.seed))
    try:
        backend.train_step(*batch(cfg, 8, seed=0), tc.lr)
    finally:
        backend.close()

    assert {path for path, _ in requests} == {"/forward", "/backward", last_path}
    for _, headers in requests:
        assert headers["X-Run"] == tc.run_name
        assert headers["X-Step"] == "0"
        assert headers["X-Micro"] in ("0", "1")
        assert headers["X-Mode"] == "train"


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_repeated_worker_requests_match_b0(monkeypatch, method):
    from ddt.model.reference import B0Backend
    from test_b1 import assert_close

    send = HTTPClient.send

    def repeat(client, request, **kwargs):
        response = send(client, request, **kwargs)
        if request.url.path in {"/forward", "/backward", "/step"}:
            assert response.is_success
            repeated = send(client, request, **kwargs)
            assert repeated.status_code == response.status_code
            assert repeated.content == response.content
            for name in ("X-Compute-Ns", "X-Queue"):
                assert repeated.headers.get(name) == response.headers.get(name)
        return response

    monkeypatch.setattr(HTTPClient, "send", repeat)
    cfg = MODELS["orta"]
    tc = TrainConfig(method=method, name="tekrar-testi", nodes=3, micro=2, threads=2)
    params = init_params(cfg, tc.seed)
    baseline = B0Backend(cfg, params, tc.momentum)
    backend = make_backend(tc, cfg, params)
    try:
        for index in range(3):
            x, y = batch(cfg, 8, seed=index)
            expected = baseline.train_step(x, y, tc.lr)
            assert backend.train_step(x, y, tc.lr) == pytest.approx(expected, abs=1e-4)

        for index in range(2):
            x, y = batch(cfg, 8, seed=10 + index)
            assert backend.eval_loss(x, y) == pytest.approx(baseline.eval_loss(x, y), abs=1e-4)

        assert_close(baseline.params(), backend.params())
    finally:
        backend.close()
