from dataclasses import asdict

import pytest
import torch
from fastapi.testclient import TestClient

from ddt.model.config import MODELS
from ddt.model.params import init_params
from ddt.model.split import plan_y1, plan_y2, split_y1, split_y2
from ddt.net.serialize import encode, decode, encode_params
from ddt.worker.app import create_app
from ddt.worker.part import export_part


def make_setup(method):
    cfg = MODELS["kucuk"]
    params = init_params(cfg, 42)

    if method == "y1":
        plan = plan_y1(cfg, 2)
        part = split_y1(plan, params)[1]
    else:
        plan = plan_y2(cfg, 2)
        _, parts = split_y2(plan, params)
        part = parts[1]

    req = {
        "run": "test-run",
        "method": method,
        "model": cfg.name,
        "index": 1,
        "plan": asdict(plan),
        "momentum": 0.9,
        "micro": 4,
        "next_url": None,
        "prev_url": None,
        "alert_url": None,
        "threads": 4,
    }

    return req, part


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_setup_and_weights(method):
    app = create_app("test-worker")
    client = TestClient(app)
    req, params = make_setup(method)

    r = client.post("/setup", json=req)

    assert r.status_code == 200, r.text
    assert app.state.part is None

    body, headers = encode_params(params)
    r = client.post("/weights", content=body, headers=headers)

    assert r.status_code == 200, r.text
    assert app.state.part is not None

    actual, _ = export_part(app)

    assert actual.keys() == params.keys()

    for k in params:
        assert torch.equal(actual[k], params[k])


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_checkpoint_momentum(method):
    app = create_app("test-worker")
    client = TestClient(app)
    req, params = make_setup(method)

    assert client.post("/setup", json=req).status_code == 200

    momentum = {k: torch.randn_like(v) for k, v in params.items()}

    body, headers = encode_params(params, momentum)
    r = client.post("/weights", content=body, headers=headers)

    assert r.status_code == 200, r.text

    p, m = export_part(app)

    for k in params:
        assert torch.equal(p[k], params[k])
        assert torch.equal(m[k], momentum[k])


def test_weights_without_setup():
    client = TestClient(create_app("empty"))
    _, params = make_setup("y1")

    body, headers = encode_params(params)

    assert client.post(
        "/weights", content=body, headers=headers
    ).status_code == 409


@pytest.mark.parametrize("field,value", [
    ("model", "unknown"),
    ("method", "unknown"),
    ("index", 99),
    ("index", -1),
    ("threads", 0),
    ("micro", 0),
])
def test_invalid_setup(field, value):
    client = TestClient(create_app("invalid"))
    req, _ = make_setup("y1")
    req[field] = value

    assert client.post("/setup", json=req).status_code == 422


def test_invalid_weights_preserve_model():
    app = create_app("test-worker")
    client = TestClient(app)
    req, params = make_setup("y1")

    assert client.post("/setup", json=req).status_code == 200

    body, headers = encode_params(params)
    assert client.post(
        "/weights", content=body, headers=headers
    ).status_code == 200

    old_part = app.state.part

    invalid = dict(params)
    name = next(iter(invalid))
    invalid[name] = torch.zeros(1)

    body, headers = encode_params(invalid)

    assert client.post(
        "/weights", content=body, headers=headers
    ).status_code == 422

    assert app.state.part is old_part


def test_corrupt_weights():
    client = TestClient(create_app("test-worker"))
    req, _ = make_setup("y1")

    assert client.post("/setup", json=req).status_code == 200

    assert client.post(
        "/weights", content=b"invalid"
    ).status_code == 422


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_forward_after_http_setup(method):
    app = create_app("test-worker")
    client = TestClient(app)
    req, params = make_setup(method)

    assert client.post("/setup", json=req).status_code == 200

    body, headers = encode_params(params)
    assert client.post(
        "/weights", content=body, headers=headers
    ).status_code == 200

    cfg = MODELS["kucuk"]

    if method == "y1":
        x = torch.randn(4, cfg.hidden[0])
        expected = app.state.part.forward(x)
    else:
        x = torch.randn(4, cfg.in_dim)
        expected = app.state.part.forward(0, x)

    body, headers = encode(x)
    headers["X-Mode"] = "eval"

    if method == "y2":
        headers["X-Pair"] = "0"

    r = client.post("/forward", content=body, headers=headers)

    assert r.status_code == 200, r.text
    torch.testing.assert_close(
        decode(r.content, r.headers), expected
    )


@pytest.mark.parametrize("method", ["y1", "y2"])
@pytest.mark.parametrize("same_setup", [True, False])
def test_checkpoint_reuses_matching_setup(method, same_setup, monkeypatch):
    from ddt.net.worker_setup import load_worker_weights

    app = create_app("test-worker")
    client = TestClient(app)
    req, params = make_setup(method)
    assert client.post("/setup", json=req).status_code == 200
    before = app.state.setup

    settings = req if same_setup else {**req, "run": "resumed"}
    momentum = {key: torch.ones_like(value) for key, value in params.items()}
    calls = []
    post = client.post

    def record(url, **kwargs):
        response = post(url, **kwargs)
        calls.append((url, response.status_code))
        if response.status_code == 412:
            assert app.state.setup is before
            assert app.state.part is None
        return response

    monkeypatch.setattr(client, "post", record)
    load_worker_weights(client, "", settings, params, momentum, resume=True)

    if same_setup:
        assert calls == [("/weights", 200)]
        assert app.state.setup is before
    else:
        assert calls == [("/weights", 412), ("/setup", 200), ("/weights", 200)]
        assert app.state.setup[0].run == settings["run"]

    loaded_params, loaded_momentum = export_part(app)
    torch.testing.assert_close(loaded_params, params, rtol=0, atol=0)
    torch.testing.assert_close(loaded_momentum, momentum, rtol=0, atol=0)
