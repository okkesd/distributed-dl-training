import pytest
import torch
from fastapi.testclient import TestClient

from ddt.net.serialize import encode_params, decode_params
from ddt.worker.app import create_app
from test_setup import make_setup


def test_get_weights_without_model():
    with TestClient(create_app("empty")) as client:
        response = client.get("/weights")

        assert response.status_code == 409


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_get_weights_roundtrip(method):
    app = create_app("worker")
    req, params = make_setup(method)

    momentum = {
        k: torch.randn_like(v)
        for k, v in params.items()
    }

    with TestClient(app) as client:
        response = client.post("/setup", json=req)
        assert response.status_code == 200

        body, headers = encode_params(params, momentum)

        response = client.post(
            "/weights",
            content=body,
            headers=headers,
        )

        assert response.status_code == 200, response.text

        response = client.get("/weights")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "application/octet-stream"
        )

        actual, actual_momentum = decode_params(
            response.content,
            response.headers,
        )

        assert actual.keys() == params.keys()
        assert actual_momentum.keys() == momentum.keys()

        for k in params:
            assert torch.equal(actual[k], params[k])
            assert torch.equal(
                actual_momentum[k], momentum[k]
            )


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_get_weights_without_momentum(method):
    req, params = make_setup(method)

    with TestClient(create_app("worker")) as client:
        assert client.post(
            "/setup", json=req
        ).status_code == 200

        body, headers = encode_params(params)

        assert client.post(
            "/weights",
            content=body,
            headers=headers,
        ).status_code == 200

        response = client.get("/weights")
        assert response.status_code == 200

        actual, momentum = decode_params(
            response.content,
            response.headers,
        )

        assert momentum == {}

        for k in params:
            assert torch.equal(actual[k], params[k])


def test_export_after_reload():
    req, params = make_setup("y1")

    with TestClient(create_app("worker")) as client:
        assert client.post(
            "/setup", json=req
        ).status_code == 200

        for value in [1.0, 2.0]:
            updated = {
                k: torch.full_like(v, value)
                for k, v in params.items()
            }

            body, headers = encode_params(updated)

            assert client.post(
                "/weights",
                content=body,
                headers=headers,
            ).status_code == 200

            response = client.get("/weights")
            assert response.status_code == 200

            actual, _ = decode_params(
                response.content,
                response.headers,
            )

            for k in updated:
                assert torch.equal(actual[k], updated[k])
