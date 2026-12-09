import httpx
import pytest

from ddt.net.client import HTTPClient


def test_multiple_requests():
    def handler(request):
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)

    with HTTPClient(transport=transport) as client:
        for _ in range(3):
            response = client.get("http://worker/ping")
            assert response.json() == {"ok": True}

        timings = client.timings()

        assert len(timings) == 3

        for timing in timings:
            assert timing.duration_ns > 0
            assert timing.method == "GET"
            assert timing.status_code == 200
            assert timing.error is None


def test_post_request():
    def handler(request):
        assert request.content == b"tensor"
        return httpx.Response(202)

    with HTTPClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        response = client.post(
            "http://worker/forward",
            content=b"tensor",
        )

        assert response.status_code == 202
        assert client.timings()[0].method == "POST"


def test_timeout_configuration():
    with HTTPClient(timeout=5.0) as client:
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 5.0
        assert client.timeout.write == 5.0
        assert client.timeout.pool == 5.0


def test_timeout_recorded():
    def handler(request):
        raise httpx.ReadTimeout(
            "test timeout", request=request
        )

    with HTTPClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.get("http://worker/ping")

        timing = client.timings()[0]

        assert timing.status_code is None
        assert timing.error == "ReadTimeout"
        assert timing.duration_ns > 0


def test_http_error_status():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(503)
    )

    with HTTPClient(transport=transport) as client:
        response = client.get("http://worker/ping")

        with pytest.raises(httpx.HTTPStatusError):
            response.raise_for_status()

        assert client.timings()[0].status_code == 503


def test_clear_timings():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200)
    )

    with HTTPClient(transport=transport) as client:
        client.get("http://worker/ping")

        assert len(client.timings(clear=True)) == 1
        assert client.timings() == []
