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


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ConnectTimeout])
@pytest.mark.parametrize("recover", [True, False])
def test_training_retries_connection_failure_once(failure, recover):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1 or not recover:
            raise failure("bağlantı kurulamadı", request=request)
        return httpx.Response(202)

    headers = {"X-Run": "retry", "X-Step": "3", "X-Micro": "1"}
    url = "http://worker/forward"
    with HTTPClient(transport=httpx.MockTransport(handler)) as client:
        assert client.timeout.as_dict() == dict.fromkeys(("connect", "read", "write", "pool"), 30)
        if recover:
            assert client.post_training(url, headers=headers, content=b"girdi").status_code == 202
        else:
            with pytest.raises(failure):
                client.post_training(url, headers=headers, content=b"girdi")

    assert len(requests) == 2
    assert requests[0].url == requests[1].url
    assert requests[0].headers == requests[1].headers
    assert requests[0].content == requests[1].content == b"girdi"


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError,
    httpx.RemoteProtocolError, httpx.PoolTimeout,
])
def test_training_does_not_retry_ambiguous_delivery(failure):
    def handler(request):
        raise failure("iletim tamamlanamadı", request=request)

    with HTTPClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(failure):
            client.post_training("http://worker/step", headers={}, json={"step": 3})
        assert len(client.timings()) == 1


@pytest.mark.parametrize("status", [409, 503])
def test_training_does_not_retry_http_errors(status):
    transport = httpx.MockTransport(lambda request: httpx.Response(status))

    with HTTPClient(transport=transport) as client:
        response = client.post_training("http://worker/forward", headers={}, content=b"girdi")
        assert response.status_code == status
        assert len(client.timings()) == 1
