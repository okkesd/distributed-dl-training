"""Aynı kimlikli eşzamanlı ve eski worker istekleri."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from ddt.worker.replay import RequestReplay


def request(step):
    return Request({
        "type": "http",
        "path": "/step",
        "headers": [(b"x-run", b"test"), (b"x-step", str(step).encode()), (b"x-micro", b"0")],
    })


def test_concurrent_duplicates_share_response():
    replay = RequestReplay()
    started, release = Event(), Event()

    def execute():
        started.set()
        assert release.wait(5)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(replay.call, request(0), execute)
        try:
            assert started.wait(5)
            second = pool.submit(replay.call, request(0), lambda: pytest.fail("yinelenen hesap"))
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5)


def test_expired_response_cannot_apply_step_again():
    replay = RequestReplay()
    assert replay.call(request(0), lambda: "ilk") == "ilk"
    assert replay.call(request(1), lambda: "ikinci") == "ikinci"
    assert replay.call(request(2), lambda: "üçüncü") == "üçüncü"
    assert replay.call(request(1), lambda: pytest.fail("yinelenen hesap")) == "ikinci"
    with pytest.raises(HTTPException) as error:
        replay.call(request(0), lambda: pytest.fail("eski hesap"))
    assert error.value.status_code == 409
