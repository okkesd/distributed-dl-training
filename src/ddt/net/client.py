"""Ortak HTTP istemcisi (F1.4)."""
import threading
import time
from dataclasses import dataclass

import httpx

HTTP_TIMEOUT_S = 30.0  # K-060: HTTP fazı başına.


@dataclass(frozen=True)
class RequestTiming:
    method: str
    url: str
    duration_ns: int
    status_code: int | None
    error: str | None


class HTTPClient(httpx.Client):
    def __init__(self, *, timeout=HTTP_TIMEOUT_S, **kwargs):
        super().__init__(timeout=timeout, **kwargs)
        self._timings = []
        self._timing_lock = threading.Lock()

    def post_training(self, url, *, headers, content=None, json=None):
        """K-060: bağlantı kurulamadıysa aynı eğitim mesajını bir kez daha gönder."""
        try:
            return self.post(url, headers=headers, content=content, json=json)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return self.post(url, headers=headers, content=content, json=json)

    def send(self, request, **kwargs):
        start = time.perf_counter_ns()
        status = None
        error = None

        try:
            response = super().send(request, **kwargs)
            status = response.status_code
            return response

        except Exception as exc:
            error = type(exc).__name__
            raise

        finally:
            duration = time.perf_counter_ns() - start

            timing = RequestTiming(
                method=request.method,
                url=str(request.url),
                duration_ns=duration,
                status_code=status,
                error=error,
            )

            with self._timing_lock:
                self._timings.append(timing)

    def timings(self, *, clear=False):
        with self._timing_lock:
            result = list(self._timings)

            if clear:
                self._timings.clear()

        return result
