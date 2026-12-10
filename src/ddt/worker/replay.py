"""Yüklenen worker parçasının istek kimlikleri ve önceki yanıtları."""
from concurrent.futures import Future
from threading import Lock

from fastapi import HTTPException


class RequestReplay:
    def __init__(self):
        self._lock = Lock()
        self._latest = {}
        self._responses = {}

    def call(self, request, execute):
        headers = request.headers
        if not all(key in headers for key in ("X-Run", "X-Step", "X-Micro")):
            return execute()

        try:
            step = int(headers["X-Step"])
            micro = int(headers["X-Micro"])
            pair = int(headers["X-Pair"]) if "X-Pair" in headers else None
        except ValueError as exc:
            raise HTTPException(422, "geçersiz istek kimliği") from exc

        stream = headers["X-Run"], headers.get("X-Mode", "train")
        key = stream, step, micro, pair, request.url.path
        with self._lock:
            response = self._responses.get(key)
            first = response is None
            if first:
                latest = self._latest.get(stream, step)
                if step < latest - 1:
                    raise HTTPException(409, "istek adımı yanıt önbelleğinden eski")
                if step > latest or stream not in self._latest:
                    self._latest[stream] = step
                    self._prune(stream)
                response = self._responses[key] = Future()

        if not first:
            return response.result()

        try:
            result = execute()
        except Exception as exc:
            with self._lock:
                del self._responses[key]
                response.set_exception(exc)
            raise

        with self._lock:
            response.set_result(result)
            self._prune(stream)
        return result

    def _prune(self, stream):
        oldest = self._latest[stream] - 1
        expired = [
            key for key, response in self._responses.items()
            if key[0] == stream and key[1] < oldest and response.done()
        ]
        for key in expired:
            del self._responses[key]
