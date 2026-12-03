"""POST /result — F6.1 (Ökkeş). Y1'de son stage logits'i (`X-Kind: fwd`) ve stage 1'in
girdi gradyanını (`X-Kind: bwd`) ana düğüme getirir. Eğitim döngüsü `ResultBox.get` ile bekler."""
import threading
import time

from fastapi import APIRouter, Depends, Request, Response

from ddt.net.serialize import decode

router = APIRouter()


class Aborted(RuntimeError):
    """Eğitim durduruldu: worker /alert yaptı veya sonuç zamanında gelmedi."""


class ResultBox:
    """(kind, mode, step, micro) → tensör. Gelen sonuçlar burada bekler."""

    def __init__(self):
        self._d: dict = {}
        self._cv = threading.Condition()
        self.alerts: list[dict] = []

    def put(self, key, t) -> None:
        with self._cv:
            self._d[key] = t
            self._cv.notify_all()

    def alert(self, info: dict) -> None:
        with self._cv:
            self.alerts.append(info)
            self._cv.notify_all()

    def take_any(self, keys: set, timeout: float):
        """keys'ten ilk gelen (key, tensör). timeout=0: yoksa None döner (beklemez)."""
        end = time.monotonic() + timeout
        with self._cv:
            while True:
                if self.alerts:
                    raise Aborted(f"worker hatası: {self.alerts[-1]}")
                for k in keys:
                    if k in self._d:
                        return k, self._d.pop(k)
                if timeout == 0:
                    return None
                left = end - time.monotonic()
                if left <= 0:
                    raise Aborted(f"sonuç gelmedi ({timeout:.0f} sn): {len(keys)} sonuç bekleniyor")
                self._cv.wait(left)

    def get(self, key, timeout: float):
        end = time.monotonic() + timeout
        with self._cv:
            while key not in self._d:
                if self.alerts:
                    raise Aborted(f"worker hatası: {self.alerts[-1]}")
                left = end - time.monotonic()
                if left <= 0:
                    raise Aborted(f"sonuç gelmedi ({timeout:.0f} sn): {key}")
                self._cv.wait(left)
            return self._d.pop(key)


def result_key(kind: str, mode: str, step: int, micro: int) -> tuple:
    return kind, mode, step, micro


async def raw_body(request: Request) -> bytes:
    return await request.body()


@router.post("/result")
def result(request: Request, body: bytes = Depends(raw_body)) -> Response:
    h = request.headers
    key = result_key(h["X-Kind"], h.get("X-Mode", "train"), int(h["X-Step"]), int(h["X-Micro"]))
    request.app.state.box.put(key, decode(body, h))
    return Response(status_code=202)
