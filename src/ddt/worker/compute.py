"""Hesap endpointleri — F5 (Ökkeş). Akış ve header'lar: memory/08-mimari.md.

- POST /forward  : girdi → parça çıktısı. Y1: stage, Y2: `X-Pair` çifti.
- POST /backward : çıktı gradyanı → girdi gradyanı (Y1 ilk stage: 204, gövde yok).
- POST /step     : {step, lr} → biriken gradyanla SGD + momentum, aktivasyon önbelleği temizlenir.

Aktivasyonlar `(X-Step, X-Micro)` anahtarıyla saklanır. `X-Mode: eval` ise saklanmaz (val loss).
K-028: endpointler sync `def`, hesap kilit içinde; süre `X-Compute-Ns` header'ında döner.
Gövde okuma/yazma (serileştirme) kilit dışında.

Y1 zinciri (F6.1, K-049): parça kuyrukla yüklendiyse (`app.state.pipe`) /forward ve /backward
mesajı kuyruğa koyar, `202` + `X-Queue` döner; sonuç komşuya gider. Kuyruk doluysa `503`.
/step yük raporunu döner (K-050).
"""
import queue
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from ddt.model.split import Y1Stage
from ddt.net.serialize import decode, encode

router = APIRouter()

OCTET = "application/octet-stream"


async def raw_body(request: Request) -> bytes:
    return await request.body()


def _key(h) -> tuple[int, int] | None:
    if h.get("X-Mode", "train") == "eval":
        return None
    return int(h.get("X-Step", 0)), int(h.get("X-Micro", 0))


def _run(request: Request, fn):
    """Kilit içinde fn(part) çalıştırır, (sonuç, ns) döner."""
    st = request.app.state
    with st.lock:
        part = st.part
        if part is None:
            raise HTTPException(409, "parça yüklenmedi (/setup, /weights)")
        t0 = time.perf_counter_ns()
        try:
            out = fn(part)
        except KeyError as e:
            raise HTTPException(409, f"önbellekte aktivasyon yok: {e}") from e
        return out, time.perf_counter_ns() - t0


def _enqueue(request: Request, kind: str, t) -> Response | None:
    """Y1 zinciri: kuyruğa koy, 202. Kuyruk yoksa None (senkron yol)."""
    pipe = request.app.state.pipe
    if pipe is None:
        return None
    meta = {k: request.headers[k] for k in ("X-Step", "X-Micro", "X-Mode", "X-Lr", "X-Micros") if k in request.headers}
    try:
        n = pipe.submit(kind, t, meta)
    except queue.Full:
        pipe.alert(f"kuyruk dolu ({kind})", meta)
        raise HTTPException(503, "kuyruk dolu") from None
    return Response(status_code=202, headers={"X-Queue": str(n)})


def _reply(out, ns: int) -> Response:
    if out is None:
        return Response(status_code=204, headers={"X-Compute-Ns": str(ns)})
    body, headers = encode(out)
    headers["X-Compute-Ns"] = str(ns)
    return Response(content=body, media_type=OCTET, headers=headers)


@router.post("/forward")
def forward(request: Request, body: bytes = Depends(raw_body)) -> Response:
    h = request.headers
    x, key = decode(body, h), _key(h)
    if (r := _enqueue(request, "fwd", x)) is not None:
        return r

    def fn(part):
        if isinstance(part, Y1Stage):
            return part.forward(x, key)
        return part.forward(int(h["X-Pair"]), x, key)

    return _reply(*_run(request, fn))


@router.post("/backward")
def backward(request: Request, body: bytes = Depends(raw_body)) -> Response:
    h = request.headers
    d, key = decode(body, h), _key(h)
    if (r := _enqueue(request, "bwd", d)) is not None:
        return r

    def fn(part):
        if isinstance(part, Y1Stage):
            return part.backward(d, key)
        return part.backward(int(h["X-Pair"]), d, key)

    return _reply(*_run(request, fn))


@router.get("/stats")
def stats(request: Request) -> list[dict]:
    """Y1 adım başı yük raporu (K-050, K-054); okunan kayıtlar silinir."""
    pipe = request.app.state.pipe
    return pipe.take_history() if pipe is not None else []


class StepIn(BaseModel):
    step: int
    lr: float


@router.post("/step")
def step(request: Request, req: StepIn) -> dict:
    pipe = request.app.state.pipe
    if pipe is not None and not pipe.wait_idle(5.0):
        raise HTTPException(409, "kuyrukta iş varken /step")
    _, ns = _run(request, lambda part: part.step(req.lr))
    out = {"ok": True, "step": req.step, "update_ns": ns}
    if pipe is not None:
        out.update(pipe.take_stats())  # K-050
    return out
