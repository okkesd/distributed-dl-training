"""Ağ ölçümü endpointleri — F1.8 (Selin). Worker ve ana düğüm uygulamasına eklenir.

- GET  /net/ping    : RTT için en küçük yanıt.
- POST /net/sink    : gövdeyi tamamen okur, bayt sayısını döner (hesap/decode yok).
- POST /net/measure : `{target, sizes?, reps?}` → bu düğümden target'a ölçüm (measure.measure_link).
  Sync: thread havuzunda çalışır, health check'i bloklamaz (K-028).
"""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ddt.net import measure

router = APIRouter(prefix="/net")


@router.get("/ping")
async def net_ping() -> dict:
    return {"ok": True}


@router.post("/sink")
async def net_sink(request: Request) -> dict:
    body = await request.body()
    return {"bytes": len(body)}


class MeasureIn(BaseModel):
    target: str
    sizes: list[int] = measure.SIZES
    reps: int = measure.REPS
    pings: int = measure.PINGS


@router.post("/measure")
def net_measure(req: MeasureIn) -> dict:
    if not req.sizes or max(req.sizes) > 64 << 20 or req.reps < 1:
        raise HTTPException(422, "boyut 1 B - 64 MB, tekrar ≥ 1")
    try:
        return measure.measure_link(req.target, req.sizes, req.reps, req.pings)
    except Exception as e:  # noqa: BLE001 — hata ölçümü yapan tarafa döner
        raise HTTPException(502, f"ölçüm başarısız: {req.target}: {e!r}") from e
