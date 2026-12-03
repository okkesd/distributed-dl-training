"""POST /alert — K-049 (Ökkeş). Worker hata bildirir: 202 gelmedi, kuyruk dolu, hesap hatası.
Ana düğüm bekleyen sonuçları bırakır, eğitim `Aborted` ile durur."""
from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter()


class AlertIn(BaseModel):
    node: str
    reason: str
    step: str | None = None
    micro: str | None = None


@router.post("/alert")
def alert(request: Request, a: AlertIn) -> dict:
    print(f"[alert] {a.node}: {a.reason} (step={a.step}, micro={a.micro})")
    request.app.state.box.alert(a.model_dump())
    return {"ok": True}
