from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/ping")
def ping(request: Request) -> dict:
    # Kurulum testi için geçici. F1.6'da /health ile değiştirilecek.
    return {"node": request.app.state.name, "role": "worker"}
