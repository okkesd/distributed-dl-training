"""Worker FastAPI uygulaması.

Endpointler: memory/08-mimari.md
- F1.1 (Rabia - Çağatay): server iskeleti, endpoint listesi
- F1.5, F1.6 (Selin): /info, /health
- F4.1-F4.3: /setup, /weights
- F5 (Ökkeş): /forward, /backward, /step

K-028: hesap endpointleri `def` (async değil) yazılır, hesap kilidi kullanılır.
"""
from fastapi import FastAPI


def create_app(name: str, master: str | None = None) -> FastAPI:
    app = FastAPI(title=f"ddt-worker-{name}")
    app.state.name = name
    app.state.master = master

    @app.get("/ping")
    def ping() -> dict:
        # Kurulum testi için geçici. F1.6'da /health ile değiştirilecek.
        return {"node": name, "role": "worker"}

    return app
