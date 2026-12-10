"""Worker FastAPI uygulaması.

Endpointler: memory/08-mimari.md
- F1.1 (Rabia - Çağatay): server iskeleti, endpoint listesi
- F1.5, F1.6 (Selin): /info, /health
- F4.1-F4.3: /setup, /weights
- F5 (Ökkeş): /forward, /backward, /step

K-028: hesap endpointleri `def` (async değil) yazılır, hesap kilidi kullanılır.
"""
from fastapi import FastAPI

from ddt.net.endpoints import router as net_router
from ddt.worker.compute import router as compute_router
from ddt.worker.health import router as health_router
from ddt.worker.health import start_register
from ddt.worker.part import init_state
from ddt.worker.ping import router as ping_router
from ddt.worker.weights import router as weights_router


def create_app(name: str, master: str | None = None, url: str | None = None) -> FastAPI:
    """url: ana düğümün bu worker'a ulaşacağı adres. master ve url verilirse açılışta kayıt (F1.7)."""
    app = FastAPI(title=f"ddt-worker-{name}")
    app.state.name = name
    app.state.master = master
    app.state.url = url
    app.state.setup = None
    init_state(app)

    app.include_router(ping_router)
    app.include_router(health_router)
    app.include_router(net_router)
    app.include_router(compute_router)
    app.include_router(weights_router)

    if master and url:
        start_register(app)

    return app
