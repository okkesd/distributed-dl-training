"""Ana düğüm FastAPI uygulaması. Eğitim döngüsü ana thread'de, sunucu arka plan thread'inde.

Endpointler (memory/08-mimari.md):
- F6.1 (Ökkeş): /result — results.py
- K-049 (Ökkeş): /alert — alerts.py
- F1.7 (Selin): /register, /health — registry.py
"""
import threading
import time

import uvicorn
from fastapi import FastAPI

from ddt.master.alerts import router as alerts_router
from ddt.net.endpoints import router as net_router
from ddt.master.registry import Registry
from ddt.master.registry import router as registry_router
from ddt.master.results import ResultBox
from ddt.master.results import router as results_router


def create_master_app(name: str = "master") -> FastAPI:
    app = FastAPI(title=f"ddt-master-{name}")
    app.state.name = name
    app.state.box = ResultBox()
    app.state.registry = Registry()
    app.include_router(results_router)
    app.include_router(alerts_router)
    app.include_router(registry_router)
    app.include_router(net_router)
    return app


def start_server(app: FastAPI, host: str, port: int, timeout: float = 10.0) -> uvicorn.Server:
    """uvicorn'u arka plan thread'inde başlatır, hazır olunca döner. Durdurmak: stop_server."""
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                           workers=1))
    thread = threading.Thread(target=server.run, daemon=True, name=f"uvicorn-{port}")
    thread.start()
    server.ddt_thread = thread  # stop_server portun bırakılmasını bekler
    end = time.monotonic() + timeout
    while not server.started:
        if time.monotonic() > end:
            raise RuntimeError(f"sunucu başlamadı: {host}:{port}")
        time.sleep(0.01)
    return server


def stop_server(server: uvicorn.Server, timeout: float = 10.0) -> None:
    """Kapanmayı bekler: arka arkaya koşularda aynı port hemen tekrar açılabilsin."""
    server.should_exit = True
    thread = getattr(server, "ddt_thread", None)
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout)
