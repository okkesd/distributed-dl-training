"""Worker'ın model parçası ve hesap kilidi (F5).

`/setup` + `/weights` (F4.1, F4.2) parçayı `load_part` ile yükler; `/weights` GET (F4.3)
`export_part` ile ağırlık + momentum çeker (F5.5, K-030). Hesap endpointleri: compute.py.

Y1 zinciri (F6.1, K-049): `next_url` ve `prev_url` verilirse parça kuyrukla çalışır
(worker/pipeline.py). next_url: sonraki stage'in `/forward`'ı veya ana düğümün `/result`'ı
(son stage). prev_url: önceki stage'in `/backward`'ı veya ana düğümün `/result`'ı (stage 1).
"""
import threading

from fastapi import FastAPI

from ddt.model.config import MLPConfig
from ddt.model.params import Params
from ddt.model.split import Y1Plan, Y1Stage, Y2Plan, Y2Shard
from ddt.worker.pipeline import Pipeline
from ddt.worker.replay import RequestReplay


def init_state(app: FastAPI) -> None:
    app.state.replay = RequestReplay()
    app.state.part = None  # Y1Stage | Y2Shard
    app.state.lock = threading.Lock()  # K-028: aynı anda tek hesap
    app.state.pipe = None  # Pipeline | None (Y1 zinciri)


def load_part(app: FastAPI, method: str, cfg: MLPConfig, plan: Y1Plan | Y2Plan, index: int,
              params: Params, momentum: float = 0.9, opt_state: Params | None = None,
              next_url: str | None = None, prev_url: str | None = None,
              alert_url: str | None = None, micro: int = 4) -> None:
    """method: y1 (index = stage no) | y2 (index = parça no; params bu parçanın)."""
    if method == "y1":
        part = Y1Stage(cfg, plan, index, params, momentum)
    elif method == "y2":
        part = Y2Shard(plan, params, momentum)
    else:
        raise ValueError(method)
    if opt_state is not None:
        part.opt.load_state(opt_state)
    close_part(app)
    with app.state.lock:
        app.state.part = part
        app.state.replay = RequestReplay()
    if method == "y1" and next_url and prev_url:
        app.state.pipe = Pipeline(app.state.name, part, app.state.lock, next_url, prev_url,
                                  alert_url, maxsize=2 * micro)  # K-050


def close_part(app: FastAPI) -> None:
    if app.state.pipe is not None:
        app.state.pipe.close()
        app.state.pipe = None


def export_part(app: FastAPI) -> tuple[Params, Params]:
    """(ağırlıklar, momentum durumu). Kopya döner. Y1'de önce kuyruk ve yerel güncelleme
    bitmeli (K-054): son gradyan gönderildikten hemen sonra güncelleme hâlâ sürüyor olabilir."""
    if app.state.pipe is not None and not app.state.pipe.wait_idle(30.0):
        raise RuntimeError("kuyruk boşalmadı, ağırlık okunamıyor")
    with app.state.lock:
        part = app.state.part
        return ({k: v.clone() for k, v in part.p.items()},
                {k: v.clone() for k, v in part.opt.state().items()})
