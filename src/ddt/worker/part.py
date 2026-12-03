"""Worker'ın model parçası ve hesap kilidi (F5).

`/setup` + `/weights` (F4.1, F4.2) parçayı `load_part` ile yükler; `/weights` GET (F4.3)
`export_part` ile ağırlık + momentum çeker (F5.5, K-030). Hesap endpointleri: compute.py.
"""
import threading

from fastapi import FastAPI

from ddt.model.config import MLPConfig
from ddt.model.params import Params
from ddt.model.split import Y1Plan, Y1Stage, Y2Plan, Y2Shard


def init_state(app: FastAPI) -> None:
    app.state.part = None  # Y1Stage | Y2Shard
    app.state.lock = threading.Lock()  # K-028: aynı anda tek hesap


def load_part(app: FastAPI, method: str, cfg: MLPConfig, plan: Y1Plan | Y2Plan, index: int,
              params: Params, momentum: float = 0.9, opt_state: Params | None = None) -> None:
    """method: y1 (index = stage no) | y2 (index = parça no; params bu parçanın)."""
    if method == "y1":
        part = Y1Stage(cfg, plan, index, params, momentum)
    elif method == "y2":
        part = Y2Shard(plan, params, momentum)
    else:
        raise ValueError(method)
    if opt_state is not None:
        part.opt.load_state(opt_state)
    with app.state.lock:
        app.state.part = part


def export_part(app: FastAPI) -> tuple[Params, Params]:
    """(ağırlıklar, momentum durumu). Kopya döner."""
    with app.state.lock:
        part = app.state.part
        return ({k: v.clone() for k, v in part.p.items()},
                {k: v.clone() for k, v in part.opt.state().items()})
