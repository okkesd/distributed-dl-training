from typing import Literal

import torch
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ddt.model.config import MODELS
from ddt.model.split import Y1Plan, Y2Plan
from ddt.net.serialize import decode_params
from ddt.net.worker_setup import setup_digest
from ddt.worker.compute import raw_body
from ddt.worker.part import load_part

router = APIRouter()


class SetupIn(BaseModel):
    run: str
    method: Literal["y1", "y2"]
    model: str
    index: int = Field(ge=0)
    plan: dict
    momentum: float = Field(default=0.9, ge=0, le=1)
    micro: int = Field(default=4, ge=1)
    next_url: str | None = None
    prev_url: str | None = None
    alert_url: str | None = None
    threads: int = Field(default=4, ge=1)


def _tuples(value):
    if isinstance(value, (list, tuple)):
        return tuple(_tuples(v) for v in value)
    return value


def _make_plan(req):
    data = {k: _tuples(v) for k, v in req.plan.items()}

    if req.method == "y1":
        return Y1Plan(**data)

    return Y2Plan(**data)


def _expected_shapes(cfg, plan, index):
    shapes = {}

    if isinstance(plan, Y1Plan):
        start, end = plan.stages[index]

        if index == 0:
            shapes["emb"] = (cfg.vocab_size, cfg.n_embd)

        for k in range(start, end):
            i, o = cfg.layer_dims[k]
            shapes[f"W{k}"] = (i, o)
            shapes[f"b{k}"] = (o,)

    else:
        shapes["emb"] = (cfg.vocab_size, cfg.n_embd)
        for j, (a, b) in enumerate(plan.pairs):
            start, end = plan.bounds[j][index]
            width = end - start

            shapes[f"W{a}"] = (cfg.layer_dims[a][0], width)
            shapes[f"b{a}"] = (width,)
            shapes[f"W{b}"] = (width, cfg.layer_dims[b][1])

            if plan.topology == "a2a":
                start, end = plan.out_bounds[j][index]
                shapes[f"b{b}"] = (end - start,)

    return shapes


def _check_params(params, shapes):
    if params.keys() != shapes.keys():
        raise ValueError("parametre isimleri planla uyumsuz")

    for name, shape in shapes.items():
        tensor = params[name]

        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name}: geçersiz shape")

        if tensor.dtype != torch.float32:
            raise ValueError(f"{name}: float32 bekleniyor")


@router.post("/setup")
def setup(request: Request, req: SetupIn) -> dict:
    if req.model not in MODELS:
        raise HTTPException(422, "bilinmeyen model")

    cfg = MODELS[req.model]

    try:
        plan = _make_plan(req)

        if plan.model != req.model:
            raise ValueError("plan ve model uyumsuz")

        if not 0 <= req.index < plan.n:
            raise ValueError("geçersiz parça indeksi")

        if isinstance(plan, Y1Plan):
            cursor = 0

            for start, end in plan.stages:
                if start != cursor or not start < end <= cfg.n_linear:
                    raise ValueError("geçersiz stage aralığı")
                cursor = end

            if cursor != cfg.n_linear:
                raise ValueError("eksik stage")

            if bool(req.next_url) != bool(req.prev_url):
                raise ValueError("next_url ve prev_url birlikte verilmeli")

        else:
            if plan.n_linear != cfg.n_linear:
                raise ValueError("katman sayısı uyumsuz")

            if plan.topology not in ("star", "a2a"):
                raise ValueError("geçersiz topoloji")

            pairs = tuple(
                (k, k + 1)
                for k in range(0, cfg.n_linear - 1, 2)
            )
            tail = (cfg.n_linear - 1,) if cfg.n_linear % 2 else ()

            if plan.pairs != pairs or plan.tail != tail:
                raise ValueError("geçersiz katman çiftleri")

            if len(plan.bounds) != len(pairs):
                raise ValueError("geçersiz parça sınırları")

            for j, (a, b) in enumerate(pairs):
                _check_bounds(plan.bounds[j], plan.n, cfg.layer_dims[a][1])

            if plan.topology == "a2a":
                if len(plan.out_bounds) != len(pairs):
                    raise ValueError("geçersiz çıktı sınırları")

                for j, (a, b) in enumerate(pairs):
                    _check_bounds(
                        plan.out_bounds[j], plan.n, cfg.layer_dims[b][1]
                    )

        shapes = _expected_shapes(cfg, plan, req.index)

    except (ValueError, TypeError, IndexError, KeyError) as e:
        raise HTTPException(422, str(e)) from e

    request.app.state.setup = (req, cfg, plan, shapes)

    return {"ok": True}


def _check_bounds(bounds, n, width):
    if len(bounds) != n:
        raise ValueError("parça sayısı uyumsuz")

    cursor = 0

    for start, end in bounds:
        if start != cursor or not start < end <= width:
            raise ValueError("geçersiz parça aralığı")
        cursor = end

    if cursor != width:
        raise ValueError("eksik parça")


@router.post("/weights")
def weights(request: Request, body: bytes = Depends(raw_body)) -> dict:
    saved = getattr(request.app.state, "setup", None)

    if saved is None:
        raise HTTPException(409, "önce /setup çağrılmalı")

    req, cfg, plan, shapes = saved
    expected = request.headers.get("If-Match")
    if expected is not None:
        current = setup_digest(req.model_dump(exclude_unset=True))
        if expected != f'"{current}"':
            raise HTTPException(412, "worker kurulumu eşleşmiyor")

    try:
        params, opt_state = decode_params(body, request.headers)
        if req.method == "y2" and "emb" not in params:
            _check_params(params, {k: v for k, v in shapes.items() if k != "emb"})
        else:
            _check_params(params, shapes)

        for name, tensor in opt_state.items():
            if name not in shapes or (req.method == "y2" and name == "emb"):
                raise ValueError(f"bilinmeyen momentum: {name}")

            if tuple(tensor.shape) != shapes[name]:
                raise ValueError(f"{name}: momentum shape uyumsuz")

            if tensor.dtype != torch.float32:
                raise ValueError(f"{name}: momentum float32 olmalı")

    except (ValueError, TypeError, RuntimeError, OverflowError) as e:
        raise HTTPException(422, str(e)) from e

    torch.set_num_threads(req.threads)

    load_part(
        request.app,
        req.method,
        cfg,
        plan,
        req.index,
        params,
        momentum=req.momentum,
        opt_state=opt_state or None,
        next_url=req.next_url,
        prev_url=req.prev_url,
        alert_url=req.alert_url,
        micro=req.micro,
    )

    return {"ok": True}


@router.get("/weights")
def get_weights(request: Request):
    from fastapi.responses import Response
    from ddt.net.serialize import encode_params
    from ddt.worker.part import export_part

    app = request.app

    if app.state.part is None:
        raise HTTPException(409, "model parçası yüklenmedi")

    try:
        params, opt_state = export_part(app)
        body, headers = encode_params(params, opt_state)

    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    return Response(
        content=body,
        headers=headers,
        media_type="application/octet-stream",
    )
