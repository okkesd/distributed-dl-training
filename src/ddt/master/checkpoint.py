"""Ana düğüm checkpoint işlemleri (F4.4)."""
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from ddt.model.split import merge_y1, merge_y2
from ddt.net.serialize import decode_params


def clone_state(state):
    return {
        k: v.detach().cpu().clone()
        for k, v in state.items()
    }


def fetch_worker(client, url):
    response = client.get(url.rstrip("/") + "/weights")
    response.raise_for_status()

    params, momentum = decode_params(
        response.content,
        response.headers,
    )

    return clone_state(params), clone_state(momentum)


def collect_y1(backend):
    params = [clone_state(backend.stage0.p)]
    momentum = [clone_state(backend.stage0.opt.state())]

    for url in backend.addr[1:]:
        p, m = fetch_worker(backend.client, url)
        params.append(p)
        momentum.append(m)

    return {
        "method": "y1",
        "step": backend.step_no,
        "plan": asdict(backend.plan),
        "params": merge_y1(params),
        "momentum": merge_y1(momentum),
        "parts": params,
        "part_momentum": momentum,
    }


def collect_y2(backend):
    master = clone_state(backend.p)
    master_momentum = clone_state(backend.opt.state())

    shards = [clone_state(backend.local.p)]
    shard_momentum = [
        clone_state(backend.local.opt.state())
    ]

    for url in backend.workers:
        p, m = fetch_worker(backend.client, url)

        p.pop("emb", None)
        m.pop("emb", None)

        shards.append(p)
        shard_momentum.append(m)

    momentum = {}

    if master_momentum or any(shard_momentum):
        momentum = merge_y2(
            backend.plan,
            master_momentum,
            shard_momentum,
        )

    return {
        "method": "y2",
        "step": backend.step_id,
        "plan": asdict(backend.plan),
        "params": merge_y2(
            backend.plan, master, shards
        ),
        "momentum": momentum,
        "master_params": master,
        "master_momentum": master_momentum,
        "parts": shards,
        "part_momentum": shard_momentum,
    }


def collect_checkpoint(backend):
    if backend.name == "y1":
        return collect_y1(backend)

    if backend.name == "y2":
        return collect_y2(backend)

    raise ValueError(
        f"Checkpoint desteklenmeyen yöntem: {backend.name}"
    )


def save_checkpoint(path, backend, config=None, generator=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = collect_checkpoint(backend)

    state["version"] = 1
    state["config"] = (
        asdict(config) if config is not None else {}
    )

    if generator is not None:
        state["rng_state"] = generator.get_state().clone()

    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )

    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_name, path)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    return path


def load_checkpoint(path):
    state = torch.load(
        Path(path),
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(state, dict):
        raise ValueError("Geçersiz checkpoint")

    if state.get("version") != 1:
        raise ValueError("Desteklenmeyen checkpoint sürümü")

    required = {
        "method",
        "step",
        "plan",
        "params",
        "momentum",
        "parts",
        "part_momentum",
        "config",
    }

    if not required.issubset(state):
        raise ValueError("Checkpoint alanları eksik")

    if state["method"] not in ("y1", "y2"):
        raise ValueError("Geçersiz eğitim yöntemi")

    if not isinstance(state["step"], int) or state["step"] < 0:
        raise ValueError("Geçersiz eğitim adımı")

    return state
