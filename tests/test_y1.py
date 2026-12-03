"""F6 — Y1 dağıtık eğitim, localhost'ta gerçek HTTP (LocalCluster). B0 ile toleransta (K-046)."""
import time

import pytest
import torch

from ddt.master.results import Aborted
from ddt.master.y1 import LocalCluster
from ddt.model.config import MODELS
from ddt.model.params import init_params
from ddt.model.reference import B0Backend
from test_b1 import assert_close, batch
from test_split import HAS_DATA, SMALL4
from ddt.train import TrainConfig, run


@pytest.fixture
def cluster():
    made = []

    def make(n):
        c = LocalCluster(n)
        made.append(c)
        return c
    yield make
    for c in made:
        c.close()


@pytest.mark.parametrize("cfg,n,micro,steps", [
    (MODELS["kucuk"], 2, 1, 6),   # F6.2 naive
    (MODELS["kucuk"], 2, 4, 6),   # F6.3
    (SMALL4, 4, 4, 6),
    (MODELS["orta"], 3, 4, 4),    # F6.4
    (MODELS["buyuk"], 4, 4, 3),
    (MODELS["xl"], 3, 4, 2),
], ids=lambda v: getattr(v, "name", v))
def test_y1_matches_b0(cluster, cfg, n, micro, steps):
    params = init_params(cfg, 42)
    b0 = B0Backend(cfg, params, 0.9)
    be = cluster(n).backend(cfg, params, 0.9, micro)
    for s in range(steps):
        x, y = batch(cfg, 64, seed=s)
        lr = 0.03 if s < steps // 2 else 0.003
        l0, l1 = b0.train_step(x, y, lr), be.train_step(x, y, lr)
        assert abs(l0 - l1) < 1e-4, f"adım {s}: {l0} vs {l1}"
    assert_close(b0.params(), be.params())
    x, y = batch(cfg, 16, seed=99)
    torch.testing.assert_close(b0.logits(x), be.logits(x), rtol=1e-4, atol=1e-5)
    assert abs(b0.eval_loss(x, y) - be.eval_loss(x, y)) < 1e-4
    be.close()


def _slow(app, delay):
    part = app.state.part
    f, b = part.forward, part.backward

    def fwd(*a, **k):
        time.sleep(delay)
        return f(*a, **k)

    def bwd(*a, **k):
        time.sleep(delay)
        return b(*a, **k)
    part.forward, part.backward = fwd, bwd


def test_pipeline_overlaps(cluster):
    """F6.3: W1 micro m+1'i hesaplarken W2 micro m'yi hesaplıyor (zincir beklemiyor)."""
    cfg = SMALL4
    c = cluster(3)
    be = c.backend(cfg, init_params(cfg, 42), 0.9, micro=4)
    for app in c.apps.values():
        _slow(app, 0.03)
    t0 = time.perf_counter()
    be.train_step(*batch(cfg, 64), 0.03)
    dt = time.perf_counter() - t0
    w1, w2 = (c.apps[be.addr[s]].state.pipe.last_computes for s in (1, 2))
    f1 = [(a, b) for k, _, a, b in w1 if k == "fwd"]
    f2 = [(a, b) for k, _, a, b in w2 if k == "fwd"]
    assert any(a1 < b2 and a2 < b1 for a1, b1 in f1 for a2, b2 in f2), "forward'lar örtüşmüyor"
    # K-051: son stage, tüm forward'lar bitmeden ilk backward'ı alıyor (ana düğüm beklemiyor)
    kinds = [k for k, *_ in sorted(w2, key=lambda r: r[2])]
    assert kinds.index("bwd") < len(kinds) - 1 - kinds[::-1].index("fwd"), kinds
    # sıralı: 2 worker × 4 micro × (fwd + bwd) × 30 ms = 480 ms; pipeline: 2 × (4+1) × 30 = 300 ms
    assert dt < 0.42, f"adım {dt * 1000:.0f} ms, pipeline yok gibi"


def test_load_report(cluster):
    """F6.5 / K-050: /step yanıtı hesap, bekleme, en büyük kuyruk."""
    cfg = MODELS["kucuk"]
    be = cluster(2).backend(cfg, init_params(cfg, 42), 0.9, micro=4)
    be.train_step(*batch(cfg, 64), 0.03)
    (node,) = be.stats[-1]["nodes"]
    assert node["compute_ns"] > 0 and node["idle_ns"] >= 0
    assert 1 <= node["max_queue"] <= 8


def test_worker_error_aborts_fast(cluster):
    """K-049: worker hatası /alert ile ana düğümü hemen durdurur (zaman aşımını beklemez)."""
    cfg = MODELS["kucuk"]
    c = cluster(2)
    be = c.backend(cfg, init_params(cfg, 42), 0.9, micro=2, timeout=20)

    def boom(*a, **k):
        raise RuntimeError("test")
    next(iter(c.apps.values())).state.part.forward = boom
    t0 = time.perf_counter()
    with pytest.raises(Aborted, match="hesap hatası"):
        be.train_step(*batch(cfg, 64), 0.03)
    assert time.perf_counter() - t0 < 5


def test_dead_worker_aborts(cluster):
    """Worker kapalıysa gönderim 202 almaz, eğitim durur."""
    cfg = MODELS["kucuk"]
    c = cluster(2)
    be = c.backend(cfg, init_params(cfg, 42), 0.9, micro=2, timeout=5)
    c.servers[1].should_exit = True
    time.sleep(0.5)
    with pytest.raises(Aborted):
        be.train_step(*batch(cfg, 64), 0.03)


@pytest.mark.skipif(not HAS_DATA, reason="veri yok: uv run ddt-data")
@pytest.mark.parametrize("micro", [1, 4])
def test_y1_run_close_to_b0(tmp_path, micro):
    """F6.2/F6.3: train.py ile uçtan uca (localhost HTTP), val loss B0 ile aynı."""
    kw = dict(model="kucuk", steps=50, eval_every=25, eval_windows=256, out_dir=str(tmp_path))
    s0 = run(TrainConfig(method="b0", name="b0", **kw))
    s1 = run(TrainConfig(method="y1", name=f"y1-m{micro}", nodes=2, micro=micro, **kw))
    assert abs(s0["val_loss"] - s1["val_loss"]) < 1e-4
    assert s1["load"]["stage1"]["compute_ms"] > 0
