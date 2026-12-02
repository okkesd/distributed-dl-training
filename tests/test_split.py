"""F3 — bölme planı, ağırlık bölme/birleştirme ve ağsız simülasyon (F3.3) doğruluk testi.
Y1/Y2 gradyanları ve adımları B0 ile tolerans içinde (K-046)."""
from pathlib import Path

import pytest
import torch

from ddt.model.config import MODELS, MLPConfig
from ddt.model.params import init_params
from ddt.model.reference import B0Backend
from ddt.model.sim import SimBackend, Y1Sim, Y2Sim
from ddt.model.split import (NodeProfile, even_split, merge_y1, merge_y2, plan_y1, plan_y2,
                             split_y1, split_y2, weighted_split)
from ddt.train import TrainConfig, run
from test_b1 import ATOL, SMALL, assert_close, b0_grads, batch

HAS_DATA = Path("data/cache/train.npy").exists()
SMALL4 = MLPConfig("test4", hidden=(40, 30, 20))  # 4 Linear, tail yok


# --- Plan ---------------------------------------------------------------

Y1_EXPECTED = {  # Linear indeksleri, [k0, k1)
    ("kucuk", 2): ((0, 1), (1, 2)),
    ("orta", 2): ((0, 1), (1, 4)),
    ("orta", 3): ((0, 1), (1, 2), (2, 4)),
    ("orta", 4): ((0, 1), (1, 2), (2, 3), (3, 4)),
    ("buyuk", 2): ((0, 2), (2, 5)),
    ("buyuk", 3): ((0, 1), (1, 3), (3, 5)),
    ("buyuk", 4): ((0, 1), (1, 2), (2, 3), (3, 5)),
    ("xl", 2): ((0, 2), (2, 5)),
    ("xl", 3): ((0, 2), (2, 3), (3, 5)),
    ("xl", 4): ((0, 1), (1, 2), (2, 3), (3, 5)),
}


@pytest.mark.parametrize("key", list(Y1_EXPECTED))
def test_plan_y1(key):
    name, n = key
    assert plan_y1(MODELS[name], n).stages == Y1_EXPECTED[key]


def test_plan_y1_too_many_nodes():
    with pytest.raises(ValueError):
        plan_y1(MODELS["kucuk"], 3)


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("n", [2, 3, 4])
def test_plan_y2(name, n):
    cfg = MODELS[name]
    pl = plan_y2(cfg, n)
    assert pl.pairs == tuple((k, k + 1) for k in range(0, cfg.n_linear - 1, 2))
    assert pl.tail == ((cfg.n_linear - 1,) if cfg.n_linear % 2 else ())
    for (a, _), bd in zip(pl.pairs, pl.bounds):
        sizes = [e - s for s, e in bd]
        assert sum(sizes) == cfg.layer_dims[a][1] and max(sizes) - min(sizes) <= 1


def test_even_split():
    assert even_split(256, 3) == ((0, 86), (86, 171), (171, 256))


# --- Bölme / birleştirme -------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_split_merge_roundtrip(n):
    p = init_params(SMALL, 42)
    pl1 = plan_y1(SMALL, n)
    assert_close(merge_y1(split_y1(pl1, p)), p)
    for topo in ("star", "a2a"):
        pl2 = plan_y2(SMALL, n, topo)
        assert_close(merge_y2(pl2, *split_y2(pl2, p)), p)


def test_a2a_bias_owned_by_nodes():
    """a2a'da b_B ana düğümde değil, dilim sahiplerinde."""
    pl = plan_y2(MODELS["orta"], 3, "a2a")
    master, shards = split_y2(pl, init_params(MODELS["orta"], 42))
    assert set(master) == {"emb"}
    assert [s["b1"].shape[0] for s in shards] == [342, 341, 341]
    assert [s["b3"].shape[0] for s in shards] == [30, 30, 30]


# --- Doğruluk: gradyan --------------------------------------------------

def y1_cases():
    for cfg in (SMALL, SMALL4, MODELS["kucuk"], MODELS["orta"]):
        for n in range(2, min(cfg.n_linear, 4) + 1):
            yield cfg, n


@pytest.mark.parametrize("cfg,n", list(y1_cases()), ids=lambda v: getattr(v, "name", v))
@pytest.mark.parametrize("micro", [1, 4])
def test_y1_grads_match_b0(cfg, n, micro):
    params = init_params(cfg, 42)
    x, y = batch(cfg)
    l0, g0 = b0_grads(cfg, params, x, y)
    l1, g1 = Y1Sim(cfg, params, 0.9, n, micro).grads(x, y)
    assert abs(l0 - l1) < ATOL
    assert_close(g0, g1)


@pytest.mark.parametrize("cfg", [SMALL, SMALL4, MODELS["kucuk"], MODELS["orta"]],
                         ids=lambda c: c.name)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("topo", ["star", "a2a"])
def test_y2_grads_match_b0(cfg, n, topo):
    params = init_params(cfg, 42)
    x, y = batch(cfg)
    l0, g0 = b0_grads(cfg, params, x, y)
    l2, g2 = Y2Sim(cfg, params, 0.9, n, topo).grads(x, y)
    assert abs(l0 - l2) < ATOL
    assert_close(g0, g2)


# --- Doğruluk: adımlar (momentum, lr değişimi) ---------------------------

@pytest.mark.parametrize("method,cfg,n,topo", [
    ("y1sim", MODELS["kucuk"], 2, "star"),
    ("y1sim", SMALL4, 3, "star"),
    ("y2sim", MODELS["kucuk"], 3, "star"),
    ("y2sim", SMALL, 4, "star"),
    ("y2sim", MODELS["kucuk"], 3, "a2a"),
    ("y2sim", SMALL, 3, "a2a"),
], ids=lambda v: getattr(v, "name", v))
def test_steps_match_b0(method, cfg, n, topo):
    params = init_params(cfg, 42)
    b0 = B0Backend(cfg, params, 0.9)
    sim = SimBackend(method, cfg, params, 0.9, n, topology=topo)
    for s in range(30):
        x, y = batch(cfg, 64, seed=s)
        lr = 0.03 if s < 15 else 0.003
        l0, l1 = b0.train_step(x, y, lr), sim.train_step(x, y, lr)
        assert abs(l0 - l1) < 1e-4, f"adım {s}: {l0} vs {l1}"
    assert_close(b0.params(), sim.params())
    x, y = batch(cfg, 16, seed=99)
    torch.testing.assert_close(b0.logits(x), sim.logits(x), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not HAS_DATA, reason="veri yok: uv run ddt-data")
@pytest.mark.parametrize("method,topo", [("y1sim", "star"), ("y2sim", "star"), ("y2sim", "a2a")])
def test_sim_run_close_to_b0(tmp_path, method, topo):
    kw = dict(model="kucuk", steps=50, eval_every=25, eval_windows=256, out_dir=str(tmp_path))
    s0 = run(TrainConfig(method="b0", name="b0", **kw))
    s1 = run(TrainConfig(method=method, name=f"{method}-{topo}", nodes=2, topology=topo, **kw))
    assert abs(s0["val_loss"] - s1["val_loss"]) < 1e-4


# --- Düğüm profili (S-026, opsiyonel) -----------------------------------

P = NodeProfile
G1, G25 = 117.0, 294.0


def test_weighted_split():
    assert weighted_split(1024, [2, 1, 1]) == ((0, 512), (512, 768), (768, 1024))
    assert weighted_split(256, [1, 1, 1]) == even_split(256, 3)
    with pytest.raises(ValueError):
        weighted_split(2, [1, 1, 100])


@pytest.mark.parametrize("key", [k for k in Y1_EXPECTED if k[1] <= 3])
def test_plan_y1_equal_profiles_same_as_default(key):
    name, n = key
    pl = plan_y1(MODELS[name], n, [P(100, 1e6)] * n)
    assert pl.stages == Y1_EXPECTED[key] and pl.order == tuple(range(n))


@pytest.mark.parametrize("name", ["orta", "buyuk", "xl"])
def test_plan_y1_slow_link_last(name):
    """1G düğüm zincirin sonuna: son link sadece logits taşır."""
    pl = plan_y1(MODELS[name], 3, [P(100, G25), P(100, G1), P(100, G25)])
    assert pl.order == (0, 2, 1)


def test_plan_y1_slow_cpu_gets_less():
    cfg = MODELS["buyuk"]
    pl = plan_y1(cfg, 3, [P(100, G25), P(100, G25), P(50, G25)])
    share = {pl.node(s): b - a for s, (a, b) in enumerate(pl.stages)}
    assert share[2] < share[1]


def test_plan_y2_weighted_by_gflops():
    pl = plan_y2(MODELS["orta"], 3, nodes=[P(100), P(100), P(50)])
    assert [e - s for s, e in pl.bounds[0]] == [410, 409, 205]


@pytest.mark.parametrize("topo", ["star", "a2a"])
def test_profiled_sims_match_b0(topo):
    """Ağırlıklı/eşit olmayan bölmeler de B0 ile aynı sonucu verir."""
    cfg = MODELS["orta"]
    prof = [P(100, G25), P(100, G1), P(40, G25)]
    params = init_params(cfg, 42)
    x, y = batch(cfg)
    l0, g0 = b0_grads(cfg, params, x, y)
    for sim in (Y1Sim(cfg, params, 0.9, 3, 4, prof), Y2Sim(cfg, params, 0.9, 3, topo, prof)):
        l, g = sim.grads(x, y)
        assert abs(l0 - l) < ATOL
        assert_close(g0, g)
