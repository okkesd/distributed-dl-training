"""F2.6 — B0 (autograd) ve B1 (elle) doğruluk testi. Tolerans S-005: rtol=1e-4, atol=1e-5."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ddt.model import ops
from ddt.model.config import MODELS, MLPConfig
from ddt.model.manual import B1Backend, ManualMLP
from ddt.model.params import init_params
from ddt.model.reference import B0Backend, ReferenceMLP
from ddt.train import TrainConfig, run

RTOL, ATOL = 1e-4, 1e-5
HAS_DATA = Path("data/cache/train.npy").exists()
SMALL = MLPConfig("test", hidden=(64, 48))  # hızlı, 3 Linear


def batch(cfg, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, cfg.vocab_size, (n, cfg.block_size), generator=g)
    y = torch.randint(0, cfg.vocab_size, (n,), generator=g)
    return x, y


def b0_grads(cfg, params, x, y):
    m = ReferenceMLP(cfg, params)
    loss = F.cross_entropy(m(x), y)
    loss.backward()
    g = {"emb": m.emb.weight.grad}
    for k, lin in enumerate(m.layers):
        g[f"W{k}"] = lin.weight.grad.T
        g[f"b{k}"] = lin.bias.grad
    return loss.item(), g


def assert_close(a, b):
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=RTOL, atol=ATOL, msg=lambda m: f"{k}: {m}")


def test_cross_entropy_matches_torch():
    logits = torch.randn(16, 90) * 5
    y = torch.randint(0, 90, (16,))
    loss, d = ops.cross_entropy_backward(logits, y)
    ref = logits.clone().requires_grad_()
    F.cross_entropy(ref, y).backward()
    torch.testing.assert_close(loss, F.cross_entropy(logits, y))
    torch.testing.assert_close(d, ref.grad)


@pytest.mark.parametrize("name", ["test", "kucuk", "orta"])
def test_grads_match_b0(name):
    cfg = SMALL if name == "test" else MODELS[name]
    params = init_params(cfg, 42)
    x, y = batch(cfg)
    l0, g0 = b0_grads(cfg, params, x, y)
    l1, g1 = ManualMLP(cfg, params).grads(x, y)
    assert abs(l0 - l1) < ATOL
    assert_close(g0, g1)


def test_steps_match_b0():
    """Momentum ve lr değişimi dahil 30 adım sonra ağırlıklar aynı."""
    cfg = MODELS["kucuk"]
    params = init_params(cfg, 42)
    b0, b1 = B0Backend(cfg, params, 0.9), B1Backend(cfg, params, 0.9)
    for s in range(30):
        x, y = batch(cfg, 64, seed=s)
        lr = 0.03 if s < 15 else 0.003
        l0, l1 = b0.train_step(x, y, lr), b1.train_step(x, y, lr)
        assert abs(l0 - l1) < 1e-4, f"adım {s}: {l0} vs {l1}"
    assert_close(b0.params(), b1.params())


@pytest.mark.skipif(not HAS_DATA, reason="veri yok: uv run ddt-data")
def test_b1_run_close_to_b0(tmp_path):
    kw = dict(model="kucuk", steps=50, eval_every=25, eval_windows=256, out_dir=str(tmp_path))
    s0 = run(TrainConfig(method="b0", name="b0", **kw))
    s1 = run(TrainConfig(method="b1", name="b1", **kw))
    assert abs(s0["val_loss"] - s1["val_loss"]) < 1e-4
