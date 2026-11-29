import pytest
import torch.nn as nn

from ddt.model.config import MODELS

# memory/09-deney-plani.md tablosu: (yaklaşık parametre, linear sayısı)
EXPECTED = {"kucuk": (0.55e6, 2), "orta": (4.3e6, 4), "buyuk": (17e6, 5), "xl": (46e6, 5)}


@pytest.mark.parametrize("name", MODELS)
def test_params_match_plan(name):
    cfg = MODELS[name]
    approx, n_linear = EXPECTED[name]
    assert cfg.n_linear == n_linear
    assert abs(cfg.n_params - approx) / approx < 0.02


@pytest.mark.parametrize("name", MODELS)
def test_params_match_torch(name):
    # Sayım, aynı mimarideki torch modülleriyle birebir aynı olmalı
    cfg = MODELS[name]
    mods = [nn.Embedding(cfg.vocab_size, cfg.n_embd)] + [nn.Linear(i, o) for i, o in cfg.layer_dims]
    assert cfg.n_params == sum(p.numel() for m in mods for p in m.parameters())


def test_layer_chain():
    for cfg in MODELS.values():
        dims = cfg.layer_dims
        assert dims[0][0] == 2048 and dims[-1][1] == 90
        assert all(a[1] == b[0] for a, b in zip(dims, dims[1:]))
