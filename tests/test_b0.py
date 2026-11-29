from pathlib import Path

import pytest
import torch

from ddt.model.config import MODELS
from ddt.model.params import init_params, max_abs_diff
from ddt.model.reference import ReferenceMLP
from ddt.train import TrainConfig, run

HAS_DATA = Path("data/cache/train.npy").exists()


def test_init_deterministic_and_roundtrip():
    cfg = MODELS["kucuk"]
    a, b = init_params(cfg, 42), init_params(cfg, 42)
    assert max_abs_diff(a, b) == 0.0
    assert max_abs_diff(a, init_params(cfg, 43)) > 0
    assert max_abs_diff(a, ReferenceMLP(cfg, a).export_params()) == 0.0


@pytest.mark.skipif(not HAS_DATA, reason="veri yok: uv run ddt-data")
def test_b0_run_deterministic(tmp_path):
    kw = dict(method="b0", model="kucuk", steps=20, eval_every=10, eval_windows=256, out_dir=str(tmp_path))
    s1, s2 = run(TrainConfig(name="a", **kw)), run(TrainConfig(name="b", **kw))
    assert s1["val_loss"] == s2["val_loss"]
    p1, p2 = torch.load(tmp_path / "a/final.pt"), torch.load(tmp_path / "b/final.pt")
    assert max_abs_diff(p1, p2) == 0.0
