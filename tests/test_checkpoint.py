"""Y1 ve Y2 eğitimini yeni worker'larda checkpoint'ten sürdürür."""
from dataclasses import replace

import pytest
import torch

from ddt import train
from ddt.master import checkpoint
from ddt.model.params import init_params


@pytest.mark.parametrize("method", ["y1", "y2"])
def test_resume_matches_uninterrupted(tmp_path, monkeypatch, method):
    cfg = train.MODELS["kucuk"]
    tokens = torch.arange(2048, dtype=torch.long) % cfg.vocab_size
    monkeypatch.setattr(train.data, "load", lambda _: ([], tokens, tokens))
    monkeypatch.setattr(train, "get_init", lambda cfg, seed, _: init_params(cfg, seed))
    monkeypatch.setattr(train, "sample", lambda *args, **kwargs: "")

    intermediate = tmp_path / "intermediate.pt"
    save_checkpoint = checkpoint.save_checkpoint

    def save(path, backend, config, generator):
        result = save_checkpoint(path, backend, config, generator)
        if checkpoint.load_checkpoint(path)["step"] == 2:
            save_checkpoint(intermediate, backend, config, generator)
        return result

    monkeypatch.setattr(checkpoint, "save_checkpoint", save)
    config = train.TrainConfig(
        method=method, name="full", out_dir=str(tmp_path), steps=4,
        batch=8, eval_windows=8, threads=2, checkpoint_every=2, micro=2,
    )
    train.run(config)
    train.run(replace(config, name="resumed", resume=str(intermediate)))

    full = checkpoint.load_checkpoint(tmp_path / "full" / "checkpoint.pt")
    resumed = checkpoint.load_checkpoint(tmp_path / "resumed" / "checkpoint.pt")
    assert full["step"] == resumed["step"] == config.steps
    assert torch.equal(full["rng_state"], resumed["rng_state"])
    for key in ("params", "momentum"):
        assert full[key]
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
