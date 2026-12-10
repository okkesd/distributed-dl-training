"""Y2 gerçek HTTP üzerinden B0 doğruluk testi."""
import pytest
import torch

from ddt.master.y1 import LocalCluster
from ddt.master.y2 import Y2Backend
from ddt.model.config import MODELS
from ddt.model.params import init_params
from ddt.model.reference import B0Backend
from ddt.net.serialize import encode, decode
from test_b1 import assert_close, batch


def test_uint8_tokens():
    x = torch.arange(
        90, dtype=torch.uint8
    ).reshape(3, 30)

    body, headers = encode(x, "none")

    assert len(body) == x.numel()
    assert torch.equal(decode(body, headers), x)


@pytest.mark.parametrize("name,n,steps", [
    ("kucuk", 2, 6),
    ("orta", 3, 4),
    ("buyuk", 4, 3),
    ("xl", 3, 2),
])
def test_y2_matches_b0(name, n, steps):
    cfg = MODELS[name]
    p = init_params(cfg, 42)

    b0 = B0Backend(cfg, p, 0.9)

    cluster = LocalCluster(n)

    be = Y2Backend(
        cfg,
        p,
        0.9,
        cluster.workers,
        fetch=cluster.fetch,
        on_close=cluster.close,
    )

    try:
        for s in range(steps):
            x, y = batch(cfg, 64, seed=s)

            lr = 0.03 if s < steps // 2 else 0.003

            loss_b0 = b0.train_step(x, y, lr)
            loss_y2 = be.train_step(x, y, lr)

            assert abs(loss_b0 - loss_y2) < 1e-4

            for app in cluster.apps.values():
                part = app.state.part

                assert torch.equal(
                    part.p["emb"],
                    be.p["emb"],
                )

                assert "emb" not in part.opt.state()

        assert_close(b0.params(), be.params())

        x, y = batch(cfg, 16, seed=99)

        torch.testing.assert_close(
            b0.logits(x),
            be.logits(x),
            rtol=1e-4,
            atol=1e-5,
        )

        assert abs(
            b0.eval_loss(x, y) - be.eval_loss(x, y)
        ) < 1e-4

    finally:
        be.close()
