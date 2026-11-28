"""B1 — elle yazılmış forward/backward ile monolit eğitim (F2.5). Hız referansı (K-005).

B0 ile aynı arayüz (train_step, eval_loss, logits, params). Ağ yok.
"""
import torch

from ddt.model import ops
from ddt.model.config import MLPConfig
from ddt.model.params import Params


class ManualMLP:
    def __init__(self, cfg: MLPConfig, params: Params):
        self.cfg = cfg
        self.p = {k: v.clone() for k, v in params.items()}
        self.n = cfg.n_linear

    def forward(self, x: torch.Tensor, keep: bool = False):
        """keep=True: backward için ara değerleri döndürür. hs[k] = k. Linear'ın girdisi."""
        p = self.p
        h = ops.embedding_forward(p["emb"], x)
        hs = [h]
        for k in range(self.n):
            z = ops.linear_forward(h, p[f"W{k}"], p[f"b{k}"])
            h = ops.tanh_forward(z) if k < self.n - 1 else z
            hs.append(h)
        return (h, hs) if keep else h

    def backward(self, x: torch.Tensor, hs: list[torch.Tensor], dlogits: torch.Tensor) -> Params:
        p, g = self.p, {}
        dz = dlogits
        for k in reversed(range(self.n)):
            dh, g[f"W{k}"], g[f"b{k}"] = ops.linear_backward(hs[k], p[f"W{k}"], dz)
            if k > 0:
                dz = ops.tanh_backward(hs[k], dh)
        g["emb"] = ops.embedding_backward(p["emb"].shape, x, dh)
        return g

    def grads(self, x: torch.Tensor, y: torch.Tensor):
        """(loss, gradyanlar). Doğruluk testi (F2.6) için ayrı."""
        logits, hs = self.forward(x, keep=True)
        loss, dlogits = ops.cross_entropy_backward(logits, y)
        return loss.item(), self.backward(x, hs, dlogits)


class B1Backend:
    name = "b1"

    def __init__(self, cfg: MLPConfig, params: Params, momentum: float):
        self.model = ManualMLP(cfg, params)
        self.opt = ops.SGD(momentum)

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
        loss, g = self.model.grads(x, y)
        self.opt.step(self.model.p, g, lr)
        return loss

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward(x)

    @torch.no_grad()
    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return ops.cross_entropy(self.model.forward(x), y).item()

    def params(self) -> Params:
        return {k: v.clone() for k, v in self.model.p.items()}
