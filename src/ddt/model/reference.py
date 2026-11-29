"""B0 — torch autograd ile monolit eğitim (F2.2). Doğruluk referansı (K-005)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ddt.model.config import MLPConfig
from ddt.model.params import Params


class ReferenceMLP(nn.Module):
    def __init__(self, cfg: MLPConfig, params: Params):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in cfg.layer_dims)
        self.load_params(params)

    @torch.no_grad()
    def load_params(self, p: Params) -> None:
        self.emb.weight.copy_(p["emb"])
        for k, lin in enumerate(self.layers):
            lin.weight.copy_(p[f"W{k}"].T)
            lin.bias.copy_(p[f"b{k}"])

    def export_params(self) -> Params:
        p = {"emb": self.emb.weight.detach().clone()}
        for k, lin in enumerate(self.layers):
            p[f"W{k}"] = lin.weight.detach().T.contiguous()
            p[f"b{k}"] = lin.bias.detach().clone()
        return p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x).view(x.shape[0], -1)
        last = len(self.layers) - 1
        for k, lin in enumerate(self.layers):
            h = lin(h)
            if k < last:
                h = torch.tanh(h)
        return h


class B0Backend:
    """Eğitim döngüsü arayüzü: train_step, eval_loss, logits, params.
    B1, Y1, Y2 aynı arayüzü uygular (ddt/train.py)."""

    name = "b0"

    def __init__(self, cfg: MLPConfig, params: Params, momentum: float):
        self.model = ReferenceMLP(cfg, params)
        # torch SGD: buf = momentum*buf + grad; p -= lr*buf  (dampening=0, nesterov=False)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.0, momentum=momentum)

    def train_step(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.model(x), y)
        loss.backward()
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @torch.no_grad()
    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return F.cross_entropy(self.model(x), y).item()

    def params(self) -> Params:
        return self.model.export_params()
