"""Ağsız simülasyon — F3.3. Bölünmüş parçalarla tek süreçte eğitim.

Ağ hatalarını hesap hatalarından ayırır: Y1/Y2'nin hesap tarafı B0 ile toleransta
aynı olmalı (K-046). Ağ çağrılarının yerinde doğrudan parça metotları çağrılır.
Ana düğüm mantığı (Y1 micro-batch akışı, Y2 toplama) F6/F7'de buradan alınır.

B0/B1 ile aynı arayüz: train_step, eval_loss, logits, params.
"""
import torch

from ddt.model import ops
from ddt.model.config import MLPConfig
from ddt.model.params import Params
from ddt.model.split import (NodeProfile, Y1Stage, Y2Shard, merge_y1, merge_y2, plan_y1, plan_y2,
                             split_y1, split_y2, tanh_after)


class Y1Sim:
    """Y1 zinciri, GPipe (K-009): tüm micro-batch'ler forward, sonra hepsi backward,
    gradyanlar birikir, adım sonunda her stage kendi parçasını günceller."""

    def __init__(self, cfg: MLPConfig, params: Params, momentum: float, nodes: int, micro: int = 4,
                 profiles: list[NodeProfile] | None = None):
        self.cfg, self.micro = cfg, micro
        self.plan = plan_y1(cfg, nodes, profiles)
        self.stages = [Y1Stage(cfg, self.plan, s, p, momentum)
                       for s, p in enumerate(split_y1(self.plan, params))]

    def forward(self, x: torch.Tensor, key=None) -> torch.Tensor:
        h = x
        for st in self.stages:
            h = st.forward(h, key)
        return h

    def backward(self, dlogits: torch.Tensor, key) -> None:
        d = dlogits
        for st in reversed(self.stages):
            d = st.backward(d, key)

    def grads(self, x: torch.Tensor, y: torch.Tensor) -> tuple[float, Params]:
        """Micro-batch'li forward/backward. Loss tüm batch'in ortalaması olacak şekilde
        her micro-batch'in gradyanı b_m / B ile ölçeklenir."""
        B = x.shape[0]
        xs, ys = x.chunk(self.micro), y.chunk(self.micro)
        loss = 0.0
        dls = []
        for m, (xm, ym) in enumerate(zip(xs, ys)):
            logits = self.forward(xm, key=m)
            lm, d = ops.cross_entropy_backward(logits, ym)
            w = xm.shape[0] / B
            loss += lm.item() * w
            dls.append(d.mul_(w))
        for m, d in enumerate(dls):
            self.backward(d, key=m)
        g: Params = {}
        for st in self.stages:
            g.update(st.g)
        return loss, g


class Y2Sim:
    """Y2. Ana düğüm embedding, tail Linear ve loss'u yapar; parça 0'ı da kendisi hesaplar (K-026).
    topology="star": ana düğüm Σ z_i + b_B ve tanh'ı yapar, sonucu yayar.
    topology="a2a": düğümler arası reduce-scatter + all-gather (split.py başı, S-022)."""

    def __init__(self, cfg: MLPConfig, params: Params, momentum: float, nodes: int,
                 topology: str = "star", profiles: list[NodeProfile] | None = None):
        self.cfg = cfg
        self.plan = plan_y2(cfg, nodes, topology, profiles)
        master, shards = split_y2(self.plan, params)
        self.p = master
        self.opt = ops.SGD(momentum)
        self.shards = [Y2Shard(self.plan, s, momentum) for s in shards]

    # --- çift sınırı: forward ---------------------------------------------

    def _pair_forward(self, j: int, h: torch.Tensor, key) -> torch.Tensor:
        zs = [s.forward(j, h, key) for s in self.shards]  # h herkese (broadcast/all-gather)
        if self.plan.topology == "star":
            b = self.plan.pairs[j][1]
            z = torch.stack(zs).sum(0) + self.p[f"b{b}"]
            return ops.tanh_forward(z) if self.plan.tanh_after_pair(j) else z
        # reduce-scatter: düğüm k herkesin k. dilimini alır; all-gather (son çiftte gather)
        ob = self.plan.out_bounds[j]
        owned = [s.reduce_own(j, [z[:, a:e] for z in zs], key) for s, (a, e) in zip(self.shards, ob)]
        return torch.cat(owned, dim=1)

    # --- çift sınırı: backward --------------------------------------------

    def _pair_backward(self, j: int, d, key, g: Params, from_master: bool) -> list[torch.Tensor]:
        """d: çift çıktısının gradyanı. from_master=True ise ana düğümdeki tam tensör,
        değilse sonraki çiftin düğüm başı kısmi dx_i listesi. Düğüm başı kısmi dx_i döner."""
        plan = self.plan
        if plan.topology == "star":
            dh = d if from_master else torch.stack(d).sum(0)
            b = plan.pairs[j][1]
            dz = ops.tanh_backward(self._h[j + 1], dh) if plan.tanh_after_pair(j) else dh
            g[f"b{b}"] = dz.sum(0)
        else:
            ob = plan.out_bounds[j]
            parts = ([[d[:, a:e]] for a, e in ob] if from_master  # ana düğüm dilimleri dağıtır
                     else [[dx[:, a:e] for dx in d] for a, e in ob])  # reduce-scatter
            dz = torch.cat([s.reduce_own_backward(j, pk, key)
                            for s, pk in zip(self.shards, parts)], dim=1)  # all-gather
        return [s.backward(j, dz, key) for s in self.shards]

    def forward(self, x: torch.Tensor, keep: bool = False):
        cfg, p = self.cfg, self.p
        key = 0 if keep else None
        h = ops.embedding_forward(p["emb"], x)
        hs = [h]  # her çiftin/tail'in girdisi, en sonda logits
        for j in range(len(self.plan.pairs)):
            h = self._pair_forward(j, h, key)
            hs.append(h)
        for k in self.plan.tail:
            z = ops.linear_forward(h, p[f"W{k}"], p[f"b{k}"])
            h = ops.tanh_forward(z) if tanh_after(cfg, k) else z
            hs.append(h)
        if keep:
            self._h = hs
        return (h, hs) if keep else h

    def grads(self, x: torch.Tensor, y: torch.Tensor) -> tuple[float, Params]:
        cfg, p, plan = self.cfg, self.p, self.plan
        logits, hs = self.forward(x, keep=True)
        loss, d = ops.cross_entropy_backward(logits, y)
        g: Params = {}
        np_ = len(plan.pairs)
        # tail (ana düğümde, ters sırada): d çıktının gradyanı
        for t, k in reversed(list(enumerate(plan.tail))):
            out = hs[np_ + t + 1]
            dz = ops.tanh_backward(out, d) if tanh_after(cfg, k) else d
            d, g[f"W{k}"], g[f"b{k}"] = ops.linear_backward(hs[np_ + t], p[f"W{k}"], dz)
        # çiftler: son çiftin gradyanı ana düğümden, diğerleri kısmi dx_i'lerden
        for j in reversed(range(np_)):
            d = self._pair_backward(j, d, 0, g, from_master=(j == np_ - 1))
        d = torch.stack(d).sum(0)  # ilk çiftin dx_i'leri ana düğümde toplanır (embedding için)
        g["emb"] = ops.embedding_backward(p["emb"].shape, x, d)
        self.g = g
        self._h = None
        return loss.item(), merge_y2(plan, g, [s.g for s in self.shards])


class SimBackend:
    """train.py arayüzü. method: y1sim | y2sim (topology: star | a2a)."""

    def __init__(self, method: str, cfg: MLPConfig, params: Params, momentum: float,
                 nodes: int, micro: int = 4, topology: str = "star",
                 profiles: list[NodeProfile] | None = None):
        self.name = method
        if method == "y1sim":
            self.sim = Y1Sim(cfg, params, momentum, nodes, micro, profiles)
        elif method == "y2sim":
            self.sim = Y2Sim(cfg, params, momentum, nodes, topology, profiles)
        else:
            raise ValueError(method)

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
        loss, _ = self.sim.grads(x, y)
        if isinstance(self.sim, Y1Sim):
            for st in self.sim.stages:
                st.step(lr)
        else:
            self.sim.opt.step(self.sim.p, self.sim.g, lr)
            for s in self.sim.shards:
                s.step(lr)
        return loss

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.sim.forward(x)

    @torch.no_grad()
    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return ops.cross_entropy(self.sim.forward(x), y).item()

    def params(self) -> Params:
        s = self.sim
        if isinstance(s, Y1Sim):
            return merge_y1([st.p for st in s.stages])
        return merge_y2(s.plan, s.p, [sh.p for sh in s.shards])
