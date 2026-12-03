"""Model bölme — F3.1 (Y1), F3.2 (Y2).

Ağdan bağımsız: bölme planı, ağırlıkları parçalara ayırma/birleştirme, parça hesabı.
Worker (F5) ve ağsız simülasyon (F3.3, model/sim.py) aynı sınıfları kullanır.

Y1: art arda Linear'lar stage'lere. Stage 0 ana düğümde, embedding de onda (K-026).
Y2: ardışık iki Linear bir çift (K-048). A kolon, B satır bölünür. Düğüm i, A çıktısının
    bounds[j][i] aralığını tutar. Düğüm 0 ana düğüm. Çiftlenemeyen son Linear ana düğümde.
    Toplama (Σ z_i) iki şekilde (S-022):
    - star: ana düğüm toplar, b_B + tanh uygular, sonucu herkese gönderir.
    - a2a:  düğümler arası reduce-scatter + all-gather. B çıktısı out_bounds[j] ile dilimlenir,
            düğüm k k. dilimin sahibidir: Σ z_i[k] + b_B[k], tanh → h[k] (b_B[k] onda durur).
            Sonra all-gather (son çiftte ana düğüme gather). Backward simetrik.

Özet tablo: uv run python -m ddt.model.split
"""
import itertools
from dataclasses import dataclass

import torch

from ddt.model import ops
from ddt.model.config import MODELS, MLPConfig
from ddt.model.params import Params

@dataclass(frozen=True)
class NodeProfile:
    """Düğüm profili (S-026, opsiyonel). Verilmezse tüm düğümler eşit varsayılır.
    gflops: etkin hesap hızı (ör. /setup'ta 4 thread matmul benchmark'ı).
    mb_s:   ağ hızı, MB/s (ör. F1.8 / iperf3). Link hızı = iki ucun yavaşı."""
    gflops: float = 100.0
    mb_s: float = 117.0  # 1G


# Y1 planında darboğazı en fazla bu oranda kötüleştiren bölmeler de aday sayılır;
# aralarından ana düğüm stage'i en hafif olan seçilir (ana düğüm ayrıca veri, embedding,
# loss ve koordinasyon yapar). Sonra değişebilir: ölçümden sonra gözden geçir.
Y1_TOLERANCE = 0.05


def layer_costs(cfg: MLPConfig) -> list[int]:
    """Linear başına göreli hesap maliyeti (girdi × çıktı ∝ FLOP)."""
    return [i * o for i, o in cfg.layer_dims]


def tanh_after(cfg: MLPConfig, k: int) -> bool:
    """k. Linear'ın çıktısına tanh uygulanır mı (son Linear hariç hepsi)."""
    return k < cfg.n_linear - 1


# =====================================================================
# Y1 — katman bazlı
# =====================================================================

@dataclass(frozen=True)
class Y1Plan:
    model: str
    stages: tuple[tuple[int, int], ...]  # stage s: Linear [k0, k1). Stage 0 = ana düğüm
    order: tuple[int, ...] = ()  # order[s]: stage s'i alan düğüm (profil indeksi). Boş: sırayla

    @property
    def n(self) -> int:
        return len(self.stages)

    def node(self, s: int) -> int:
        return self.order[s] if self.order else s


def plan_y1(cfg: MLPConfig, n: int, nodes: list[NodeProfile] | None = None,
            batch: int = 256) -> Y1Plan:
    """Linear'ları n art arda gruba böler. Tüm bölmeler denenir (en fazla 5 Linear).

    Profilsiz: maliyet = stage FLOP payı. Profilli (S-026): her worker sıralaması da denenir
    (stage 0 hep ana düğüm = nodes[0], K-026); maliyet = stage hesap süresi (FLOP / gflops)
    ve stage'ler arası link süreleri (aktivasyon / iki ucun yavaş linki), ileri + geri.
    Seçim: darboğaz en aza ± Y1_TOLERANCE; adaylar arasında ana düğüm stage'i en hafif olan;
    o da eşitse maliyetler daha dengeli olan.
    """
    L = cfg.n_linear
    if not 1 <= n <= L:
        raise ValueError(f"{cfg.name}: Y1 için düğüm sayısı 1..{L} olmalı, {n} verildi")
    if nodes is not None and len(nodes) != n:
        raise ValueError(f"{n} düğüm için {len(nodes)} profil verildi")
    costs = layer_costs(cfg)
    orders = ([(0, *p) for p in itertools.permutations(range(1, n))] if nodes else [()])
    cands = []
    for order in orders:
        for cuts in itertools.combinations(range(1, L), n - 1):
            stages = tuple(itertools.pairwise((0, *cuts, L)))
            if nodes is None:
                sc = [sum(costs[a:b]) for a, b in stages]
                times = sc
            else:
                sc = [6 * batch * sum(costs[a:b]) / (nodes[order[s]].gflops * 1e9)
                      for s, (a, b) in enumerate(stages)]
                links = []
                for s, (_, b) in enumerate(stages):
                    u, v = nodes[order[s]], nodes[order[(s + 1) % n]]
                    if n > 1:
                        width = cfg.layer_dims[b - 1][1]
                        links.append(2 * batch * width * 4 / (min(u.mb_s, v.mb_s) * 1e6))
                times = sc + links
            cands.append((max(times), sc[0], sorted(times, reverse=True), stages, order))
    best = min(c[0] for c in cands)
    ok = [c for c in cands if c[0] <= best * (1 + Y1_TOLERANCE)]
    *_, stages, order = min(ok, key=lambda c: (c[1], c[2]))
    return Y1Plan(cfg.name, stages, order)


def y1_stage_params(plan: Y1Plan, params: Params, s: int) -> Params:
    k0, k1 = plan.stages[s]
    p = {"emb": params["emb"]} if s == 0 else {}
    for k in range(k0, k1):
        p[f"W{k}"], p[f"b{k}"] = params[f"W{k}"], params[f"b{k}"]
    return {k: v.clone() for k, v in p.items()}


def split_y1(plan: Y1Plan, params: Params) -> list[Params]:
    return [y1_stage_params(plan, params, s) for s in range(plan.n)]


def merge_y1(parts: list[Params]) -> Params:
    out: Params = {}
    for p in parts:
        out.update({k: v.clone() for k, v in p.items()})
    return out


class Y1Stage:
    """Bir Y1 stage'i. İlk stage embedding'i de hesaplar (girdi: token indeksleri),
    son stage logits üretir. Aktivasyonlar `key` (ör. (step, micro)) ile saklanır,
    gradyanlar `step()`'e kadar birikir (GPipe, K-009)."""

    def __init__(self, cfg: MLPConfig, plan: Y1Plan, s: int, params: Params, momentum: float):
        self.cfg = cfg
        self.k0, self.k1 = plan.stages[s]
        self.first = s == 0
        self.p = {k: v.clone() for k, v in params.items()}
        self.opt = ops.SGD(momentum)
        self.cache: dict = {}
        self.g: Params = {}

    def forward(self, x: torch.Tensor, key=None) -> torch.Tensor:
        """key verilirse backward için ara değerler saklanır."""
        p = self.p
        h = ops.embedding_forward(p["emb"], x) if self.first else x
        hs = [h]
        for k in range(self.k0, self.k1):
            z = ops.linear_forward(h, p[f"W{k}"], p[f"b{k}"])
            h = ops.tanh_forward(z) if tanh_after(self.cfg, k) else z
            hs.append(h)
        if key is not None:
            self.cache[key] = (x, hs)
        return h

    def backward(self, dout: torch.Tensor, key=None) -> torch.Tensor | None:
        """dout: stage çıktısının gradyanı. Girdinin gradyanını döndürür (ilk stage: None)."""
        x, hs = self.cache.pop(key)
        p = self.p
        last = self.k1 - 1
        dz = ops.tanh_backward(hs[-1], dout) if tanh_after(self.cfg, last) else dout
        for k in reversed(range(self.k0, self.k1)):
            dh, dW, db = ops.linear_backward(hs[k - self.k0], p[f"W{k}"], dz)
            self._acc(f"W{k}", dW)
            self._acc(f"b{k}", db)
            if k > self.k0:
                dz = ops.tanh_backward(hs[k - self.k0], dh)
        if self.first:
            self._acc("emb", ops.embedding_backward(p["emb"].shape, x, dh))
            return None
        return dh

    def _acc(self, k: str, g: torch.Tensor) -> None:
        if k in self.g:
            self.g[k].add_(g)
        else:
            self.g[k] = g

    def step(self, lr: float) -> None:
        self.opt.step(self.p, self.g, lr)
        self.g = {}
        self.cache.clear()


# =====================================================================
# Y2 — katman içi
# =====================================================================

def even_split(size: int, n: int) -> tuple[tuple[int, int], ...]:
    """[0, size) aralığını n parçaya böler; kalan ilk parçalara 1'er eklenir (256/3 → 86, 85, 85)."""
    return weighted_split(size, [1.0] * n)


def weighted_split(size: int, weights: list[float]) -> tuple[tuple[int, int], ...]:
    """[0, size) aralığını ağırlıklarla orantılı böler (en büyük kalan yöntemi).
    Eşit ağırlıkta even_split ile aynı. Her parça en az 1."""
    tot = sum(weights)
    raw = [size * w / tot for w in weights]
    sizes = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: sizes[i] - raw[i])[:size - sum(sizes)]:
        sizes[i] += 1
    if min(sizes) < 1:
        raise ValueError(f"{size} boyutu {weights} ağırlıklarıyla bölünemez (boş parça)")
    bounds, s = [], 0
    for z in sizes:
        bounds.append((s, s + z))
        s += z
    return tuple(bounds)


TOPOLOGIES = ("star", "a2a")


@dataclass(frozen=True)
class Y2Plan:
    model: str
    n: int
    n_linear: int
    pairs: tuple[tuple[int, int], ...]  # (A, B) Linear indeksleri
    tail: tuple[int, ...]  # çiftlenemeyen, ana düğümde tek başına hesaplanan Linear'lar
    bounds: tuple[tuple[tuple[int, int], ...], ...]  # bounds[j][i]: çift j, düğüm i'nin A çıktı aralığı
    topology: str = "star"
    out_bounds: tuple[tuple[tuple[int, int], ...], ...] = ()  # a2a: out_bounds[j][k], düğüm k'nın B çıktı dilimi

    def tanh_after_pair(self, j: int) -> bool:
        return self.pairs[j][1] < self.n_linear - 1


def plan_y2(cfg: MLPConfig, n: int, topology: str = "star",
            nodes: list[NodeProfile] | None = None) -> Y2Plan:
    """Profilli (S-026): A parçaları düğüm gflops'u ile orantılı. Ağ hızı parça boyutunu
    değiştirmez (her düğüm girdinin tamamını alır). a2a dilimleri (out_bounds) eşit kalır."""
    if nodes is not None and len(nodes) != n:
        raise ValueError(f"{n} düğüm için {len(nodes)} profil verildi")
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology {TOPOLOGIES} olmalı, {topology} verildi")
    L = cfg.n_linear
    pairs = tuple((k, k + 1) for k in range(0, L - 1, 2))
    tail = (L - 1,) if L % 2 else ()
    bounds, out_bounds = [], []
    for a, b in pairs:
        h, o = cfg.layer_dims[a][1], cfg.layer_dims[b][1]
        lim = min(h, o) if topology == "a2a" else h
        if not 1 <= n <= lim:
            raise ValueError(f"{cfg.name}: Y2 için düğüm sayısı 1..{lim} olmalı, {n} verildi")
        bounds.append(weighted_split(h, [p.gflops for p in nodes]) if nodes else even_split(h, n))
        out_bounds.append(even_split(o, n))
    return Y2Plan(cfg.name, n, L, pairs, tail, tuple(bounds), topology,
                  tuple(out_bounds) if topology == "a2a" else ())


def y2_master_keys(plan: Y2Plan) -> list[str]:
    """Bölünmeyen, sadece ana düğümde duran ağırlıklar: embedding, tail; star'da B bias'ları."""
    keys = ["emb"]
    if plan.topology == "star":
        keys += [f"b{b}" for _, b in plan.pairs]
    for k in plan.tail:
        keys += [f"W{k}", f"b{k}"]
    return keys


def y2_shard_params(plan: Y2Plan, params: Params, i: int) -> Params:
    p = {}
    for (a, b), bd in zip(plan.pairs, plan.bounds):
        s, e = bd[i]
        p[f"W{a}"] = params[f"W{a}"][:, s:e]
        p[f"b{a}"] = params[f"b{a}"][s:e]
        p[f"W{b}"] = params[f"W{b}"][s:e, :]
    for (_, b), ob in zip(plan.pairs, plan.out_bounds):  # a2a: sahip olunan b_B dilimi
        s, e = ob[i]
        p[f"b{b}"] = params[f"b{b}"][s:e]
    return {k: v.clone().contiguous() for k, v in p.items()}


def split_y2(plan: Y2Plan, params: Params) -> tuple[Params, list[Params]]:
    """(ana düğümün bölünmeyen ağırlıkları, düğüm başına parça). Parça 0 da ana düğümde."""
    master = {k: params[k].clone() for k in y2_master_keys(plan)}
    return master, [y2_shard_params(plan, params, i) for i in range(plan.n)]


def merge_y2(plan: Y2Plan, master: Params, shards: list[Params]) -> Params:
    out = {k: v.clone() for k, v in master.items()}
    for a, b in plan.pairs:
        out[f"W{a}"] = torch.cat([s[f"W{a}"] for s in shards], dim=1)
        out[f"b{a}"] = torch.cat([s[f"b{a}"] for s in shards], dim=0)
        out[f"W{b}"] = torch.cat([s[f"W{b}"] for s in shards], dim=0)
        if plan.topology == "a2a":
            out[f"b{b}"] = torch.cat([s[f"b{b}"] for s in shards], dim=0)
    return out


class Y2Shard:
    """Bir düğümün Y2 parçası. Çift j için: h_i = tanh(x·W_A,i + b_A,i), z_i = h_i·W_B,i.
    Ana düğüm z = Σ z_i + b_B toplamını yapar. Backward: dz → dx_i (ana düğüm Σ dx_i)."""

    def __init__(self, plan: Y2Plan, params: Params, momentum: float):
        self.plan = plan
        self.p = {k: v.clone() for k, v in params.items()}
        self.opt = ops.SGD(momentum)
        self.cache: dict = {}
        self.g: Params = {}

    def forward(self, j: int, x: torch.Tensor, key=None) -> torch.Tensor:
        a, b = self.plan.pairs[j]
        h = ops.tanh_forward(ops.linear_forward(x, self.p[f"W{a}"], self.p[f"b{a}"]))
        if key is not None:
            self.cache[(j, key)] = (x, h)
        return ops.linear_forward(h, self.p[f"W{b}"], None)

    def backward(self, j: int, dz: torch.Tensor, key=None) -> torch.Tensor:
        a, b = self.plan.pairs[j]
        x, h = self.cache.pop((j, key))
        self._acc(f"W{b}", h.t() @ dz)
        dh = dz @ self.p[f"W{b}"].t()
        dx, dWa, dba = ops.linear_backward(x, self.p[f"W{a}"], ops.tanh_backward(h, dh))
        self._acc(f"W{a}", dWa)
        self._acc(f"b{a}", dba)
        return dx

    # --- a2a: sahip olunan dilim (out_bounds[j][i]) -----------------------

    def reduce_own(self, j: int, parts: list[torch.Tensor], key=None) -> torch.Tensor:
        """Reduce-scatter sonrası: parts = her düğümün z_i'sinin bu düğüme düşen dilimi.
        Σ + b_B[k], son Linear değilse tanh. Sonuç all-gather ile herkese (son çiftte ana düğüme)."""
        b = self.plan.pairs[j][1]
        z = torch.stack(parts).sum(0) + self.p[f"b{b}"]
        out = ops.tanh_forward(z) if self.plan.tanh_after_pair(j) else z
        if key is not None:
            self.cache[("own", j, key)] = out
        return out

    def reduce_own_backward(self, j: int, parts: list[torch.Tensor], key=None) -> torch.Tensor:
        """parts = çift çıktısı gradyanının bu düğüme düşen dilimleri (ara sınırda her düğümün
        dx_i dilimi, son çiftte ana düğümden gelen tek dilim). dz[k] döner, all-gather ile herkese."""
        b = self.plan.pairs[j][1]
        out = self.cache.pop(("own", j, key))
        dh = torch.stack(parts).sum(0)
        dz = ops.tanh_backward(out, dh) if self.plan.tanh_after_pair(j) else dh
        self._acc(f"b{b}", dz.sum(0))
        return dz

    def _acc(self, k: str, g: torch.Tensor) -> None:
        if k in self.g:
            self.g[k].add_(g)
        else:
            self.g[k] = g

    def step(self, lr: float) -> None:
        self.opt.step(self.p, self.g, lr)
        self.g = {}
        self.cache.clear()


# =====================================================================

def summary(nodes=(2, 3, 4)) -> str:
    rows = []
    for cfg in MODELS.values():
        costs = layer_costs(cfg)
        total = sum(costs)
        pct = " ".join(f"L{k + 1}:{c / total:.0%}" for k, c in enumerate(costs))
        rows.append(f"{cfg.name}  ({pct})")
        for n in nodes:
            if n <= cfg.n_linear:
                pl = plan_y1(cfg, n)
                st = [f"L{a + 1}" if b - a == 1 else f"L{a + 1}-L{b}" for a, b in pl.stages]
                sc = [sum(costs[a:b]) / total for a, b in pl.stages]
                y1 = " | ".join(f"{s} {c:.0%}" for s, c in zip(st, sc)) + f"   darboğaz {max(sc):.0%}"
            else:
                y1 = "—"
            p2 = plan_y2(cfg, n)
            sizes = "/".join(str(e - s) for s, e in p2.bounds[0])
            y2 = f"çift {len(p2.pairs)}, tail {'L' + str(p2.tail[0] + 1) if p2.tail else '—'}, parça {sizes}"
            rows.append(f"  N={n}  Y1: {y1}\n        Y2: {y2}")
    return "\n".join(rows)


if __name__ == "__main__":
    print(summary())
