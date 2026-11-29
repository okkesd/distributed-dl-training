"""Başlangıç ağırlıkları — tüm yöntemler aynı init'ten başlar (K-039).

Format (framework'ten bağımsız dict):
    "emb": (vocab, n_embd)
    "W{i}": (girdi, çıktı)   # x @ W şeklinde kullanılır (torch Linear'ın transpozu)
    "b{i}": (çıktı,)
"""
from pathlib import Path

import torch
import torch.nn as nn

from ddt.model.config import MLPConfig

Params = dict[str, torch.Tensor]


def init_params(cfg: MLPConfig, seed: int = 42) -> Params:
    """torch varsayılan init'i (Embedding: N(0,1), Linear: kaiming uniform), sabit seed ile."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        lins = [nn.Linear(i, o) for i, o in cfg.layer_dims]
    p = {"emb": emb.weight.detach().clone()}
    for k, lin in enumerate(lins):
        p[f"W{k}"] = lin.weight.detach().T.contiguous()
        p[f"b{k}"] = lin.bias.detach().clone()
    return p


def init_path(cfg: MLPConfig, seed: int, data_dir: Path | str = "data") -> Path:
    return Path(data_dir) / "init" / f"{cfg.name}_s{seed}.pt"


def get_init(cfg: MLPConfig, seed: int = 42, data_dir: Path | str = "data") -> Params:
    """Kayıtlı init varsa yükler, yoksa üretip kaydeder."""
    path = init_path(cfg, seed, data_dir)
    if path.exists():
        return torch.load(path)
    p = init_params(cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(p, path)
    return p


def max_abs_diff(a: Params, b: Params) -> float:
    return max((a[k] - b[k]).abs().max().item() for k in a)
