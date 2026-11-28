"""MLP ailesi config'i — F2.1.

Bengio tarzı, karakter seviyesi: bağlam 64 karakter, embedding 32 -> girdi 2048.
Gizli katmanlarda tanh, her Linear'da bias. Çıkış = vocab (90).
Tablo: memory/09-deney-plani.md

Kullanım:
    from ddt.model.config import MODELS
    cfg = MODELS["orta"]
    uv run python -m ddt.model.config     # özet tablo
"""
from dataclasses import dataclass

BYTES_FP32 = 4


@dataclass(frozen=True)
class MLPConfig:
    name: str
    hidden: tuple[int, ...]  # gizli katman genişlikleri
    vocab_size: int = 90
    block_size: int = 64  # bağlam (karakter)
    n_embd: int = 32
    activation: str = "tanh"

    @property
    def in_dim(self) -> int:
        return self.block_size * self.n_embd

    @property
    def layer_dims(self) -> list[tuple[int, int]]:
        """Her Linear için (girdi, çıktı). Sıra: girdi -> gizli... -> vocab."""
        dims = [self.in_dim, *self.hidden, self.vocab_size]
        return list(zip(dims[:-1], dims[1:]))

    @property
    def n_linear(self) -> int:
        """Linear sayısı = Y1'de en fazla stage sayısı."""
        return len(self.layer_dims)

    @property
    def n_emb_params(self) -> int:
        return self.vocab_size * self.n_embd

    @property
    def n_params(self) -> int:
        return self.n_emb_params + sum(i * o + o for i, o in self.layer_dims)

    @property
    def weight_bytes(self) -> int:
        return self.n_params * BYTES_FP32

    def flops_per_sample(self) -> int:
        """Forward için örnek başına FLOP (çarpma+toplama = 2). Backward ≈ 2x forward."""
        return sum(2 * i * o for i, o in self.layer_dims)

    def activation_bytes(self, batch: int) -> list[int]:
        """Her Linear'ın girdisinin boyutu (bayt): Y1'de stage'ler arası aktarılan veri."""
        return [batch * i * BYTES_FP32 for i, _ in self.layer_dims]


MODELS: dict[str, MLPConfig] = {
    "kucuk": MLPConfig("kucuk", hidden=(256,)),
    "orta": MLPConfig("orta", hidden=(1024,) * 3),
    "buyuk": MLPConfig("buyuk", hidden=(2048,) * 4),
    "xl": MLPConfig("xl", hidden=(3584,) * 4),
}

REQUIRED = ("kucuk", "orta", "buyuk", "xl")  # K-044


def summary(batch: int = 256) -> str:
    rows = [f"{'model':<7}{'mimari':<26}{'linear':>7}{'parametre':>13}{'MB':>8}{'MFLOP/örnek':>13}"]
    for c in MODELS.values():
        arch = " → ".join(str(d) for d in [c.in_dim, *c.hidden, c.vocab_size])
        if len(arch) > 24:
            arch = f"{c.in_dim} → {c.hidden[0]} ×{len(c.hidden)} → {c.vocab_size}"
        rows.append(f"{c.name:<7}{arch:<26}{c.n_linear:>7}{c.n_params:>13,}"
                    f"{c.weight_bytes / 2**20:>8.1f}{c.flops_per_sample() / 1e6:>13.1f}")
    return "\n".join(rows)


if __name__ == "__main__":
    print(summary())
