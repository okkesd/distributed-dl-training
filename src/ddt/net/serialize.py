"""Tensör serileştirme — F1.2.

GEÇİCİ TASLAK (Ökkeş, F5 için). F1.2 Rabia'da: içi geliştirilebilir (dtype kontrolü, hatalar,
birim test, kopyasız okuma), ama imza sabit kalır; F5 (worker/compute.py) bunları çağırır.

Format (memory/08-mimari.md): gövde ham bayt (little-endian), metadata header'larda.
Sıkıştırma (F8.1, Ökkeş): `X-Compression` header'ı; varsayılan `COMPRESSION` (F8.3 kararı).
"""
import sys

import torch

_DTYPES = {"float32": torch.float32, "int64": torch.int64}
_NAMES = {v: k for k, v in _DTYPES.items()}

assert sys.byteorder == "little"

COMPRESSION = "none"  # K-052: varsayılan kapalı (aktivasyon/gradyan oranı ~1.18, kazandırmaz)
# K-052: embedding çıktısı (Y2 ilk çiftin yayın x'i) her zaman sıkıştırılır, oran ~12.9.
# Kullanım: encode(h_emb, EMB_COMPRESSION)
EMB_COMPRESSION = "blosc2-zstd"


def encode(tensor: torch.Tensor, compression: str | None = None) -> tuple[bytes, dict[str, str]]:
    """Tensör → (gövde, header'lar). compression: None → COMPRESSION, "none" veya compress.METHODS."""
    t = tensor.detach().contiguous()
    headers = {"X-Shape": ",".join(map(str, t.shape)), "X-Dtype": _NAMES[t.dtype]}
    c = compression or COMPRESSION
    if c == "none":
        return t.numpy().tobytes(), headers
    from ddt.net.compress import compress

    headers["X-Compression"] = c
    return compress(t.numpy(), c, typesize=t.element_size()), headers


def decode(body: bytes, headers) -> torch.Tensor:
    """(gövde, header'lar) → tensör. headers: dict veya HTTP header nesnesi."""
    dtype = _DTYPES[headers["X-Dtype"]]
    if headers.get("X-Compression", "none") != "none":
        from ddt.net.compress import decompress

        body = decompress(body)
    shape = tuple(int(s) for s in headers["X-Shape"].split(",") if s)
    # bytearray: frombuffer yazılabilir bellek ister; kopya, tensör gövdeden bağımsız olur
    return torch.frombuffer(bytearray(body), dtype=dtype).reshape(shape)
