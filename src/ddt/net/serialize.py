"""Tensör serileştirme — F1.2.

GEÇİCİ TASLAK (Ökkeş, F5 için). F1.2 Rabia'da: içi geliştirilebilir (dtype kontrolü, hatalar,
birim test, kopyasız okuma), ama imza sabit kalır; F5 (worker/compute.py) bunları çağırır.

Format (memory/08-mimari.md): gövde ham bayt (little-endian), metadata header'larda.
"""
import sys

import torch

_DTYPES = {"float32": torch.float32, "int64": torch.int64}
_NAMES = {v: k for k, v in _DTYPES.items()}

assert sys.byteorder == "little"


def encode(tensor: torch.Tensor) -> tuple[bytes, dict[str, str]]:
    """Tensör → (gövde, header'lar)."""
    t = tensor.detach().contiguous()
    headers = {"X-Shape": ",".join(map(str, t.shape)), "X-Dtype": _NAMES[t.dtype]}
    return t.numpy().tobytes(), headers


def decode(body: bytes, headers) -> torch.Tensor:
    """(gövde, header'lar) → tensör. headers: dict veya HTTP header nesnesi."""
    dtype = _DTYPES[headers["X-Dtype"]]
    shape = tuple(int(s) for s in headers["X-Shape"].split(",") if s)
    # bytearray: frombuffer yazılabilir bellek ister; kopya, tensör gövdeden bağımsız olur
    return torch.frombuffer(bytearray(body), dtype=dtype).reshape(shape)
