"""Tensör serileştirme — F1.2.

Format (memory/08-mimari.md): gövde ham bayt (little-endian), metadata header'larda.
Sıkıştırma (F8.1, Ökkeş): X-Compression header'ı.
Paketli ağırlık formatı: K-059.
"""

import json
import math
import struct
import sys

import torch

_DTYPES = {"float32": torch.float32, "int64": torch.int64, "uint8": torch.uint8}
_NAMES = {v: k for k, v in _DTYPES.items()}
_SIZES = {"float32": 4, "int64": 8, "uint8": 1}

assert sys.byteorder == "little"

COMPRESSION = "none"  # K-052
EMB_COMPRESSION = "blosc2-zstd"


def encode(tensor: torch.Tensor, compression: str | None = None) -> tuple[bytes, dict[str, str]]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor bekleniyor")

    if tensor.dtype not in _NAMES:
        raise ValueError(f"desteklenmeyen dtype: {tensor.dtype}")

    t = tensor.detach().cpu().contiguous()
    headers = {
        "X-Shape": ",".join(map(str, t.shape)),
        "X-Dtype": _NAMES[t.dtype],
        "Content-Type": "application/octet-stream",
    }

    c = compression or COMPRESSION

    if c == "none":
        return t.numpy().tobytes(), headers

    from ddt.net.compress import METHODS, compress

    if c not in METHODS:
        raise ValueError(f"bilinmeyen sıkıştırma: {c}")

    if t.numel() == 0:
        return b"", headers

    headers["X-Compression"] = c
    return compress(t.numpy(), c, typesize=t.element_size()), headers


def decode(body: bytes, headers) -> torch.Tensor:
    h = {k.lower(): v for k, v in headers.items()}

    try:
        name = h["x-dtype"]
        shape_text = h["x-shape"]
    except KeyError as e:
        raise ValueError(f"eksik header: {e}") from e

    if name not in _DTYPES:
        raise ValueError(f"desteklenmeyen dtype: {name}")

    try:
        shape = tuple(int(s) for s in shape_text.split(",")) if shape_text else ()
    except (TypeError, ValueError) as e:
        raise ValueError("geçersiz shape") from e

    if any(d < 0 for d in shape):
        raise ValueError("negatif shape")

    c = h.get("x-compression", "none")

    if c != "none":
        from ddt.net.compress import METHODS, decompress

        if c not in METHODS:
            raise ValueError(f"bilinmeyen sıkıştırma: {c}")

        try:
            body = decompress(body)
        except Exception as e:
            raise ValueError("sıkıştırılmış gövde açılamadı") from e

    expected = math.prod(shape) * _SIZES[name]

    if len(body) != expected:
        raise ValueError(f"gövde boyutu: {len(body)}, beklenen: {expected}")

    if expected == 0:
        return torch.empty(shape, dtype=_DTYPES[name])

    return torch.frombuffer(
        bytearray(body), dtype=_DTYPES[name]
    ).reshape(shape)


def encode_params(params, opt_state=None) -> tuple[bytes, dict[str, str]]:
    manifest = []
    chunks = []
    offset = 0

    entries = list(params.items())

    if opt_state is not None:
        entries.extend((f"opt.{k}", v) for k, v in opt_state.items())

    names = set()

    for name, tensor in entries:
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("geçersiz veya tekrarlanan parametre adı")

        names.add(name)
        body, headers = encode(tensor, "none")

        manifest.append({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": headers["X-Dtype"],
            "offset": offset,
        })

        chunks.append(body)
        offset += len(body)

    metadata = json.dumps(
        manifest, separators=(",", ":")
    ).encode("utf-8")

    body = b"".join([
        struct.pack("<I", len(metadata)),
        metadata,
        *chunks,
    ])

    return body, {"Content-Type": "application/octet-stream"}


def decode_params(body: bytes, headers=None):
    if len(body) < 4:
        raise ValueError("eksik manifest uzunluğu")

    size = struct.unpack_from("<I", body)[0]

    if size > len(body) - 4:
        raise ValueError("eksik manifest")

    try:
        manifest = json.loads(body[4:4 + size])
    except (ValueError, UnicodeError) as e:
        raise ValueError("geçersiz manifest") from e

    if not isinstance(manifest, list):
        raise ValueError("manifest liste olmalı")

    payload = memoryview(body)[4 + size:]
    params = {}
    opt_state = {}
    names = set()
    cursor = 0

    for item in manifest:
        try:
            name = item["name"]
            shape = item["shape"]
            dtype = item["dtype"]
            offset = item["offset"]
        except (KeyError, TypeError) as e:
            raise ValueError("eksik manifest alanı") from e

        if not isinstance(name, str) or not name or name in names:
            raise ValueError("geçersiz veya tekrarlanan parametre adı")

        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise ValueError("geçersiz dtype")

        if not isinstance(shape, list) or any(
            type(d) is not int or d < 0 for d in shape
        ):
            raise ValueError("geçersiz shape")

        if type(offset) is not int or offset != cursor:
            raise ValueError("geçersiz offset")

        nbytes = math.prod(shape) * _SIZES[dtype]
        end = offset + nbytes

        if end > len(payload):
            raise ValueError("eksik tensör verisi")

        tensor = decode(
            payload[offset:end],
            {
                "X-Shape": ",".join(map(str, shape)),
                "X-Dtype": dtype,
            },
        )

        names.add(name)

        if name.startswith("opt."):
            if not name[4:]:
                raise ValueError("geçersiz momentum adı")
            opt_state[name[4:]] = tensor
        else:
            params[name] = tensor

        cursor = end

    if cursor != len(payload):
        raise ValueError("pakette fazla veri")

    return params, opt_state
