import json
import struct

import pytest
import torch

from ddt.net.serialize import (
    encode,
    decode,
    encode_params,
    decode_params,
)


@pytest.mark.parametrize("tensor", [
    torch.randn(3, 4),
    torch.arange(12).reshape(3, 4),
    torch.randn(3, 4).t(),
    torch.tensor(2.5),
    torch.tensor(7),
    torch.empty(0, 4),
    torch.empty(2, 0, dtype=torch.int64),
    torch.randn(3, requires_grad=True),
])
def test_tensor_roundtrip(tensor):
    body, headers = encode(tensor)
    result = decode(body, headers)

    assert result.shape == tensor.shape
    assert result.dtype == tensor.dtype
    assert torch.equal(result, tensor)


def test_lowercase_headers():
    tensor = torch.randn(2, 3)
    body, headers = encode(tensor)
    headers = {k.lower(): v for k, v in headers.items()}

    assert torch.equal(decode(body, headers), tensor)


def test_unsupported_dtype():
    with pytest.raises(ValueError):
        encode(torch.ones(3, dtype=torch.float64))


@pytest.mark.parametrize("headers", [
    {},
    {"X-Dtype": "float64", "X-Shape": "2"},
    {"X-Dtype": "float32", "X-Shape": "-2"},
    {"X-Dtype": "float32", "X-Shape": "a"},
    {"X-Dtype": "float32", "X-Shape": "2,,3"},
    {"X-Dtype": "float32", "X-Shape": "2",
     "X-Compression": "unknown"},
])
def test_invalid_headers(headers):
    with pytest.raises(ValueError):
        decode(b"\x00" * 8, headers)


def test_invalid_body_size():
    body, headers = encode(torch.randn(2, 3))

    with pytest.raises(ValueError):
        decode(body[:-1], headers)

    with pytest.raises(ValueError):
        decode(body + b"\x00", headers)


def test_independent_buffer():
    tensor = torch.ones(4)
    body, headers = encode(tensor)
    result = decode(body, headers)
    result.zero_()

    assert torch.equal(decode(body, headers), tensor)


def test_params_roundtrip():
    params = {
        "W0": torch.randn(3, 4),
        "b0": torch.randn(4),
        "emb": torch.randn(90, 8),
    }

    opt = {k: torch.randn_like(v) for k, v in params.items()}

    body, headers = encode_params(params, opt)
    p, m = decode_params(body, headers)

    assert p.keys() == params.keys()
    assert m.keys() == opt.keys()

    for k in params:
        assert torch.equal(p[k], params[k])
        assert torch.equal(m[k], opt[k])


def test_params_without_momentum():
    params = {"W0": torch.randn(2, 3)}
    body, headers = encode_params(params)
    p, m = decode_params(body, headers)

    assert torch.equal(p["W0"], params["W0"])
    assert m == {}


def test_manifest_format():
    params = {"W0": torch.ones(2, 3)}
    opt = {"W0": torch.zeros(2, 3)}

    body, _ = encode_params(params, opt)

    size = struct.unpack_from("<I", body)[0]
    manifest = json.loads(body[4:4 + size])

    assert manifest == [
        {"name": "W0", "shape": [2, 3],
         "dtype": "float32", "offset": 0},
        {"name": "opt.W0", "shape": [2, 3],
         "dtype": "float32", "offset": 24},
    ]


def test_invalid_params_packet():
    body, _ = encode_params({"W0": torch.ones(2, 3)})

    for invalid in [b"", body[:3], body[:-1], body + b"x"]:
        with pytest.raises(ValueError):
            decode_params(invalid)


def test_invalid_manifest_offset():
    manifest = json.dumps([
        {"name": "W0", "shape": [1],
         "dtype": "float32", "offset": 1},
    ]).encode()

    body = struct.pack("<I", len(manifest)) + manifest + b"\x00" * 4

    with pytest.raises(ValueError):
        decode_params(body)
