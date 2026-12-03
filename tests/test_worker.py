"""F5 — worker hesap endpointleri. Ağsız: FastAPI TestClient, tek süreç.

Simülasyondaki (F3.3) worker parçaları HTTP üzerinden çağrılan vekillerle değiştirilir;
ana düğüm mantığı simülasyonda kalır. Sonuç B0 ile toleransta aynı olmalı (K-046, kural 6).
"""
import pytest
import torch
from fastapi.testclient import TestClient

from ddt.model.config import MODELS
from ddt.model.params import init_params
from ddt.model.reference import B0Backend
from ddt.model.sim import SimBackend
from ddt.net.serialize import decode, encode
from ddt.worker.app import create_app
from ddt.worker.part import export_part, load_part
from test_b1 import SMALL, assert_close, batch
from test_split import SMALL4


# --- Serileştirme (F1.2 taslağı) ------------------------------------------

@pytest.mark.parametrize("t", [torch.randn(4, 7), torch.randint(0, 90, (3, 8)), torch.randn(5),
                               torch.randn(6, 4).t()])
def test_serialize_roundtrip(t):
    body, h = encode(t)
    out = decode(body, h)
    assert out.dtype == t.dtype and out.shape == t.shape
    assert torch.equal(out, t)


# --- HTTP vekilleri ---------------------------------------------------------

class _Remote:
    def __init__(self, cfg, plan, method, index, part):
        self.app = create_app(f"w{index}")
        load_part(self.app, method, cfg, plan, index, part.p, 0.9)
        self.c = TestClient(self.app)
        self.step_no = 0

    def _post(self, path, t, key, pair=None):
        body, h = encode(t)
        if key is None:
            h["X-Mode"] = "eval"
        else:
            h["X-Step"] = str(self.step_no)
            h["X-Micro"] = str(key)
        if pair is not None:
            h["X-Pair"] = str(pair)
        r = self.c.post(path, content=body, headers=h)
        assert r.status_code in (200, 204), r.text
        assert int(r.headers["X-Compute-Ns"]) > 0
        return None if r.status_code == 204 else decode(r.content, r.headers)

    def step(self, lr):
        r = self.c.post("/step", json={"step": self.step_no, "lr": lr})
        assert r.status_code == 200, r.text
        self.step_no += 1

    # Test için doğrudan okunur; gerçek akışta GET /weights (F4.3)
    @property
    def p(self):
        return export_part(self.app)[0]

    @property
    def g(self):
        return self.app.state.part.g


class RemoteStage(_Remote):
    def forward(self, x, key=None):
        return self._post("/forward", x, key)

    def backward(self, d, key=None):
        return self._post("/backward", d, key)


class RemoteShard(_Remote):
    def forward(self, j, x, key=None):
        return self._post("/forward", x, key, j)

    def backward(self, j, d, key=None):
        return self._post("/backward", d, key, j)


def remote_backend(method, cfg, params, n):
    """Ana düğüm parçası yerelde, diğerleri HTTP worker'larda."""
    be = SimBackend(method, cfg, params, 0.9, n)
    s = be.sim
    if method == "y1sim":
        s.stages[1:] = [RemoteStage(cfg, s.plan, "y1", i, st) for i, st in enumerate(s.stages) if i]
    else:
        s.shards[1:] = [RemoteShard(cfg, s.plan, "y2", i, sh) for i, sh in enumerate(s.shards) if i]
    return be


# --- Doğruluk -----------------------------------------------------------------

@pytest.mark.parametrize("method,cfg,n", [
    ("y1sim", MODELS["kucuk"], 2),
    ("y1sim", SMALL4, 4),
    ("y1sim", MODELS["orta"], 3),
    ("y2sim", SMALL, 2),
    ("y2sim", MODELS["kucuk"], 3),
    ("y2sim", MODELS["orta"], 4),
], ids=lambda v: getattr(v, "name", v))
def test_http_steps_match_b0(method, cfg, n):
    params = init_params(cfg, 42)
    b0 = B0Backend(cfg, params, 0.9)
    be = remote_backend(method, cfg, params, n)
    for s in range(8):
        x, y = batch(cfg, 64, seed=s)
        lr = 0.03 if s < 4 else 0.003
        l0, l1 = b0.train_step(x, y, lr), be.train_step(x, y, lr)
        assert abs(l0 - l1) < 1e-4, f"adım {s}: {l0} vs {l1}"
    assert_close(b0.params(), be.params())
    x, y = batch(cfg, 16, seed=99)
    torch.testing.assert_close(b0.logits(x), be.logits(x), rtol=1e-4, atol=1e-5)


def test_momentum_exported():
    """F5.5: momentum parçayla birlikte dışarı alınır, yeni worker'a yüklenince aynı devam eder."""
    cfg = MODELS["kucuk"]
    be = remote_backend("y1sim", cfg, init_params(cfg, 42), 2)
    for s in range(3):
        be.train_step(*batch(cfg, 64, seed=s), 0.03)
    w = be.sim.stages[1]
    p, m = export_part(w.app)
    assert m.keys() == p.keys()
    w2 = create_app("yedek")
    load_part(w2, "y1", cfg, be.sim.plan, 1, p, 0.9, m)
    w.app = w2  # yedek worker devralır (F9.3)
    w.c = TestClient(w2)
    b0 = B0Backend(cfg, init_params(cfg, 42), 0.9)
    for s in range(5):
        x, y = batch(cfg, 64, seed=s)
        l0 = b0.train_step(x, y, 0.03)
        if s >= 3:
            assert abs(l0 - be.train_step(x, y, 0.03)) < 1e-4
    assert_close(b0.params(), be.params())


# --- Hata durumları --------------------------------------------------------

def test_no_part_409():
    c = TestClient(create_app("bos"))
    body, h = encode(torch.randn(2, 3))
    assert c.post("/forward", content=body, headers=h).status_code == 409
    assert c.post("/step", json={"step": 0, "lr": 0.1}).status_code == 409


def test_backward_without_forward_409():
    cfg = MODELS["kucuk"]
    be = remote_backend("y1sim", cfg, init_params(cfg, 42), 2)
    w = be.sim.stages[1]
    body, h = encode(torch.randn(4, cfg.vocab_size))
    h.update({"X-Step": "5", "X-Micro": "0"})
    assert w.c.post("/backward", content=body, headers=h).status_code == 409


# --- Sıkıştırma (F8.1) ---------------------------------------------------------

@pytest.mark.parametrize("method", ["blosc2-zstd", "blosc2-zstd3", "blosc2-zstd-bit", "blosc2-lz4"])
@pytest.mark.parametrize("t", [torch.tanh(torch.randn(64, 256)), torch.randint(0, 90, (8, 64)),
                               torch.zeros(1000)])
def test_compress_roundtrip(method, t):
    """Kayıpsız: açılan tensör birebir aynı."""
    body, h = encode(t, method)
    assert h["X-Compression"] == method
    assert torch.equal(decode(body, h), t)


def test_http_steps_match_b0_compressed(monkeypatch):
    import ddt.net.serialize as ser
    monkeypatch.setattr(ser, "COMPRESSION", "blosc2-zstd")
    test_http_steps_match_b0("y2sim", MODELS["kucuk"], 3)


def test_embedding_compresses_well():
    """K-052: embedding çıktısı tekrar eden satırlardan oluşur, çok iyi sıkışır."""
    from ddt.model import ops
    from ddt.net.serialize import EMB_COMPRESSION
    cfg = MODELS["kucuk"]
    x, _ = batch(cfg, 256)
    h = ops.embedding_forward(init_params(cfg, 42)["emb"], x)
    body, hd = encode(h, EMB_COMPRESSION)
    assert h.numel() * 4 / len(body) > 5
    assert torch.equal(decode(body, hd), h)
