"""Elle forward/backward (F2.4, K-004). Autograd yok, sadece torch tensör işlemleri.

Her op saf fonksiyon: forward çıktıyı, backward gelen gradyandan girdi/ağırlık gradyanını üretir.
Y1 ve Y2 aynı fonksiyonları parça parça kullanır (Y2: W'nin kolon/satır dilimi ile).

Konvansiyon: Linear z = x @ W + b, W şekli (girdi, çıktı) — model/params.py.
"""
import torch


# --- Linear ---------------------------------------------------------------

def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    if b is None:
        return x @ W
    return torch.addmm(b, x, W)


def linear_backward(x: torch.Tensor, W: torch.Tensor, dz: torch.Tensor, need_dx: bool = True):
    """dz: (B, out) → (dx (B, in) | None, dW (in, out), db (out,))."""
    dW = x.t() @ dz
    db = dz.sum(0)
    dx = dz @ W.t() if need_dx else None
    return dx, dW, db


# --- tanh -----------------------------------------------------------------

def tanh_forward(z: torch.Tensor) -> torch.Tensor:
    return torch.tanh(z)


def tanh_backward(h: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    """h = tanh(z) çıktısı saklanır; dz = dh * (1 - h²)."""
    return dh * (1 - h * h)


# --- Embedding ------------------------------------------------------------

def embedding_forward(emb: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """x: (B, T) indeks → (B, T*E) düzleştirilmiş."""
    return emb[x].view(x.shape[0], -1)


def embedding_backward(emb_shape: torch.Size, x: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    """dh: (B, T*E) → dEmb (V, E). Aynı indeksin gradyanları toplanır."""
    V, E = emb_shape
    d = torch.zeros(V, E, dtype=dh.dtype)
    return d.index_add_(0, x.reshape(-1), dh.reshape(-1, E))


# --- Cross-entropy (softmax ile birlikte) ---------------------------------

def cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Ortalama loss (skaler tensör)."""
    lse = torch.logsumexp(logits, dim=1)
    return (lse - logits.gather(1, y.view(-1, 1)).squeeze(1)).mean()


def cross_entropy_backward(logits: torch.Tensor, y: torch.Tensor):
    """(loss, dlogits). dlogits = (softmax - onehot) / B."""
    B = logits.shape[0]
    lse = torch.logsumexp(logits, dim=1, keepdim=True)
    loss = (lse.squeeze(1) - logits.gather(1, y.view(-1, 1)).squeeze(1)).mean()
    d = torch.exp(logits - lse)
    d[torch.arange(B), y] -= 1.0
    d /= B
    return loss, d


# --- SGD + momentum -------------------------------------------------------

class SGD:
    """torch.optim.SGD ile aynı: buf = m*buf + g; p -= lr*buf (dampening=0, nesterov=False).
    İlk adımda buf = g (torch ile aynı; m*0 + g)."""

    def __init__(self, momentum: float):
        self.momentum = momentum
        self.buf: dict[str, torch.Tensor] = {}

    def step(self, params: dict[str, torch.Tensor], grads: dict[str, torch.Tensor], lr: float) -> None:
        m = self.momentum
        for k, g in grads.items():
            b = self.buf.get(k)
            if b is None:
                b = self.buf[k] = g.clone()
            else:
                b.mul_(m).add_(g)
            params[k].add_(b, alpha=-lr)

    def state(self) -> dict[str, torch.Tensor]:
        return self.buf

    def load_state(self, buf: dict[str, torch.Tensor]) -> None:
        self.buf = {k: v.clone() for k, v in buf.items()}
