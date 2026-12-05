"""Ölçüm ve log — F2.3 (Selin).

JSONL logger + perf_counter_ns zamanlayıcı. Şema: memory/08-mimari.md "Log şeması".

Her düğüm kendi dosyasına yazar: `logs/<run>/<node>.jsonl`, satır başı bir olay:

    {"run": "y1-orta-3n-r1", "node": "rabia", "role": "worker", "step": 1250, "micro": 3,
     "event": "fwd_compute", "dur_ns": 1834000, "bytes": 0, "peer": null, "t_ns": 52318000}

- `t_ns`: logger açıldığından beri geçen süre (perf_counter_ns). Sadece aynı düğümün olaylarını
  sıralamak içindir; makineler arası karşılaştırılmaz (K-011).
- Ek alanlar serbest (ör. `loss` olayında `value`).
- Thread-safe: worker'ın hesap ve gönderme thread'leri aynı logger'a yazabilir.

Kullanım:
    log = Logger("y1-orta-3n-r1", "rabia", "worker")
    with log.timer("fwd_compute", step=s, micro=m):
        out = part.forward(x)
    log.event("send", step=s, micro=m, dur_ns=dt, bytes=len(body), peer="cagatay")
    log.close()

Log istenmiyorsa `NULL` (hiçbir şey yazmaz) kullanılır; kodda `if log:` kontrolü gerekmez.
"""
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# 08 "Log şeması" tablosu. Yeni olay gerekiyorsa buraya ve 08'e eklenir.
EVENTS = frozenset({
    # hesap
    "fwd_compute", "bwd_compute", "update",
    # dönüşüm
    "serialize", "deserialize", "compress", "decompress",
    # iletişim
    "send", "wait",
    # ana düğüm
    "loss", "val_loss", "checkpoint", "info", "net",
    # resilience
    "health_fail", "timeout", "retry", "reassign", "join", "master_lost",
})

FIELDS = ("run", "node", "role", "step", "micro", "event", "dur_ns", "bytes", "peer", "t_ns")


class Logger:
    def __init__(self, run: str, node: str, role: str, log_dir: str | Path = "logs"):
        if role not in ("master", "worker"):
            raise ValueError(f"bilinmeyen rol: {role}")
        self.run, self.node, self.role = run, node, role
        self.path = Path(log_dir) / run / f"{node}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Satır tamponlu: süreç çökerse (F9) yazılan olaylar dosyada kalır.
        self._f = open(self.path, "a", buffering=1, encoding="utf-8")
        self._lock = threading.Lock()
        self._t0 = time.perf_counter_ns()

    def __bool__(self) -> bool:
        return True

    def event(self, event: str, *, step: int | None = None, micro: int | None = None,
              dur_ns: int = 0, bytes: int = 0, peer: str | None = None, **extra) -> None:
        if event not in EVENTS:
            raise ValueError(f"bilinmeyen olay: {event} (08 log şeması)")
        rec = {"run": self.run, "node": self.node, "role": self.role, "step": step,
               "micro": micro, "event": event, "dur_ns": int(dur_ns), "bytes": int(bytes),
               "peer": peer, "t_ns": time.perf_counter_ns() - self._t0}
        for k in extra:
            if k in rec:
                raise ValueError(f"ek alan şema alanını ezemez: {k}")
        rec.update(extra)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            if not self._f.closed:
                self._f.write(line)

    @contextmanager
    def timer(self, event: str, **fields) -> Iterator[dict]:
        """Bloğun süresini ölçüp olay yazar. Blok içinde `bytes`, `peer` vb. sonradan eklenebilir:

            with log.timer("send", step=s) as f:
                r = client.post(...)
                f["bytes"] = len(body)
        """
        t0 = time.perf_counter_ns()
        try:
            yield fields
        finally:
            self.event(event, dur_ns=time.perf_counter_ns() - t0, **fields)

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.close()

    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _NullLogger:
    """Hiçbir şey yazmaz. Logger ile aynı arayüz; `bool(NULL)` False."""

    run = node = role = None
    path = None

    def __bool__(self) -> bool:
        return False

    def event(self, event: str, **fields) -> None:
        pass

    @contextmanager
    def timer(self, event: str, **fields) -> Iterator[dict]:
        yield fields

    def close(self) -> None:
        pass

    def __enter__(self) -> "_NullLogger":
        return self

    def __exit__(self, *exc) -> None:
        pass


NULL = _NullLogger()


def read_jsonl(path: str | Path) -> list[dict]:
    """Bir düğüm log dosyasını okur. Yarım kalmış son satır (çökme) atlanır."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def read_run(run_dir: str | Path) -> list[dict]:
    """`logs/<run>/` altındaki tüm düğüm dosyalarını birleştirir (F10.5 analiz bunu kullanır).
    Sıra: düğüm adı, sonra düğüm içi `t_ns`."""
    recs = []
    for p in sorted(Path(run_dir).glob("*.jsonl")):
        recs.extend(sorted(read_jsonl(p), key=lambda r: r.get("t_ns", 0)))
    return recs
