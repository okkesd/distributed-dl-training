"""Y1 worker kuyruğu — F6.1 (K-049, K-050).

/forward ve /backward mesajı `submit` ile kuyruğa koyar ve hemen 202 döner. Hesap thread'i
mesajları sırayla işler (hesap kilidi içinde), sonucu gönderme kuyruğuna koyar. Gönderme thread'i
çıktıyı sonraki düğüme (forward), gradyanı önceki düğüme (backward) gönderir. 202 gelmezse
yeniden dener, olmazsa ana düğüme `/alert` yapar.

Kuyruk 2×micro ile sınırlı: adım bariyeri yüzünden düğüm adım başı en fazla m forward +
m backward görür. Dolarsa bu hatadır (K-050).

Yerel güncelleme (K-054): adımın son backward'ı (`X-Micros` tane) hesaplanınca gradyan önce
gönderme kuyruğuna konur, sonra aynı hesap thread'inde SGD (`X-Lr`). /step turu yok. Sonraki
adımın forward'ı ancak ana düğüm tüm gradyanları aldıktan sonra gelir ve aynı thread'de
güncellemeden sonra işlenir: sonuç B0 ile aynı kalır. Yük raporu adım başı `history`'de,
ana düğüm GET /stats ile çeker.
"""
from collections import defaultdict
import queue
import threading
import time

import httpx
from ddt.net.client import HTTPClient
import torch

from ddt.net.serialize import encode

# S-010 kararına kadar geçici değerler
SEND_TIMEOUT_S = 30.0
SEND_RETRIES = 1


class Pipeline:
    def __init__(self, name: str, part, lock: threading.Lock, next_url: str, prev_url: str,
                 alert_url: str | None, maxsize: int):
        self.name = name
        self.part, self.lock = part, lock
        self.next_url, self.prev_url, self.alert_url = next_url, prev_url, alert_url
        self.inq: queue.Queue = queue.Queue(maxsize)
        self.outq: queue.Queue = queue.Queue()
        self._stat_lock = threading.Lock()
        self._reset_stats()
        self.history: list[dict] = []  # adım başı yük raporu (K-050, K-054)
        self._bwd_done: dict[int, int] = defaultdict(int)
        self.client = HTTPClient(timeout=SEND_TIMEOUT_S)
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=f, daemon=True, name=f"{name}-{f.__name__}")
                         for f in (self._compute_loop, self._send_loop)]
        for t in self._threads:
            t.start()

    # --- giriş ---------------------------------------------------------------

    def submit(self, kind: str, t: torch.Tensor, meta: dict[str, str]) -> int:
        """kind: fwd | bwd. Kuyruk doluysa queue.Full. Kuyruk uzunluğunu döndürür."""
        self.inq.put_nowait((kind, t, meta))
        n = self.inq.qsize()
        with self._stat_lock:
            self.max_queue = max(self.max_queue, n)
        return n

    # --- hesap -----------------------------------------------------------------

    def _compute_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter_ns()
            try:
                kind, t, meta = self.inq.get(timeout=0.1)
            except queue.Empty:
                with self._stat_lock:
                    self.idle_ns += time.perf_counter_ns() - t0
                continue
            t1 = time.perf_counter_ns()
            try:
                key = None if meta.get("X-Mode") == "eval" else (int(meta["X-Step"]), int(meta["X-Micro"]))
                with self.lock:
                    c0 = time.perf_counter_ns()
                    out = self.part.forward(t, key) if kind == "fwd" else self.part.backward(t, key)
                    c1 = time.perf_counter_ns()
                with self._stat_lock:
                    self.idle_ns += t1 - t0
                    self.compute_ns += c1 - c0
                    self.computes.append((kind, meta.get("X-Micro"), c0, c1))
                if out is not None:
                    self.outq.put((kind, out, meta))
                if kind == "bwd" and key is not None:
                    self._after_backward(key[0], meta)
            except Exception as e:  # noqa: BLE001 — her hata ana düğüme bildirilir
                self.alert(f"hesap hatası ({kind}): {e!r}", meta)
            finally:
                self.inq.task_done()

    def _after_backward(self, step: int, meta: dict) -> None:
        """Adımın son backward'ıysa yerel SGD güncellemesi ve adım raporu (K-054)."""
        self._bwd_done[step] += 1
        if self._bwd_done[step] < int(meta["X-Micros"]):
            return
        del self._bwd_done[step]
        with self.lock:
            u0 = time.perf_counter_ns()
            self.part.step(float(meta["X-Lr"]))
            u1 = time.perf_counter_ns()
        with self._stat_lock:
            self.history.append({"step": step, "compute_ns": self.compute_ns, "idle_ns": self.idle_ns,
                                 "max_queue": self.max_queue, "update_ns": u1 - u0})
            self.last_computes = self.computes
            self._reset_stats()

    def take_history(self) -> list[dict]:
        with self._stat_lock:
            h, self.history = self.history, []
        return h

    # --- gönderme ------------------------------------------------------------

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            try:
                kind, out, meta = self.outq.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                url = self.next_url if kind == "fwd" else self.prev_url
                body, h = encode(out)
                h.update({k: v for k, v in meta.items() if k in ("X-Run", "X-Step", "X-Micro", "X-Mode", "X-Lr", "X-Micros")})
                h["X-Kind"] = kind
                h["X-Node"] = self.name
                err = None
                for _ in range(SEND_RETRIES + 1):
                    try:
                        r = self.client.post(url, content=body, headers=h)
                        if r.status_code == 202:
                            err = None
                            break
                        err = f"{r.status_code} {r.text[:200]}"
                    except httpx.HTTPError as e:
                        err = repr(e)
                if err is not None:
                    self.alert(f"202 gelmedi: {url}: {err}", meta)
            finally:
                self.outq.task_done()

    def alert(self, reason: str, meta: dict | None = None) -> None:
        if not self.alert_url:
            return
        meta = meta or {}
        try:
            self.client.post(self.alert_url, json={
                "node": self.name, "reason": reason,
                "step": meta.get("X-Step"), "micro": meta.get("X-Micro")}, timeout=5.0)
        except httpx.HTTPError:
            pass  # ana düğüm de yoksa yapacak bir şey yok (F9.5)

    # --- adım sonu -------------------------------------------------------------

    def idle(self) -> bool:
        return self.inq.unfinished_tasks == 0 and self.outq.unfinished_tasks == 0

    def wait_idle(self, timeout: float) -> bool:
        """Son gönderimin task_done'u /step'ten biraz sonra gelebilir; kısa bekle."""
        end = time.monotonic() + timeout
        while not self.idle():
            if time.monotonic() > end:
                return False
            time.sleep(0.0005)
        return True

    def _reset_stats(self) -> None:
        self.compute_ns = 0
        self.idle_ns = 0
        self.max_queue = 0
        self.computes: list = []  # (kind, micro, başlangıç_ns, bitiş_ns); test ve analiz için

    def take_stats(self) -> dict:
        with self._stat_lock:
            s = {"compute_ns": self.compute_ns, "idle_ns": self.idle_ns, "max_queue": self.max_queue}
            self.last_computes = self.computes
            self._reset_stats()
        return s

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1)
        self.client.close()
