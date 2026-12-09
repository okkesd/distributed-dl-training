"""Worker kaydı ve health check, ana düğüm tarafı — F1.5, F1.6, F1.7 (Selin). K-013.

- POST /register : worker açılışta kaydolur `{name, url, info}`. Aynı isimle tekrar gelirse
  kaydı güncellenir (yeniden katılma).
- GET /health    : worker'lar ana düğümü izler (F9.5).
- GET /workers   : kayıtlı worker listesi ve durumları (hata ayıklama).
- HealthMonitor  : arka plan thread'i, her `interval` sn'de tüm canlı worker'lara GET /health.
  Üst üste `max_fails` başarısızlıkta worker ölü sayılır, `on_dead` çağrılır (F9.3 bunu kullanır).
- collect_info   : run başında tüm worker'lardan GET /info, run loguna `info` olayı (F1.5).

Aralık, timeout ve deneme sayısı S-010 kesinleşene kadar parametre; varsayılanlar öneri.
"""
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel

from ddt.obs import NULL

# S-010 önerisi (kesinleşmedi): 2 sn aralık, 1 sn timeout, 3 kaçırma → ölü (~6-7 sn'de fark edilir)
HEALTH_INTERVAL_S = 2.0
HEALTH_TIMEOUT_S = 1.0
HEALTH_MAX_FAILS = 3

router = APIRouter()


@dataclass
class WorkerEntry:
    name: str
    url: str
    info: dict = field(default_factory=dict)
    alive: bool = True
    fails: int = 0  # üst üste başarısız health
    joined: int = 1  # kaç kez kaydoldu
    last_ok: float = field(default_factory=time.monotonic)
    last_health: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {"name": self.name, "url": self.url, "alive": self.alive, "fails": self.fails,
                "joined": self.joined, "since_ok_s": round(time.monotonic() - self.last_ok, 3),
                "health": self.last_health,
                "info": {k: self.info.get(k) for k in ("cpu", "cores", "ram_gib", "threads",
                                                       "os", "git")}}


class Registry:
    """Aktif worker listesi. Thread-safe: endpoint'ler, monitor ve eğitim döngüsü birlikte kullanır.
    Sıra kayıt sırasıdır (F9.4 yedek seçimi için)."""

    def __init__(self, log=NULL):
        self._lock = threading.Lock()
        self._workers: dict[str, WorkerEntry] = {}
        self.log = log
        self.on_join: list[Callable[[WorkerEntry, bool], None]] = []  # (kayıt, yeni_mi)
        self.on_dead: list[Callable[[WorkerEntry], None]] = []
        self._changed = threading.Condition(self._lock)

    def add(self, name: str, url: str, info: dict | None = None) -> tuple[WorkerEntry, bool]:
        url = url.rstrip("/")
        with self._lock:
            w = self._workers.get(name)
            new = w is None
            if new:
                w = WorkerEntry(name, url, info or {})
                self._workers[name] = w
            else:
                w.url, w.info = url, info or w.info
                w.alive, w.fails, w.last_ok = True, 0, time.monotonic()
                w.joined += 1
            self._changed.notify_all()
        self.log.event("join", peer=name, url=url, rejoin=not new)
        print(f"[kayıt] {'yeni' if new else 'yeniden'} worker: {name} {url}", flush=True)
        for cb in list(self.on_join):
            cb(w, new)
        return w, new

    def get(self, name: str) -> WorkerEntry | None:
        with self._lock:
            return self._workers.get(name)

    def all(self) -> list[WorkerEntry]:
        with self._lock:
            return list(self._workers.values())

    def alive(self) -> list[WorkerEntry]:
        with self._lock:
            return [w for w in self._workers.values() if w.alive]

    def urls(self) -> list[str]:
        """Canlı worker adresleri, kayıt sırasıyla (Y1Backend `workers` argümanı)."""
        return [w.url for w in self.alive()]

    def wait_for(self, n: int, timeout: float | None = None) -> list[WorkerEntry]:
        """En az n canlı worker kaydolana kadar bekler. Yetmezse TimeoutError."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while sum(w.alive for w in self._workers.values()) < n:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    have = sum(w.alive for w in self._workers.values())
                    raise TimeoutError(f"{n} worker bekleniyordu, {have} kayıtlı")
                self._changed.wait(left)
            return [w for w in self._workers.values() if w.alive]

    def mark_ok(self, name: str, health: dict) -> None:
        with self._lock:
            w = self._workers.get(name)
            if w is not None and w.alive:
                w.fails, w.last_ok, w.last_health = 0, time.monotonic(), health

    def mark_fail(self, name: str, reason: str, max_fails: int) -> bool:
        """Başarısız health'i sayar. Worker bu çağrıyla ölü sayıldıysa True."""
        with self._lock:
            w = self._workers.get(name)
            if w is None or not w.alive:
                return False
            w.fails += 1
            died = w.fails >= max_fails
            if died:
                w.alive = False
                self._changed.notify_all()
            fails = w.fails
        self.log.event("health_fail", peer=name, fails=fails, reason=reason, dead=died)
        if died:
            print(f"[health] worker ölü sayıldı: {name} ({fails} kez: {reason})", flush=True)
            for cb in list(self.on_dead):
                cb(w)
        return died


# --- endpointler ---------------------------------------------------------------

class RegisterIn(BaseModel):
    name: str
    url: str
    info: dict = {}


@router.post("/register")
def register(request: Request, req: RegisterIn) -> dict:
    reg: Registry = request.app.state.registry
    w, new = reg.add(req.name, req.url, req.info)
    return {"ok": True, "name": w.name, "new": new, "workers": len(reg.alive()),
            "health_interval_s": getattr(request.app.state, "health_interval", HEALTH_INTERVAL_S)}


@router.get("/health")
async def master_health(request: Request) -> dict:
    st = request.app.state
    if getattr(st, "boot", None) is None:  # her açılışta yeni: worker restart'ı anlar (F9.5)
        st.boot = uuid.uuid4().hex[:12]
    return {"status": "ok", "node": st.name, "role": "master", "boot": st.boot,
            "step": getattr(st, "last_step", None), "workers": len(st.registry.alive())}


@router.get("/workers")
def workers(request: Request) -> list[dict]:
    return [w.public() for w in request.app.state.registry.all()]


# --- periyodik health check (F1.6) -----------------------------------------------

class HealthMonitor:
    def __init__(self, registry: Registry, interval: float = HEALTH_INTERVAL_S,
                 timeout: float = HEALTH_TIMEOUT_S, max_fails: int = HEALTH_MAX_FAILS):
        self.registry, self.interval, self.timeout, self.max_fails = registry, interval, timeout, max_fails
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rounds = 0

    def check_once(self, client: httpx.Client) -> None:
        for w in self.registry.alive():
            try:
                r = client.get(f"{w.url}/health", timeout=self.timeout)
                r.raise_for_status()
                self.registry.mark_ok(w.name, r.json())
            except (httpx.HTTPError, ValueError) as e:
                self.registry.mark_fail(w.name, type(e).__name__, self.max_fails)
        self.rounds += 1

    def _run(self) -> None:
        with httpx.Client() as client:
            while not self._stop.is_set():
                t0 = time.monotonic()
                self.check_once(client)
                self._stop.wait(max(0.0, self.interval - (time.monotonic() - t0)))

    def start(self) -> "HealthMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True, name="health-monitor")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + self.timeout + 1)


def start_monitor(app: FastAPI, interval: float = HEALTH_INTERVAL_S,
                  timeout: float = HEALTH_TIMEOUT_S, max_fails: int = HEALTH_MAX_FAILS) -> HealthMonitor:
    app.state.health_interval = interval
    app.state.monitor = HealthMonitor(app.state.registry, interval, timeout, max_fails).start()
    return app.state.monitor


# --- run başı sistem bilgisi (F1.5) ------------------------------------------------

def collect_info(registry: Registry, log=NULL, timeout: float = 15.0) -> dict[str, dict]:
    """Tüm canlı worker'lardan GET /info; her biri run loguna `info` olayı olarak yazılır.
    Ulaşılamayan worker için kayıttaki bilgi kullanılır (`stale: true`)."""
    out = {}
    with httpx.Client(timeout=timeout) as client:
        for w in registry.alive():
            try:
                r = client.get(f"{w.url}/info")
                r.raise_for_status()
                info, stale = r.json(), False
                w.info = info
            except (httpx.HTTPError, ValueError):
                info, stale = w.info, True
            out[w.name] = info
            log.event("info", peer=w.name, info=info, stale=stale)
    return out
