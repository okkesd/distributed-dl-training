"""Otomatik kurtarma — F9.3 (worker kopması), F9.4 (yedek worker), F9.5 (ana düğüm restart).

Akış (train.run, `--recover N` ile açılır):
1. Eğitim adımı veya kurulum `Aborted` / `httpx.HTTPError` ile durur (F9.1, K-060: tek retry
   bağlantı hatasında, sonra hata). Y1'de health monitor ölü worker'ı fark ederse `ResultBox`'a
   alert düşer, adım 30 sn timeout'u beklemeden durur.
2. `WorkerPool.recover`: aktif worker'lar `/health` ile yoklanır. Ölüler, yedeklerden
   (`--spares` + `/register` ile katılan ve sağlıklı olanlar, K-034) sağlıklı ilkiyle değiştirilir.
   Yedek yoksa ölü worker'ın geri gelmesi `recover_wait` sn beklenir. Yeniden bölme yok (K-034).
3. Son checkpoint'ten (yoksa adım 0'dan) aynı plan ile yeniden kurulur (`/setup` + `/weights`,
   K-057), o adımdan devam edilir. Batch sırası checkpoint'teki RNG durumundan: sonuç B0 ile aynı.

Ana düğüm çökmesi (F9.5): `--resume auto` son checkpoint'i bulur (yoksa baştan). Worker tarafı
`worker/health.py` `start_master_watch`.
"""
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from ddt.master.results import Aborted

RECOVERABLE: tuple[type[BaseException], ...] = (Aborted, httpx.HTTPError)
PROBE_TIMEOUT_S = 1.0  # S-010 health timeout ile aynı
RECOVER_WAIT_S = 60.0  # yedek yoksa ölü worker'ın dönmesini bekleme süresi
POLL_S = 0.5


class NoSpareWorker(RuntimeError):
    """Ölü worker'ın yerine geçecek sağlıklı worker bulunamadı."""


def probe(url: str, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """Worker ayakta mı: `/health` (F1.6), yoksa `/ping`."""
    url = url.rstrip("/")
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as c:
            r = c.get(url + "/health")
            if r.status_code == 404:
                r = c.get(url + "/ping")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


def checkpoint_path(out_dir: str | Path, run_name: str) -> Path:
    """train.py'nin checkpoint yazdığı yer."""
    return Path(out_dir) / run_name / "checkpoint.pt"


def resolve_resume(resume: str | None, out_dir: str | Path, run_name: str) -> str | None:
    """`auto` → son checkpoint varsa yolu, yoksa None (baştan). Diğer değerler aynen."""
    if resume != "auto":
        return resume
    p = checkpoint_path(out_dir, run_name)
    return str(p) if p.exists() else None


def split_urls(s: str | None) -> list[str]:
    return [u.strip().rstrip("/") for u in (s or "").split(",") if u.strip()]


class WorkerPool:
    """Aktif worker listesi (sıra = plan'daki düğüm sırası) ve yedekler.

    Yedek kaynakları: sabit liste (`--spares`) ve verilirse kayıt defteri (`/register`, F1.7).
    Yerine geçen worker, ölünün sırasını alır: plan aynı kalır (K-034).
    """

    def __init__(self, active: list[str], spares: list[str] | None = None, registry=None,
                 probe_fn: Callable[[str], bool] = probe):
        self.active = [u.rstrip("/") for u in active]
        self.spares = [u.rstrip("/") for u in (spares or [])]
        self.registry = registry
        self.probe = probe_fn
        self.dead: set[str] = set()

    def candidates(self) -> list[str]:
        """Aktif olmayan yedekler, sırayla: önce sabit liste, sonra kayıt olanlar."""
        out = list(self.spares)
        if self.registry is not None:
            out += [w.url.rstrip("/") for w in self.registry.alive()]
        seen, res = set(self.active), []
        for u in out:
            if u not in seen:
                seen.add(u)
                res.append(u)
        return res

    def find_dead(self) -> list[int]:
        return [i for i, u in enumerate(self.active) if not self.probe(u)]

    def recover(self, wait_s: float = RECOVER_WAIT_S, poll_s: float = POLL_S,
                log=None) -> list[tuple[str, str]]:
        """Ölü aktif worker'ları değiştirir. Dönen: [(eski, yeni), ...]. Ölü yoksa [] (geçici
        hata: aynı worker'larla checkpoint'ten devam). `wait_s` içinde yer bulunamazsa
        NoSpareWorker."""
        end = time.monotonic() + wait_s
        swaps: list[tuple[str, str]] = []
        dead = self.find_dead()
        while dead:
            for i in list(dead):
                old = self.active[i]
                # ölünün kendisi geri geldiyse (restart) onu, yoksa sağlıklı ilk yedeği al
                pick = old if self.probe(old) else next(
                    (c for c in self.candidates() if c not in self.dead and self.probe(c)), None)
                if pick is None:
                    continue
                if pick != old:
                    self.dead.add(old)
                    if old in self.spares:
                        self.spares.remove(old)
                    if pick in self.spares:
                        self.spares.remove(pick)
                    self.active[i] = pick
                    swaps.append((old, pick))
                    if log is not None:
                        log.event("reassign", peer=pick, old=old, index=i + 1)
                    print(f"[kurtarma] düğüm {i + 1}: {old} → {pick}")
                else:
                    print(f"[kurtarma] düğüm {i + 1}: {old} geri geldi")
                dead.remove(i)
            if not dead:
                break
            if time.monotonic() >= end:
                raise NoSpareWorker(
                    "yerine geçecek sağlıklı worker yok: "
                    + ", ".join(self.active[i] for i in dead))
            time.sleep(poll_s)
        return swaps


def alert_on_dead(registry, box_getter: Callable[[], object], active: Callable[[], list[str]]):
    """Health monitor bir aktif worker'ı ölü sayarsa Y1 adımını beklemeden durdur (F9.3)."""

    def cb(w) -> None:
        if w.url.rstrip("/") in active():
            box = box_getter()
            if box is not None:
                box.alert({"node": w.name, "reason": "health: worker yanıt vermiyor",
                           "step": None, "micro": None})

    registry.on_dead.append(cb)
    return cb
