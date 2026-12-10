"""Worker `/health`, `/info` ve ana düğüme kayıt — F1.5, F1.6, F1.7 (Selin).

- GET /health : canlılık. `{status, node, role, step, part, busy, queue}`. Hızlı ve kilitsiz:
  hesap sürerken de yanıt verir (async, event loop'ta; hesap thread havuzunda, K-028).
- GET /info   : sistem bilgisi (CPU, çekirdek, RAM, thread, OS, Python/torch, IP, git commit).
  İlk çağrıda hesaplanır, sonra önbellekten döner.
- Kayıt (K-013): worker açılışta ana düğüme `POST /register` yapar. Ana düğüm henüz açık değilse
  arka plan thread'i belirli aralıkla tekrar dener.
- Ana düğüm takibi (F9.5, K-014): kayıttan sonra aynı thread ana düğümün `/health`'ini yoklar.
  Üst üste `max_fails` kaçırmada ana düğüm kayıp sayılır: Y1 kuyruğu durdurulur (parça ve kurulum
  durur), worker bekler. Ana düğüm dönünce yeniden kaydolur; ana düğüm checkpoint'ten
  `/setup` + `/weights` ile devam eder.
"""
import platform
import subprocess
import threading
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, FastAPI, Request

router = APIRouter()

REGISTER_RETRY_S = 2.0  # S-010 önerisi, kesinleşmedi
MASTER_WATCH_S = 2.0  # ana düğüm yoklama aralığı (S-010 önerisi)
MASTER_MAX_FAILS = 3


def tailnet_ip() -> str | None:
    """Tailscale yüklü ve bağlıysa bu makinenin tailnet IPv4'ü."""
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                             timeout=3).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[0] if out else None


def system_info(name: str, ip: str | None) -> dict:
    """F1.5 sistem bilgisi. Donanım alanları `ddt-lan` ile aynı (lan.node_info)."""
    import torch

    from ddt.lan import node_info

    info = node_info(name, ip or "")
    info.update({
        "role": "worker",
        "hostname": platform.node(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "tailnet_ip": tailnet_ip(),
    })
    return info


def advertise_url(host: str, port: int, master: str | None) -> str:
    """Ana düğümün bu worker'a ulaşacağı adres. `--host 0.0.0.0` ise ana düğüme giden yoldaki
    yerel IP kullanılır (tailnet veya LAN)."""
    if host not in ("0.0.0.0", "", "::"):
        return f"http://{host}:{port}"
    if master:
        from ddt.lan import local_ip

        m = urlparse(master).hostname
        if m in ("127.0.0.1", "localhost"):
            return f"http://127.0.0.1:{port}"
        try:
            return f"http://{local_ip(m)}:{port}"
        except OSError:
            pass
    return f"http://{platform.node()}:{port}"


# --- endpointler ---------------------------------------------------------------

@router.get("/health")
async def health(request: Request) -> dict:
    st = request.app.state
    pipe = getattr(st, "pipe", None)
    lock = getattr(st, "lock", None)
    return {
        "status": "ok",
        "node": st.name,
        "role": "worker",
        "step": getattr(st, "last_step", None),  # hesap kodu yazarsa (F5/F9)
        "part": getattr(st, "part", None) is not None,
        "busy": bool(lock and lock.locked()),
        "queue": pipe.inq.qsize() if pipe is not None else 0,
        "master_lost": bool(getattr(st, "master_lost", False)),  # F9.5
    }


@router.get("/info")
def info(request: Request) -> dict:
    st = request.app.state
    if getattr(st, "info", None) is None:
        ip = urlparse(st.url).hostname if getattr(st, "url", None) else None
        st.info = system_info(st.name, ip)
    return st.info


# --- kayıt (F1.7) --------------------------------------------------------------

def register_once(app: FastAPI, client: httpx.Client) -> dict:
    st = app.state
    if getattr(st, "info", None) is None:
        st.info = system_info(st.name, urlparse(st.url).hostname)
    r = client.post(f"{st.master.rstrip('/')}/register",
                    json={"name": st.name, "url": st.url, "info": st.info})
    r.raise_for_status()
    return r.json()


def on_master_lost(app: FastAPI) -> None:
    """F9.5: ana düğüm kayıp. İşi durdur (Y1 kuyruğu ve gönderim thread'leri), bekle.
    Parça ve kurulum kalır; ana düğüm dönünce `/weights` (If-Match) ile üzerine yükler."""
    from ddt.worker.part import close_part

    app.state.master_lost = True
    close_part(app)
    print(f"[ana düğüm] {app.state.master} yanıt vermiyor: iş durduruldu, bekleniyor", flush=True)


def start_register(app: FastAPI, retry_s: float = REGISTER_RETRY_S,
                   timeout: float = 5.0, watch_s: float = MASTER_WATCH_S,
                   max_fails: int = MASTER_MAX_FAILS) -> threading.Thread:
    """Arka planda kayıt olur; ana düğüm açılana kadar `retry_s` aralıkla dener.
    Sonuç `app.state.registered` (Event) ve `app.state.register_reply`.
    Kayıttan sonra ana düğümü `watch_s` aralıkla yoklar (F9.5); `watch_s=0` takibi kapatır."""
    st = app.state
    st.registered = threading.Event()
    st.register_stop = threading.Event()
    st.master_lost = False

    def register(client: httpx.Client) -> None:
        n = 0
        while not st.register_stop.is_set():
            try:
                st.register_reply = register_once(app, client)
                st.registered.set()
                print(f"[kayıt] ana düğüme kaydedildi: {st.master} ({st.url})", flush=True)
                return
            except httpx.HTTPError as e:
                n += 1
                if n == 1 or n % 15 == 0:
                    print(f"[kayıt] ana düğüme ulaşılamadı ({st.master}): {e!r}; "
                          f"{retry_s:g} sn'de bir tekrar deneniyor", flush=True)
            st.register_stop.wait(retry_s)

    def watch(client: httpx.Client) -> None:
        fails, seen = 0, {}
        while not st.register_stop.wait(watch_s):
            try:
                r = client.get(f"{st.master.rstrip('/')}/health", timeout=min(timeout, watch_s))
                r.raise_for_status()
                boot = r.json().get("boot")
            except (httpx.HTTPError, ValueError):
                fails += 1
                if fails >= max_fails and not st.master_lost:
                    on_master_lost(app)
                continue
            fails = 0
            restarted = boot is not None and seen.get("boot") not in (None, boot)
            seen["boot"] = boot
            if st.master_lost or restarted:
                print(f"[ana düğüm] {st.master} geri geldi, yeniden kayıt", flush=True)
                register(client)
                st.master_lost = False

    def run() -> None:
        with httpx.Client(timeout=timeout) as client:
            register(client)
            if watch_s > 0:
                watch(client)

    t = threading.Thread(target=run, daemon=True, name="register")
    t.start()
    return t


def stop_register(app: FastAPI) -> None:
    ev = getattr(app.state, "register_stop", None)
    if ev is not None:
        ev.set()

