"""LAN kurulumu, kontrol ve ağ ölçümü — `uv run ddt-lan ...`

Bir araya gelince (kablolar switch'te):
  1. Herkes IP'sini ayarlar:   uv run ddt-lan ip --ip 10.10.0.X --apply
  2. Ana düğüm:                uv run ddt-lan master --expect 3
  3. Diğerleri:                uv run ddt-lan join --master 10.10.0.1

Herkes katılınca ana düğüm testleri sırayla koşturur (aynı anda iki ölçüm olmaz),
raporu `runs/lan/<zaman>/` altına yazar (report.md, report.json), özeti herkese gönderir.

Testler:
- Kurulum: Python/torch sürümü, git commit, uv.lock, byteorder aynı mı (D-02, D-03), kart hızı, MTU (D-04)
- Erişim: her düğümden diğerlerine HTTP /ping, port 8000 (D-01). Medyan RTT
- Ham TCP (port 8001): her yönde tek akış, çift yönlü (D-07), yıldız: ana düğüm herkese aynı anda (D-25)
- HTTP: ana düğüm ↔ worker, 64 KB-16 MB gövde; sabit yük + MB/s (D-08, D-09)

Ham TCP ölçümü Python soket ile yapılır, iperf3 gerekmez.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import socketserver
import statistics
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
PORT = 8000  # HTTP (worker portu ile aynı: firewall testi de olur). Ham TCP: PORT + 1
CHUNK = 4 << 20
TCP_SECONDS = 3.0
HTTP_SIZES = [64 << 10, 1 << 20, 4 << 20, 16 << 20]
HTTP_REPS = 10


# =====================================================================
# Düğüm bilgisi
# =====================================================================

def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu() -> str:
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        return _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor()


def _ram_gib() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError, OSError):
        return None


def _nic(ip: str) -> dict:
    """IP'nin bağlı olduğu arayüz, hız (Mb/s), MTU. Sadece Linux."""
    out = {"iface": None, "speed_mbps": None, "mtu": None}
    if not sys.platform.startswith("linux"):
        return out
    for line in _sh(["ip", "-o", "-4", "addr"]).splitlines():
        f = line.split()
        if len(f) > 3 and f[3].split("/")[0] == ip:
            out["iface"] = f[1]
            for key, fn in (("speed_mbps", "speed"), ("mtu", "mtu")):
                try:
                    out[key] = int(Path(f"/sys/class/net/{f[1]}/{fn}").read_text())
                except (OSError, ValueError):
                    pass
    return out


def local_ip(target: str) -> str:
    """target'a giden yolda bu makinenin IP'si."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((target, 9))
        return s.getsockname()[0]


def node_info(name: str, ip: str) -> dict:
    import torch

    lock = ROOT / "uv.lock"
    return {
        "name": name, "ip": ip, "os": platform.platform(), "cpu": _cpu(), "cores": os.cpu_count(),
        "ram_gib": _ram_gib(), "python": platform.python_version(), "torch": torch.__version__,
        "byteorder": sys.byteorder, "git": _sh(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_sh(["git", "status", "--porcelain", "--untracked-files=no"])),
        "uv_lock": hashlib.sha256(lock.read_bytes()).hexdigest()[:12] if lock.exists() else None,
        **_nic(ip),
    }


# =====================================================================
# Ham TCP ölçümü
# =====================================================================

def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = s.recv(n - len(buf))
        if not b:
            raise ConnectionError("bağlantı erken kapandı")
        buf += b
    return bytes(buf)


def _drain(s: socket.socket) -> int:
    buf = memoryview(bytearray(CHUNK))
    n = 0
    while (k := s.recv_into(buf)) > 0:
        n += k
    return n


def _pump(s: socket.socket, seconds: float) -> int:
    data = memoryview(bytearray(CHUNK))
    end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < end:
        s.sendall(data)
        n += len(data)
    return n


class _TCPHandler(socketserver.BaseRequestHandler):
    """Başlık: 1 bayt mod + 8 bayt süre. S: gelen veriyi say, sayıyı döndür. G: süre boyunca gönder."""

    def handle(self) -> None:
        s = self.request
        hdr = _recv_exact(s, 9)
        mode, seconds = hdr[:1], struct.unpack("<d", hdr[1:])[0]
        if mode == b"S":
            s.sendall(struct.pack("<q", _drain(s)))
        elif mode == b"G":
            _pump(s, seconds)
            s.shutdown(socket.SHUT_WR)


class _TCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def tcp_up(host: str, port: int, seconds: float) -> float:
    """Bu düğüm → host, MB/s (alıcının saydığı bayt)."""
    with socket.create_connection((host, port), timeout=seconds + 30) as s:
        s.sendall(b"S" + struct.pack("<d", seconds))
        t0 = time.perf_counter()
        _pump(s, seconds)
        s.shutdown(socket.SHUT_WR)
        n = struct.unpack("<q", _recv_exact(s, 8))[0]
        return n / (time.perf_counter() - t0) / 1e6


def tcp_down(host: str, port: int, seconds: float) -> float:
    """host → bu düğüm, MB/s."""
    with socket.create_connection((host, port), timeout=seconds + 30) as s:
        s.sendall(b"G" + struct.pack("<d", seconds))
        t0 = time.perf_counter()
        n = _drain(s)
        return n / (time.perf_counter() - t0) / 1e6


def _parallel(jobs: dict[str, callable]) -> dict:
    out: dict = {}

    def run(k, fn):
        try:
            out[k] = fn()
        except Exception as e:  # noqa: BLE001 — rapora hata olarak yazılır
            out[k] = f"hata: {e!r}"

    ts = [threading.Thread(target=run, args=(k, fn)) for k, fn in jobs.items()]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


# =====================================================================
# Ajan: her düğümde çalışan küçük HTTP sunucu
# =====================================================================

def create_agent(name: str, ip: str):
    from fastapi import FastAPI, Request

    app = FastAPI(title=f"ddt-lan-{name}")
    app.state.done = threading.Event()
    app.state.report = ""
    app.state.joined = {}
    app.state.join_lock = threading.Lock()

    @app.get("/ping")
    def ping() -> dict:
        return {"node": name}

    @app.get("/info")
    def info() -> dict:
        return node_info(name, ip)

    @app.post("/sink")
    async def sink(request: Request) -> dict:
        body = await request.body()  # worker'daki gibi gövdenin tamamı okunur
        return {"n": len(body)}

    @app.post("/task")
    def task(req: dict) -> dict:
        kind = req["kind"]
        if kind == "rtt":
            out = {}
            with httpx.Client(timeout=5) as c:
                for url in req["targets"]:
                    try:
                        ts = []
                        for i in range(35):
                            t0 = time.perf_counter()
                            c.get(f"{url}/ping").raise_for_status()
                            if i >= 5:
                                ts.append((time.perf_counter() - t0) * 1e3)
                        out[url] = round(statistics.median(ts), 3)
                    except httpx.HTTPError as e:
                        out[url] = f"hata: {e!r}"
            return out
        if kind == "tcp":
            sec = req.get("seconds", TCP_SECONDS)
            jobs = {}
            for hp in req.get("up", []):
                h, p = hp.rsplit(":", 1)
                jobs[f"up {hp}"] = lambda h=h, p=int(p): tcp_up(h, p, sec)
            for hp in req.get("down", []):
                h, p = hp.rsplit(":", 1)
                jobs[f"down {hp}"] = lambda h=h, p=int(p): tcp_down(h, p, sec)
            return _parallel(jobs)
        if kind == "http":
            out = []
            with httpx.Client(timeout=60) as c:
                for size in req["sizes"]:
                    body = bytes(size)
                    ts = []
                    for i in range(HTTP_REPS + 3):
                        t0 = time.perf_counter()
                        c.post(f"{req['target']}/sink", content=body,
                               headers={"Content-Type": "application/octet-stream"}).raise_for_status()
                        if i >= 3:
                            ts.append((time.perf_counter() - t0) * 1e3)
                    out.append({"bytes": size, "ms": round(statistics.median(ts), 3)})
            return {"points": out}
        return {"hata": f"bilinmeyen görev: {kind}"}

    @app.post("/join")
    def join(req: dict) -> dict:
        with app.state.join_lock:
            app.state.joined[req["name"]] = req
        print(f"  + katıldı: {req['name']} ({req['url']})", flush=True)
        return {"ok": True}

    @app.post("/done")
    def done(req: dict) -> dict:
        app.state.report = req.get("report", "")
        app.state.done.set()
        return {"ok": True}

    return app


def start_agent(name: str, ip: str, host: str, port: int):
    from ddt.master.app import start_server

    app = create_agent(name, ip)
    tcp = _TCPServer((host, port + 1), _TCPHandler)
    threading.Thread(target=tcp.serve_forever, daemon=True, name="lan-tcp").start()
    server = start_server(app, host, port)
    return app, server, tcp


# =====================================================================
# Ana düğüm: testleri koşturur, rapor yazar
# =====================================================================

def _task(node: dict, body: dict, timeout: float = 600) -> dict:
    r = httpx.post(f"{node['url']}/task", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _fit(points: list[dict]) -> dict:
    """Sabit yük ≈ en küçük gövdenin süresi (ms). Verim: en büyük iki boyut arası fark (MB/s)."""
    a, b = points[-2], points[-1]
    dt = b["ms"] - a["ms"]
    return {"fixed_ms": points[0]["ms"],
            "mb_s": round((b["bytes"] - a["bytes"]) / 1e6 / (dt / 1e3), 1) if dt > 0 else None}


def _f(v) -> str:
    return f"{v:.0f}" if isinstance(v, float) else str(v)


def run_tests(nodes: list[dict], seconds: float, log) -> dict:
    """nodes[0] ana düğüm. Her test sırayla: aynı anda iki ölçüm olmaz."""
    res: dict = {"nodes": [], "rtt_ms": {}, "up_mb_s": {}, "bidir_mb_s": {}, "star": {}, "http": {}}
    names = [n["name"] for n in nodes]
    tcp = {n["name"]: f"{n['host']}:{n['port'] + 1}" for n in nodes}

    log("1/5 düğüm bilgisi")
    for n in nodes:
        res["nodes"].append(httpx.get(f"{n['url']}/info", timeout=30).json())

    log("2/5 erişim ve RTT (HTTP /ping)")
    for a in nodes:
        r = _task(a, {"kind": "rtt", "targets": [b["url"] for b in nodes if b is not a]})
        for b in nodes:
            if b is not a:
                res["rtt_ms"][f"{a['name']}>{b['name']}"] = r[b["url"]]

    log(f"3/5 ham TCP, tek yön ({len(nodes) * (len(nodes) - 1)} ölçüm × {seconds:.0f} sn)")
    for a in nodes:
        for b in nodes:
            if b is not a:
                r = _task(a, {"kind": "tcp", "up": [tcp[b["name"]]], "seconds": seconds})
                res["up_mb_s"][f"{a['name']}>{b['name']}"] = next(iter(r.values()))

    log("4/5 ham TCP, çift yönlü ve yıldız")
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            r = _task(a, {"kind": "tcp", "up": [tcp[b["name"]]], "down": [tcp[b["name"]]], "seconds": seconds})
            res["bidir_mb_s"][f"{a['name']}<>{b['name']}"] = {
                f"{a['name']}>{b['name']}": r[f"up {tcp[b['name']]}"],
                f"{b['name']}>{a['name']}": r[f"down {tcp[b['name']]}"]}
    m, workers = nodes[0], nodes[1:]
    if len(workers) >= 2:
        targets = [tcp[w["name"]] for w in workers]
        for label, body in (("gönder", {"up": targets}), ("al", {"down": targets}),
                            ("ikisi", {"up": targets, "down": targets})):
            r = _task(m, {"kind": "tcp", "seconds": seconds, **body})
            who = {v: k for k, v in tcp.items()}
            res["star"][label] = {(f"{m['name']}>{who[k.split()[1]]}" if k.startswith("up")
                                   else f"{who[k.split()[1]]}>{m['name']}"): v for k, v in r.items()}

    log("5/5 HTTP (sabit yük, verim)")
    for w in workers:
        for a, b in ((m, w), (w, m)):
            pts = _task(a, {"kind": "http", "target": b["url"], "sizes": HTTP_SIZES})["points"]
            res["http"][f"{a['name']}>{b['name']}"] = {"points": pts, **_fit(pts)}

    res["names"] = names
    return res


def checks(infos: list[dict]) -> list[str]:
    out = []
    for key, what in (("python", "Python"), ("torch", "torch"), ("git", "git commit"), ("uv_lock", "uv.lock")):
        vals = {i["name"]: i[key] for i in infos}
        same = len(set(vals.values())) == 1
        out.append(f"- {'✓' if same else '✗'} {what}: " + (str(next(iter(vals.values()))) if same else str(vals)))
    dirty = [i["name"] for i in infos if i["git_dirty"]]
    out.append(f"- {'✗' if dirty else '✓'} commit edilmemiş değişiklik: {', '.join(dirty) or 'yok'}")
    big = [i["name"] for i in infos if i["byteorder"] != "little"]
    out.append(f"- {'✗' if big else '✓'} little-endian (D-02): {'big-endian: ' + ', '.join(big) if big else 'hepsi'}")
    return out


def render(res: dict) -> str:
    names = res["names"]
    L = [f"# LAN raporu — {datetime.now():%Y-%m-%d %H:%M}", "", "## Düğümler", "",
         "| Ad | IP | CPU | Çekirdek | RAM GiB | OS | Kart | Hız Mb/s | MTU |",
         "|----|----|-----|----------|---------|----|------|----------|-----|"]
    for i in res["nodes"]:
        L.append(f"| {i['name']} | {i['ip']} | {i['cpu']} | {i['cores']} | {i['ram_gib']} | {i['os']} "
                 f"| {i['iface']} | {i['speed_mbps']} | {i['mtu']} |")
    L += ["", "## Kurulum kontrolü", "", *checks(res["nodes"])]

    def matrix(title: str, data: dict, fmt) -> list[str]:
        out = ["", f"## {title}", "", "| ↓ gönderen / alan → | " + " | ".join(names) + " |",
               "|---" * (len(names) + 1) + "|"]
        for a in names:
            out.append(f"| {a} | " + " | ".join("—" if a == b else fmt(data.get(f"{a}>{b}", "?"))
                                                 for b in names) + " |")
        return out

    L += matrix("HTTP RTT, ms (medyan, port 8000)", res["rtt_ms"], str)
    L += matrix("Ham TCP tek yön, MB/s (1G ≈ 117, 2.5G ≈ 294)", res["up_mb_s"], _f)
    L += ["", "## Çift yönlü (aynı anda iki yön), MB/s (D-07)", ""]
    for pair, d in res["bidir_mb_s"].items():
        L.append(f"- {pair}: " + ", ".join(f"{k} {_f(v)}" for k, v in d.items()))
    if res["star"]:
        L += ["", f"## Yıldız: {names[0]} tüm worker'larla aynı anda, MB/s (D-25)", ""]
        for label, d in res["star"].items():
            vals = [v for v in d.values() if isinstance(v, float)]
            L.append(f"- {label}: toplam {sum(vals):.0f} — " + ", ".join(f"{k} {_f(v)}" for k, v in d.items()))
    L += ["", "## HTTP (FastAPI, gövde tamamı okunur) — D-08, D-09", "",
          "| Yön | Sabit yük ms (64 KB) | Verim MB/s (4→16 MB) | Ham TCP MB/s | " + " | ".join(f"{s >> 10} KB ms" for s in HTTP_SIZES) + " |",
          "|---" * (4 + len(HTTP_SIZES)) + "|"]
    for k, d in res["http"].items():
        L.append(f"| {k} | {d['fixed_ms']} | {d['mb_s']} | {_f(res['up_mb_s'].get(k, '?'))} | "
                 + " | ".join(str(p["ms"]) for p in d["points"]) + " |")
    return "\n".join(L) + "\n"


def cmd_master(a) -> None:
    name = a.name or socket.gethostname()
    app, server, tcp = start_agent(name, a.ip, a.host, a.port)
    me = {"name": name, "host": a.ip, "port": a.port, "url": f"http://{a.ip}:{a.port}"}
    print(f"Ana düğüm {me['url']} hazır. {a.expect} düğüm bekleniyor "
          f"(diğerleri: uv run ddt-lan join --master {a.ip})", flush=True)
    while len(app.state.joined) < a.expect:
        time.sleep(0.5)
    workers = sorted(app.state.joined.values(), key=lambda j: j["host"])
    nodes = [me] + [{k: j[k] for k in ("name", "host", "port", "url")} for j in workers]
    print("Herkes katıldı, testler başlıyor.", flush=True)

    res = run_tests(nodes, a.seconds, lambda s: print(f"[{datetime.now():%H:%M:%S}] {s}", flush=True))
    md = render(res)
    out = ROOT / "runs" / "lan" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (out / "report.md").write_text(md)
    print("\n" + md + f"\nRapor: {out}", flush=True)
    for w in nodes[1:]:
        try:
            httpx.post(f"{w['url']}/done", json={"report": md}, timeout=10)
        except httpx.HTTPError:
            print(f"  ! {w['name']} bitti mesajını alamadı", flush=True)
    server.should_exit = True
    tcp.shutdown()


def cmd_join(a) -> None:
    ip = a.ip or local_ip(a.master)
    name = a.name or socket.gethostname()
    app, server, tcp = start_agent(name, ip, a.host, a.port)
    url = f"http://{ip}:{a.port}"
    master = f"http://{a.master}:{a.master_port}"
    print(f"{name} {url} hazır. Ana düğüme katılınıyor: {master}", flush=True)
    while True:
        try:
            httpx.post(f"{master}/join", json={"name": name, "host": ip, "port": a.port, "url": url},
                       timeout=5).raise_for_status()
            break
        except httpx.HTTPError:
            print("  ana düğüm henüz yok, 2 sn sonra tekrar", flush=True)
            time.sleep(2)
    print("Katıldı. Testler ana düğümden yönetiliyor, bu pencereyi kapatma.", flush=True)
    app.state.done.wait()
    print("\n" + app.state.report, flush=True)
    server.should_exit = True
    tcp.shutdown()


# =====================================================================
# IP ayarı (switch'te DHCP yok)
# =====================================================================

def cmd_ip(a) -> None:
    ip, port = a.ip, PORT
    cmds: list[list[str]] = []
    notes: list[str] = []
    if sys.platform.startswith("linux"):
        iface = a.iface
        if not iface:
            for line in _sh(["nmcli", "-t", "-f", "DEVICE,TYPE", "device"]).splitlines():
                dev, _, typ = line.partition(":")
                if typ == "ethernet":
                    iface = dev
                    break
        if not iface:
            sys.exit("Kablolu arayüz bulunamadı (nmcli). --iface ile ver: `ip link` listesine bak.")
        cmds = [["nmcli", "con", "add", "type", "ethernet", "ifname", iface, "con-name", "ddt-lan",
                 "ipv4.method", "manual", "ipv4.addresses", f"{ip}/24", "ipv4.never-default", "yes",
                 "ipv6.method", "disabled", "802-3-ethernet.mtu", str(a.mtu)],
                ["nmcli", "con", "up", "ddt-lan"]]
        if shutil.which("ufw"):
            notes.append(f"ufw varsa: sudo ufw allow {port}:{port + 1}/tcp")
        if a.apply:
            _sh(["nmcli", "con", "delete", "ddt-lan"])  # önceki deneme varsa
            for c in cmds:
                print("$", " ".join(c), flush=True)
                r = subprocess.run(c)
                if r.returncode != 0:
                    sys.exit("Başarısız. sudo ile tekrar dene: sudo $(which uv) run ddt-lan ip ...")
            print(f"Tamam: {iface} = {ip}/24, MTU {a.mtu}. İnternet Wi-Fi'dan devam eder.")
        else:
            print("Çalıştırılacak komutlar (uygulamak için --apply):")
            for c in cmds:
                print("  " + " ".join(c))
    elif sys.platform == "darwin":
        notes += ["macOS: servis adını bul:  networksetup -listallnetworkservices",
                  f'  sudo networksetup -setmanual "<USB LAN servisi>" {ip} 255.255.255.0',
                  f'  MTU: sudo networksetup -setMTU <arayüz, ör. en5> {a.mtu}',
                  "Firewall açıksa Python'a gelen bağlantı izni ver (ilk çalıştırmada sorar)."]
    else:
        notes += ["Windows (yönetici PowerShell): arayüz adını bul:  Get-NetAdapter",
                  f'  netsh interface ipv4 set address name="Ethernet" static {ip} 255.255.255.0',
                  f'  netsh advfirewall firewall add rule name="ddt" dir=in action=allow protocol=TCP localport={port}-{port + 1}']
    for n in notes:
        print(n)
    print("Kontrol: diğer bir makineye  ping 10.10.0.1")


def main() -> None:
    p = argparse.ArgumentParser(prog="ddt-lan", description="LAN kurulumu, kontrol ve ağ ölçümü")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ip", help="kablolu arayüze statik IP ver (switch'te DHCP yok)")
    s.add_argument("--ip", required=True, help="Ökkeş 10.10.0.1, Rabia .2, Çağatay .3, Selin .4")
    s.add_argument("--iface", default=None, help="Linux arayüz adı (varsayılan: ilk ethernet)")
    s.add_argument("--mtu", type=int, default=1500, help="jumbo frame için 9000 (S-030)")
    s.add_argument("--apply", action="store_true", help="komutları çalıştır (Linux)")

    s = sub.add_parser("master", help="ana düğüm: herkesi bekle, testleri koştur, rapor yaz")
    s.add_argument("--ip", default="10.10.0.1", help="ana düğümün LAN IP'si")
    s.add_argument("--expect", type=int, default=3, help="beklenen worker sayısı")
    s.add_argument("--seconds", type=float, default=TCP_SECONDS, help="TCP ölçüm süresi")

    s = sub.add_parser("join", help="worker: ana düğüme katıl, testler bitene kadar bekle")
    s.add_argument("--master", default="10.10.0.1", help="ana düğüm IP'si")
    s.add_argument("--master-port", type=int, default=PORT)
    s.add_argument("--ip", default=None, help="bu makinenin LAN IP'si (varsayılan: otomatik)")

    for s in sub.choices.values():
        if s.prog.endswith(("master", "join")):
            s.add_argument("--name", default=None, help="düğüm adı (varsayılan: hostname)")
            s.add_argument("--host", default="0.0.0.0", help="dinlenecek adres")
            s.add_argument("--port", type=int, default=PORT, help=f"HTTP portu; ham TCP port+1")

    a = p.parse_args()
    {"ip": cmd_ip, "master": cmd_master, "join": cmd_join}[a.cmd](a)


if __name__ == "__main__":
    main()
