"""Ortak eğitim döngüsü — tüm yöntemler (B0, B1, Y1, Y2) bunu kullanır.

Yöntemler arasında değişen tek şey backend'dir. Veri, batch sırası, lr, değerlendirme aynı.
- Aynı init (K-039), aynı seed'li batch sırası (K-040), sabit val alt kümesi (K-041).

Kullanım:
    uv run ddt-train --method b0 --model kucuk --steps 5000 --lr 0.03
    uv run ddt-train --method y2sim --nodes 3 --model orta   # ağsız simülasyon (F3.3)
    uv run ddt-train --method y1 --workers URL1,URL2 --checkpoint-every 50 --recover 3 \
        --spares URL3 --master-url URL0   # otomatik kurtarma (F9.3-F9.5, master/recovery.py)
Çıktı: runs/<name>/{history.csv, summary.json, final.pt, sample.txt}
"""
import argparse
import functools
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import torch

from ddt import data
from ddt.model.config import MODELS, MLPConfig
from ddt.model.params import Params, get_init

print = functools.partial(print, flush=True)  # log dosyasına anında yazılsın


@dataclass
class TrainConfig:
    method: str = "b0"
    model: str = "kucuk"
    steps: int = 5000
    batch: int = 256
    lr: float = 0.03
    momentum: float = 0.9
    seed: int = 42
    eval_every: int = 500
    eval_windows: int = 20 * 256
    threads: int = 4
    nodes: int = 2  # y1sim/y2sim: düğüm sayısı (ana düğüm dahil, K-026)
    micro: int = 4  # y1sim: micro-batch sayısı (K-030)
    topology: str = "star"  # y2sim: star | a2a (S-022)
    workers: str = "local"  # y1: "local" (aynı süreçte, localhost HTTP) veya adresler (F4 gerekir)
    data_dir: str = "data"
    out_dir: str = "runs"
    name: str | None = None
    master_url: str | None = None
    master_host: str = "0.0.0.0"
    master_port: int = 8001
    checkpoint_every: int = 0
    resume: str | None = None  # checkpoint yolu veya "auto": varsa son checkpoint (F9.5)
    recover: int = 0  # F9.3: kesintide en fazla kaç kez otomatik kurtarma (0: kapalı)
    spares: str = ""  # F9.4: yedek worker adresleri, virgülle
    recover_wait: float = 60.0  # yedek yoksa ölü worker'ın dönmesini bekleme (sn)

    @property
    def run_name(self) -> str:
        if self.name:
            return self.name
        nodes = f"-n{self.nodes}" if self.method.endswith("sim") or self.method in ("y1", "y2") else ""
        if self.method == "y2sim" and self.topology != "star":
            nodes += f"-{self.topology}"
        return f"{self.method}{nodes}-{self.model}-s{self.steps}-lr{self.lr:g}"


def lr_at(tc: TrainConfig, step: int) -> float:
    """Adımların son %50'sinde ×0.1 (K-030)."""
    return tc.lr * (0.1 if step >= tc.steps // 2 else 1.0)


def make_backend(tc: TrainConfig, mcfg: MLPConfig, params: Params, checkpoint=None,
                 master_app=None):
    """master_app: kurtarma açıkken (F9.3) denemeler boyunca açık kalan ana düğüm sunucusu."""
    if tc.method == "b0":
        from ddt.model.reference import B0Backend

        return B0Backend(mcfg, params, tc.momentum)
    if tc.method == "b1":
        from ddt.model.manual import B1Backend

        return B1Backend(mcfg, params, tc.momentum)
    if tc.method in ("y1sim", "y2sim"):
        from ddt.model.sim import SimBackend

        return SimBackend(tc.method, mcfg, params, tc.momentum, tc.nodes, tc.micro,
                          tc.topology)
    if tc.method in ("y1", "y2"):
        from ddt.master.app import create_master_app, start_server, stop_server
        from ddt.master.y1 import LocalCluster, Y1Backend
        from ddt.master.y2 import Y2Backend
        from ddt.model.split import plan_y1, plan_y2

        if tc.nodes < 2:
            raise ValueError("Dağıtık eğitim için en az iki düğüm gerekir")
        if tc.topology != "star":
            raise ValueError("Ağ backend'i yalnızca yıldız Y2 veya zincir Y1 destekler")
        if checkpoint:
            plan = (plan_y1 if tc.method == "y1" else plan_y2)(mcfg, tc.nodes)
            if checkpoint["plan"] != asdict(plan):
                raise ValueError("Checkpoint bölme planı uyumsuz")

        close = None
        if tc.workers == "local":
            cluster = LocalCluster(tc.nodes)
            workers, master_url, box = cluster.workers, cluster.master_url, cluster.box
            close = cluster.close
        else:
            workers = [w.strip() for w in tc.workers.split(",") if w.strip()]
            if len(workers) != tc.nodes - 1 or len(set(workers)) != len(workers):
                raise ValueError("nodes - 1 farklı worker adresi gerekir")
            if tc.method == "y1":
                if not tc.master_url:
                    raise ValueError("Uzak Y1 worker'ları için --master-url gerekir")
            if tc.method == "y1" and master_app is not None:
                master_url, box = tc.master_url, master_app.state.box
            elif tc.method == "y1":
                app = create_master_app()
                server = start_server(app, tc.master_host, tc.master_port)
                master_url, box = tc.master_url, app.state.box

                def close():
                    stop_server(server)

        if tc.method == "y2":
            return Y2Backend(mcfg, params, tc.momentum, workers, tc.run_name,
                             tc.threads, on_close=close, checkpoint=checkpoint)
        try:
            backend = Y1Backend.over_http(mcfg, params, tc.momentum, workers,
                                          master_url, box, tc.run_name, tc.micro,
                                          tc.threads, checkpoint)
        except Exception:
            if close is not None:
                close()
            raise
        backend.on_close = close
        return backend

    raise ValueError(f"bilinmeyen yöntem: {tc.method}")


def load_summary(stats: list[dict]) -> dict:
    """Y1 yük raporu özeti (K-050, F6.5): stage başı adım ortalaması, ms."""
    out = {}
    for rep in stats:
        for nd in rep["nodes"]:
            o = out.setdefault(f"stage{nd['stage']}", {"compute_ms": 0.0, "idle_ms": 0.0, "max_queue": 0})
            o["compute_ms"] += nd["compute_ns"] / 1e6 / len(stats)
            o["idle_ms"] += nd["idle_ns"] / 1e6 / len(stats)
            o["max_queue"] = max(o["max_queue"], nd["max_queue"])
    return out


def eval_loss(backend, ex: torch.Tensor, ey: torch.Tensor, chunk: int = 1024) -> float:
    total = 0.0
    for i in range(0, ex.shape[0], chunk):
        xb, yb = ex[i:i + chunk], ey[i:i + chunk]
        total += backend.eval_loss(xb, yb) * xb.shape[0]
    return total / ex.shape[0]


@torch.no_grad()
def sample(backend, itos: list[str], valid: torch.Tensor, block: int, n: int = 400, seed: int = 0) -> str:
    """Valid'deki ilk hikaye sonundan (EOT) başlayıp n karakter üretir."""
    eot_id = itos.index("\0")
    eots = (valid[block:] == eot_id).nonzero()
    i = int(eots[0]) + block if len(eots) else block - 1
    ctx = valid[i - block + 1:i + 1].long().tolist()
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        logits = backend.logits(torch.tensor([ctx]))
        nxt = int(torch.multinomial(torch.softmax(logits[0], -1), 1, generator=g))
        out.append(nxt)
        ctx = ctx[1:] + [nxt]
    return "".join(itos[t] for t in out).replace("\0", "\n<|endoftext|>\n")


def run(tc: TrainConfig) -> dict:
    from ddt.master.recovery import resolve_resume

    resume = resolve_resume(tc.resume, tc.out_dir, tc.run_name)
    if tc.resume == "auto":
        print(f"[{tc.run_name}] --resume auto: "
              + (f"checkpoint'ten devam ({resume})" if resume else "checkpoint yok, baştan"))
    tc = replace(tc, resume=resume)
    if tc.recover > 0:
        return _run_with_recovery(tc)
    return _run_attempt(tc)


def _run_with_recovery(tc: TrainConfig) -> dict:
    """F9.3-F9.4: kesintide ölü worker'ı değiştir, son checkpoint'ten devam et (master/recovery.py)."""
    from ddt.master.recovery import (RECOVERABLE, NoSpareWorker, WorkerPool, alert_on_dead,
                                     checkpoint_path, split_urls)
    from ddt.obs import Logger

    if tc.method not in ("y1", "y2"):
        raise ValueError("Otomatik kurtarma yalnızca Y1 ve Y2 için")
    remote = tc.workers != "local"
    pool = WorkerPool(split_urls(tc.workers) if remote else [], split_urls(tc.spares))
    log = Logger(tc.run_name, "master", "master")
    app = server = monitor = None
    if remote and tc.master_url:
        # Kayıt (F1.7, F9.4 join), health monitor (F1.6) ve Y1 /result denemeler boyunca açık
        from ddt.master.app import create_master_app, start_server, stop_server
        from ddt.master.registry import start_monitor

        app = create_master_app()
        app.state.registry.log = log
        server = start_server(app, tc.master_host, tc.master_port)
        monitor = start_monitor(app)
        pool.registry = app.state.registry
        alert_on_dead(app.state.registry, lambda: app.state.box, lambda: pool.active)

    history: list = []
    events: list[dict] = []
    attempt = 0
    try:
        while True:
            if app is not None:
                from ddt.master.results import ResultBox

                app.state.box = ResultBox()  # önceki denemenin alert ve sonuçları kalmasın
            cur = replace(tc, workers=",".join(pool.active)) if remote else tc
            try:
                return _run_attempt(cur, app, history, events)
            except RECOVERABLE as e:
                if attempt >= tc.recover:
                    raise
                attempt += 1
                failed_at = history[-1][0] if history else None
                print(f"[kurtarma] deneme {attempt}/{tc.recover}: eğitim durdu: {e!r}")
                log.event("retry", attempt=attempt, error=repr(e)[:300])
                swaps = []
                if remote:
                    try:
                        swaps = pool.recover(tc.recover_wait, log=log)
                    except NoSpareWorker as ns:
                        raise ns from e
                ck = checkpoint_path(tc.out_dir, tc.run_name)
                tc = replace(tc, resume=str(ck) if ck.exists() else None)
                events.append({"attempt": attempt, "error": repr(e)[:300],
                               "swaps": [list(s) for s in swaps], "last_eval_step": failed_at})
    finally:
        if monitor is not None:
            monitor.stop()
        if server is not None:
            stop_server(server)
        log.close()


def _run_attempt(tc: TrainConfig, master_app=None, history: list | None = None,
                 recovery: list | None = None) -> dict:
    torch.set_num_threads(tc.threads)
    mcfg = MODELS[tc.model]
    itos, train, valid = data.load(tc.data_dir)
    from ddt.master.checkpoint import load_checkpoint

    if tc.checkpoint_every < 0:
        raise ValueError("Checkpoint aralığı negatif olamaz")
    if (tc.checkpoint_every or tc.resume) and tc.method not in ("y1", "y2"):
        raise ValueError("Checkpoint yalnızca Y1 ve Y2 için desteklenir")

    gen = torch.Generator().manual_seed(tc.seed)  # batch sırası (K-040)
    checkpoint = load_checkpoint(tc.resume) if tc.resume else None
    if checkpoint:
        for key in ("method", "model", "nodes", "micro", "momentum",
                    "seed", "batch", "steps", "lr", "topology"):
            if checkpoint["config"].get(key) != getattr(tc, key):
                raise ValueError(f"Checkpoint ayarı uyumsuz: {key}")
        if not 0 <= checkpoint["step"] <= tc.steps or "rng_state" not in checkpoint:
            raise ValueError("Checkpoint adımı veya batch RNG durumu geçersiz")
        gen.set_state(checkpoint["rng_state"])

    params = checkpoint["params"] if checkpoint else get_init(mcfg, tc.seed, tc.data_dir)
    start = checkpoint["step"] if checkpoint else 0
    if recovery:
        recovery[-1]["resumed_step"] = start
        print(f"[kurtarma] {'checkpoint' if checkpoint else 'baştan'}: adım {start}'den devam, "
              f"worker'lar: {tc.workers}")
    backend = make_backend(tc, mcfg, params, checkpoint, master_app)
    try:
        return _run_training(tc, mcfg, itos, train, valid, backend, gen, start,
                             history, recovery)
    finally:
        if hasattr(backend, "close"):
            backend.close()


def _run_training(tc, mcfg, itos, train, valid, backend, gen, start, history=None,
                  recovery=None):
    """history: kurtarmada (F9.3) önceki denemenin satırları; `start` sonrası atılır."""
    from ddt.master.checkpoint import save_checkpoint

    ex, ey = data.get_batch(valid, mcfg.block_size, tc.eval_windows,
                            torch.Generator().manual_seed(tc.seed + 1))  # sabit val (K-041)

    out = Path(tc.out_dir) / tc.run_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{tc.run_name}] {mcfg.name}: {mcfg.n_params:,} parametre, "
          f"batch={tc.batch}, adım={tc.steps}, lr={tc.lr}, thread={tc.threads}")

    if history is None:
        history = []  # step, lr, loss, val_loss, train_s
    history[:] = [h for h in history if h[0] <= start]
    prior_s = history[-1][4] if history else 0.0  # kurtarmada önceki denemelerin süresi
    first = history[0][0] if history else start
    if not history or history[-1][0] != start:
        val0 = eval_loss(backend, ex, ey)
        history.append((start, lr_at(tc, start), None, val0, prior_s))
        print(f"  {start:>7}  val={val0:.4f}")

    data_ns = step_ns = 0
    loss_acc, n_acc = 0.0, 0
    for step in range(start, tc.steps):
        t0 = time.perf_counter_ns()
        x, y = data.get_batch(train, mcfg.block_size, tc.batch, gen)
        t1 = time.perf_counter_ns()
        loss = backend.train_step(x, y, lr_at(tc, step))
        t2 = time.perf_counter_ns()
        data_ns += t1 - t0
        step_ns += t2 - t1
        loss_acc += loss
        n_acc += 1
        done = step + 1
        if tc.checkpoint_every and (done % tc.checkpoint_every == 0 or done == tc.steps):
            save_checkpoint(out / "checkpoint.pt", backend, tc, gen)
        if done % tc.eval_every == 0 or done == tc.steps:
            val = eval_loss(backend, ex, ey)
            train_s = prior_s + step_ns / 1e9
            history.append((done, lr_at(tc, step), loss_acc / n_acc, val, train_s))
            print(f"  {done:>7}  loss={loss_acc / n_acc:.4f}  val={val:.4f}  "
                  f"t={train_s:.1f}s  {step_ns / 1e6 / (done - start):.2f} ms/adım")
            loss_acc, n_acc = 0.0, 0

    final = backend.params()
    torch.save(final, out / "final.pt")
    text = sample(backend, itos, valid, mcfg.block_size, seed=tc.seed)
    (out / "sample.txt").write_text(text, encoding="utf-8")
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "train_loss", "val_loss", "train_s"])
        w.writerows(history)
    summary = {
        "run": tc.run_name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(tc),
        "n_params": mcfg.n_params,
        "val_loss": history[-1][3],
        "train_s": prior_s + step_ns / 1e9,
        "data_s": data_ns / 1e9,
        "ms_per_step": (prior_s * 1e3 + step_ns / 1e6) / max(1, tc.steps - first),
        "torch": torch.__version__,
    }
    if recovery:  # F9.3: kurtarma geçmişi
        summary["recovery"] = recovery
    stats = getattr(backend, "stats", None)  # Y1 yük raporu (F6.5)
    if stats:
        with open(out / "load.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in stats)
        summary["load"] = load_summary(stats)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"  bitti: val={summary['val_loss']:.4f}  {summary['ms_per_step']:.2f} ms/adım  → {out}")
    print("  örnek:\n" + "\n".join("    " + s for s in text.splitlines()[:6]))
    return summary


def main() -> None:
    d = TrainConfig()
    p = argparse.ArgumentParser(prog="ddt-train", description="Monolit/dağıtık eğitim")
    p.add_argument("--method", default=d.method, choices=["b0", "b1", "y1sim", "y2sim", "y1", "y2"])
    p.add_argument("--model", default=d.model, choices=list(MODELS))
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--batch", type=int, default=d.batch)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--momentum", type=float, default=d.momentum)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--eval-windows", type=int, default=d.eval_windows)
    p.add_argument("--threads", type=int, default=d.threads)
    p.add_argument("--nodes", type=int, default=d.nodes)
    p.add_argument("--micro", type=int, default=d.micro)
    p.add_argument("--topology", default=d.topology, choices=["star", "a2a"])
    p.add_argument("--data-dir", default=d.data_dir)
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--workers", default=d.workers)
    p.add_argument("--name", default=None)
    p.add_argument("--master-url", help="Uzak Y1 worker'larından erişilebilen ana düğüm URL'si")
    p.add_argument("--master-host", default=d.master_host)
    p.add_argument("--master-port", type=int, default=d.master_port)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume", help="Devam edilecek checkpoint.pt dosyası; 'auto': varsa son "
                                    "checkpoint (ana düğüm restart, F9.5)")
    p.add_argument("--recover", type=int, default=d.recover,
                   help="kesintide en fazla N kez otomatik kurtarma (F9.3)")
    p.add_argument("--spares", default=d.spares, help="yedek worker adresleri, virgülle (F9.4)")
    p.add_argument("--recover-wait", type=float, default=d.recover_wait,
                   help="yedek yoksa ölü worker'ı bekleme süresi, sn")
    a = vars(p.parse_args())
    run(TrainConfig(**{k.replace("-", "_"): v for k, v in a.items()}))


if __name__ == "__main__":
    main()
