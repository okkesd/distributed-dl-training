"""Grafikler — F11.1 (Selin). `analysis.analyze` çağırır; PNG, rapor için.

1. time_by_model.png  : yöntem başına toplam eğitim süresi, model başına (dağıtıkta en hızlı düğüm sayısı)
2. breakdown.png      : süre dağılımı (stacked): hesap / serileştirme / sıkıştırma / iletişim / bekleme
3. size_vs_time.png   : model boyutu (parametre) vs ms/adım, yöntem başına çizgi
4. loss_curves.png    : val loss eğrileri, model başına panel; yöntemler üst üste (doğruluk)
5. nodes_effect.png   : düğüm sayısı vs ms/adım, model başına panel; B1 referans çizgisi

Renk kuralı: her yöntemin rengi ve işaretçisi sabit (sıradan değil, yöntemden gelir). Palet
renk körlüğü kontrolünden geçti (dataviz doğrulayıcı); açık renkler 3:1 altında olduğu için
çizgilerde doğrudan etiket var ve tüm sayılar report.md tablolarında.
"""
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from ddt.analysis import CATEGORIES, CATEGORY_TR, LOCAL, METHOD_ORDER, MODEL_ORDER, label  # noqa: E402

# Kategorik palet, sabit sıra: yöntem → slot
METHOD_COLOR = {"b0": "#257de0", "b1": "#f47230", "y1": "#00b894", "y2": "#f2a600",
                "y1sim": "#ee7fac", "y2sim": "#008a17"}
METHOD_MARKER = {"b0": "o", "b1": "s", "y1": "^", "y2": "D", "y1sim": "v", "y2sim": "P"}
METHOD_NAME = {"b0": "B0 (autograd)", "b1": "B1 (elle)", "y1": "Y1 (katman bazlı)",
               "y2": "Y2 (katman içi)", "y1sim": "Y1 sim (ağsız)", "y2sim": "Y2 sim (ağsız)"}
CAT_COLOR = dict(zip(CATEGORIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MODEL_TR = {"kucuk": "Küçük", "orta": "Orta", "buyuk": "Büyük", "xl": "XL"}

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "legend.labelcolor": TEXT,
    "lines.linewidth": 1.5, "lines.markersize": 6, "font.size": 9,
}


def _si(v, _=None) -> str:
    """Parametre sayısı: 550K, 4.3M."""
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"{v / div:.3g}{suf}"
    return f"{v:g}"


def _methods(rows):
    return sorted({r["method"] for r in rows}, key=lambda m: METHOD_ORDER.index(m)
                  if m in METHOD_ORDER else 99)


def _models(rows):
    return sorted({r["model"] for r in rows}, key=lambda m: MODEL_ORDER.index(m)
                  if m in MODEL_ORDER else 99)


def _best(summary):
    """(yöntem, model) başına en hızlı kombinasyon (dağıtıkta düğüm sayısı seçilir)."""
    best = {}
    for r in summary:
        if r["ms_per_step"] is None:
            continue
        k = (r["method"], r["model"])
        if k not in best or r["ms_per_step"] < best[k]["ms_per_step"]:
            best[k] = r
    return best


def _save(fig, out: Path, name: str, made: list[str]) -> None:
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    made.append(name)


def _end_label(ax, xs, ys, text, color):
    """Çizginin sonuna doğrudan etiket (metin rengi metin mürekkebi, işaret renkli)."""
    ax.annotate(text, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT)


def plot_time_by_model(summary, out, made):
    best = _best(summary)
    if not best:
        return
    models, methods = _models(best.values()), _methods(best.values())
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(models), 3.6))
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        for i, model in enumerate(models):
            r = best.get((m, model))
            if r is None or r["train_s"] is None:
                continue
            x = i + (j - (len(methods) - 1) / 2) * w
            ax.bar(x, r["train_s"], w, color=METHOD_COLOR.get(m, "#999"), edgecolor="white",
                   linewidth=1, label=METHOD_NAME.get(m, m) if i == models.index(
                       next(md for md in models if (m, md) in best)) else None)
            if m not in LOCAL:
                ax.annotate(f"n{r['nodes']}", (x, r["train_s"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(models)), [MODEL_TR.get(m, m) for m in models])
    ax.set_ylabel("toplam eğitim süresi (sn)")
    ax.set_title("Yöntem başına toplam süre")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    ax.legend(ncols=min(3, len(methods)), loc="upper left", bbox_to_anchor=(0, -0.1))
    _save(fig, out, "time_by_model.png", made)


def plot_breakdown(summary, out, made):
    rows = [r for r in summary if any(f"{c}_ms" in r for c in CATEGORIES)]
    if not rows:
        return
    cats = [c for c in CATEGORIES if any(r.get(f"{c}_ms") for r in rows)]
    names = [f"{MODEL_TR.get(r['model'], r['model'])} · {label(r)}" for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.32 * len(rows)))
    left = [0.0] * len(rows)
    for c in cats:
        vals = [r.get(f"{c}_ms") or 0.0 for r in rows]
        ax.barh(range(len(rows)), vals, left=left, height=0.7, color=CAT_COLOR[c],
                edgecolor="white", linewidth=1, label=CATEGORY_TR[c])
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(range(len(rows)), names)
    ax.invert_yaxis()
    ax.set_xlabel("adım başı süre (ms, tüm düğümler toplamı)")
    ax.set_title("Süre dağılımı")
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=len(cats), loc="upper left", bbox_to_anchor=(0, -0.22 - 0.6 / len(rows)))
    _save(fig, out, "breakdown.png", made)


def plot_size_vs_time(summary, out, made):
    best = _best(summary)
    by_m = defaultdict(list)
    for (m, _), r in best.items():
        if r["n_params"]:
            by_m[m].append(r)
    if not any(len(v) >= 2 for v in by_m.values()):
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in _methods(best.values()):
        rs = sorted(by_m[m], key=lambda r: r["n_params"])
        if not rs:
            continue
        xs, ys = [r["n_params"] for r in rs], [r["ms_per_step"] for r in rs]
        ax.plot(xs, ys, color=METHOD_COLOR.get(m, "#999"), marker=METHOD_MARKER.get(m, "o"),
                markeredgecolor="white", markeredgewidth=1, label=METHOD_NAME.get(m, m))
        if len(by_m) <= 4:
            _end_label(ax, xs, ys, METHOD_NAME.get(m, m).split(" (")[0], METHOD_COLOR.get(m))
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted({r["n_params"] for rs in by_m.values() for r in rs})
    ax.set_xticks(sizes, [_si(v) for v in sizes])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
    ax.set_xlabel("parametre sayısı (log)")
    ax.set_ylabel("ms / adım (log)")
    ax.set_title("Model boyutu ve adım süresi")
    ax.legend(loc="upper left")
    ax.margins(x=0.15)
    _save(fig, out, "size_vs_time.png", made)


def plot_loss_curves(runs, histories, out, made):
    # tekrar 1, dağıtıkta en çok düğümlü koşu (eğri düğüm sayısından bağımsız olmalı)
    pick = {}
    for r in runs:
        if r["repeat"] != 1 or not histories.get(r["run"]):
            continue
        k = (r["model"], r["method"])
        if k not in pick or (r["nodes"] or 0) > (pick[k]["nodes"] or 0):
            pick[k] = r
    models = _models(pick.values())
    if not models:
        return
    cols = min(2, len(models))
    rows_n = (len(models) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.0 * rows_n), squeeze=False,
                             sharex=False)
    handles = {}
    for ax, model in zip(axes.flat, models):
        ms = [m for m in _methods(pick.values()) if (model, m) in pick]
        for k, m in enumerate(ms):
            h = [p for p in histories[pick[(model, m)]["run"]] if p.get("val_loss") is not None]
            xs, ys = [p["step"] for p in h], [p["val_loss"] for p in h]
            # Aynı eğriler üst üste biner (beklenen): kesik çizgi + işaret alttakini gösterir
            ln, = ax.plot(xs, ys, color=METHOD_COLOR.get(m, "#999"), marker=METHOD_MARKER.get(m, "o"),
                          markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                          linestyle="-" if k == 0 else (0, (4, 2 + k)), zorder=3 + k)
            handles[m] = ln
        ax.set_title(MODEL_TR.get(model, model))
        ax.set_xlabel("adım")
        ax.set_ylabel("val loss")
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)
    ms = [m for m in METHOD_ORDER if m in handles]
    fig.legend([handles[m] for m in ms], [METHOD_NAME.get(m, m) for m in ms],
               loc="lower center", ncols=min(6, len(ms)), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Val loss: yöntemler üst üste (doğruluk)", x=0.02, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    _save(fig, out, "loss_curves.png", made)


def plot_nodes_effect(summary, out, made):
    dist = [r for r in summary if r["method"] not in LOCAL and r["nodes"] and r["ms_per_step"]]
    by_model = defaultdict(list)
    for r in dist:
        by_model[r["model"]].append(r)
    models = [m for m in _models(dist) if len({r["nodes"] for r in by_model[m]}) >= 2]
    if not models:
        return
    ref = {r["model"]: r for r in summary if r["method"] == "b1" and r["ms_per_step"]}
    cols = min(2, len(models))
    rows_n = (len(models) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.0 * rows_n), squeeze=False)
    for ax, model in zip(axes.flat, models):
        series = defaultdict(list)
        for r in by_model[model]:
            if r["topology"] in ("", "star"):
                series[r["method"]].append(r)
        for m in _methods(by_model[model]):
            rs = sorted(series.get(m, []), key=lambda r: r["nodes"])
            if not rs:
                continue
            xs, ys = [r["nodes"] for r in rs], [r["ms_per_step"] for r in rs]
            ax.plot(xs, ys, color=METHOD_COLOR.get(m, "#999"), marker=METHOD_MARKER.get(m, "o"),
                    markeredgecolor="white", markeredgewidth=1, label=METHOD_NAME.get(m, m))
            _end_label(ax, xs, ys, METHOD_NAME.get(m, m).split(" (")[0], METHOD_COLOR.get(m))
        if model in ref:
            ax.axhline(ref[model]["ms_per_step"], color=TEXT2, linewidth=1, linestyle=(0, (2, 2)))
            ax.annotate("B1 (tek makine)", (ax.get_xlim()[0], ref[model]["ms_per_step"]),
                        xytext=(2, 3), textcoords="offset points", fontsize=7, color=TEXT2)
        ax.set_xticks(sorted({r["nodes"] for r in by_model[model]}))
        ax.set_title(MODEL_TR.get(model, model))
        ax.set_xlabel("düğüm sayısı")
        ax.set_ylabel("ms / adım")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.25)
        ax.legend(loc="lower left", fontsize=7)
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)
    fig.suptitle("Düğüm sayısının etkisi", x=0.02, ha="left", fontsize=11, fontweight="bold",
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out, "nodes_effect.png", made)


def make_all(res: dict, summary: list[dict], out: Path) -> list[str]:
    made: list[str] = []
    with plt.rc_context(STYLE):
        plot_time_by_model(summary, out, made)
        plot_breakdown(summary, out, made)
        plot_size_vs_time(summary, out, made)
        plot_loss_curves(res["runs"], res["histories"], out, made)
        plot_nodes_effect(summary, out, made)
    return made
