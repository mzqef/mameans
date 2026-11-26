"""Figures for the real-data MSE-vs-time (time-to-accuracy) comparison.

Reads ``results/real_time_to_accuracy.json`` (produced by
``benchmarks/run_real_time_to_accuracy.py``) and emits one figure per centroid
budget: five per-dataset MSE-vs-wall-clock panels plus a summary panel with the
equal-accuracy speed-up.

The x-axis is wall-clock time and the y-axis is held-out MSE, so the question
"cheaper *for the same accuracy*" is answered by reading horizontally, and
"more accurate within the same budget" by reading vertically.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "real_time_to_accuracy.json"
SRC_BASE = ROOT / "results" / "real_baseline_curves.json"
FIG = ROOT / "paper" / "figures"

PRETTY = {
    "sift1m": "SIFT1M (1M × 128)",
    "deep10m": "Deep10M (1M × 96)",
    "imagenet-clip": "ImageNet-CLIP (1M × 768)",
    "cohere10m": "Cohere-10M (1M × 768)",
    "nyc-taxi-4d": "NYC-Taxi-20M (20M × 4)",
}
ORDER = ["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"]

COL_EM = "#2ca02c"
COL_MA = "#6a3d9a"

# (json key, label, colour, linestyle, marker)
BASELINES = [
    ("lloyd_pp", "Lloyd-k-means++ (FP32)", "#4d4d4d", "--", None),
    ("mbkm", "Sculley-MBKM (FP32)", "#ff7f0e", "-.", None),
    ("srmbkm", "SR-MBKM O(n) (FP32)", "#d62728", ":", None),
    ("faiss_gpu", "FAISS GpuKmeans (25it)", "#17becf", "none", "D"),
    ("flash", "Flash-KMeans (25it)", "#1f77b4", "none", "^"),
    ("hamerly", "Hamerly / Ball exact pruning", "#8c564b", "none", "*"),
]


def _median_curve(runs: list[dict]) -> list[tuple[float, float, float]]:
    """(epoch, median wall-clock, median MSE) per distinct epoch budget."""
    by_ep: dict[float, list[tuple[float, float]]] = {}
    for r in runs:
        by_ep.setdefault(r["epochs"], []).append((r["time_ms"], r["test_mse"]))
    out = []
    for e in sorted(by_ep):
        t = float(np.median([x[0] for x in by_ep[e]]))
        m = float(np.median([x[1] for x in by_ep[e]]))
        out.append((e, t, m))
    return out


def _envelope(curve: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Best-so-far (anytime) envelope: the accuracy actually achieved by a budget."""
    out = []
    best = np.inf
    for e, t, m in sorted(curve, key=lambda r: r[1]):
        if m < best:
            best = m
            out.append((e, t, m))
    return out


def _baseline_points(runs: list[dict]) -> list[tuple[float, float]]:
    """Median wall-clock vs median MSE per budget, as an anytime envelope."""
    by_b: dict[float, list[tuple[float, float]]] = {}
    for r in runs:
        by_b.setdefault(r["budget"], []).append((r["time_ms"], r["test_mse"]))
    pts = [(float(np.median([x[0] for x in v])), float(np.median([x[1] for x in v])))
           for _, v in sorted(by_b.items())]
    out, best = [], np.inf
    for t, m in sorted(pts):
        if m < best:
            best = m
            out.append((t, m))
    return out


def main() -> None:
    res = json.loads(SRC.read_text())
    seeds = res["meta"]["seeds"]
    base = {}
    if SRC_BASE.exists():
        base = json.loads(SRC_BASE.read_text()).get("benchmarks", {})
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    for k in (1024, 4096):
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), constrained_layout=True)
        summary_labels, summary_speedup = [], []

        for ax, ds in zip(axes.flat, ORDER):
            cell = res["benchmarks"].get(ds, {}).get("by_k", {}).get(str(k))
            if cell is None:
                ax.set_visible(False)
                continue
            lay = cell.get("layer2")
            if lay is None:
                ax.set_visible(False)
                continue
            em_env = _envelope(_median_curve(lay["curves"]["emeans"]))
            ma_env = _envelope(_median_curve(lay["curves"]["ma"]))
            em_ep, em_t, em_m = zip(*em_env)
            ma_ep, ma_t, ma_m = zip(*ma_env)
            target = lay["reference_mse"]

            ax.axhline(target, color=COL_EM, ls=":", lw=1.3, alpha=0.7, zorder=0)
            ax.step(em_t, em_m, where="post", color=COL_EM, lw=1.8, label="Meta e-means (anytime)", zorder=3)
            ax.plot(em_t, em_m, "o", color=COL_EM, ms=5.0, zorder=4)
            ax.step(ma_t, ma_m, where="post", color=COL_MA, lw=1.8, label="MA-Means-Core (anytime)", zorder=3)
            ax.plot(ma_t, ma_m, "s", color=COL_MA, ms=5.0, zorder=4)
            # Classical baselines on the same axes (each at its own operator stack).
            base_cell = base.get(ds, {}).get("by_k", {}).get(str(k), {})
            all_x: list[float] = list(em_t) + list(ma_t)
            all_y: list[float] = list(em_m) + list(ma_m)
            for key, label, colour, ls, marker in BASELINES:
                entry = base_cell.get(key)
                if not entry:
                    continue
                pts = _baseline_points(entry["runs"])
                if not pts:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                all_x += xs
                all_y += ys
                if len(pts) > 1 and marker is None:
                    ax.step(xs, ys, where="post", color=colour, ls=ls, lw=1.3, alpha=0.9, zorder=2)
                    ax.plot(xs, ys, "o", color=colour, ms=3.4, alpha=0.9, zorder=3)
                else:
                    ax.plot(xs, ys, ls="none", marker=marker, color=colour, ms=8.5,
                            mfc="none", mew=1.5, zorder=3)

            ax.set_xscale("log")
            ax.set_xlim(min(all_x) / 1.7, max(all_x) * 1.7)

            def _tag_points(env_pts, colour, above):
                pts = [tuple(pt) for pt in env_pts]
                if len(pts) > 3:
                    idx = sorted({0, len(pts) // 2, len(pts) - 1})
                    pts = [pts[i] for i in idx]
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                lx0, lx1 = np.log10(x0), np.log10(x1)
                cut = 10 ** (lx0 + 0.62 * (lx1 - lx0))
                for e, x, y in pts:
                    if np.log10(x) > lx0 + 0.82 * (lx1 - lx0):
                        continue  # too close to the right edge: label would be clipped
                    right = x > cut
                    # flip below->above near the bottom edge, and above->below near the top edge
                    if y > y0 + 0.84 * (y1 - y0):
                        put_above = False
                    else:
                        put_above = above or (y < y0 + 0.18 * (y1 - y0))
                    ax.annotate(
                        f"{e:g}ep", (x, y), textcoords="offset points",
                        xytext=(-7 if right else 7, 8 if put_above else -11),
                        ha="right" if right else "left",
                        va="bottom" if put_above else "top",
                        fontsize=6.6, color=colour,
                    )

            _tag_points(em_env, COL_EM, above=False)
            _tag_points(ma_env, COL_MA, above=True)

            # Equal-accuracy markers: where each curve crosses the target.
            tta_em, tta_ma = lay["emeans_tta_ms_median"], lay["ma_tta_ms_median"]
            for tta, col, mk in ((tta_em, COL_EM, "o"), (tta_ma, COL_MA, "s")):
                if tta:
                    ax.plot([tta], [target], marker=mk, color=col, ms=10, mfc="none",
                            mew=1.7, zorder=4)
            verdict = ""
            if tta_em and tta_ma:
                sp = tta_em / tta_ma
                who = "MA faster" if sp >= 1.0 else "MA slower"
                verdict = (f"\nequal accuracy: {tta_em:,.0f} → {tta_ma:,.0f} ms "
                           f"({who}, {sp:.2f}\u00d7)")
                summary_labels.append(PRETTY[ds].split(" (")[0])
                summary_speedup.append(sp)

            ax.set_xscale("log")
            lo = min(min(all_y), target)
            hi = max(max(all_y), target)
            pad = 0.06 * (hi - lo + 1e-12)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel("Wall-clock time (ms, log scale)")
            ax.set_ylabel("Held-out Test MSE (anytime envelope)")
            ax.set_title(PRETTY[ds] + (verdict if tta_em and tta_ma else ""), fontsize=9.4)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        axs = axes.flat[5]
        if summary_labels:
            y = np.arange(len(summary_labels))
            bars = axs.barh(y, summary_speedup, color=[COL_MA if v >= 1 else "#bbbbbb" for v in summary_speedup])
            axs.axvline(1.0, color="#222222", ls="--", lw=1.1)
            axs.set_yticks(y)
            axs.set_yticklabels(summary_labels)
            axs.set_xscale("log")
            axs.set_xlabel("Equal-accuracy speed-up  TTA(e-means) / TTA(MA)")
            axs.set_title("Equal-accuracy time-to-accuracy")
            for b, v in zip(bars, summary_speedup):
                axs.text(v * 1.06, b.get_y() + b.get_height() / 2, f"{v:.2f}×",
                         va="center", fontsize=8.0)
            lo_x = min(0.42, min(summary_speedup) * 0.72)
            axs.set_xlim(lo_x, max(3.4, max(summary_speedup) * 1.55))
            ticks = [t for t in [0.25, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
                     if lo_x <= t <= max(3.4, max(summary_speedup) * 1.55)]
            axs.set_xticks(ticks)
            axs.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axs.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            axs.set_visible(False)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        for key, label, colour, ls, marker in BASELINES:
            handles.append(plt.Line2D([], [], color=colour, ls=ls if ls != "none" else "none",
                                      marker=marker if marker else ("o" if ls != "none" else ""),
                                      markersize=6.5))
            labels.append(label)
        fig.legend(handles, labels, loc="outside lower center", ncol=5, framealpha=0.95,
                   fontsize=8.0)

        out = FIG / f"fig5_real_time_to_accuracy_k{k}.png"
        fig.savefig(out, dpi=240, bbox_inches="tight")
        fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
