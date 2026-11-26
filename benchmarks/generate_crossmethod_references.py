"""Add non-EMA algorithm references to the two main-text cross-method figures.

The paper's main-text figures previously contrasted only `MA-Means` against
Meta `e-means`.  This script keeps those comparisons intact and overlays
reference points for the other published solvers, so every panel answers
"where do *all* the algorithms sit?" rather than "who wins a head-to-head".

It writes exactly two files, at the same pixel budget as the figures they
replace, so the 9-page main text does not grow:

  fig7_frontier_ma_vs_emeans.png  -- 10-seed epoch frontier (unchanged curves)
                                     + hollow reference markers from the
                                     same-protocol 5-seed 19-method matrix
  fig8_equal_distortion_ratio.png -- wall-clock and test-MSE ratio to 5-epoch
                                     `e-means` for every evaluated method

Nothing else is touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FRONTIER_STYLE = {
    "emeans": dict(color="#1f77b4", marker="o", label="Meta e-means (10-seed frontier)"),
    "ma": dict(color="#d62728", marker="s", label="MA-L2 (10-seed frontier)"),
}

# Reference solvers overlaid as hollow markers (5-seed medians, Table 6C).
REF_METHODS = [
    ("lloyd_pp", "Lloyd-k-means++ (25 ep)", "D", "#111111", 44),
    ("mbkm", "Sculley MBKM (5 ep)", "^", "#555555", 54),
    ("hamerly", "Hamerly exact (25 ep)", "P", "#7a5195", 62),
]

PANELS = [("sift1m", 1024), ("sift1m", 4096), ("cohere10m", 1024),
          ("cohere10m", 4096), ("imagenet-clip", 1024), ("imagenet-clip", 4096)]
TITLES = {"sift1m": "SIFT1M (128d, smooth uniform)", "deep10m": "Deep10M (96d)",
          "cohere10m": "Cohere-10M (768d, smooth uniform)",
          "imagenet-clip": "ImageNet-CLIP (768d, multimodal)",
          "nyc-taxi-4d": "NYC-Taxi (4d, heavy-tailed)"}

# Ratio panels: (json key, display label, colour, marker)
RATIO_METHODS = [
    ("ma_core_bf16", "MA-Core (5 ep)", "#d62728", "o"),
    ("ma_fast_bf16", "MA-Fast (1.4 ep)", "#ff7f0e", "s"),
    ("flash", "Flash-KMeans (25 it)", "#2ca02c", "v"),
    ("faiss_gpu", "FAISS GpuKmeans (25 it)", "#17becf", "D"),
    ("srmbkm", "SR-MBKM (3 ep)", "#8c564b", "<"),
    ("mbkm", "Sculley MBKM (5 ep)", "#9467bd", ">"),
    ("lloyd_pp", "Lloyd-k-means++ (25 ep)", "#7f7f7f", "^"),
    ("hamerly", "Hamerly exact (25 ep)", "#bcbd22", "P"),
]
DATASETS = ["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"]


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def frontier_with_references(frontier: dict, matrix: dict, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))
    for ax, (ds, k) in zip(axes.ravel(), PANELS):
        cell = frontier["benchmarks"][ds]["by_k"][str(k)]
        for method in ("emeans", "ma"):
            rows = cell[method]
            t = np.array([r["ms"] for r in rows], dtype=float)
            m = np.array([r["mse"] for r in rows], dtype=float)
            st = FRONTIER_STYLE[method]
            ax.plot(t, m, color=st["color"], marker=st["marker"], lw=2.0, ms=6,
                    label=st["label"], zorder=3, clip_on=False)
            for ti, mi, r in zip(t, m, rows):
                ax.annotate(f"{r['epochs']:g}", (ti, mi), textcoords="offset points",
                            xytext=(0, -14 if method == "ma" else 8), ha="center",
                            fontsize=7.5, color=st["color"])

        cell5 = matrix["datasets"][ds][str(k)]
        for key, label, marker, colour, size in REF_METHODS:
            rec = cell5.get(key, {})
            if rec.get("status") != "ok":
                continue
            ax.scatter([rec["time_ms_med"]], [rec["test_mse_med"]], marker=marker,
                       s=size, facecolors="none", edgecolors=colour, linewidths=1.3,
                       zorder=4, label=label, clip_on=False)

        ax.set_title(f"{TITLES[ds]}   K={k}", fontsize=11)
        ax.set_xscale("log")
        ax.set_xlabel("wall clock (ms, log scale)", fontsize=9)
        ax.set_ylabel("test distortion (MSE)", fontsize=9)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        vals = [r["mse"] for kk in ("emeans", "ma") for r in cell[kk]]
        for key, *_ in REF_METHODS:
            rec = cell5.get(key, {})
            if rec.get("status") == "ok":
                vals.append(rec["test_mse_med"])
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.30 if hi > lo else abs(lo) * 0.01
        ax.set_ylim(lo - pad * 0.5, hi + pad)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("MA-L2 vs Meta e-means epoch frontiers, with other published solvers as "
                 "reference (numbers = epoch budget; hollow markers = 5-seed medians, Table 6C)",
                 fontsize=12.5, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"fig7_frontier_ma_vs_emeans.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ratio_panels(matrix: dict, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6), sharey=True)
    ys = np.arange(len(DATASETS))[::-1]
    for ax, k in zip(axes, ("1024", "4096")):
        for yi, ds in zip(ys, DATASETS):
            cell = matrix["datasets"][ds][k]
            base = cell.get("meta_official", {})
            if base.get("status") != "ok":
                continue
            ref_t, ref_m = base["time_ms_med"], base["test_mse_med"]
            for key, label, colour, marker in RATIO_METHODS:
                rec = cell.get(key, {})
                if rec.get("status") != "ok":
                    continue
                ax.scatter(rec["time_ms_med"] / ref_t, yi, s=46, marker=marker,
                           color=colour, zorder=3, label=label if (k == "1024" and ds == DATASETS[0]) else None)
                # Dim the point when the method is also less accurate than e-means.
                if rec["test_mse_med"] > ref_m:
                    ax.scatter(rec["time_ms_med"] / ref_t, yi, s=110, marker=marker,
                               facecolors="none", edgecolors=colour, linewidths=0.7, alpha=0.35, zorder=2)
        ax.axvline(1.0, color="k", lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(f"wall clock / 5-epoch e-means  (K={k}, log)", fontsize=9.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{d}" for d in DATASETS], fontsize=9)
        ax.grid(True, which="both", axis="x", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        ax.set_ylim(-0.7, len(DATASETS) - 0.3)
    axes[0].set_ylabel("dataset (each point = one solver at its own budget)", fontsize=9.5)
    handles = [Line2D([0], [0], marker=m, color="none", markerfacecolor=c, markeredgecolor=c,
                      markersize=7, label=l) for _, l, c, m in RATIO_METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=8, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Cost of every evaluated solver relative to 5-epoch e-means "
                 "(left of the dashed line = faster; hollow ring = also lower accuracy)",
                 fontsize=11.5, y=1.045)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"fig8_equal_distortion_ratio.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", default="results/real_frontier_sweep.json")
    ap.add_argument("--matrix", default="benchmarks/real_benchmark_results_5seed.json")
    ap.add_argument("--outdir", default="results/figures")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frontier = _load(args.frontier)
    matrix = _load(args.matrix)
    frontier_with_references(frontier, matrix, outdir)
    ratio_panels(matrix, outdir)
    print(f"wrote {outdir}/fig7_frontier_ma_vs_emeans.{{png,svg}} and "
          f"fig8_equal_distortion_ratio.{{png,svg}}")

    # Emit the exact numbers used by the main-text cross-method table.
    print("\ncell | lloyd_pp | best_other | emeans | ma_core | delta%")
    for ds in DATASETS:
        for k in ("1024", "4096"):
            c = matrix["datasets"][ds][k]
            others = [(c[m]["test_mse_med"], m) for m in
                      ("lloyd_pp", "mbkm", "srmbkm", "faiss_gpu", "flash", "hamerly", "ball")
                      if c.get(m, {}).get("status") == "ok"]
            best, who = min(others)
            em = c["meta_official"]["test_mse_med"]
            ma = c["ma_core_bf16"]["test_mse_med"]
            print(f"{ds:14s} K={k}  lloyd={c['lloyd_pp']['test_mse_med']:.6g}  "
                  f"best={best:.6g}({who})  emeans={em:.6g}  ma={ma:.6g}  "
                  f"d={100*(ma-em)/em:+.3f}%")


if __name__ == "__main__":
    main()
