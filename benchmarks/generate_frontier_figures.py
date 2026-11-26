"""Render the MA-Means vs Meta e-means epoch-grid frontier as PNG + SVG.

Each panel plots test distortion against steady-state wall clock; every marker is
one epoch budget with its epoch count annotated, so the curve -- not a single
5-epoch point -- carries the comparison.  A shared log scale on the y axis makes
sub-percent differences visible across datasets of very different absolute MSE.

Usage:
    python benchmarks/generate_frontier_figures.py [--input results/real_frontier_sweep.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {
    "emeans": dict(color="#1f77b4", marker="o", label="Meta e-means (official)"),
    "ma": dict(color="#d62728", marker="s", label="MA-L2 (Kalman + O(K) revival, BF16 graph)"),
}
PANELS = [("sift1m", 1024), ("sift1m", 4096), ("cohere10m", 1024),
          ("cohere10m", 4096), ("imagenet-clip", 1024), ("imagenet-clip", 4096)]
TITLES = {"sift1m": "SIFT1M (128d, smooth uniform)", "deep10m": "Deep10M (96d)",
          "cohere10m": "Cohere-10M (768d, smooth uniform)",
          "imagenet-clip": "ImageNet-CLIP (768d, multimodal)",
          "nyc-taxi-4d": "NYC-Taxi (4d, heavy-tailed)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/real_frontier_sweep.json")
    ap.add_argument("--outdir", default="results/figures")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text())
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))
    for ax, (ds, k) in zip(axes.ravel(), PANELS):
        cell = data["benchmarks"][ds]["by_k"][str(k)]
        for method in ("emeans", "ma"):
            rows = cell[method]
            t = np.array([r["ms"] for r in rows], dtype=float)
            m = np.array([r["mse"] for r in rows], dtype=float)
            st = STYLE[method]
            ax.plot(t, m, color=st["color"], marker=st["marker"], lw=2.0, ms=6,
                    label=st["label"], zorder=3, clip_on=False)
            for ti, mi, r in zip(t, m, rows):
                ax.annotate(f"{r['epochs']:g}", (ti, mi), textcoords="offset points",
                            xytext=(0, -14 if method == "ma" else 8), ha="center",
                            fontsize=7.5, color=st["color"])
        ax.set_title(f"{TITLES[ds]}   K={k}", fontsize=11)
        ax.set_xlabel("wall clock (ms, min-of-3 steady state)", fontsize=9)
        ax.set_ylabel("test distortion (MSE, 10-seed mean)", fontsize=9)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        lo = min(min(r["mse"] for r in cell[k2]) for k2 in ("emeans", "ma"))
        hi = max(max(r["mse"] for r in cell[k2]) for k2 in ("emeans", "ma"))
        pad = (hi - lo) * 0.30 if hi > lo else abs(lo) * 0.01
        ax.set_ylim(lo - pad * 0.5, hi + pad)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("MA-L2 vs Meta e-means across smooth-uniform (R1) and multimodal (R2) regimes "
                 "(numbers = epoch budget)", fontsize=12.5, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    for ext in ("png", "svg"):
        fig.savefig(outdir / f"fig7_frontier_ma_vs_emeans.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Equal-distortion time-to-accuracy panel: time needed to reach each
    # e-means distortion level, ratio MA / e-means.
    fig2, ax = plt.subplots(figsize=(9.5, 4.6))
    for (ds, k) in PANELS:
        cell = data["benchmarks"][ds]["by_k"][str(k)]
        base = [(r["ms"], r["mse"]) for r in cell["emeans"]]
        other = sorted(((r["ms"], r["mse"]) for r in cell["ma"]))
        ratios, x = [], []
        for t_em, tgt in base:
            t_ma = None
            for (t0, m0), (t1, m1) in zip(other, other[1:]):
                if m1 <= tgt <= m0 and m0 != m1:
                    t_ma = t0 + (m0 - tgt) / (m0 - m1) * (t1 - t0)
                    break
            if t_ma is not None:
                x.append(t_em)
                ratios.append(t_ma / t_em)
        if ratios:
            ax.plot(x, ratios, marker="o", ms=4, lw=1.6, label=f"{ds} K={k}")
    ax.axhline(1.0, color="k", lw=1.0, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("target-distortion budget: e-means wall clock to reach it (ms)", fontsize=9)
    ax.set_ylabel("MA-Means / e-means time to that distortion", fontsize=9)
    ax.set_title("Equal-distortion time ratio (<1 means MA-Means reaches the same distortion sooner)",
                 fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, ncol=2)
    fig2.tight_layout()
    for ext in ("png", "svg"):
        fig2.savefig(outdir / f"fig8_equal_distortion_ratio.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {outdir}/fig7_frontier_ma_vs_emeans.{{png,svg}} and fig8_equal_distortion_ratio.{{png,svg}}")


if __name__ == "__main__":
    main()
