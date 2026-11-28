from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS = Path("results")
OUTDIR = Path("results/figures")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)


def make_fig2_frontiers() -> None:
    d = json.loads((RESULTS / "mameans2_equal_distortion.json").read_text())
    cells = [
        ("deep10m_k1024", "Deep10M ($1\\text{M}\\times 96, K{=}1024$)"),
        ("cohere10m_k1024", "Cohere-10M ($980\\text{k}\\times 768, K{=}1024$)"),
        ("imagenet-clip_k1024", "ImageNet-CLIP ($1\\text{M}\\times 768, K{=}1024$)"),
        ("imagenet-clip_k4096", "ImageNet-CLIP ($1\\text{M}\\times 768, K{=}4096$)"),
        ("nyc-taxi-4d_k1024", "NYC-Taxi-20M ($20\\text{M}\\times 4, K{=}1024$)"),
        ("nyc-taxi-4d_k4096", "NYC-Taxi-20M ($20\\text{M}\\times 4, K{=}4096$)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.4), dpi=220)
    for ax, (key, title) in zip(axes.flat, cells):
        c = d["cells"][key]
        pts = sorted([(v["time_ms"], v["mse"], float(ep)) for ep, v in c["curve"].items()], key=lambda x: x[0])
        ts = [p[0] for p in pts]
        ms = [p[1] for p in pts]
        eps = [p[2] for p in pts]
        ax.plot(ts, ms, "-o", color="#c0392b", lw=2.0, ms=5.0, label="MA-Means (1–7 ep)")
        for t, m, ep in zip(ts, ms, eps):
            if ep in (1.0, 3.0, 5.0):
                ax.annotate(f"{int(ep)}ep", (t, m), textcoords="offset points", xytext=(3, 4), fontsize=7.2, color="#922b21")
        # 5-epoch Official e-means reference point & horizontal line
        ax.axhline(c["target_mse"], ls="--", color="#2471a3", lw=1.2, alpha=0.85)
        ax.scatter([c["em5_time_ms"]], [c["target_mse"]], marker="s", s=55, color="#1f618d", zorder=5, label="e-means (5 ep)")
        sp = c.get("equal_distortion_speedup")
        if sp is not None:
            prefix = ">" if c.get("met_at_1ep") else ""
            ax.text(
                0.97,
                0.93,
                f"Eq-MSE: {prefix}{sp:.2f}×",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#c0392b", lw=0.7),
            )
        ax.set_title(title, fontsize=9.2)
        ax.set_xlabel("Wall-clock time (ms)")
        ax.set_ylabel("Held-out Test MSE")
        ax.grid(True, ls=":", alpha=0.35)
    axes.flat[0].legend(loc="lower left", frameon=True, framealpha=0.9)
    fig.tight_layout(pad=1.0)
    fig.savefig(OUTDIR / "fig2_v2_frontiers.png", dpi=240)
    plt.close(fig)


def make_fig3_10seed_summary() -> None:
    d = json.loads((RESULTS / "mameans2_real_10seed.json").read_text())
    order = [
        ("sift1m_k1024", "SIFT1M\nK=1024"),
        ("sift1m_k4096", "SIFT1M\nK=4096"),
        ("deep10m_k1024", "Deep10M\nK=1024"),
        ("deep10m_k4096", "Deep10M\nK=4096"),
        ("cohere10m_k1024", "Cohere\nK=1024"),
        ("cohere10m_k4096", "Cohere\nK=4096"),
        ("imagenet-clip_k1024", "CLIP\nK=1024"),
        ("imagenet-clip_k4096", "CLIP\nK=4096"),
        ("nyc-taxi-4d_k1024", "NYC-20M\nK=1024"),
        ("nyc-taxi-4d_k4096", "NYC-20M\nK=4096"),
    ]
    labels = [lbl for _, lbl in order]
    t_ratios_5 = []
    t_ratios_3 = []
    mse_deltas_5 = []
    for k, _ in order:
        c = d["cells"][k]
        em_t = c["e_means_5ep"]["time_ms_med"]
        t_ratios_5.append(c["ma2_5ep"]["time_ms_med"] / em_t)
        t_ratios_3.append(c["ma2_3ep"]["time_ms_med"] / em_t)
        mse_deltas_5.append(c["ma2_5ep_vs_emeans"]["delta_pct"])

    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.6), dpi=220)

    ax1.bar(x - w / 2, t_ratios_3, width=w, color="#e67e22", label="MA-Means (3 ep)")
    ax1.bar(x + w / 2, t_ratios_5, width=w, color="#c0392b", label="MA-Means (5 ep)")
    ax1.axhline(1.0, ls="--", color="#2c3e50", lw=1.1, label="e-means (5 ep) parity")
    for xi, v in zip(x + w / 2, t_ratios_5):
        ax1.text(xi, v + 0.02, f"{v:.2f}×", ha="center", va="bottom", fontsize=7.0, color="#922b21")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Wall-clock ratio vs. 5-ep e-means (↓ faster)")
    ax1.set_title("(a) Wall-Clock Ratio Across All 10 Public Cells (10 Seeds)")
    ax1.set_ylim(0, max(t_ratios_5) * 1.18)
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", ls=":", alpha=0.35)

    # Panel (b): MSE delta on embeddings (first 8) + inset/annotation for NYC-Taxi (-55% to -64%)
    emb_x = np.arange(8)
    emb_deltas = mse_deltas_5[:8]
    colors = ["#27ae60" if v < 0 else "#7f8c8d" for v in emb_deltas]
    ax2.bar(emb_x, emb_deltas, width=0.55, color=colors)
    ax2.axhline(0.0, color="#2c3e50", lw=0.9)
    for xi, v in zip(emb_x, emb_deltas):
        va = "top" if v < 0 else "bottom"
        off = -0.02 if v < 0 else 0.015
        ax2.text(xi, v + off, f"{v:+.2f}%", ha="center", va=va, fontsize=7.2, fontweight="bold" if v < -0.1 else "normal")
    ax2.set_xticks(emb_x)
    ax2.set_xticklabels(labels[:8], fontsize=7.6)
    ax2.set_ylabel("Held-out Test MSE Δ vs. 5-ep e-means (↓ better)")
    ax2.set_title("(b) Embedding MSE Δ (NYC-20M: −55% to −64%, off-scale)")
    ax2.set_ylim(min(emb_deltas) * 1.28, max(0.14, max(emb_deltas) * 1.5))
    ax2.grid(axis="y", ls=":", alpha=0.35)

    fig.tight_layout(pad=1.0)
    fig.savefig(OUTDIR / "fig3_v2_10seed_summary.png", dpi=240)
    plt.close(fig)


def make_fig4_scaling() -> None:
    d = json.loads((RESULTS / "mameans2_scaling_10m.json").read_text())
    grid = d["deep10m_grid"]
    ns = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 9_970_000]
    ns_m = [n / 1e6 for n in ns]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), dpi=220)

    # (a) Deep10M K=1024 and K=4096 wall-clock ratio vs e-means
    ax = axes[0]
    for k, col, mk in [(1024, "#c0392b", "o"), (4096, "#8e44ad", "s")]:
        r5 = [grid[f"k{k}_n{n}"]["ma2_5ep"]["time_ms_med"] / grid[f"k{k}_n{n}"]["em5"]["time_ms_med"] for n in ns]
        r3 = [grid[f"k{k}_n{n}"]["ma2_3ep"]["time_ms_med"] / grid[f"k{k}_n{n}"]["em5"]["time_ms_med"] for n in ns]
        ax.plot(ns_m, r5, f"-{mk}", color=col, lw=2.0, label=f"MA-Means 5ep (K={k})")
        ax.plot(ns_m, r3, f"--{mk}", color=col, lw=1.4, alpha=0.75, label=f"MA-Means 3ep (K={k})")
    ax.axhline(1.0, ls=":", color="#2c3e50", lw=1.1)
    ax.set_xlabel("Rows $n$ (millions)")
    ax.set_ylabel("Wall-clock ratio vs. 5-ep e-means")
    ax.set_title("(a) Deep10M Row-Count Scaling ($1\\text{M}\\to 10\\text{M}$)")
    ax.set_ylim(0.3, 1.15)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, ls=":", alpha=0.35)

    # (b) Marginal per-row epoch cost tau_row (ns/row) at K=1024
    ax = axes[1]
    t_em = [grid[f"k1024_n{n}"]["tau_em_ns"] for n in ns]
    t_m2 = [grid[f"k1024_n{n}"]["tau_ma2_ns"] for n in ns]
    ax.plot(ns_m, t_em, "-s", color="#1f618d", lw=2.0, label="e-means (K=1024)")
    ax.plot(ns_m, t_m2, "-o", color="#c0392b", lw=2.0, label="MA-Means (K=1024)")
    ax.set_xlabel("Rows $n$ (millions)")
    ax.set_ylabel("Marginal epoch cost $\\tau_{\\mathrm{row}}$ (ns/row)")
    ax.set_title("(b) Per-Row Marginal Cost ($K{=}1024$)")
    ax.legend(fontsize=8.0)
    ax.grid(True, ls=":", alpha=0.35)

    # (c) 10M synthetic suites: MSE reduction & time ratio
    ax = axes[2]
    syn = d["synthetic_10m"]
    skinds = ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]
    slabels = ["Balanced\n10M", "Zipf\n10M", "Stretched\n10M", "MultiScale\n10M"]
    msed = [-syn[k]["ma2_vs_em5"]["delta_pct"] for k in skinds]
    tr = [syn[k]["time_ratio"] for k in skinds]
    x = np.arange(len(skinds))
    bars = ax.bar(x, msed, width=0.55, color="#27ae60")
    for xi, v, r in zip(x, msed, tr):
        ax.text(xi, v + 1.5, f"-{v:.1f}%\n({r:.2f}× t)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=7.8)
    ax.set_ylabel("Test MSE Reduction vs. e-means (%)")
    ax.set_title("(c) $n=10\\text{M}$ Synthetic Suites (All Faster + Lower MSE)")
    ax.set_ylim(0, max(msed) * 1.24)
    ax.grid(axis="y", ls=":", alpha=0.35)

    fig.tight_layout(pad=1.0)
    fig.savefig(OUTDIR / "fig4_v2_scaling.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    OUTDIR = args.outdir
    OUTDIR.mkdir(parents=True, exist_ok=True)
    make_fig2_frontiers()
    make_fig3_10seed_summary()
    make_fig4_scaling()
    print("Generated figures in", OUTDIR)
