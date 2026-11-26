from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



def _place_labels(ax, items, fontsize=7.6):
    """Greedy, deterministic label placement with leader offset candidates.

    ``items`` is a list of ``(x, y, text, color)``.  For every label the first
    candidate offset whose bounding box collides with neither an already placed
    label nor a data marker is used, so the annotations can never wander outside
    the axes (unlike physics-based de-overlap solvers).
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bb = ax.get_window_extent(renderer)
    occupied = []
    for x, y, _txt, _col in items:
        px, py = ax.transData.transform((x, y))
        occupied.append(matplotlib.transforms.Bbox.from_extents(px - 6, py - 6, px + 6, py + 6))

    candidates = [
        (11, 7), (11, -16), (-11, 7), (-11, -16),
        (11, 22), (11, -31), (-11, 22), (-11, -31),
        (24, 0), (-24, 0), (0, 19), (0, -25),
        (30, 26), (30, -34), (-30, 26), (-30, -34),
        (11, 34), (11, -43), (-11, 34), (-11, -43),
        (44, 40), (44, -48), (-44, 40), (-44, -48),
    ]
    for x, y, txt, col in items:
        chosen = None
        for dx, dy in candidates:
            t = ax.annotate(txt, (x, y), textcoords="offset points", xytext=(dx, dy),
                            fontsize=fontsize, color=col,
                            ha="left" if dx >= 0 else "right",
                            va="bottom" if dy >= 0 else "top")
            bb = t.get_window_extent(renderer).expanded(1.06, 1.2)
            inside = (bb.x0 >= axes_bb.x0 and bb.x1 <= axes_bb.x1
                      and bb.y0 >= axes_bb.y0 and bb.y1 <= axes_bb.y1)
            if inside and not any(bb.overlaps(o) for o in occupied):
                chosen = (t, bb)
                break
            t.remove()
        if chosen is None:
            # Fall back to the first candidate that at least stays inside the axes.
            for dx, dy in candidates:
                t = ax.annotate(txt, (x, y), textcoords="offset points", xytext=(dx, dy),
                                fontsize=fontsize, color=col,
                                ha="left" if dx >= 0 else "right",
                                va="bottom" if dy >= 0 else "top")
                bb = t.get_window_extent(renderer).expanded(1.06, 1.2)
                if (bb.x0 >= axes_bb.x0 and bb.x1 <= axes_bb.x1
                        and bb.y0 >= axes_bb.y0 and bb.y1 <= axes_bb.y1):
                    chosen = (t, bb)
                    break
                t.remove()
        if chosen is None:
            t = ax.annotate(txt, (x, y), textcoords="offset points", xytext=(11, 7),
                            fontsize=fontsize, color=col, ha="left", va="bottom")
            chosen = (t, t.get_window_extent(renderer).expanded(1.06, 1.2))
        occupied.append(chosen[1])


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "benchmarks" / "benchmark_results.json"
    fig_dir = root / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    res = json.loads(data_path.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 120,
            "savefig.bbox": "tight",
        }
    )

    # =========================================================================
    # FIGURE 1: Memory Table Scaling (Empirical Linear + Billion-Scale Log-Log)
    # =========================================================================
    s4 = res["suite4_memory_scaling"]
    n_vals = np.array([row["n"] for row in s4], dtype=float)
    sr_kb = np.array([row["srmbkm_on_kb"] for row in s4], dtype=float)
    win8_kb = np.array([row["window8_centroids_kb"] for row in s4], dtype=float)
    ma_i8_kb = np.array([row["mameans_full_int8_kb"] for row in s4], dtype=float)
    ma_py_kb = np.array([row["mameans_full_pyth_kb"] for row in s4], dtype=float)
    ma_fast_kb = np.array([row["mameans_fast_kb"] for row in s4], dtype=float)
    meta_kb = np.array([row["meta_emeans_kb"] for row in s4], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)

    ax1.plot(n_vals / 1e3, sr_kb, "o-", color="#d62728", lw=2.2, label="SR-MBKM O(n) Per-Sample Table")
    ax1.plot(n_vals / 1e3, win8_kb, "--", color="#7f7f7f", lw=1.8, label="Naive 8-Round Centroid Window")
    ax1.plot(n_vals / 1e3, ma_i8_kb, "s-", color="#1f77b4", lw=2.2, label="MA-Means-Full (INT8-Chord, P<=4096)")
    ax1.plot(n_vals / 1e3, ma_py_kb, "^-", color="#2ca02c", lw=2.0, label="MA-Means-Full (Pyth-Sketch32, P<=4096)")
    ax1.plot(n_vals / 1e3, ma_fast_kb, "d-", color="#9467bd", lw=2.0, label="MA-Means-Fast (M_cluster only)")
    ax1.plot(n_vals / 1e3, meta_kb, ":", color="#8c564b", lw=1.6, label="Meta e-means (N_j scalar only)")
    ax1.axhline(512.0, color="#111111", ls="-.", lw=1.1, alpha=0.65, label="1x FP32 Centroid Matrix (512 KB)")

    ax1.set_xlabel("Dataset Size n (thousands of vectors, d=128, k=1024)")
    ax1.set_ylabel("Auxiliary Memory Table Size (KB)")
    ax1.set_title("(a) Measured Auxiliary Memory Footprint (n = 25k to 1M)")
    ax1.set_ylim(0, 4450)

    # Panel (b): Analytical + Empirical Log-Log Projection up to n = 10^10 (DINO10B scale)
    n_ext = np.logspace(4.4, 10.0, 200)
    sr_mb = (n_ext * 4.0 + 1024 * 4.0) / (1024.0**2)
    ma_i8_mb = np.full_like(n_ext, ma_i8_kb[-1] / 1024.0)
    ma_py_mb = np.full_like(n_ext, ma_py_kb[-1] / 1024.0)
    ma_fast_mb = np.full_like(n_ext, ma_fast_kb[-1] / 1024.0)

    ax2.loglog(n_ext, sr_mb, "-", color="#d62728", lw=2.3, label="SR-MBKM O(n) Table (37.3 GB @ n=10B)")
    ax2.loglog(n_vals, sr_kb / 1024.0, "o", color="#d62728", ms=5)
    ax2.loglog(n_ext, ma_i8_mb, "-", color="#1f77b4", lw=2.2, label="MA-Means-Full INT8-Chord (0.74 MB ceiling)")
    ax2.loglog(n_vals, ma_i8_kb / 1024.0, "s", color="#1f77b4", ms=5)
    ax2.loglog(n_ext, ma_py_mb, "--", color="#2ca02c", lw=2.0, label="MA-Means-Full Pyth-Sketch32 (0.64 MB ceiling)")
    ax2.loglog(n_ext, ma_fast_mb, "-.", color="#9467bd", lw=2.0, label="MA-Means-Fast M_cluster (0.16 MB flat)")
    ax2.set_xlabel("Dataset Size n (log scale, d=128, k=1024, max_tiles=4096)")
    ax2.set_ylabel("Auxiliary Memory Table Size (MB, log scale)")
    ax2.set_title("(b) Asymptotic O(1)-in-n Boundedness vs O(n) Linear Growth")

    handles1, labels1 = ax1.get_legend_handles_labels()
    fig.legend(handles1, labels1, loc="outside lower center", ncol=4,
               framealpha=0.95, fontsize=8.2)
    fig.savefig(fig_dir / "fig1_memory_scaling.svg")
    fig.savefig(fig_dir / "fig1_memory_scaling.png", dpi=240)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 2x2 Per-Dataset Speed-Quality Pareto (Operator-Neutral PyTorch FP32)
    # =========================================================================
    s1 = res["suite1_main"]
    titles = {
        "gaussian_balanced": "(a) Balanced Isotropic GMM (n=200k, D=128, K=1024)",
        "gaussian_zipf": "(b) Zipf Power-Law GMM (n=200k, D=128, K=1024)",
        "stretched_embedding": "(c) Stretched Hierarchical Embedding (i^-1 spectrum)",
        "multiscale_trap": "(d) Multi-Scale Super-Blob Local-Minima Trap",
    }
    fig2, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), constrained_layout=True)

    # Only *same-configuration* budgets are joined; MA-Fast and MA-Full are two
    # different solvers and must never be connected as if they formed one curve.
    families = [
        ("Sculley-MBKM", ["Sculley-MBKM (3ep)", "Sculley-MBKM (5ep)"],
         "#ff7f0e", "v", "Sculley-MBKM"),
        ("Meta e-means", ["Meta e-means (3ep)", "Meta e-means (5ep, default)"],
         "#2ca02c", "o", "Meta e-means"),
        ("MA-Means-Fast", ["MA-Means-Fast (1.0ep)", "MA-Means-Fast (1.4ep)"],
         "#1f77b4", "*", "MA-Means-Fast"),
        ("MA-Means-Full", ["MA-Means (3.0ep)", "MA-Means (5.0ep)"],
         "#9467bd", "s", "MA-Means-Full"),
    ]
    singles = [
        ("Lloyd-Random (25ep)", "#7f7f7f", "X", "Lloyd-Random (25ep)"),
        ("Lloyd-k-means++ (25ep)", "#222222", "P", "Lloyd-k-means++ (25ep)"),
        ("SR-MBKM O(n) (3ep)", "#d62728", "D", "SR-MBKM O(n) (3ep)"),
    ]

    for ax, kind in zip(axes.flat, ["gaussian_balanced", "gaussian_zipf",
                                    "stretched_embedding", "multiscale_trap"]):
        d_k = s1[kind]
        texts = []

        # Equal-accuracy reference: the 5-epoch e-means operating point.
        ref = d_k["Meta e-means (5ep, default)"]
        ax.axhline(ref["test_mse_med"], color="#2ca02c", ls=":", lw=1.2, alpha=0.55, zorder=0)
        ax.axvline(ref["time_ms"], color="#2ca02c", ls=":", lw=1.2, alpha=0.4, zorder=0)


        for _, members, col, mk, name in families:
            xs = [d_k[m]["time_ms"] for m in members]
            ys = [d_k[m]["test_mse_med"] for m in members]
            # Trajectory arrow pointing towards the larger epoch budget.
            ax.annotate(
                "", xy=(xs[-1], ys[-1]), xytext=(xs[0], ys[0]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, alpha=0.65,
                                shrinkA=7, shrinkB=7, mutation_scale=11),
                zorder=1,
            )
            for m, x, y in zip(members, xs, ys):
                rec = d_k[m]
                ax.errorbar(x, y, yerr=rec["test_mse_std"], fmt=mk, color=col,
                            markersize=11.0 if mk == "*" else 8.2, capsize=3,
                            zorder=3, markeredgecolor="white", markeredgewidth=0.6)
            ep = members[-1].split("(")[-1].rstrip(")")
            ep = ep.replace(", default", "")
            texts.append((xs[-1], ys[-1], f"{name} {ep}", col))

        for m, col, mk, name in singles:
            rec = d_k[m]
            ax.errorbar(rec["time_ms"], rec["test_mse_med"], yerr=rec["test_mse_std"],
                        fmt=mk, color=col, markersize=8.2, capsize=3, zorder=3,
                        markeredgecolor="white", markeredgewidth=0.6)
            texts.append((rec["time_ms"], rec["test_mse_med"], name, col))

        _place_labels(ax, texts)

        ax.set_xscale("log")
        ax.set_xticks([30, 50, 100, 200, 300])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Operator-Neutral PyTorch FP32 Wall-Clock Time (ms, log scale)")
        ax.set_ylabel("Held-Out Test MSE (FP64 exact, lower is better)")
        ax.set_title(titles[kind])

    handles = [plt.Line2D([], [], marker=mk, color=col, ls="none", markersize=9,
                          label=name) for _, _, col, mk, name in families]
    handles += [plt.Line2D([], [], marker=mk, color=col, ls="none", markersize=9,
                           label=name) for _, col, mk, name in singles]
    handles.append(plt.Line2D([], [], color="#2ca02c", ls=":", lw=1.4,
                              label="e-means 5ep equal-accuracy target"))
    handles.append(plt.Line2D([], [], color="#666666", ls="-", lw=1.3, marker=">",
                              markersize=6, label="same-solver epoch trajectory"))
    fig2.legend(handles=handles, loc="outside upper center", ncol=4, framealpha=0.95, fontsize=8.2)
    fig2.savefig(fig_dir / "fig2_pareto_4datasets.svg")
    fig2.savefig(fig_dir / "fig2_pareto_4datasets.png", dpi=240)
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: Checkpoint Mode Audit & Large-Scale Layer-1 vs Layer-2 Scaling
    # =========================================================================
    s5 = res["suite5_ckpt_modes"]
    s3 = res["suite3_scale_hetero"]["stretched_embedding"]

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    ds_keys = ["gaussian_balanced", "multiscale_trap", "stretched_embedding", "gaussian_zipf"]
    ds_labels = ["Balanced\nGMM", "Multi-Scale\nTrap", "Stretched\nEmbedding", "Zipf\nGMM"]
    x_pos = np.arange(len(ds_keys))
    width = 0.25

    for idx_m, (m_key, m_lbl, col) in enumerate(
        [
            ("fp32_chord", f"FP32-Chord ({s5['gaussian_balanced']['fp32_chord']['mem_kb']:,.1f} KB)", "#7f7f7f"),
            ("int8_chord", f"INT8-Chord + Exact Eps ({s5['gaussian_balanced']['int8_chord']['mem_kb']:,.1f} KB)", "#1f77b4"),
            ("pyth_sketch", f"Pyth-Sketch32 + Path-Sum ({s5['gaussian_balanced']['pyth_sketch']['mem_kb']:,.1f} KB)", "#2ca02c"),
        ]
    ):
        vals = [s5[k][m_key]["byp_ep_med"] for k in ds_keys]
        errs = [s5[k][m_key]["byp_ep_std"] for k in ds_keys]
        ax3a.bar(x_pos + (idx_m - 1) * width, vals, width, yerr=errs, capsize=3, color=col, label=m_lbl, alpha=0.9)

    ax3a.set_xticks(x_pos)
    ax3a.set_xticklabels(ds_labels)
    ax3a.set_ylabel("Exact Zero-Error Bypassed Epochs (out of 5.0 ep)")
    ax3a.set_title("(a) Deterministic Checkpoint Representation Audit (10 Seeds)")
    ax3a.legend(loc="upper right", framealpha=0.92)

    # Panel (b): Large-scale n=500k, d=256, k=4096 Speed vs Test MSE across Layer 1 & Layer 2
    s3_items = [
        ("Lloyd-Random (25ep, FP32)", "Lloyd 25ep\n[L1 FP32]", "#7f7f7f"),
        ("Meta e-means (5ep, FP32)", "e-means 5ep\n[L1 FP32]", "#2ca02c"),
        ("MA-Means-Fast (1.4ep, FP32)", "MA-Fast 1.4ep\n[L1 FP32]", "#1f77b4"),
        ("MA-Means-Full (5ep, Sync FP32)", "MA-Full 5ep\n[L1 FP32]", "#6a3d9a"),
        ("Meta e-means (5ep, Triton BF16)", "e-means 5ep\n[L2 BF16]", "#66c2a5"),
        ("MA-Means-Fast (1.4ep, Triton BF16)", "MA-Fast 1.4ep\n[L2 BF16]", "#08519c"),
        ("MA-Means-Full (5ep, Async HeteroCPU+GPU BF16)", "MA-Full 5ep\n[L2 Hetero]", "#9467bd"),
    ]
    names_b = [it[1] for it in s3_items]
    times_b = [s3[it[0]]["time_ms"] for it in s3_items]
    mses_b = [s3[it[0]]["test_mse_med"] for it in s3_items]
    cols_b = [it[2] for it in s3_items]

    xb = np.arange(len(s3_items))
    bars = ax3b.bar(xb, times_b, width=0.56, color=cols_b, alpha=0.88)
    ax3b.axvline(3.5, color="#222222", ls="--", lw=1.2, alpha=0.75)
    ax3b.text(1.5, 3100, "Layer 1: Operator-Neutral FP32", ha="center", fontsize=8.2, fontweight="bold")
    ax3b.text(5.0, 3100, "Layer 2: Triton BF16 + HeteroCPU", ha="center", fontsize=8.2, fontweight="bold")
    ax3b.set_yscale("log")
    ax3b.set_xticks(xb)
    ax3b.set_xticklabels(names_b, fontsize=7.6)
    ax3b.set_ylabel("Wall-Clock Time (ms, log scale)")
    ax3b.set_title("(b) Stretched Embedding (n=500k, d=256, k=4096, 10 Seeds)")
    for bar, t_v, mse_v in zip(bars, times_b, mses_b):
        ax3b.text(
            bar.get_x() + bar.get_width() / 2.0,
            t_v * 1.12,
            f"{t_v:.0f}ms\nMSE:{mse_v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    ax3b.set_ylim(25, 5200)

    fig3.savefig(fig_dir / "fig3_ckpt_modes_and_scale.svg")
    fig3.savefig(fig_dir / "fig3_ckpt_modes_and_scale.png", dpi=240)
    plt.close(fig3)

    # =========================================================================
    # FIGURE 4: 5-Seed Headline at K=4096, D=256 Across All 4 Datasets (L1 vs L2)
    # =========================================================================
    s3_l1 = res["suite3_layer1_fp32_k4096"]
    s3_l2 = res["suite3_layer2_hetero_k4096"]
    titles4 = {
        "gaussian_balanced": "(a) Balanced Isotropic GMM (n=500k, D=256, K=4096)",
        "gaussian_zipf": "(b) Zipf Power-Law GMM (n=500k, D=256, K=4096)",
        "stretched_embedding": "(c) Stretched Embedding (n=500k, D=256, K=4096)",
        "multiscale_trap": "(d) Multi-Scale Trap (n=500k, D=256, K=4096)",
    }
    fig4, axes4 = plt.subplots(2, 2, figsize=(12.4, 8.8), constrained_layout=True)
    l1_plot = [
        ("Lloyd-Random (25ep, FP32)", "X", "#7f7f7f", "L1: Lloyd-Random (25ep FP32)", "Lloyd"),
        ("Sculley-MBKM (5ep, FP32)", "v", "#ff7f0e", "L1: Sculley-MBKM (5ep FP32)", "Sculley"),
        ("SR-MBKM O(n) (3ep, FP32)", "D", "#d62728", "L1: SR-MBKM O(n) (3ep FP32)", "SR-MBKM"),
        ("Meta e-means (5ep, FP32)", "o", "#2ca02c", "L1: Meta e-means (5ep FP32)", "e-means(FP32)"),
        ("MA-Means-Fast (1.4ep, FP32)", "*", "#1f77b4", "L1: MA-Means-Fast (1.4ep FP32)", "MA-Fast(FP32)"),
        ("MA-Means-Full (5ep, Sync FP32)", "s", "#6a3d9a", "L1: MA-Means-Full (5ep Sync FP32)", "MA-Full(FP32)"),
    ]
    l2_plot = [
        ("Meta e-means (5ep, Triton BF16)", "^", "#66c2a5", "L2: Meta e-means (5ep Triton BF16)", "e-means(BF16)"),
        ("MA-Means-Fast (1.4ep, Triton BF16)", "P", "#08519c", "L2: MA-Means-Fast (1.4ep Triton BF16)", "MA-Fast(BF16)"),
        ("MA-Means-Full (5ep, Sync GPU, Triton BF16)", "d", "#b2abd2", "L2: MA-Means-Full (5ep Sync BF16)", None),
        ("MA-Means-Full (5ep, Async HeteroCPU+GPU BF16)", "h", "#e31a1c", "L2: MA-Means-Full (5ep Async Hetero)", None),
    ]

    for ax, kind in zip(axes4.flat, ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]):
        d_l1 = s3_l1[kind]
        d_l2 = s3_l2[kind]
        texts4: list = []
        for key, mk, col, lbl, tag in l1_plot:
            r = d_l1[key]
            ax.errorbar(
                r["time_ms"],
                r["test_mse_med"],
                yerr=min(r["test_mse_std"], 12.0),
                fmt=mk,
                color=col,
                markersize=9.5 if mk == "*" else 7.5,
                capsize=3,
                label=lbl if kind == "gaussian_balanced" else None,
            )
            if tag:
                lbl_txt = f"Sculley (±{r['test_mse_std']:.1f}!)" if (kind == "multiscale_trap" and tag == "Sculley") else tag
                texts4.append((r["time_ms"], r["test_mse_med"], lbl_txt, col))
        for key, mk, col, lbl, tag in l2_plot:
            r = d_l2[key]
            ax.errorbar(
                r["time_ms"],
                r["test_mse_med"],
                yerr=min(r["test_mse_std"], 12.0),
                fmt=mk,
                color=col,
                markersize=8.0,
                capsize=3,
                label=lbl if kind == "gaussian_balanced" else None,
            )
            if tag:
                texts4.append((r["time_ms"], r["test_mse_med"], tag, col))
        ax.set_xscale("log")
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.06 * (y1 - y0))
        _place_labels(ax, texts4)
        ax.set_xlabel("Wall-Clock Time (ms, log scale)")
        ax.set_ylabel("Held-Out Test MSE (FP64 exact, 10-seed median ± std)")
        ax.set_title(titles4[kind])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    handles4, labels4 = axes4[0, 0].get_legend_handles_labels()
    fig4.legend(handles4, labels4, loc="outside upper center", ncol=5, framealpha=0.95, fontsize=8.0)
    fig4.savefig(fig_dir / "fig4_k4096_headline_4datasets.svg")
    fig4.savefig(fig_dir / "fig4_k4096_headline_4datasets.png", dpi=240)
    plt.close(fig4)
    print(f"Generated 4 figures in {fig_dir}")


if __name__ == "__main__":
    main()
