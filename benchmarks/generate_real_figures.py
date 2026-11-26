#!/usr/bin/env python
"""Render publication figures from the real-world benchmark JSON outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHORT = {
    "lloyd_pp": "Lloyd++",
    "lloyd_rand": "Lloyd-R",
    "mbkm": "MBKM",
    "srmbkm": "SR-MBKM",
    "meta_port": "Meta (FP32)",
    "meta_port_bf16": "Meta (BF16)",
    "meta_official": "Meta (official)",
    "faiss_gpu": "FAISS GPU",
    "faiss_cpu": "FAISS CPU",
    "flash": "Flash-KMeans",
    "elkan": "Elkan",
    "hamerly": "Hamerly",
    "ball": "Ball",
    "ma_fast": "MA-Fast (FP32)",
    "ma_core": "MA-Core (FP32)",
    "ma_full": "MA-Full (FP32)",
    "ma_full_hetero": "MA-Full+Hetero",
    "ma_fast_bf16": "MA-Fast (BF16)",
    "ma_core_bf16": "MA-Core (BF16)",
    "ma_full_bf16": "MA-Full (BF16)",
}

PALETTE = {
    "ma_fast": "#d62728",
    "ma_core": "#8b0000",
    "ma_core_bf16": "#ff1744",
    "ma_full": "#9467bd",
    "ma_full_bf16": "#6a1b9a",
    "ma_full_hetero": "#8c564b",
    "ma_fast_bf16": "#e377c2",
    "meta_port": "#1f77b4",
    "meta_port_bf16": "#0288d1",
    "meta_official": "#17becf",
    "lloyd_pp": "#7f7f7f",
    "lloyd_rand": "#bcbd22",
    "mbkm": "#ff7f0e",
    "srmbkm": "#2ca02c",
    "faiss_gpu": "#000000",
    "faiss_cpu": "#555555",
    "flash": "#5e35b1",
    "elkan": "#8c564b",
    "hamerly": "#e377c2",
    "ball": "#00897b",
}


def _plt_setup() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig_main_table(data: dict, out_dir: Path) -> list[Path]:
    datasets = [k for k, v in data.get("datasets", {}).items() if v]
    if not datasets:
        return []
    ks = sorted({k for d in datasets for k in data["datasets"][d]}, key=int)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.0 * len(datasets), 2.6), squeeze=False)
    written = []
    for ax, ds in zip(axes[0], datasets):
        k0 = str(max(int(x) for x in ks)) if len(ks) > 1 else ks[0]
        summary = data["datasets"][ds].get(k0, {})
        labels, vals, errs, colors = [], [], [], []
        for method, entry in summary.items():
            if entry.get("status") != "ok":
                continue
            labels.append(SHORT.get(method, method))
            vals.append(entry["test_mse_med"])
            errs.append(entry.get("test_mse_std", 0.0))
            colors.append(PALETTE.get(method, "#1f77b4"))
        if not labels:
            continue
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        errs = [errs[i] for i in order]
        colors = [colors[i] for i in order]
        y = range(len(vals))
        ax.barh(list(y), vals, xerr=errs, color=colors, alpha=0.85, capsize=1.5)
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels)
        ax.set_xlabel("FP64 Test MSE (lower is better)")
        ax.set_title(f"{ds}  K={k0}")
        ax.invert_yaxis()
    fig.tight_layout()
    for suffix in ("svg", "png"):
        p = out_dir / f"real_main_table.{suffix}"
        fig.savefig(p, bbox_inches="tight")
        written.append(p)
    plt.close(fig)
    return written


def fig_recall(data: dict, out_dir: Path) -> list[Path]:
    written: list[Path] = []
    for ds, per_k in data.get("datasets", {}).items():
        for kk, summary in per_k.items():
            methods = [m for m, e in summary.items() if e.get("status") == "ok" and "ivf" in e]
            if not methods:
                continue
            probes = sorted(
                {int(key.rsplit("nprobe", 1)[1]) for m in methods for key in summary[m]["ivf"] if key.startswith("recall@")}
            )
            if not probes:
                continue
            fig, ax = plt.subplots(figsize=(3.2, 2.4))
            for m in methods:
                ys = [summary[m]["ivf"].get(f"recall@10@nprobe{p}", {}).get("med", float("nan")) for p in probes]
                ax.plot(probes, ys, marker="o", ms=3, lw=1.2, color=PALETTE.get(m, None), label=SHORT.get(m, m))
            ax.set_xscale("log", base=2)
            ax.set_xticks(probes)
            ax.set_xticklabels([str(p) for p in probes])
            ax.set_xlabel("nprobe")
            ax.set_ylabel("IVF-Flat Recall@10")
            ax.set_title(f"{ds} K={kk}")
            ax.legend(ncol=2, frameon=False)
            fig.tight_layout()
            for suffix in ("svg", "png"):
                p = out_dir / f"real_ivf_recall_{ds}_k{kk}.{suffix}"
                fig.savefig(p, bbox_inches="tight")
                written.append(p)
            plt.close(fig)
    return written


def fig_pareto(data: dict, out_dir: Path, *, metric: str) -> list[Path]:
    written: list[Path] = []
    for ds, per_k in data.get("datasets", {}).items():
        for kk, summary in per_k.items():
            key = "pareto_time" if metric == "time" else "pareto_flops"
            curves = summary.get(key, {})
            if not curves:
                continue
            fig, ax = plt.subplots(figsize=(3.3, 2.5))
            for method, curve in curves.items():
                if not curve:
                    continue
                xs = [p[0] for p in curve]
                ys = [p[1] for p in curve]
                ax.plot(xs, ys, marker="o", ms=2.5, lw=1.2, color=PALETTE.get(method, None), label=SHORT.get(method, method))
            if metric == "time":
                ax.set_xscale("log")
                ax.set_xlabel("wall-clock time (ms)")
            else:
                ax.set_xlabel("effective epochs (#DistEvals / (nK))")
            ax.set_yscale("log")
            ax.set_ylabel("FP64 Test MSE")
            ax.set_title(f"{ds} K={kk}")
            ax.legend(frameon=False)
            fig.tight_layout()
            for suffix in ("svg", "png"):
                p = out_dir / f"real_pareto_{metric}_{ds}_k{kk}.{suffix}"
                fig.savefig(p, bbox_inches="tight")
                written.append(p)
            plt.close(fig)
    return written


def fig_sensitivity(data: dict, out_dir: Path) -> list[Path]:
    sweeps = data.get("sweeps", {})
    if not sweeps:
        return []
    written = []
    for ds, per_sweep in sweeps.items():
        names = [n for n in ("H", "r", "Pmax", "epsilon_u", "eta_conf") if n in per_sweep]
        if not names:
            continue
        fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names), 2.1))
        if len(names) == 1:
            axes = [axes]
        for ax, name in zip(axes, names):
            entries = per_sweep[name]
            xs, ys, yerr, byp = [], [], [], []
            for setting, entry in entries.items():
                if entry.get("status") != "ok":
                    continue
                raw = setting.split("=")[-1]
                xs.append(float(raw))
                ys.append(entry["test_mse_med"])
                yerr.append(entry.get("test_mse_std", 0.0))
                byp.append(entry.get("byp_ep_med", 0.0))
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]
            ys = [ys[i] for i in order]
            yerr = [yerr[i] for i in order]
            byp = [byp[i] for i in order]
            ax.errorbar(xs, ys, yerr=yerr, marker="o", ms=3, lw=1.2, capsize=2, color="#d62728")
            ax.set_title(name)
            ax.set_xlabel(name)
            ax.set_ylabel("Test MSE")
            ax2 = ax.twinx()
            ax2.plot(xs, byp, marker="s", ms=2, lw=0.9, ls="--", color="#1f77b4", alpha=0.7)
            ax2.set_ylabel("bypass / n", color="#1f77b4", fontsize=7)
            ax2.tick_params(axis="y", labelsize=6, colors="#1f77b4")
            ax2.grid(False)
        fig.suptitle(f"MA-Means sensitivity - {ds}", fontsize=9)
        fig.tight_layout()
        for suffix in ("svg", "png"):
            p = out_dir / f"real_sensitivity_{ds}.{suffix}"
            fig.savefig(p, bbox_inches="tight")
            written.append(p)
        plt.close(fig)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, default=Path("benchmarks/real_benchmark_results.json"))
    ap.add_argument("--pareto", type=Path, default=Path("benchmarks/real_pareto_results.json"))
    ap.add_argument("--sensitivity", type=Path, default=Path("benchmarks/real_sensitivity_results.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    _plt_setup()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if args.main.exists():
        main_data = json.loads(args.main.read_text())
        written += fig_main_table(main_data, args.out_dir)
        written += fig_recall(main_data, args.out_dir)
    if args.pareto.exists():
        par = json.loads(args.pareto.read_text())
        written += fig_pareto(par, args.out_dir, metric="time")
        written += fig_pareto(par, args.out_dir, metric="flops")
    if args.sensitivity.exists():
        written += fig_sensitivity(json.loads(args.sensitivity.read_text()), args.out_dir)
    for p in written:
        print(f"wrote {p}")
    print(f"{len(written)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
