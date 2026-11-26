"""Render the row-count scaling crossover (Figure 9/Figure 4) as PNG + SVG.

Four panels:
  (a) `deep10m` K=1024 -- wall-clock ratio to 5-epoch `e-means` versus n
  (b) `deep10m` K=4096 -- same
  (c) marginal per-pass cost (ns per row) versus n: `e-means` rises, MA is flat
  (d) synthetic suites (D=128, K=1024) -- `MA-Core` / `e-means` time ratio versus n

The MA/e-means curves are unchanged.  When `--references` is supplied, the
same panels also carry the non-EMA solvers measured by
`benchmarks/run_scaling_references.py` at each solver's published budget, plus
a single `n=1M` anchor marker for FAISS/Hamerly from the 5-seed matrix.  Panel
(d) summarises all non-EMA suites/solvers as one min--max band so the four MA
trajectories stay readable.

Usage:
    python benchmarks/generate_scaling_figures.py \
        --input results/scaling_study.json \
        --references results/scaling_references.json \
        --matrix benchmarks/real_benchmark_results_5seed.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "e-means": "#1f77b4",
    "MA-L2": "#ff7f0e",
    "MA-Core": "#d62728",
    "MA-Full": "#7f7f7f",
}
MARKERS = {"e-means": "o", "MA-L2": "^", "MA-Core": "s", "MA-Full": "x"}

# Non-EMA reference styles: thin, distinct, and deliberately outside the MA palette.
REF_STYLE = {
    "flash": dict(color="#2ca02c", ls="-", marker="v", label="Flash 25it"),
    "mbkm": dict(color="#9467bd", ls="--", marker=">", label="MBKM 5ep"),
    "srmbkm": dict(color="#8c564b", ls="-.", marker="<", label="SR-MBKM 3ep"),
    "lloyd_pp": dict(color="#111111", ls=":", marker="D", label="Lloyd 25ep"),
}
REF_ORDER = ("flash", "mbkm", "srmbkm", "lloyd_pp")
ANCHOR_STYLE = {
    "faiss_gpu": dict(color="#17becf", marker="P", label="FAISS 25it (1M)"),
    "hamerly": dict(color="#7a5195", marker="X", label="Hamerly 25ep (1M)"),
}
SYNTHETIC = ("gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap")


def _series(block, method):
    ns = sorted(int(n) for n in block[method])
    return ns, [block[method][str(n)] for n in ns]


def _ms(rec):
    return rec["points"][-1]["ms"]


def _ratio_by_n(ref_block, method, base_ms_by_n):
    ns, recs = _series(ref_block, method)
    return ns, [recs[i]["time_ms_med"] / base_ms_by_n[str(ns[i])] for i in range(len(ns))]


def _anchor_ratio(matrix, dataset, k, method, base_ms):
    rec = matrix.get("datasets", {}).get(dataset, {}).get(str(k), {}).get(method, {})
    if rec.get("status") != "ok":
        return None
    return rec["time_ms_med"] / base_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/scaling_study.json")
    ap.add_argument("--references", default=None)
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--outdir", default="results/figures")
    args = ap.parse_args()
    d = json.loads(Path(args.input).read_text())
    refs = json.loads(Path(args.references).read_text()) if args.references else None
    matrix = json.loads(Path(args.matrix).read_text()) if args.matrix else None
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0))

    for ax, k in zip(axes[0], ("1024", "4096")):
        cell = d["real"]["deep10m"]["by_k"][k]
        base_ns, base = _series(cell, "e-means")
        base_ms = [_ms(r) for r in base]
        base_by_n = {str(n): m for n, m in zip(base_ns, base_ms)}
        for method in ("MA-L2", "MA-Core", "MA-Full"):
            ns, recs = _series(cell, method)
            ratio = [_ms(r) / b for r, b in zip(recs, base_ms)]
            ax.plot(ns, ratio, color=COLORS[method], marker=MARKERS[method],
                    lw=1.9, ms=5.5, label=method, zorder=3)
        if refs:
            ref_cell = refs["real"]["deep10m"]["by_k"][k]
            for method in REF_ORDER:
                st = REF_STYLE[method]
                ns, ratio = _ratio_by_n(ref_cell, method, base_by_n)
                ax.plot(ns, ratio, color=st["color"], ls=st["ls"], marker=st["marker"],
                        lw=1.2, ms=4.0, alpha=0.9, label=st["label"], zorder=2)
            if matrix:
                x0 = base_ns[0]
                for method, st in ANCHOR_STYLE.items():
                    y = _anchor_ratio(matrix, "deep10m", k, method, base_by_n[str(x0)])
                    if y is not None:
                        ax.scatter([x0], [y], marker=st["marker"], s=34,
                                   facecolors="none", edgecolors=st["color"],
                                   linewidths=1.2, zorder=4, label=st["label"])
        ax.axhline(1.0, color="k", lw=1.1, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"deep10m (D=96), K={k}", fontsize=12)
        ax.set_xlabel("rows n (log scale)", fontsize=10.5)
        ax.set_ylabel("wall clock / 5-epoch e-means (log)", fontsize=10.5)
        ax.grid(True, which="both", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=9.5)

    ax = axes[1, 0]
    cell = d["real"]["deep10m"]["by_k"]["1024"]
    for method in ("e-means", "MA-L2", "MA-Core"):
        ns, recs = _series(cell, method)
        ax.plot(ns, [r["T_ep_ns_per_row"] for r in recs], color=COLORS[method],
                marker=MARKERS[method], lw=1.9, ms=5.5, label=method, zorder=3)
    if refs:
        ref_cell = refs["real"]["deep10m"]["by_k"]["1024"]
        for method in REF_ORDER:
            st = REF_STYLE[method]
            ns, recs = _series(ref_cell, method)
            ax.plot(ns, [r["ns_per_row_per_pass_med"] for r in recs],
                    color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.2,
                    ms=4.0, alpha=0.9, label=st["label"], zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("deep10m K=1024: marginal per-pass cost", fontsize=12)
    ax.set_xlabel("rows n (log scale)", fontsize=10.5)
    ax.set_ylabel("per-pass cost (ns per row)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9.5)

    ax = axes[1, 1]
    for key, style in zip(SYNTHETIC, ("-", "--", "-.", ":")):
        cell = d["synthetic"][key]["by_k"]["1024"]
        base_ns, base = _series(cell, "e-means")
        base_ms = [_ms(r) for r in base]
        ns, recs = _series(cell, "MA-Core")
        ax.plot(ns, [_ms(r) / b for r, b in zip(recs, base_ms)], color="#d62728",
                ls=style, marker="s", lw=1.7, ms=4.5, label=key, zorder=3)
    if refs:
        grid = sorted(int(n) for n in refs["synthetic"][SYNTHETIC[0]]["by_k"]["1024"][REF_ORDER[0]])
        lo_by_n, hi_by_n = {}, {}
        for n in grid:
            vals = []
            for key in SYNTHETIC:
                cell = d["synthetic"][key]["by_k"]["1024"]
                base_ns, base = _series(cell, "e-means")
                base_by_n = {str(nn): _ms(r) for nn, r in zip(base_ns, base)}
                ref_cell = refs["synthetic"][key]["by_k"]["1024"]
                for method in REF_ORDER:
                    rec = ref_cell[method].get(str(n), {})
                    if rec.get("status") == "ok":
                        vals.append(rec["time_ms_med"] / base_by_n[str(n)])
            if vals:
                lo_by_n[n] = min(vals)
                hi_by_n[n] = max(vals)
        xs = sorted(lo_by_n)
        ax.fill_between(xs, [lo_by_n[n] for n in xs], [hi_by_n[n] for n in xs],
                        color="#777777", alpha=0.18, lw=0, zorder=1,
                        label="non-EMA range")
    ax.axhline(1.0, color="k", lw=1.1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("synthetic (D=128, K=1024): MA-Core / e-means", fontsize=12)
    ax.set_xlabel("rows n (log scale)", fontsize=10.5)
    ax.set_ylabel("wall clock / 5-epoch e-means (log)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9.5)

    handles, labels, seen = [], [], set()
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in seen and not label.startswith("_"):
                seen.add(label)
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Fixed start-up washes out with row count; the marginal epoch cost decides the limit",
                 fontsize=13, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"fig9_scaling_crossover.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {outdir}/fig9_scaling_crossover.{{png,svg}}")


if __name__ == "__main__":
    main()
