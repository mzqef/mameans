"""Render the Markdown tables that the paper's real-world section reports.

All efficiency statements are produced at *equal distortion* (the wall clock each
solver needs to reach a common MSE target) or at *equal wall clock* (the MSE each
solver reaches inside the other's budget).  Fixed-epoch ratios are deliberately
not emitted.

Usage:
    python benchmarks/summarize_frontier.py [--input results/real_frontier_sweep.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LABEL = {
    "sift1m": "`sift1m` ($1\\text{M}\\times 128$)",
    "deep10m": "`deep10m` ($1\\text{M}\\times 96$)",
    "imagenet-clip": "`imagenet-clip` ($1\\text{M}\\times 768$)",
    "cohere10m": "`cohere10m` ($1\\text{M}\\times 768$)",
    "nyc-taxi-4d": "`nyc-taxi-4d` ($4$D telemetry)",
}


def _interp(curve: list[dict], target: float) -> float | None:
    """Wall clock at which ``curve`` first reaches ``target``.

    Returns a negative value when the target is already met by the shortest
    budget in the grid (reported as ``< first budget``).
    """
    pts = sorted(((c["ms"], c["mse"]) for c in curve))
    if target > pts[0][1]:
        return -pts[0][0]
    if target < min(p[1] for p in pts):
        return None
    for (t0, m0), (t1, m1) in zip(pts, pts[1:]):
        if m1 <= target <= m0 and m0 != m1:
            return t0 + (m0 - target) / (m0 - m1) * (t1 - t0)
    return None


def _fmt(v: float | None, spec: str = "{:.6g}") -> str:
    if v is None:
        return "never"
    if v < 0:
        return f"$<${-v:,.0f}"
    return spec.format(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/real_frontier_sweep.json")
    args = ap.parse_args()
    data = json.loads(Path(args.input).read_text())

    # ---- Table A: equal distortion, target = the 5-epoch e-means distortion ----
    lines = []
    ratios = []
    for ds, v in data["benchmarks"].items():
        for k, cell in v["by_k"].items():
            em, ma = cell["emeans"], cell["ma"]
            ref = next(r for r in em if r["epochs"] == 5.0)
            t_em = ref["ms"]
            t_ma = _interp(ma, ref["mse"])
            r = (t_ma / t_em) if (t_ma and t_ma > 0) else None
            if r:
                ratios.append(r)
            lines.append(
                f"| {LABEL.get(ds, ds)} | {k} | {ref['mse']:.6g} | {t_em:,.1f} | "
                f"{_fmt(t_ma, '{:,.1f}')} | "
                f"{('**' + format(r, '.2f') + '$\\times$**') if r else '---'} |"
            )
    print("#### Table 7A: Equal-Distortion Time-to-Accuracy, Layer 2 (10 Seeds)\n")
    print(f"Target = the distortion reached by 5-epoch `e-means`; time in ms. "
          f"Geometric mean speed-up: **{statistics.geometric_mean(ratios):.2f}$\\times$** "
          f"(MA-Means faster in {sum(1 for r in ratios if r < 1)}/{len(ratios)} cells).\n")
    print("| Dataset | $K$ | Target MSE | `e-means` time-to-target | `MA-Means` time-to-target | Speed-up |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    print("\n".join(lines))
    print()

    # ---- Table B: equal distortion across the whole grid (all targets) ----
    lines = []
    allr = []
    for ds, v in data["benchmarks"].items():
        for k, cell in v["by_k"].items():
            rs = []
            for e in cell["emeans"]:
                t = _interp(cell["ma"], e["mse"])
                if t and t > 0:
                    rs.append(t / e["ms"])
            if rs:
                allr += rs
                lines.append(
                    f"| {LABEL.get(ds, ds)} | {k} | {len(rs)} | "
                    f"{min(rs):.2f} / {statistics.median(rs):.2f} / {max(rs):.2f} | "
                    f"{sum(1 for x in rs if x < 1)}/{len(rs)} |"
                )
    print("#### Table 7B: Equal-Distortion Time Ratio Over the Whole Epoch Grid (10 Seeds)\n")
    print(f"`MA-Means`/`e-means` time to reach each of `e-means`' own distortions "
          f"(1,2,3,4,5,7 epochs). Geomean over all {len(allr)} targets: "
          f"**{statistics.geometric_mean(allr):.3f}**.\n")
    print("| Dataset | $K$ | Targets | min / median / max ratio | MA faster |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print("\n".join(lines))
    print()

    # ---- Table C: cost decomposition T(e) = S + e * T_ep ----
    print("#### Table 9: Measured Fixed Cost $S$ and Marginal Epoch Cost $T_{\\text{ep}}$ (ms)\n")
    print("| Dataset | $K$ | $S$ `e-means` | $T_{\\text{ep}}$ `e-means` | $S$ `MA` | $T_{\\text{ep}}$ `MA` |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for ds, v in data["benchmarks"].items():
        for k, cell in v["by_k"].items():
            row = []
            for meth in ("emeans", "ma"):
                pts = [(r["epochs"], r["ms"]) for r in cell[meth] if r["epochs"] <= 5.0]
                n = len(pts)
                sx = sum(p[0] for p in pts)
                sy = sum(p[1] for p in pts)
                sxx = sum(p[0] ** 2 for p in pts)
                sxy = sum(p[0] * p[1] for p in pts)
                slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
                inter = (sy - slope * sx) / n
                row.append((inter, slope))
            print(f"| {LABEL.get(ds, ds)} | {k} | {row[0][0]:.2f} | {row[0][1]:.2f} | "
                  f"{row[1][0]:.2f} | **{row[1][1]:.2f}** |")
    print()


if __name__ == "__main__":
    main()
