"""Render the non-EMA reference tables (main Table 3b and appendix Table 7L).

The two tables are derived mechanically from the untouched MA/e-means scaling
study (`results/scaling_study.json`) and the companion reference run
(`results/scaling_references.json`), so every ratio is reproducible and the
e-means denominators are the exact same 5-seed medians used in Figure 4.

Usage:
    python benchmarks/summarize_scaling_references.py \
        --study results/scaling_study.json \
        --references results/scaling_references.json \
        --matrix benchmarks/real_benchmark_results_5seed.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METHODS = (("flash", "Flash 25it"), ("mbkm", "MBKM 5ep"),
           ("srmbkm", "SR-MBKM 3ep"), ("lloyd_pp", "Lloyd 25ep"))
SYNTHETIC = ("gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap")


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _fmt_time(ms: float) -> str:
    return f"{ms:,.0f}" if ms >= 100 else f"{ms:.1f}"


def _fmt_mse(mse: float) -> str:
    return f"{mse:.6g}" if mse < 1 else f"{mse:.3f}"


def _e_ms(study: dict, suite: str, k: str, n: str, kind: str) -> float:
    block = study[kind][suite]["by_k"][k]["e-means"][n]
    return block["points"][-1]["ms"]


def table_3b(study: dict, refs: dict, matrix: dict) -> str:
    rows = []
    for k in ("1024", "4096"):
        n = "9970000"
        cells = []
        for method, _ in METHODS:
            rec = refs["real"]["deep10m"]["by_k"][k][method][n]
            cells.append(f"{_fmt_time(rec['time_ms_med'])} / {_fmt_mse(rec['test_mse_med'])}")
        rows.append((f"`deep10m` ($9.97\\text{{M}}\\times96$, $K{{=}}{k}$)", cells, "---", "---"))
    for kind in SYNTHETIC:
        n = "10000000"
        cells = []
        for method, _ in METHODS:
            rec = refs["synthetic"][kind]["by_k"]["1024"][method][n]
            cells.append(f"{_fmt_time(rec['time_ms_med'])} / {_fmt_mse(rec['test_mse_med'])}")
        rows.append((f"`{kind}` ($10\\text{{M}}\\times128$, $K{{=}}1024$)", cells, "---", "---"))
    for k in ("1024",):
        cell = matrix["datasets"]["nyc-taxi-4d"][k]
        cells = []
        for method, _ in METHODS:
            rec = cell[method]
            cells.append(f"{_fmt_time(rec['time_ms_med'])} / {_fmt_mse(rec['test_mse_med'])}")
        rows.append((f"`nyc-taxi-4d` ($19.98\\text{{M}}\\times4$, $K{{=}}{k}$)", cells,
                     f"{_fmt_time(cell['hamerly']['time_ms_med'])} / {_fmt_mse(cell['hamerly']['test_mse_med'])}",
                     f"{_fmt_time(cell['ball']['time_ms_med'])} / {_fmt_mse(cell['ball']['test_mse_med'])}"))
    head = ("| Benchmark (n, K) | `Flash-KMeans` 25it | `Sculley MBKM` 5ep | "
            "`SR-MBKM` 3ep | `Lloyd-k++` 25ep | `Hamerly` 25ep | `Ball` 25ep |")
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    body = [f"| {name} | " + " | ".join(cells + [ham, ball]) + " |"
            for name, cells, ham, ball in rows]
    return "\n".join([head, sep] + body)


def table_7l(study: dict, refs: dict) -> str:
    lines = []
    for label, kind, suite, k in (
        ("`deep10m`, $K{=}1024$", "real", "deep10m", "1024"),
        ("`deep10m`, $K{=}4096$", "real", "deep10m", "4096"),
    ):
        lines += [f"**{label}**", "",
                  "| $n$ | `Flash` / `e-means` | `MBKM` / `e-means` | `SR-MBKM` / `e-means` | `Lloyd` / `e-means` |",
                  "| :---: | :---: | :---: | :---: | :---: |"]
        for n in sorted(int(x) for x in refs[kind][suite]["by_k"][k]["flash"]):
            e = _e_ms(study, suite, k, str(n), kind)
            cells = []
            for method, _ in METHODS:
                rec = refs[kind][suite]["by_k"][k][method].get(str(n), {})
                cells.append(f"{rec['time_ms_med'] / e:.1f}×" if rec.get("status") == "ok" else "OOM")
            lines.append(f"| {n:,} | " + " | ".join(cells) + " |")
        lines.append("")
    for kind in SYNTHETIC:
        lines += [f"**`{kind}`, $K{{=}}1024$**", "",
                  "| $n$ | `Flash` / `e-means` | `MBKM` / `e-means` | `SR-MBKM` / `e-means` | `Lloyd` / `e-means` |",
                  "| :---: | :---: | :---: | :---: | :---: |"]
        for n in sorted(int(x) for x in refs["synthetic"][kind]["by_k"]["1024"]["flash"]):
            e = _e_ms(study, kind, "1024", str(n), "synthetic")
            cells = []
            for method, _ in METHODS:
                rec = refs["synthetic"][kind]["by_k"]["1024"][method].get(str(n), {})
                cells.append(f"{rec['time_ms_med'] / e:.1f}×" if rec.get("status") == "ok" else "OOM")
            lines.append(f"| {n:,} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="results/scaling_study.json")
    ap.add_argument("--references", default="results/scaling_references.json")
    ap.add_argument("--matrix", default="benchmarks/real_benchmark_results_5seed.json")
    args = ap.parse_args()
    study, refs, matrix = _load(args.study), _load(args.references), _load(args.matrix)
    print("### Table 3b\n")
    print(table_3b(study, refs, matrix))
    print("\n### Table 7L\n")
    print(table_7l(study, refs))


if __name__ == "__main__":
    main()
