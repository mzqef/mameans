#!/usr/bin/env python
"""Render compact Markdown summaries of the real-world benchmark JSON files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SHORT = {
    "lloyd_pp": "Lloyd++",
    "lloyd_rand": "Lloyd-R",
    "mbkm": "MBKM",
    "srmbkm": "SR-MBKM",
    "meta_port": "Meta port",
    "meta_official": "Meta official",
    "faiss_gpu": "FAISS GPU",
    "faiss_cpu": "FAISS CPU",
    "flash": "Flash",
    "elkan": "Elkan",
    "hamerly": "Hamerly",
    "ball": "Ball",
    "ma_fast": "MA-Fast",
    "ma_full": "MA-Full",
    "ma_full_hetero": "MA-Full+Hetero",
    "ma_fast_bf16": "MA-Fast BF16",
}


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main_table(data: dict) -> None:
    print("## Head-to-head (median over seeds)\n")
    for ds, per_k in data.get("datasets", {}).items():
        for kk, summary in per_k.items():
            rows = [(m, e) for m, e in summary.items() if e.get("status") == "ok"]
            if not rows:
                continue
            rows.sort(key=lambda kv: kv[1]["test_mse_med"])
            print(f"### {ds}  K={kk}  (n={rows[0][1].get('n_seeds')} seed(s))\n")
            print("| method | Test MSE | ± std | time (ms) | eff. epochs | dead | IVF R@10 (nprobe=16) |")
            print("|---|---|---|---|---|---|---|")
            for m, e in rows:
                r16 = (e.get("ivf") or {}).get("recall@10@nprobe16", {}).get("med")
                print(
                    f"| {SHORT.get(m, m)} | {_fmt(e['test_mse_med'], 4)} | {_fmt(e.get('test_mse_std'), 4)} | "
                    f"{_fmt(e['time_ms_med'], 1)} | {_fmt(e['eff_ep_med'], 2)} | {_fmt(e['dead_med'], 0)} | {_fmt(r16, 3)} |"
                )
            skipped = [(m, e) for m, e in summary.items() if e.get("status") != "ok"]
            if skipped:
                def _why(e):
                    msg = e.get("error")
                    if not msg and e.get("errors"):
                        msg = e["errors"][0]
                    return str(msg or "?")[:70]
                print("\nSkipped: " + "; ".join(f"{SHORT.get(m, m)} ({_why(e)})" for m, e in skipped))
            print()


def pareto_table(data: dict) -> None:
    print("## Equal-wall-clock-time Pareto\n")
    for ds, per_k in data.get("datasets", {}).items():
        for kk, summary in per_k.items():
            ratios = summary.get("equal_wall_time", {}).get("ratios", {})
            if not ratios:
                continue
            print(f"### {ds} K={kk}\n")
            print("| method | median MSE ratio vs MA-Full at equal wall time | best | worst |")
            print("|---|---|---|---|")
            for m, vals in ratios.items():
                good = [v for v in vals.values() if isinstance(v, (int, float)) and math.isfinite(v)]
                if not good:
                    continue
                print(f"| {SHORT.get(m, m)} | {_fmt(sum(sorted(good))[len(good)//2], 4)} | {_fmt(min(good), 4)} | {_fmt(max(good), 4)} |")
            ttt = summary.get("time_to_target", {})
            if ttt:
                print("\nTime to reach MA-Full(5ep) Test MSE:\n")
                print("| method | wall time (ms) | effective epochs |")
                print("|---|---|---|")
                for m, v in ttt.items():
                    print(f"| {SHORT.get(m, m)} | {_fmt(v.get('time_ms'), 1)} | {_fmt(v.get('eff_ep'), 2)} |")
            print()


def sensitivity_table(data: dict) -> None:
    print("## Sensitivity sweeps\n")
    for ds, sweeps in data.get("sweeps", {}).items():
        for name, entries in sweeps.items():
            rows = [(s, e) for s, e in entries.items() if e.get("status") == "ok"]
            if not rows:
                continue
            rows.sort(key=lambda kv: kv[1]["test_mse_med"])
            base = entries.get("default", {})
            print(f"### {ds} — {name}\n")
            print("| setting | Test MSE | ± std | byp/n | mem (KB) | vs default |")
            print("|---|---|---|---|---|---|")
            for s, e in rows:
                delta = ""
                if base.get("test_mse_med"):
                    delta = f"{(e['test_mse_med'] / base['test_mse_med'] - 1.0) * 100:+.2f}%"
                print(
                    f"| {s} | {_fmt(e['test_mse_med'], 4)} | {_fmt(e.get('test_mse_std'), 4)} | "
                    f"{_fmt(e.get('byp_ep_med'), 3)} | {_fmt(e.get('mem_kb_med'), 1)} | {delta} |"
                )
            print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, default=Path("benchmarks/real_benchmark_results.json"))
    ap.add_argument("--pareto", type=Path, default=Path("benchmarks/real_pareto_results.json"))
    ap.add_argument("--sensitivity", type=Path, default=Path("benchmarks/real_sensitivity_results.json"))
    args = ap.parse_args()
    if args.main.exists():
        main_table(json.loads(args.main.read_text()))
    if args.pareto.exists():
        pareto_table(json.loads(args.pareto.read_text()))
    if args.sensitivity.exists():
        sensitivity_table(json.loads(args.sensitivity.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
