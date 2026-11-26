from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from mameans import (
    MAMeans,
    MAMeansConfig,
    evaluate_clustering,
    fit_meta_emeans,
    fit_official_emeans,
    load_real_dataset,
)


def _paired_ttest_p(diffs: list[float]) -> float:
    """Two-sided paired t-test p-value using normal/Student-t approximation (exact for df=9 via regularized beta)."""
    n = len(diffs)
    if n < 2:
        return 1.0
    mean_d = statistics.fmean(diffs)
    sd_d = statistics.stdev(diffs)
    if sd_d <= 0.0:
        return 0.0 if abs(mean_d) > 0.0 else 1.0
    t_stat = abs(mean_d) / (sd_d / math.sqrt(n))
    df = n - 1
    try:
        from scipy import stats  # type: ignore

        return float(stats.t.sf(t_stat, df) * 2.0)
    except Exception:
        # Accurate numerical integration of Student-t PDF tail for small df (e.g., df=9)
        c = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
        # Integrate from 0 to t_stat via Simpson's rule (1000 steps)
        steps = 1000
        h = t_stat / steps
        s = 0.0
        for i in range(steps + 1):
            x = i * h
            fx = (1.0 + (x * x) / df) ** (-(df + 1) / 2.0)
            w = 1.0 if (i == 0 or i == steps) else (4.0 if i % 2 == 1 else 2.0)
            s += w * fx
        cdf_half = c * s * (h / 3.0)
        return float(max(0.0, min(1.0, 1.0 - 2.0 * cdf_half)))


def _summarize(rows: list[dict[str, Any]], ref_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    mses = [r["test_mse"] for r in rows]
    tr_mses = [r["train_mse"] for r in rows]
    times = [r["wall_time_ms"] for r in rows]
    deads = [r["dead_clusters"] for r in rows]
    splits = [r.get("n_splits", 0) for r in rows]
    tps = [r.get("n_teleports", 0) for r in rows]
    out: dict[str, Any] = {
        "n_seeds": len(rows),
        "test_mse_mean": statistics.fmean(mses),
        "test_mse_std": statistics.stdev(mses) if len(mses) > 1 else 0.0,
        "train_mse_mean": statistics.fmean(tr_mses),
        "train_mse_std": statistics.stdev(tr_mses) if len(tr_mses) > 1 else 0.0,
        "wall_time_ms_mean": statistics.fmean(times),
        "wall_time_ms_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "dead_mean": statistics.fmean(deads),
        "dead_max": max(deads),
        "splits_mean": statistics.fmean(splits),
        "teleports_mean": statistics.fmean(tps),
    }
    if ref_rows is not None and len(ref_rows) == len(rows):
        rel_pcts = [(a["test_mse"] / b["test_mse"] - 1.0) * 100.0 for a, b in zip(rows, ref_rows)]
        tr_rel_pcts = [(a["train_mse"] / b["train_mse"] - 1.0) * 100.0 for a, b in zip(rows, ref_rows)]
        diffs = [a["test_mse"] - b["test_mse"] for a, b in zip(rows, ref_rows)]
        tr_diffs = [a["train_mse"] - b["train_mse"] for a, b in zip(rows, ref_rows)]
        wins = sum(1 for d in diffs if d < 0.0)
        tr_wins = sum(1 for d in tr_diffs if d < 0.0)
        out["delta_pct_mean"] = statistics.fmean(rel_pcts)
        out["delta_pct_std"] = statistics.stdev(rel_pcts) if len(rel_pcts) > 1 else 0.0
        out["train_delta_pct_mean"] = statistics.fmean(tr_rel_pcts)
        out["train_delta_pct_std"] = statistics.stdev(tr_rel_pcts) if len(tr_rel_pcts) > 1 else 0.0
        out["wins_vs_ref"] = wins
        out["train_wins_vs_ref"] = tr_wins
        out["p_value_two_sided"] = _paired_ttest_p(diffs)
        out["train_p_value_two_sided"] = _paired_ttest_p(tr_diffs)
        out["time_ratio_vs_ref"] = out["wall_time_ms_mean"] / max(statistics.fmean([r["wall_time_ms"] for r in ref_rows]), 1e-6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="10-seed real-world benchmark suite (Layer-1 FP32 + Layer-2 BF16+Graph)")
    parser.add_argument("--datasets", nargs="+", default=["sift1m", "deep10m", "imagenet-clip", "cohere10m"])
    parser.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--n-train", type=int, default=1_000_000)
    parser.add_argument("--nepochs", type=float, default=5.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--include-fp32", action="store_true", default=True)
    parser.add_argument("--no-fp32", dest="include_fp32", action="store_false")
    parser.add_argument("--include-tiled", action="store_true", default=False)
    parser.add_argument("--out", type=str, default="results/real_10seed_benchmarks.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU required for 10-seed real benchmarks"

    # Warm up Triton JIT kernels & CUDA allocator before timed runs
    for dw in (4, 96, 128, 768):
        xw = torch.randn(4096, dw, device=device)
        _ = MAMeans(
            dw,
            64,
            MAMeansConfig(
                nepochs=3.0,
                precision="bf16",
                enable_neyman_sampling=False,
                enable_exact_tile_bypass=False,
                enable_cuda_graph=True,
                seed=0,
            ),
        ).fit(xw)
        if dw >= 4:
            _ = fit_official_emeans(xw, 64, nepochs=3.0, seed=0)
        del xw
    torch.cuda.empty_cache()

    results: dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "nepochs": args.nepochs,
            "n_train": args.n_train,
            "seeds": args.seeds,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "benchmarks": {},
    }

    for ds_key in args.datasets:
        print(f"\n==================== DATASET: {ds_key} ====================", flush=True)
        ds = load_real_dataset(ds_key, n_train=args.n_train, n_val=10_000, n_test=10_000, seed=42, device=device)
        n, d = ds.x_train.shape
        print(f"Loaded {ds_key}: train=({n:,}, {d}), test={tuple(ds.x_test.shape)}", flush=True)
        results["benchmarks"][ds_key] = {"n_train": n, "d": d, "by_k": {}}

        for k in args.ks:
            print(f"\n--- {ds_key} | K={k} | {len(args.seeds)} seeds ({args.seeds[0]}..{args.seeds[-1]}) ---", flush=True)
            # Warmup per (ds, k) so Triton autotune / CUDA graph pool is hot on seed 0
            _ = fit_official_emeans(ds.x_train, k, nepochs=args.nepochs, seed=args.seeds[0])
            _ = MAMeans(
                d,
                k,
                MAMeansConfig(
                    nepochs=args.nepochs,
                    precision="bf16",
                    enable_neyman_sampling=False,
                    enable_exact_tile_bypass=False,
                    enable_cuda_graph=True,
                    seed=args.seeds[0],
                ),
            ).fit(ds.x_train)
            torch.cuda.synchronize()

            runs: dict[str, list[dict[str, Any]]] = {
                "official_emeans_bf16": [],
                "ma_core_bf16_graph": [],
            }
            if args.include_fp32:
                runs["meta_port_fp32"] = []
                runs["ma_core_fp32"] = []
            if args.include_tiled:
                runs["ma_full_tiled_bf16"] = []

            for seed in args.seeds:
                # 1. Official Meta e-means (Layer-2 BF16 + Triton + CUDA Graph)
                r_off = fit_official_emeans(ds.x_train, k, nepochs=args.nepochs, seed=seed)
                ev_off = evaluate_clustering(ds.x_train, ds.x_test, r_off.centroids)
                runs["official_emeans_bf16"].append(
                    {
                        "seed": seed,
                        "test_mse": float(ev_off.test_mse),
                        "train_mse": float(ev_off.train_mse),
                        "dead_clusters": int(ev_off.dead_clusters),
                        "wall_time_ms": float(r_off.wall_time_sec * 1000.0),
                    }
                )

                # 2. MA-Core (Layer-2 BF16 + Fused Triton Kalman-EMA + CUDA Graph)
                r_ma = MAMeans(
                    d,
                    k,
                    MAMeansConfig(
                        nepochs=args.nepochs,
                        precision="bf16",
                        enable_neyman_sampling=False,
                        enable_exact_tile_bypass=False,
                        enable_cuda_graph=True,
                        seed=seed,
                    ),
                ).fit(ds.x_train)
                ev_ma = evaluate_clustering(ds.x_train, ds.x_test, r_ma.centroids)
                runs["ma_core_bf16_graph"].append(
                    {
                        "seed": seed,
                        "test_mse": float(ev_ma.test_mse),
                        "train_mse": float(ev_ma.train_mse),
                        "dead_clusters": int(ev_ma.dead_clusters),
                        "wall_time_ms": float(r_ma.wall_time_sec * 1000.0),
                        "n_splits": int(r_ma.n_splits),
                        "n_teleports": int(r_ma.n_teleports),
                    }
                )

                # 3. Optional Layer-1 Operator-Neutral FP32 (strictly identical torch_fp32 assignment primitive!)
                if args.include_fp32:
                    r_p32 = fit_meta_emeans(ds.x_train, k, nepochs=args.nepochs, precision="torch_fp32", seed=seed)
                    ev_p32 = evaluate_clustering(ds.x_train, ds.x_test, r_p32.centroids)
                    runs["meta_port_fp32"].append(
                        {
                            "seed": seed,
                            "test_mse": float(ev_p32.test_mse),
                            "train_mse": float(ev_p32.train_mse),
                            "dead_clusters": int(ev_p32.dead_clusters),
                            "wall_time_ms": float(r_p32.wall_time_sec * 1000.0),
                            "n_splits": int(r_p32.n_splits),
                        }
                    )

                    r_m32 = MAMeans(
                        d,
                        k,
                        MAMeansConfig(
                            nepochs=args.nepochs,
                            precision="torch_fp32",
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            enable_cuda_graph=False,
                            seed=seed,
                        ),
                    ).fit(ds.x_train)
                    ev_m32 = evaluate_clustering(ds.x_train, ds.x_test, r_m32.centroids)
                    runs["ma_core_fp32"].append(
                        {
                            "seed": seed,
                            "test_mse": float(ev_m32.test_mse),
                            "train_mse": float(ev_m32.train_mse),
                            "dead_clusters": int(ev_m32.dead_clusters),
                            "wall_time_ms": float(r_m32.wall_time_sec * 1000.0),
                            "n_splits": int(r_m32.n_splits),
                            "n_teleports": int(r_m32.n_teleports),
                        }
                    )

                if args.include_tiled:
                    r_ti = MAMeans(
                        d,
                        k,
                        MAMeansConfig(
                            nepochs=args.nepochs,
                            precision="bf16",
                            enable_neyman_sampling=True,
                            enable_exact_tile_bypass=True,
                            enable_cuda_graph=False,
                            seed=seed,
                        ),
                    ).fit(ds.x_train)
                    ev_ti = evaluate_clustering(ds.x_train, ds.x_test, r_ti.centroids)
                    runs["ma_full_tiled_bf16"].append(
                        {
                            "seed": seed,
                            "test_mse": float(ev_ti.test_mse),
                            "train_mse": float(ev_ti.train_mse),
                            "dead_clusters": int(ev_ti.dead_clusters),
                            "wall_time_ms": float(r_ti.wall_time_sec * 1000.0),
                            "n_splits": int(r_ti.n_splits),
                            "n_teleports": int(r_ti.n_teleports),
                            "n_bypassed_rows": int(r_ti.n_bypassed_rows),
                            "bypass_frac": float(r_ti.n_bypassed_rows / max(1, n * args.nepochs)),
                        }
                    )

                print(
                    f"  seed={seed} | Off={ev_off.test_mse:.5g} ({r_off.wall_time_sec*1000:.1f}ms,d={ev_off.dead_clusters}) "
                    f"| MA-BF16={ev_ma.test_mse:.5g} ({(ev_ma.test_mse/ev_off.test_mse-1)*100:+.3f}%, {r_ma.wall_time_sec*1000:.1f}ms, sp={r_ma.n_splits}, tp={r_ma.n_teleports})",
                    flush=True,
                )

            summary: dict[str, Any] = {
                "official_emeans_bf16": _summarize(runs["official_emeans_bf16"]),
                "ma_core_bf16_graph": _summarize(runs["ma_core_bf16_graph"], runs["official_emeans_bf16"]),
            }
            if args.include_fp32:
                summary["meta_port_fp32"] = _summarize(runs["meta_port_fp32"])
                summary["ma_core_fp32"] = _summarize(runs["ma_core_fp32"], runs["meta_port_fp32"])
            if args.include_tiled:
                summary["ma_full_tiled_bf16"] = _summarize(runs["ma_full_tiled_bf16"], runs["official_emeans_bf16"])
                summary["ma_full_tiled_bf16"]["bypass_frac_mean"] = statistics.fmean(
                    [r["bypass_frac"] for r in runs["ma_full_tiled_bf16"]]
                )

            s_off = summary["official_emeans_bf16"]
            s_ma = summary["ma_core_bf16_graph"]
            print(
                f"  >>> SUMMARY {ds_key} K={k} (10 seeds):\n"
                f"      [Layer-2 BF16] Official = {s_off['test_mse_mean']:.5g} ± {s_off['test_mse_std']:.3g} ({s_off['wall_time_ms_mean']:.1f}ms, dead_max={s_off['dead_max']})\n"
                f"      [Layer-2 BF16] MA-Core  = {s_ma['test_mse_mean']:.5g} ± {s_ma['test_mse_std']:.3g} ({s_ma['wall_time_ms_mean']:.1f}ms, "
                f"Δ={s_ma['delta_pct_mean']:+.3f}% ± {s_ma['delta_pct_std']:.3f}%, wins={s_ma['wins_vs_ref']}/{s_ma['n_seeds']}, p={s_ma['p_value_two_sided']:.4g}, "
                f"dead_max={s_ma['dead_max']}, tp={s_ma['teleports_mean']:.1f}, ratio={s_ma['time_ratio_vs_ref']:.2f}x)",
                flush=True,
            )
            if args.include_fp32:
                s_p32 = summary["meta_port_fp32"]
                s_m32 = summary["ma_core_fp32"]
                print(
                    f"      [Layer-1 FP32] MetaPort = {s_p32['test_mse_mean']:.5g} ± {s_p32['test_mse_std']:.3g} ({s_p32['wall_time_ms_mean']:.1f}ms, dead_max={s_p32['dead_max']})\n"
                    f"      [Layer-1 FP32] MA-Core  = {s_m32['test_mse_mean']:.5g} ± {s_m32['test_mse_std']:.3g} ({s_m32['wall_time_ms_mean']:.1f}ms, "
                    f"Δ={s_m32['delta_pct_mean']:+.3f}% ± {s_m32['delta_pct_std']:.3f}%, wins={s_m32['wins_vs_ref']}/{s_m32['n_seeds']}, p={s_m32['p_value_two_sided']:.4g}, "
                    f"dead_max={s_m32['dead_max']}, tp={s_m32['teleports_mean']:.1f}, ratio={s_m32['time_ratio_vs_ref']:.2f}x)",
                    flush=True,
                )

            results["benchmarks"][ds_key]["by_k"][str(k)] = {"summary": summary, "runs": runs}
            # Incremental save after every (dataset, K)
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        del ds
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved 10-seed benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
