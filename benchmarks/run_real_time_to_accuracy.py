"""Real-data time-to-accuracy (TTA) curves for MA-Means vs. Meta e-means.

The 5-epoch-only comparison used in earlier drafts compares two solvers at a
*fixed epoch budget*, which is unfair whenever one solver converges in fewer
passes.  This script instead sweeps the epoch budget for both solvers, records
every (wall-clock, held-out MSE) point, and reports:

  * ``tta_ms``   -- wall-clock time needed to reach a target MSE
                    (the reference is Meta e-means at 5 epochs), obtained by
                    monotone-envelope interpolation along the budget curve;
  * ``best_mse_at_ref_time`` -- best MSE each solver reaches inside the
                    reference solver's 5-epoch wall-clock budget.

Both quantities are budget-agnostic, so they answer "which solver is cheaper
*for the same accuracy*" rather than "which is faster at an arbitrary epoch
count".

Every solver pair is run twice: once on the Layer-2 production stack
(Triton BF16 + CUDA Graph) and once on Layer-1 (strictly operator-neutral
``torch_fp32`` for both solvers).

Usage:
    PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_time_to_accuracy.py
"""

from __future__ import annotations

import argparse
import gc
import json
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

# Datasets whose prepared base is far larger than the 1M default.
FULL_TRAIN = {"nyc-taxi-4d": None}  # None -> use every remaining row

EMEANS_EPOCHS_BF16 = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 25.0, 35.0, 50.0]
MA_EPOCHS_BF16 = [0.5, 1.0, 1.4, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 25.0, 35.0, 50.0]
EMEANS_EPOCHS_FP32 = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
MA_EPOCHS_FP32 = [0.5, 1.0, 2.0, 3.0, 5.0]


def _monotone(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Best-so-far MSE envelope over increasing wall-clock time."""
    out: list[tuple[float, float]] = []
    best = float("inf")
    for t_ms, mse in sorted(points):
        if mse < best:
            best = mse
            out.append((t_ms, mse))
    return out


def _tta_ms(points: list[tuple[float, float]], target: float) -> float | None:
    """Wall-clock time at which the envelope first reaches ``target`` (linear in time)."""
    env = _monotone(points)
    prev: tuple[float, float] | None = None
    for t_ms, mse in env:
        if mse <= target:
            if prev is None:
                return t_ms
            t0, m0 = prev
            if m0 <= mse:
                return t_ms
            frac = (m0 - target) / (m0 - mse)
            return t0 + max(0.0, min(1.0, frac)) * (t_ms - t0)
        prev = (t_ms, mse)
    return None


def _best_within(points: list[tuple[float, float]], budget_ms: float) -> tuple[float, bool] | None:
    """Best MSE reachable inside ``budget_ms``.

    Returns ``(mse, over_budget)``.  When no budget point of the curve fits the
    window, the cheapest point is reported with ``over_budget=True`` so the
    comparison stays defined and the overrun is visible in the JSON.
    """
    vals = [mse for t_ms, mse in points if t_ms <= budget_ms]
    if vals:
        return (min(vals), False)
    if not points:
        return None
    t_min, m_min = min(points)
    return (m_min, True)


def _run(ds, k: int, kind: str, epochs: float, seed: int, layer: str) -> dict[str, Any]:
    n, d = ds.x_train.shape
    if layer == "layer2":
        if kind == "emeans":
            r = fit_official_emeans(ds.x_train, k, nepochs=epochs, seed=seed)
            teleports = 0
            splits = 0
        else:
            r = MAMeans(
                d,
                k,
                MAMeansConfig(
                    nepochs=epochs,
                    precision="bf16",
                    enable_neyman_sampling=False,
                    enable_exact_tile_bypass=False,
                    enable_cuda_graph=True,
                    seed=seed,
                ),
            ).fit(ds.x_train)
            teleports = int(r.n_teleports)
            splits = int(r.n_splits)
    else:
        if kind == "emeans":
            r = fit_meta_emeans(ds.x_train, k, nepochs=epochs, precision="torch_fp32", seed=seed)
            teleports = 0
            splits = 0
        else:
            r = MAMeans(
                d,
                k,
                MAMeansConfig(
                    nepochs=epochs,
                    precision="torch_fp32",
                    enable_neyman_sampling=False,
                    enable_exact_tile_bypass=False,
                    enable_cuda_graph=False,
                    seed=seed,
                ),
            ).fit(ds.x_train)
            teleports = int(r.n_teleports)
            splits = int(r.n_splits)
    ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
    return {
        "epochs": float(epochs),
        "seed": seed,
        "time_ms": float(r.wall_time_sec * 1000.0),
        "test_mse": float(ev.test_mse),
        "train_mse": float(ev.train_mse),
        "dead": int(ev.dead_clusters),
        "n_splits": splits,
        "n_teleports": teleports,
    }


def _per_seed_curves(runs: list[dict[str, Any]], seeds: list[int]) -> dict[int, list[tuple[float, float]]]:
    by_seed: dict[int, list[tuple[float, float]]] = {s: [] for s in seeds}
    for r in runs:
        by_seed[r["seed"]].append((r["time_ms"], r["test_mse"]))
    return by_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--layer1", action="store_true", default=True)
    ap.add_argument("--no-layer1", dest="layer1", action="store_false")
    ap.add_argument("--layers", nargs="+", choices=["layer1", "layer2"], default=None,
                    help="restrict the sweep to a subset of operator layers")
    ap.add_argument("--emeans-grid", nargs="+", type=float, default=None,
                    help="override the e-means epoch grid")
    ap.add_argument("--ma-grid", nargs="+", type=float, default=None,
                    help="override the MA-Means epoch grid")
    ap.add_argument("--out", type=str, default="results/real_time_to_accuracy.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU required"

    out_path = Path(args.out)
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    results: dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "grid": existing.get("meta", {}).get("grid") or {
                "layer2_emeans": EMEANS_EPOCHS_BF16,
                "layer2_ma": MA_EPOCHS_BF16,
                "layer1_emeans": EMEANS_EPOCHS_FP32,
                "layer1_ma": MA_EPOCHS_FP32,
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "benchmarks": existing.get("benchmarks", {}),
    }

    # Warm the Triton JIT + CUDA-graph allocator once per dimension.
    for dw in (4, 96, 128, 768):
        xw = torch.randn(4096, dw, device=device)
        _ = fit_official_emeans(xw, 64, nepochs=2.0, seed=0)
        _ = MAMeans(dw, 64, MAMeansConfig(nepochs=2.0, precision="bf16",
                                          enable_neyman_sampling=False,
                                          enable_exact_tile_bypass=False,
                                          enable_cuda_graph=True, seed=0)).fit(xw)
        del xw
    torch.cuda.empty_cache()

    for ds_key in args.datasets:
        n_train = FULL_TRAIN.get(ds_key, args.n_train)
        print(f"\n==================== {ds_key} (n_train={n_train}) ====================", flush=True)
        ds = load_real_dataset(ds_key, n_train=n_train, n_val=10_000, n_test=10_000, seed=42, device=device)
        n, d = ds.x_train.shape
        print(f"loaded train=({n:,}, {d})", flush=True)
        cell = results["benchmarks"].setdefault(ds_key, {"n_train": n, "d": d, "by_k": {}})

        for k in args.ks:
            print(f"\n--- {ds_key} K={k} ---", flush=True)
            layers = args.layers or (["layer2"] + (["layer1"] if args.layer1 else []))
            layers_out: dict[str, Any] = {}
            for layer in layers:
                em_default = EMEANS_EPOCHS_BF16 if layer == "layer2" else EMEANS_EPOCHS_FP32
                ma_default = MA_EPOCHS_BF16 if layer == "layer2" else MA_EPOCHS_FP32
                em_grid = args.emeans_grid or em_default
                ma_grid = args.ma_grid or ma_default
                runs: dict[str, list[dict[str, Any]]] = {"emeans": [], "ma": []}
                for seed in args.seeds:
                    for ep in em_grid:
                        r = _run(ds, k, "emeans", ep, seed, layer)
                        runs["emeans"].append(r)
                        print(f"  [{layer}] e-means seed={seed} ep={ep:<5} {r['time_ms']:9.1f}ms "
                              f"mse={r['test_mse']:.6g} dead={r['dead']}", flush=True)
                    for ep in ma_grid:
                        r = _run(ds, k, "ma", ep, seed, layer)
                        runs["ma"].append(r)
                        print(f"  [{layer}] MA-Core seed={seed} ep={ep:<5} {r['time_ms']:9.1f}ms "
                              f"mse={r['test_mse']:.6g} dead={r['dead']} tp={r['n_teleports']}", flush=True)

                # Reference: the reference solver at its canonical 5-epoch budget.
                ref_pts = [(r["time_ms"], r["test_mse"]) for r in runs["emeans"] if abs(r["epochs"] - 5.0) < 1e-9]
                ref_time = statistics.fmean(t for t, _ in ref_pts)
                ref_mse = statistics.fmean(m for _, m in ref_pts)

                em_seed = _per_seed_curves(runs["emeans"], args.seeds)
                ma_seed = _per_seed_curves(runs["ma"], args.seeds)
                em_tta = [t for s in args.seeds for t in [_tta_ms(em_seed[s], ref_mse)] if t is not None]
                ma_tta = [t for s in args.seeds for t in [_tta_ms(ma_seed[s], ref_mse)] if t is not None]
                em_at_p = [_best_within(em_seed[s], ref_time) for s in args.seeds]
                ma_at_p = [_best_within(ma_seed[s], ref_time) for s in args.seeds]
                em_at = [v[0] for v in em_at_p if v is not None]
                ma_at = [v[0] for v in ma_at_p if v is not None]
                ma_over_budget = any(v[1] for v in ma_at_p)

                # Equal-accuracy comparison at the *best* accuracy either solver
                # reaches anywhere on its curve (the honest "same quality" point).
                floor = min(min(m for _, m in em_seed[s]) for s in args.seeds)
                em_floor_tta = [t for s in args.seeds for t in [_tta_ms(em_seed[s], floor * 1.0005)] if t is not None]
                ma_floor_tta = [t for s in args.seeds for t in [_tta_ms(ma_seed[s], floor * 1.0005)] if t is not None]

                layers_out[layer] = {
                    "reference_epochs": 5.0,
                    "reference_time_ms": ref_time,
                    "reference_mse": ref_mse,
                    "emeans_tta_ms_median": statistics.median(em_tta) if em_tta else None,
                    "ma_tta_ms_median": statistics.median(ma_tta) if ma_tta else None,
                    "tta_speedup": (statistics.median(em_tta) / statistics.median(ma_tta)) if (em_tta and ma_tta) else None,
                    "emeans_tta_seeds": em_tta,
                    "ma_tta_seeds": ma_tta,
                    "best_mse_at_ref_time_emeans": statistics.fmean(em_at) if em_at else None,
                    "best_mse_at_ref_time_ma": statistics.fmean(ma_at) if ma_at else None,
                    "equal_time_mse_delta_pct": (
                        100.0 * (statistics.fmean(ma_at) / statistics.fmean(em_at) - 1.0)
                        if (em_at and ma_at) else None
                    ),
                    "equal_time_ma_over_budget": ma_over_budget,
                    "em_best_mse": min(m for s in args.seeds for _, m in em_seed[s]),
                    "ma_best_mse": min(m for s in args.seeds for _, m in ma_seed[s]),
                    "tta_em_to_ma_best_ms": statistics.median(
                        [_tta_ms(em_seed[s], min(m for _, m in ma_seed[s])) for s in args.seeds
                         if _tta_ms(em_seed[s], min(m for _, m in ma_seed[s])) is not None]
                    ) if any(_tta_ms(em_seed[s], min(m for _, m in ma_seed[s])) for s in args.seeds) else None,
                    "ma_best_time_ms": statistics.median(
                        [min(t for t, m in ma_seed[s] if m == min(mm for _, mm in ma_seed[s])) for s in args.seeds]
                    ),
                    "floor_mse": floor,
                    "floor_tta_ms_emeans": statistics.median(em_floor_tta) if em_floor_tta else None,
                    "floor_tta_ms_ma": statistics.median(ma_floor_tta) if ma_floor_tta else None,
                    "floor_tta_speedup": (
                        statistics.median(em_floor_tta) / statistics.median(ma_floor_tta)
                        if (em_floor_tta and ma_floor_tta) else None
                    ),
                    "curves": {name: rs for name, rs in runs.items()},
                }
                print(f"  >>> [{layer}] K={k}: ref 5ep = {ref_mse:.6g} @ {ref_time:.0f}ms | "
                      f"TTA e-means {layers_out[layer]['emeans_tta_ms_median']}ms vs MA "
                      f"{layers_out[layer]['ma_tta_ms_median']}ms "
                      f"(speedup {layers_out[layer]['tta_speedup']}) | "
                      f"equal-time MSE Δ {layers_out[layer]['equal_time_mse_delta_pct']}% | "
                      f"floor speedup {layers_out[layer]['floor_tta_speedup']}", flush=True)

            cell["by_k"].setdefault(str(k), {}).update(layers_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        del ds
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
