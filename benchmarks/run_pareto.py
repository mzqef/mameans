#!/usr/bin/env python
"""Equal-wall-clock-time and equal-FLOPs Pareto curves on real embeddings.

For every method we sweep a budget grid (0.5 .. 25 effective epochs), measure
(median wall time, median FP64 Test MSE, effective epochs) across seeds, and
build the lower-left Pareto envelope.  Baselines are then queried at the exact
wall-clock / distance-evaluation budgets of MA-Means, which is the fair
"equal resource" comparison required by the roadmap.

Example
-------
    python benchmarks/run_pareto.py --datasets sift1m --k 1024 --seeds 42 43 \
        --out benchmarks/real_pareto_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mameans import (  # noqa: E402
    MAMeans,
    MAMeansConfig,
    evaluate_clustering,
    fit_flash_kmeans,
    fit_lloyd,
    fit_meta_emeans,
    fit_official_emeans,
    load_real_dataset,
)
from mameans.baselines.faiss_kmeans import find_faiss_gpu_python, fit_faiss_gpu_kmeans  # noqa: E402
from _warmup import warmup  # noqa: E402
from mameans.datasets_real import REAL_DATASETS, is_prepared  # noqa: E402
from mameans.pareto import cost_at_value, equal_budget_table, pareto_frontier  # noqa: E402

GRID_FRACTIONAL = [0.5, 0.75, 1.0, 1.4, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0]
GRID_INTEGER = [1, 2, 3, 5, 8, 12, 18, 25]

METHOD_LABELS = {
    "ma_core": "MA-Means-Core (FP32)",
    "ma_core_bf16": "MA-Means-Core (BF16)",
    "ma_full": "MA-Means-Full (FP32)",
    "ma_full_bf16": "MA-Means-Full (BF16)",
    "meta_port": "Meta e-means port (FP32)",
    "meta_port_bf16": "Meta e-means port (BF16)",
    "meta_official": "Official Meta e-means (BF16)",
    "lloyd_pp": "Lloyd-k-means++",
    "flash": "Flash-KMeans",
    "faiss_gpu": "FAISS GpuKmeans",
}


def make_runner(method: str, x: torch.Tensor, k: int, seed: int, budget: float, x_path: Path | None):
    n, d = x.shape
    if method == "ma_core":
        cfg = MAMeansConfig(
            nepochs=float(budget),
            precision="torch_fp32",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if method == "ma_core_bf16":
        cfg = MAMeansConfig(
            nepochs=float(budget),
            precision="bf16",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if method == "ma_full":
        cfg = MAMeansConfig(
            nepochs=float(budget),
            precision="torch_fp32",
            max_tiles=65536,
            ckpt_mode="int8_chord",
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if method == "ma_full_bf16":
        cfg = MAMeansConfig(
            nepochs=float(budget),
            precision="bf16",
            max_tiles=65536,
            ckpt_mode="int8_chord",
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if method == "meta_port":
        return lambda: fit_meta_emeans(x, k, nepochs=float(budget), precision="torch_fp32", seed=seed)
    if method == "meta_port_bf16":
        return lambda: fit_meta_emeans(x, k, nepochs=float(budget), precision="bf16", seed=seed)
    if method == "meta_official":
        return lambda: fit_official_emeans(x, k, nepochs=float(budget), seed=seed)
    if method == "lloyd_pp":
        return lambda: fit_lloyd(x, k, nepochs=int(round(budget)), init="kmeans++", precision="torch_fp32", seed=seed)
    if method == "flash":
        return lambda: fit_flash_kmeans(x, k, niter=int(round(budget)), seed=seed)
    if method == "faiss_gpu":
        return lambda: fit_faiss_gpu_kmeans(x, k, nepochs=int(round(budget)), seed=seed, x_path=x_path)
    raise KeyError(method)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=["sift1m"])
    ap.add_argument("--k", nargs="+", type=int, default=[1024])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["ma_core", "ma_core_bf16", "meta_port", "meta_port_bf16", "meta_official", "lloyd_pp", "flash", "faiss_gpu"],
        choices=list(METHOD_LABELS),
    )
    ap.add_argument("--repeat", type=int, default=2, help="runs per grid point; the last is timed (JIT warmup)")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/real_pareto_results.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    warmup(device)
    if "faiss_gpu" in args.methods and find_faiss_gpu_python() is None:
        print("[warn] no faiss-gpu interpreter found (set MAMEANS_FAISS_GPU_PYTHON); skipping GpuKmeans")
        args.methods = [m for m in args.methods if m != "faiss_gpu"]
    results: dict = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                     "n_train": args.n_train, "seeds": args.seeds, "datasets": {}}
    if args.out.exists():
        try:
            prev = json.loads(args.out.read_text())
            results["datasets"] = prev.get("datasets", {})
            print(f"[merge] kept {len(results['datasets'])} dataset block(s) from {args.out}")
        except Exception:
            pass
    t0 = time.time()

    for key in args.datasets:
        if not is_prepared(key, args.data_root):
            print(f"[skip] {key}: not prepared")
            continue
        ds = load_real_dataset(key, root=args.data_root, n_train=args.n_train, n_val=10_000, n_test=10_000, seed=42, device=device)
        n, d = ds.x_train.shape
        print(f"\n=== {key} n={n} d={d} ===")
        faiss_path = None
        if "faiss_gpu" in args.methods:
            import numpy as np

            import os, tempfile

            shm = Path("/dev/shm")
            faiss_path = (shm if os.access(shm, os.W_OK) else Path(tempfile.gettempdir())) / f"mameans_pareto_{key}_n{n}.npy"
            if not faiss_path.exists():
                np.save(faiss_path, ds.x_train.detach().to("cpu", torch.float32).numpy())

        for k in args.k:
            print(f"\n  -- K={k} --")
            raw: dict[str, dict[float, list[dict]]] = {}
            for seed in args.seeds:
                for method in args.methods:
                    grid = (
                        GRID_FRACTIONAL
                        if method in {"ma_core", "ma_core_bf16", "ma_full", "ma_full_bf16", "meta_port", "meta_port_bf16", "meta_official"}
                        else GRID_INTEGER
                    )
                    for budget in grid:
                        torch.manual_seed(seed)
                        torch.cuda.empty_cache()
                        gc.collect()
                        label = METHOD_LABELS[method]
                        try:
                            runner = make_runner(method, ds.x_train, k, seed, budget, faiss_path)
                            for rep in range(max(1, args.repeat)):
                                torch.manual_seed(seed)
                                r = runner()
                                if rep < args.repeat - 1:
                                    del r
                                    torch.cuda.empty_cache()
                        except Exception as exc:
                            print(f"    {label:26s} {budget:5.2f}ep | SKIP {type(exc).__name__}: {exc}"[:180])
                            raw.setdefault(method, {}).setdefault(budget, []).append(
                                {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                            )
                            continue
                        ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                        rec = {
                            "status": "ok",
                            "eff_ep": r.distance_evals / float(n * k),
                            "time_ms": r.wall_time_sec * 1000.0,
                            "test_mse": ev.test_mse,
                            "dead": int(ev.dead_clusters),
                            "byp_ep": getattr(r, "n_bypassed_rows", 0) / float(n),
                        }
                        raw.setdefault(method, {}).setdefault(float(budget), []).append(rec)
                        print(f"    {label:26s} {budget:5.2f}ep | {rec['time_ms']:9.1f}ms | EffEp={rec['eff_ep']:6.2f} | TestMSE={rec['test_mse']:10.4f}")
                        del r
                        torch.cuda.empty_cache()

            summary: dict = {"points": {}, "pareto_time": {}, "pareto_flops": {}, "equal_wall_time": {}, "equal_flops": {}, "time_to_target": {}}
            agg: dict[str, list[tuple[float, float, float]]] = {}
            for method, per_budget in raw.items():
                points = []
                for budget, recs in sorted(per_budget.items()):
                    ok = [r for r in recs if r.get("status") == "ok"]
                    if not ok:
                        continue
                    t_med = statistics.median([r["time_ms"] for r in ok])
                    m_med = statistics.median([r["test_mse"] for r in ok])
                    e_med = statistics.median([r["eff_ep"] for r in ok])
                    points.append({"budget": budget, "time_ms": t_med, "test_mse": m_med, "eff_ep": e_med})
                summary["points"][method] = points
                time_curve = pareto_frontier([(p["time_ms"], p["test_mse"]) for p in points])
                flop_curve = pareto_frontier([(p["eff_ep"], p["test_mse"]) for p in points])
                summary["pareto_time"][method] = time_curve
                summary["pareto_flops"][method] = flop_curve
                agg[method] = [(p["time_ms"], p["test_mse"], p["eff_ep"]) for p in points]

            ref_method = "ma_core_bf16" if "ma_core_bf16" in summary["pareto_time"] else (
                "ma_core" if "ma_core" in summary["pareto_time"] else "ma_full"
            )
            if ref_method in summary["pareto_time"]:
                ref = summary["pareto_time"][ref_method]
                budgets_t = [t for t, _ in ref]
                summary["equal_wall_time"] = equal_budget_table(summary["pareto_time"], budgets_t, reference=ref_method)
                budgets_e = [x for x, _ in summary["pareto_flops"][ref_method]]
                summary["equal_flops"] = equal_budget_table(summary["pareto_flops"], budgets_e, reference=ref_method)

                target_pts = [p for p in summary["points"][ref_method] if abs(p["budget"] - 5.0) < 1e-9]
                if target_pts:
                    target = target_pts[0]["test_mse"]
                    summary["target_mse_ref_5ep"] = target
                    summary["target_ref_method"] = ref_method
                    for method, curve in summary["pareto_time"].items():
                        summary["time_to_target"][method] = {
                            "time_ms": cost_at_value(curve, target),
                            "eff_ep": cost_at_value(summary["pareto_flops"][method], target),
                        }

            results["datasets"].setdefault(key, {})[str(k)] = summary
            results["elapsed_sec"] = round(time.time() - t0, 1)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"  [saved] {args.out}")
        if faiss_path is not None:
            faiss_path.unlink(missing_ok=True)
        del ds
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\nDone in {time.time() - t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
