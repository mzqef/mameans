"""Multi-budget curves for the classical real-world baselines.

The equal-distortion comparison in ``run_real_time_to_accuracy.py`` only sweeps
``MA-Means`` and ``Meta e-means``.  This script measures the *other* methods on
the same corpora and at several budgets, so that the real-data MSE-vs-time
figures contain every solver and not just the two headline ones:

  * ``Lloyd-k-means++``        -- epochs {5, 10, 25}
  * ``Sculley-MBKM``           -- epochs {3, 5, 12, 25}
  * ``SR-MBKM``                -- epochs {2, 3, 5, 12}
  * ``FAISS GpuKmeans``        -- fixed 25 iterations
  * ``Flash-KMeans``           -- fixed 25 iterations
  * ``Hamerly`` / ``Ball``     -- 25 epochs, ``k-means++`` init

Output: ``results/real_baseline_curves.json`` in the same shape as the TTA file.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from mameans import (
    MAMeans,
    MAMeansConfig,
    evaluate_clustering,
    fit_flash_kmeans,
    fit_geometric_kmeans,
    fit_lloyd,
    fit_official_emeans,
    fit_minibatch_kmeans,
    fit_srmbatch_kmeans,
    load_real_dataset,
)
from mameans.baselines.faiss_kmeans import fit_faiss_gpu_kmeans

FULL_TRAIN = {"nyc-taxi-4d": None}

# method key -> (builder, list of budgets)
SPEC: dict[str, tuple[str, list[float]]] = {
    "lloyd_pp": ("lloyd", [5.0, 10.0, 25.0]),
    "mbkm": ("mbkm", [3.0, 5.0, 12.0, 25.0]),
    "srmbkm": ("srmbkm", [2.0, 3.0, 5.0, 12.0]),
    "faiss_gpu": ("faiss", [25.0]),
    "flash": ("flash", [25.0]),
    "hamerly": ("hamerly", [25.0]),
    "ball": ("ball", [25.0]),
}


def _fit(kind: str, x: torch.Tensor, k: int, budget: float, seed: int):
    if kind == "lloyd":
        return fit_lloyd(x, k, nepochs=int(budget), init="kmeans++", precision="torch_fp32", seed=seed)
    if kind == "mbkm":
        return fit_minibatch_kmeans(x, k, nepochs=budget, precision="torch_fp32", seed=seed)
    if kind == "srmbkm":
        return fit_srmbatch_kmeans(x, k, nepochs=budget, precision="torch_fp32", seed=seed)
    if kind == "faiss":
        return fit_faiss_gpu_kmeans(x, k, nepochs=int(budget), seed=seed)
    if kind == "flash":
        return fit_flash_kmeans(x, k, niter=int(budget), seed=seed)
    if kind in {"hamerly", "ball", "elkan"}:
        return fit_geometric_kmeans(x, k, nepochs=int(budget), variant=kind, seed=seed, init="kmeans++")
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--methods", nargs="+", default=list(SPEC))
    ap.add_argument("--out", type=str, default="results/real_baseline_curves.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    out_path = Path(args.out)
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}
    results: dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "spec": {m: SPEC[m][1] for m in args.methods},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "benchmarks": existing.get("benchmarks", {}),
    }

    # Warm the allocator / JIT caches once per dimension.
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
        ds = load_real_dataset(ds_key, n_train=n_train, n_val=10_000, n_test=10_000,
                              seed=42, device=device)
        n, d = ds.x_train.shape
        cell = results["benchmarks"].setdefault(ds_key, {"n_train": n, "d": d, "by_k": {}})
        for k in args.ks:
            print(f"\n--- {ds_key} K={k} ---", flush=True)
            methods_out: dict[str, Any] = {}
            for method in args.methods:
                kind, budgets = SPEC[method]
                runs: list[dict[str, Any]] = []
                for seed in args.seeds:
                    for budget in budgets:
                        try:
                            r = _fit(kind, ds.x_train, k, budget, seed)
                        except Exception as exc:  # noqa: BLE001 - record, never abort the sweep
                            print(f"  [{method}] seed={seed} budget={budget:g} FAILED: {exc}", flush=True)
                            continue
                        ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                        rec = {
                            "budget": float(budget),
                            "seed": seed,
                            "time_ms": float(r.wall_time_sec * 1000.0),
                            "test_mse": float(ev.test_mse),
                            "dead": int(ev.dead_clusters),
                        }
                        runs.append(rec)
                        print(f"  [{method}] seed={seed} budget={budget:g} {rec['time_ms']:9.1f}ms "
                              f"mse={rec['test_mse']:.6g} dead={rec['dead']}", flush=True)
                if runs:
                    methods_out[method] = {"runs": runs}
            cell["by_k"].setdefault(str(k), {}).update(methods_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del ds
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
