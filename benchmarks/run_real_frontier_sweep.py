"""Full epoch-grid frontier: MA-Means vs the shipped Meta e-means on R1.

Both methods are swept over the *same* epoch grid so the comparison is not
anchored at 5 epochs.  Every point is a 10-seed mean distortion plus a
steady-state wall clock (min of ``--repeats`` timed runs, warm-up discarded),
so the resulting (time, MSE) curve is a genuine equal-anything frontier.

Writes a new file; no existing result artefact is touched.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mameans import (  # noqa: E402
    MAMeans,
    MAMeansConfig,
    evaluate_clustering,
    fit_official_emeans,
    load_real_dataset,
)


def ma_cfg(seed: int, ep: float, **kw) -> MAMeansConfig:
    base = dict(
        nepochs=float(ep),
        precision="bf16",
        enable_ward_surgery=False,
        enable_teleport_merge_split=False,
        enable_velocity_memory=False,
        enable_neyman_sampling=False,
        enable_exact_tile_bypass=False,
        enable_kalman_step=True,
        enable_dead_revival=True,
        enable_cuda_graph=True,
        fast_init_sample=True,
        fast_row_norm=True,
        seed=seed,
    )
    base.update(kw)
    return MAMeansConfig(**base)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sift1m", "deep10m", "cohere10m"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--epochs", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0, 5.0, 7.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/real_frontier_sweep.json")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    out: dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "n_train": ("all remaining rows" if args.n_train <= 0 else args.n_train),
            "epochs": args.epochs,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "methods": {
                "emeans": "Official Meta FAIR faiss.contrib.e_means.Emeans",
                "ma": "MA-Means Layer-2 BF16 graph: Kalman step + O(K) revival + fast_init_sample + fast_row_norm",
            },
            "timing": f"min of {args.repeats} timed runs after one discarded warm-up",
        },
        "benchmarks": {},
    }

    for ds_key in args.datasets:
        n_req = None if args.n_train <= 0 else args.n_train
        ds = load_real_dataset(ds_key, n_train=n_req, n_val=10_000, n_test=10_000,
                               seed=42, device="cuda")
        n, d = ds.x_train.shape
        print(f"\n===== {ds_key} ({n:,}x{d}) =====", flush=True)
        out["benchmarks"][ds_key] = {"n_train": n, "d": d, "by_k": {}}
        for k in args.ks:
            cell: dict = {}
            for method in ("emeans", "ma"):
                rows = []
                for ep in args.epochs:
                    def _fit(ep=ep, seed=args.seeds[0], method=method):
                        if method == "emeans":
                            return fit_official_emeans(ds.x_train, k, nepochs=ep, seed=seed)
                        return MAMeans(d, k, ma_cfg(seed, ep)).fit(ds.x_train)

                    _fit()  # discarded warm-up
                    torch.cuda.synchronize()
                    ms = min(_fit().wall_time_sec * 1e3 for _ in range(args.repeats))
                    mse, dead = [], []
                    for seed in args.seeds:
                        if method == "emeans":
                            r = fit_official_emeans(ds.x_train, k, nepochs=ep, seed=seed)
                        else:
                            r = MAMeans(d, k, ma_cfg(seed, ep)).fit(ds.x_train)
                        ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                        mse.append(ev.test_mse)
                        dead.append(ev.dead_clusters)
                    rows.append({
                        "epochs": ep,
                        "mse": statistics.fmean(mse),
                        "mse_std": statistics.stdev(mse),
                        "dead_max": max(dead),
                        "ms": ms,
                    })
                    print(f"  {method:6s} {ep:4.1f}ep  mse={rows[-1]['mse']:10.6g}  ms={ms:8.2f}", flush=True)
                cell[method] = rows
            out["benchmarks"][ds_key]["by_k"][str(k)] = cell
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        del ds
        torch.cuda.empty_cache()
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
