"""10-seed validation of the MA-Gain sink-down on e-means' home regime (R1).

MA-Gain keeps only the mechanisms whose theorems do *not* abstain on a smooth
near-uniform manifold: the per-cluster Kalman gain (Prop. 2.1 / Thm. 2.2 / Thm. 4)
and the O(K) distortion-aware dead-cluster revival.  Ward surgery, tile bypass,
Neyman PPS and the velocity table are all disabled.

Every configuration is warmed once per (dataset, K) before timing, so the
wall-clock ratios are steady-state rather than first-call JIT artefacts.
Writes a *new* file; no existing result artefact is touched.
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


def gain_cfg(seed: int, batch_size: int | None) -> MAMeansConfig:
    return MAMeansConfig(
        nepochs=5.0,
        precision="bf16",
        enable_ward_surgery=False,
        enable_teleport_merge_split=False,
        enable_velocity_memory=False,
        enable_neyman_sampling=False,
        enable_exact_tile_bypass=False,
        enable_kalman_step=True,
        enable_dead_revival=True,  # opt-in decoupling; None would follow the surgery flag
        enable_cuda_graph=True,
        seed=seed,
        batch_size=batch_size,
    )


def run_one(kind: str, x, k: int, seed: int, bs: int | None):
    d = int(x.shape[1])
    if kind == "emeans":
        r = fit_official_emeans(x, k, nepochs=5.0, seed=seed)
    else:
        r = MAMeans(d, k, gain_cfg(seed, bs)).fit(x)
    return r, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sift1m", "deep10m", "cohere10m"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    ap.add_argument("--out", type=str, default="results/ma_gain_10seed.json")
    args = ap.parse_args()

    dev = "cuda"
    assert torch.cuda.is_available()
    cfgs = [("emeans", None), ("ma_gain_bs65536", 65536), ("ma_gain_auto", None)]
    out: dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "nepochs": 5.0,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "warm-up discarded per (dataset,K); MA-Gain = Kalman + decoupled O(K) revival only",
        },
        "benchmarks": {},
    }

    for ds_key in args.datasets:
        ds = load_real_dataset(ds_key, n_train=args.n_train, n_val=10_000, n_test=10_000,
                               seed=42, device=dev)
        n, d = ds.x_train.shape
        print(f"\n===== {ds_key} ({n:,}x{d}) =====", flush=True)
        out["benchmarks"][ds_key] = {"n_train": n, "d": d, "by_k": {}}
        for k in args.ks:
            # ---- warm-up (discarded) ----
            for kind, bs in cfgs:
                run_one(kind, ds.x_train, k, args.seeds[0], bs)
            torch.cuda.synchronize()

            runs: dict[str, list[dict]] = {name: [] for name, _ in cfgs}
            for seed in args.seeds:
                for kind, bs in cfgs:
                    name = "emeans" if kind == "emeans" else (
                        "ma_gain_bs65536" if bs == 65536 else "ma_gain_auto")
                    if kind == "emeans":
                        r = fit_official_emeans(ds.x_train, k, nepochs=5.0, seed=seed)
                        tp = 0
                    else:
                        r = MAMeans(d, k, gain_cfg(seed, bs)).fit(ds.x_train)
                        tp = int(r.n_teleports)
                    ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                    runs[name].append({
                        "seed": seed,
                        "test_mse": float(ev.test_mse),
                        "train_mse": float(ev.train_mse),
                        "dead": int(ev.dead_clusters),
                        "ms": float(r.wall_time_sec * 1e3),
                        "tp": tp,
                    })
            base = [r["test_mse"] for r in runs["emeans"]]
            base_t = [r["ms"] for r in runs["emeans"]]
            summary = {}
            for name, rows in runs.items():
                m = [r["test_mse"] for r in rows]
                t = [r["ms"] for r in rows]
                dl = [100.0 * (a / b - 1.0) for a, b in zip(m, base)]
                try:
                    from scipy import stats as _st
                    p = float(_st.ttest_rel(m, base).pvalue)
                except Exception:
                    p = float("nan")
                summary[name] = {
                    "mse": statistics.fmean(m), "mse_std": statistics.stdev(m),
                    "ms": statistics.fmean(t), "ms_std": statistics.stdev(t),
                    "dead_max": max(r["dead"] for r in rows),
                    "delta_pct": statistics.fmean(dl), "delta_std": statistics.stdev(dl),
                    "wins": sum(1 for x in dl if x < 0), "n": len(dl), "p_two_sided": p,
                    "time_ratio": statistics.fmean(t) / statistics.fmean(base_t),
                }
            out["benchmarks"][ds_key]["by_k"][str(k)] = summary
            print(f"  --- K={k} ({len(args.seeds)} seeds) ---", flush=True)
            for name in ("emeans", "ma_gain_bs65536", "ma_gain_auto"):
                s = summary[name]
                print(f"    {name:16s} mse={s['mse']:.6g}±{s['mse_std']:.2g} "
                      f"t={s['ms']:.1f}ms x{s['time_ratio']:.2f} dead={s['dead_max']} "
                      f"Δ={s['delta_pct']:+.4f}% ({s['wins']}/{s['n']}) p={s['p_two_sided']:.3f}",
                      flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        del ds
        torch.cuda.empty_cache()
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
