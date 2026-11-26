"""10-seed equal-quality frontier of MA-Means vs the shipped Meta e-means.

Compares MA-Means against the shipped Meta e-means on e-means' home regime at
*matched wall clock* rather than matched epoch count: every configuration is
warmed once per (dataset, K) before timing, and the reported ratio is
``mean(MA ms) / mean(e-means 5ep ms)``.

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

# (label, epochs)
MA_VARIANTS: list[tuple[str, float]] = [("ma_3ep", 3.0), ("ma_4ep", 4.0), ("ma_5ep", 5.0)]


def ma_cfg(seed: int, ep: float) -> MAMeansConfig:
    return MAMeansConfig(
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
        seed=seed,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sift1m", "deep10m", "cohere10m"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    ap.add_argument("--repeats", type=int, default=5, help="min-of-R wall clock per config")
    ap.add_argument("--out", type=str, default="results/ma_frontier_10seed.json")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    out: dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "n_train": args.n_train,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target": "Official Meta FAIR faiss.contrib.e_means.Emeans, nepochs=5 (shipped recipe)",
            "note": "warm-up discarded per (dataset,K); MA = Kalman step + O(K) revival + "
                    "O(k) cold-start support sampling (fast_init_sample)",
            "variants": [dict(label=lbl, nepochs=ep) for lbl, ep in MA_VARIANTS],
        },
        "benchmarks": {},
    }

    for ds_key in args.datasets:
        ds = load_real_dataset(ds_key, n_train=args.n_train, n_val=10_000, n_test=10_000,
                               seed=42, device="cuda")
        n, d = ds.x_train.shape
        print(f"\n===== {ds_key} ({n:,}x{d}) =====", flush=True)
        out["benchmarks"][ds_key] = {"n_train": n, "d": d, "by_k": {}}
        for k in args.ks:
            # warm-up (discarded) so JIT / graph capture / allocator growth is out of the timing
            fit_official_emeans(ds.x_train, k, nepochs=5.0, seed=args.seeds[0])
            for _, ep in MA_VARIANTS:
                MAMeans(d, k, ma_cfg(args.seeds[0], ep)).fit(ds.x_train)
            torch.cuda.synchronize()

            timers: dict[str, list[float]] = {}

            def _timed(tag: str, fn) -> None:
                fn()  # discarded warm
                torch.cuda.synchronize()
                best = float("inf")
                for _ in range(args.repeats):
                    best = min(best, fn())
                timers.setdefault(tag, []).append(best)

            runs: dict[str, list[dict]] = {"emeans_5ep": [], "emeans_3ep": []}
            for lbl, _ in MA_VARIANTS:
                runs[lbl] = []
            for seed in args.seeds:
                for tag, ep in (("emeans_5ep", 5.0), ("emeans_3ep", 3.0)):
                    holder = {}
                    r = fit_official_emeans(ds.x_train, k, nepochs=ep, seed=seed)
                    ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                    runs[tag].append({"seed": seed, "test_mse": float(ev.test_mse), "ms": 0.0})
                    if seed == args.seeds[0]:
                        holder["f"] = lambda ep=ep, seed=seed: fit_official_emeans(
                            ds.x_train, k, nepochs=ep, seed=seed).wall_time_sec * 1e3
                        _timed(tag, holder["f"])
                for lbl, ep in MA_VARIANTS:
                    c = ma_cfg(seed, ep)
                    r = MAMeans(d, k, c).fit(ds.x_train)
                    ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                    runs[lbl].append({"seed": seed, "test_mse": float(ev.test_mse),
                                      "dead": int(ev.dead_clusters), "ms": 0.0})
                    if seed == args.seeds[0]:
                        _timed(lbl, lambda c=c: MAMeans(d, k, c).fit(ds.x_train).wall_time_sec * 1e3)

            base = [x["test_mse"] for x in runs["emeans_5ep"]]
            base_t = statistics.fmean(timers["emeans_5ep"])
            summary = {}
            for name, rows in runs.items():
                mse = [x["test_mse"] for x in rows]
                ms = timers[name]
                delta = [100.0 * (a / c - 1.0) for a, c in zip(mse, base)]
                try:
                    from scipy import stats as st

                    p_val = float(st.ttest_rel(mse, base).pvalue)
                except Exception:
                    p_val = float("nan")
                summary[name] = {
                    "mse": statistics.fmean(mse),
                    "mse_std": statistics.stdev(mse),
                    "ms": statistics.fmean(ms),
                    "ms_min": min(ms),
                    "ms_std": statistics.stdev(ms) if len(ms) > 1 else 0.0,
                    "delta_pct": statistics.fmean(delta),
                    "delta_std": statistics.stdev(delta),
                    "wins": sum(1 for v in delta if v < 0.0),
                    "n": len(delta),
                    "p_two_sided": p_val,
                    "time_ratio": statistics.fmean(ms) / base_t,
                }
            out["benchmarks"][ds_key]["by_k"][str(k)] = summary
            print(f"  --- K={k} ({len(args.seeds)} seeds; e-means 5ep = "
                  f"{summary['emeans_5ep']['mse']:.6g} @ {summary['emeans_5ep']['ms']:.1f} ms) ---", flush=True)
            for name, s in summary.items():
                print(f"    {name:26s} mse={s['mse']:10.6g} Δ={s['delta_pct']:+.4f}% "
                      f"({s['wins']}/{s['n']}) p={s['p_two_sided']:.3f} "
                      f"t={s['ms']:7.2f}ms x{s['time_ratio']:.2f}", flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        del ds
        torch.cuda.empty_cache()
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
