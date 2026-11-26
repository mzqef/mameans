#!/usr/bin/env python
"""Single-variable hyper-parameter sensitivity sweeps for MA-Means.

Covers the roadmap grid H in {4,8,16}, r in {8,16,32}, P_max (max_tiles) in
{1024..65536}, epsilon_u in {0.25,0.5,0.75} and eta_conf in {1.5,2,3}, plus an
optional high-dimensional pass on the 768-d real embeddings.

Example
-------
    python benchmarks/run_sensitivity.py --datasets sift1m --n-train 200000 \
        --k 1024 --seeds 42 43 44 --out benchmarks/real_sensitivity_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mameans import MAMeans, MAMeansConfig, evaluate_clustering, load_real_dataset  # noqa: E402
from _warmup import warmup  # noqa: E402
from mameans.datasets_real import REAL_DATASETS, is_prepared  # noqa: E402

SWEEPS: dict[str, list[dict]] = {
    "H": [{"horizon": v} for v in (4, 8, 16)],
    "r": [{"sketch_dim": v} for v in (8, 16, 32)],
    "Pmax": [{"max_tiles": v} for v in (1024, 2048, 4096, 8192, 16384, 65536)],
    "epsilon_u": [{"uniform_explore_floor": v} for v in (0.25, 0.5, 0.75)],
    "eta_conf": [{"ward_confidence_eta": v} for v in (1.5, 2.0, 3.0)],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=["sift1m"])
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--nepochs", type=float, default=3.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--out", type=Path, default=Path("benchmarks/real_sensitivity_results.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    warmup(device)
    results: dict = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_train": args.n_train,
        "k": args.k,
        "nepochs": args.nepochs,
        "seeds": args.seeds,
        "sweeps": {},
    }
    t0 = time.time()

    for key in args.datasets:
        if not is_prepared(key, args.data_root):
            print(f"[skip] {key}: not prepared")
            continue
        ds = load_real_dataset(key, root=args.data_root, n_train=args.n_train, n_val=10_000, n_test=10_000, seed=42, device=device)
        d = ds.x_train.shape[1]
        print(f"\n=== {key} n={ds.x_train.shape[0]} d={d} K={args.k} ({args.nepochs}ep) ===")
        results["sweeps"][key] = {}

        configs: list[tuple[str, str, dict]] = [("baseline", "default", {})]
        for sweep, entries in SWEEPS.items():
            for entry in entries:
                configs.append((sweep, ",".join(f"{k}={v}" for k, v in entry.items()), entry))

        for sweep, setting, overrides in configs:
            recs = []
            for seed in args.seeds:
                cfg = MAMeansConfig(
                    nepochs=args.nepochs,
                    precision="torch_fp32",
                    seed=seed,
                    **overrides,
                )
                try:
                    r = MAMeans(d, args.k, cfg).fit(ds.x_train)
                except Exception as exc:
                    recs.append({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                    continue
                ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                recs.append(
                    {
                        "status": "ok",
                        "test_mse": ev.test_mse,
                        "dead": int(ev.dead_clusters),
                        "imb": ev.imbalance_factor,
                        "time_ms": r.wall_time_sec * 1000.0,
                        "eff_ep": r.distance_evals / float(ds.x_train.shape[0] * args.k),
                        "byp_ep": getattr(r, "n_bypassed_rows", 0) / float(ds.x_train.shape[0]),
                        "mem_kb": r.memory_table_bytes / 1024.0,
                        "n_splits": int(r.n_splits),
                        "n_teleports": int(r.n_teleports),
                    }
                )
                del r
            ok = [r for r in recs if r.get("status") == "ok"]
            if not ok:
                results["sweeps"][key].setdefault(sweep, {})[setting] = {"status": "error", "error": recs[0].get("error")}
                print(f"  {sweep:10s} {setting:22s} | ERROR {recs[0].get('error')}")
                continue
            entry = {"n_seeds": len(ok)}
            for field in ["test_mse", "dead", "imb", "time_ms", "eff_ep", "byp_ep", "mem_kb", "n_splits", "n_teleports"]:
                vals = [r[field] for r in ok]
                entry[f"{field}_med"] = statistics.median(vals)
                entry[f"{field}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            results["sweeps"][key].setdefault(sweep, {})[setting] = entry
            print(
                f"  {sweep:10s} {setting:22s} | TestMSE={entry['test_mse_med']:9.4f}±{entry['test_mse_std']:7.4f} | "
                f"Dead={entry['dead_med']:5.1f} | Byp={entry['byp_ep_med']:5.3f} | {entry['time_ms_med']:7.1f}ms | "
                f"Mem={entry['mem_kb_med']:7.1f}KB"
            )
            torch.cuda.empty_cache()
            gc.collect()

        results["elapsed_sec"] = round(time.time() - t0, 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  [saved] {args.out}")
        del ds

    print(f"\nDone in {time.time() - t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
