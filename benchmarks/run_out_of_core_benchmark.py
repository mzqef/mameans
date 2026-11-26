"""5-seed Out-of-Core Host-RAM streaming benchmark empirically verifying Theorem 5.

Streams 1,000,000 vectors in 256 dimensions (~1.0 GB Host RAM, K=512, 10 epochs)
across PCIe to the GPU under a bounded tile footprint (max_tiles=32768 -> S=31,
mean cluster occupancy rho = n / (K * S) = 63.0), auditing zero assignment false
positives (`audit_zero_fp=True`) on every bypassed host row.

Writes `results/out_of_core_5seed.json`.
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

from mameans import MAMeans, MAMeansConfig, evaluate_clustering, make_dataset  # noqa: E402
from mameans.baselines.meta_emeans import fit_meta_emeans_out_of_core  # noqa: E402


def _med_std(vals: list[float]) -> tuple[float, float]:
    return statistics.median(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--nepochs", type=float, default=10.0)
    ap.add_argument("--max-tiles", type=int, default=32_768)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", type=str, default="results/out_of_core_5seed.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dev = "cuda"

    # Warm JIT once
    ds_w = make_dataset("gaussian_balanced", n_train=8192, n_eval=512, d=args.d, k=64, seed=0, device="cpu")
    _ = fit_meta_emeans_out_of_core(ds_w.x_train, 64, nepochs=2.0, precision="bf16", seed=0, device=dev)
    _ = MAMeans(
        args.d,
        64,
        MAMeansConfig(nepochs=3.0, precision="bf16", max_tiles=512, seed=0),
    ).fit_out_of_core(ds_w.x_train, device=dev, audit_zero_fp=True)
    del ds_w
    torch.cuda.empty_cache()

    records: dict[str, list[dict]] = {
        "meta_ooc_10ep": [],
        "ma_ooc_neyman_byp": [],
        "ma_ooc_unif_byp": [],
    }

    for seed in args.seeds:
        ds_cpu = make_dataset(
            "gaussian_balanced",
            n_train=args.n_train,
            n_eval=10_000,
            d=args.d,
            k=args.k,
            seed=seed,
            device="cpu",
        )
        x_eval_tr = ds_cpu.x_train[:200_000].to(dev)
        x_eval_te = ds_cpu.x_test.to(dev)

        r0 = fit_meta_emeans_out_of_core(
            ds_cpu.x_train, args.k, nepochs=args.nepochs, precision="bf16", seed=seed, device=dev
        )
        ev0 = evaluate_clustering(x_eval_tr, x_eval_te, r0.centroids)
        records["meta_ooc_10ep"].append({
            "seed": seed,
            "time_ms": r0.wall_time_sec * 1e3,
            "pcie_gb": r0.extra["pcie_bytes_actual"] / (1024.0**3),
            "pcie_naive_gb": r0.extra["pcie_bytes_naive"] / (1024.0**3),
            "pcie_saved_pct": 0.0,
            "byp_ep": 0.0,
            "eff_ep": r0.distance_evals / (args.n_train * args.k),
            "test_mse": ev0.test_mse,
            "dead": ev0.dead_clusters,
            "false_positives": 0,
        })

        for tag, use_neyman in (("ma_ooc_neyman_byp", True), ("ma_ooc_unif_byp", False)):
            cfg = MAMeansConfig(
                nepochs=args.nepochs,
                precision="bf16",
                max_tiles=args.max_tiles,
                enable_neyman_sampling=use_neyman,
                enable_exact_tile_bypass=True,
                ckpt_mode="int8_chord",
                seed=seed,
            )
            rm = MAMeans(args.d, args.k, cfg).fit_out_of_core(
                ds_cpu.x_train, device=dev, audit_zero_fp=True
            )
            evm = evaluate_clustering(x_eval_tr, x_eval_te, rm.centroids)
            records[tag].append({
                "seed": seed,
                "time_ms": rm.wall_time_sec * 1e3,
                "pcie_gb": rm.extra["pcie_bytes_actual"] / (1024.0**3),
                "pcie_naive_gb": rm.extra["pcie_bytes_naive"] / (1024.0**3),
                "pcie_saved_pct": rm.extra["pcie_reduction_pct"],
                "byp_ep": rm.n_bypassed_rows / args.n_train,
                "eff_ep": rm.distance_evals / (args.n_train * args.k),
                "test_mse": evm.test_mse,
                "dead": evm.dead_clusters,
                "false_positives": int(rm.extra["audit_false_positives"]),
            })
        del ds_cpu, x_eval_tr, x_eval_te
        torch.cuda.empty_cache()
        print(f"seed={seed} done", flush=True)

    summary = {}
    for tag, rows in records.items():
        mse_m, mse_s = _med_std([r["test_mse"] for r in rows])
        t_m, t_s = _med_std([r["time_ms"] for r in rows])
        ps_m, ps_s = _med_std([r["pcie_saved_pct"] for r in rows])
        bp_m, bp_s = _med_std([r["byp_ep"] for r in rows])
        ef_m, _ = _med_std([r["eff_ep"] for r in rows])
        dd_m, _ = _med_std([float(r["dead"]) for r in rows])
        summary[tag] = {
            "n_seeds": len(rows),
            "time_ms_med": round(t_m, 1),
            "time_ms_std": round(t_s, 1),
            "pcie_gb_med": round(statistics.median([r["pcie_gb"] for r in rows]), 3),
            "pcie_naive_gb": round(rows[0]["pcie_naive_gb"], 3),
            "pcie_saved_pct_med": round(ps_m, 2),
            "pcie_saved_pct_std": round(ps_s, 2),
            "byp_ep_med": round(bp_m, 3),
            "byp_ep_std": round(bp_s, 3),
            "eff_ep_med": round(ef_m, 3),
            "test_mse_med": round(mse_m, 4),
            "test_mse_std": round(mse_s, 4),
            "dead_med": round(dd_m, 1),
            "total_false_positives": sum(r["false_positives"] for r in rows),
            "runs": rows,
        }
        print(
            f"  {tag:20s} | pcie_saved={ps_m:5.2f}% | byp={bp_m:4.2f}/{ef_m:5.2f}ep "
            f"| mse={mse_m:.4f}+-{mse_s:.4f} | dead={dd_m:.1f} | fp={summary[tag]['total_false_positives']}",
            flush=True,
        )

    out = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "n_train": args.n_train,
            "d": args.d,
            "k": args.k,
            "nepochs": args.nepochs,
            "max_tiles": args.max_tiles,
            "seeds": args.seeds,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": summary,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
