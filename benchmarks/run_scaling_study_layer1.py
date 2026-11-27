"""Layer-1 scaling study: operator-neutral FP32, e-means vs the MA-Means family.

The companion script ``run_scaling_study.py`` sweeps the same doubling row-count
grid in **Layer 2** (Triton BF16 + CUDA Graph), where the wall-clock result mixes
algorithmic gains with kernel engineering.  This script isolates the algorithmic
question at large ``n``:

    every solver runs through the *identical* PyTorch FP32 primitives
    (``precision="torch_fp32"``, ``enable_hetero_cpu_shadow=False``, single
    synchronous stream), so any remaining difference is attributable to the
    algorithm and not to the kernel stack.

Both sides share ``resolve_emeans_recipe`` (the upstream Meta FAIR batch/step
scaling laws) untouched, so no solver is given a different batch budget.

Outputs ``results/scaling_study_layer1.json`` with the same
``T(e) = S + e * T_ep`` two-parameter fit as the Layer-2 study, plus every
``(epochs, ms, mse)`` point so equal-distortion ratios can be recomputed.

Usage:
    python benchmarks/run_scaling_study_layer1.py \
        --datasets deep10m nyc-taxi-4d --seeds 42 43 --out results/scaling_study_layer1.json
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
    fit_meta_emeans,
    load_real_dataset,
    make_dataset,
)

# Real datasets: (key, sizes, K list).  Sizes are capped by the prepared base.
REAL_PLAN = {
    "deep10m": ([1_000_000, 2_000_000, 4_000_000, 8_000_000, 9_970_000], [1024, 4096]),
    "nyc-taxi-4d": ([1_000_000, 2_000_000, 4_000_000, 8_000_000, 19_980_000], [1024]),
    "cohere10m": ([1_000_000, 2_000_000, 4_000_000], [1024]),
    "imagenet-clip": ([1_000_000], [1024, 4096]),
    "sift1m": ([980_000], [1024, 4096]),
}
SYNTHETIC = ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]
SYN_SIZES = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 10_000_000]
SYN_D = 128


def ma_configs(seed: int, ep: float) -> dict[str, MAMeansConfig]:
    """Layer-1 configurations: FP32 primitives, no async CPU shadow engine."""
    base = dict(
        nepochs=float(ep),
        precision="torch_fp32",
        enable_hetero_cpu_shadow=False,
        enable_cuda_graph=False,
        seed=seed,
    )
    l2 = dict(
        base,
        enable_ward_surgery=False,
        enable_teleport_merge_split=False,
        enable_velocity_memory=False,
        enable_neyman_sampling=False,
        enable_exact_tile_bypass=False,
        enable_dead_revival=True,
    )
    core = dict(base, enable_neyman_sampling=False, enable_exact_tile_bypass=False)
    return {"MA-L2": MAMeansConfig(**l2), "MA-Core": MAMeansConfig(**core)}


def _fit_line(pts: list[tuple[float, float]]) -> tuple[float, float]:
    if len(pts) < 2:
        # A single-epoch probe cannot identify S and T_ep separately.
        ep, ms = pts[0]
        return 0.0, ms / ep
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - slope * sx) / n, slope


def measure(x, k, d, seed, method, ds_eval, epochs, cfgs):
    rows = []
    for ep in epochs:
        if method == "e-means":
            r = fit_meta_emeans(x, k, nepochs=ep, precision="torch_fp32", seed=seed)
            byp = 0.0
        else:
            cfg = ma_configs(seed, ep)[method]
            r = MAMeans(d, k, cfg).fit(x)
            byp = r.n_bypassed_rows / max(1.0, x.shape[0] * ep)
        ev = evaluate_clustering(ds_eval.x_train, ds_eval.x_test, r.centroids)
        rows.append((ep, r.wall_time_sec * 1e3, ev.test_mse, byp))
    return rows


def summarise(per_seed: list[list[tuple[float, float, float, float]]], n: int, epochs) -> dict:
    by_ep: dict[float, list[tuple[float, float, float]]] = {}
    for run in per_seed:
        for ep, t, m, b in run:
            by_ep.setdefault(ep, []).append((t, m, b))
    pts = [(ep, statistics.median([q[0] for q in by_ep[ep]])) for ep in epochs]
    S, T = _fit_line(pts)
    return {
        "S_ms": S,
        "T_ep_ms": T,
        "T_ep_ns_per_row": 1e6 * T / n,
        "points": [
            {
                "epochs": ep,
                "ms": statistics.median([q[0] for q in by_ep[ep]]),
                "mse": statistics.fmean([q[1] for q in by_ep[ep]]),
                "bypassed_fraction": statistics.fmean([q[2] for q in by_ep[ep]]),
            }
            for ep in epochs
        ],
        "n_seeds": len(per_seed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--epochs", nargs="+", type=float, default=[1.0, 3.0, 5.0])
    ap.add_argument("--datasets", nargs="+", default=list(REAL_PLAN))
    ap.add_argument("--methods", nargs="+", default=["e-means", "MA-L2", "MA-Core"])
    ap.add_argument("--syn-sizes", nargs="+", type=int, default=SYN_SIZES)
    ap.add_argument("--syn-datasets", nargs="+", default=SYNTHETIC)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--out", default="results/scaling_study_layer1.json")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    epochs = [float(e) for e in args.epochs]
    out_path = Path(args.out)
    # Resume: keep whatever has already been measured so a long sweep can be
    # restarted after an interruption without redoing finished cells.
    if out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"resuming from {out_path}", flush=True)
    else:
        out = {
            "meta": {
                "layer": "Layer 1 (operator-neutral PyTorch FP32)",
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "seeds": args.seeds,
                "epochs": epochs,
                "methods": args.methods,
                "protocol": {
                    "e-means": 'fit_meta_emeans(precision="torch_fp32")',
                    "MA": 'MAMeansConfig(precision="torch_fp32", enable_hetero_cpu_shadow=False, '
                          'enable_cuda_graph=False)',
                    "shared": "both sides use resolve_emeans_recipe (upstream batch/step scaling laws)",
                },
                "model": "T(e) = S + e*T_ep, least squares over the epoch grid",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "real": {},
            "synthetic": {},
        }

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    if not args.skip_real:
        for key in args.datasets:
            sizes, ks = REAL_PLAN[key]
            n_max = sizes[-1]
            ds = load_real_dataset(key, n_train=n_max, n_val=10_000, n_test=10_000, seed=42, device="cuda")
            have = ds.x_train.shape[0]
            d = int(ds.x_train.shape[1])
            print(f"\n===== {key} (d={d}, requested n={n_max:,}, available {have:,}) =====", flush=True)
            out["real"].setdefault(key, {"d": d, "by_k": {}})
            for k in ks:
                cell = out["real"][key]["by_k"].setdefault(str(k), {})
                for method in args.methods:
                    per_n = cell.setdefault(method, {})
                    for n_req in sizes:
                        n_use = min(n_req, have)
                        if str(n_use) in per_n:
                            print(f"  K={k:5d} {method:8s} n={n_use:>10,}  (cached)", flush=True)
                            continue
                        view = type(ds)(
                            name=ds.name, x_train=ds.x_train[:n_use], x_val=ds.x_val,
                            x_test=ds.x_test, k=ds.k, true_centers=None,
                        )
                        t0 = time.perf_counter()
                        per_seed = [
                            measure(view.x_train, k, d, s, method, view, epochs, None)
                            for s in args.seeds
                        ]
                        r = summarise(per_seed, n_use, epochs)
                        per_n[str(n_use)] = r
                        el = time.perf_counter() - t0
                        print(
                            f"  K={k:5d} {method:8s} n={n_use:>10,}  S={r['S_ms']:8.2f} "
                            f"T_ep={r['T_ep_ms']:8.2f} ({r['T_ep_ns_per_row']:6.3f} ns/row)  "
                            f"{epochs[-1]:g}ep={r['points'][-1]['ms']:8.1f} ms  "
                            f"mse={r['points'][-1]['mse']:.6g}  ({el:.0f}s)",
                            flush=True,
                        )
                        save()
            del ds
            torch.cuda.empty_cache()

    if not args.skip_synthetic:
        for kind in args.syn_datasets:
            print(f"\n===== synthetic:{kind} (d={SYN_D}) =====", flush=True)
            cell_root = out["synthetic"].setdefault(kind, {"d": SYN_D, "by_k": {}})
            cell_root["by_k"].setdefault("1024", {})
            cell = cell_root["by_k"]["1024"]
            for n_use in args.syn_sizes:
                ds = make_dataset(kind, n_train=n_use, n_eval=10_000, d=SYN_D, k=1024,
                                  seed=42, device="cuda")
                d = int(ds.x_train.shape[1])
                for method in args.methods:
                    per_n = cell.setdefault(method, {})
                    if str(n_use) in per_n:
                        print(f"  {method:8s} n={n_use:>10,}  (cached)", flush=True)
                        continue
                    per_seed = [
                        measure(ds.x_train, 1024, d, s, method, ds, epochs, None)
                        for s in args.seeds
                    ]
                    r = summarise(per_seed, n_use, epochs)
                    per_n[str(n_use)] = r
                    print(
                        f"  {method:8s} n={n_use:>10,}  S={r['S_ms']:8.2f} "
                        f"T_ep={r['T_ep_ms']:8.2f} ({r['T_ep_ns_per_row']:6.3f} ns/row)  "
                        f"{epochs[-1]:g}ep={r['points'][-1]['ms']:8.1f} ms  "
                        f"mse={r['points'][-1]['mse']:.6g}",
                        flush=True,
                    )
                    save()
                del ds
                torch.cuda.empty_cache()

    save()
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
