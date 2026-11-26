"""Measure non-EMA reference solvers on the same row-count grid as the MA/e-means study.

The scaling crossover (`results/scaling_study.json`) compares `e-means` with the
`MA-Means` tiers only.  This companion run keeps that comparison untouched and
adds the published non-EMA solvers at the identical datasets, row counts, and
paired seeds, each at its own published budget:

    Flash-KMeans   25 iterations
    Lloyd-k++      25 epochs
    Sculley MBKM    5 epochs
    SR-MBKM         3 epochs

Every cell reports wall clock and exact-FP64 held-out distortion, plus the
per-pass cost ``time / (n * budget)`` that is directly comparable to the
``T_ep`` term of the two-parameter law.  The output is a reference table only;
no existing number in `results/scaling_study.json` is modified.

Usage:
    python benchmarks/run_scaling_references.py --out results/scaling_references.json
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

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parent / "src"))

from _warmup import warmup  # noqa: E402
from mameans import evaluate_clustering, load_real_dataset, make_dataset  # noqa: E402
from run_real_benchmarks import build_call  # noqa: E402

# Method -> published budget (iterations for full-batch GPU solvers, epochs for MBKM variants).
METHODS = {
    "flash": 25.0,
    "lloyd_pp": 25.0,
    "mbkm": 5.0,
    "srmbkm": 3.0,
}
LABELS = {
    "flash": "Flash-KMeans (25 it)",
    "lloyd_pp": "Lloyd-k-means++ (25 ep)",
    "mbkm": "Sculley MBKM (5 ep)",
    "srmbkm": "SR-MBKM (3 ep)",
}

DEEP_SIZES = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 9_970_000]
SYN_SIZES = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 10_000_000]
SYNTHETIC = ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]


def _median(vals: list[float]) -> tuple[float, float]:
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.median(vals)), float(statistics.stdev(vals))


def measure(x: torch.Tensor, k: int, d: int, seed: int, method: str, ds_eval, repeat: int) -> dict:
    fn = build_call(method, x, k, seed, d)
    budget = METHODS[method]
    torch.cuda.empty_cache()
    gc.collect()
    try:
        # Warm-up run so JIT / allocator costs are not charged to the timed runs.
        torch.manual_seed(seed)
        r = fn()
        del r
        torch.cuda.empty_cache()
        times: list[float] = []
        last = None
        for _ in range(max(1, repeat)):
            torch.manual_seed(seed)
            last = fn()
            torch.cuda.synchronize()
            times.append(last.wall_time_sec * 1e3)
        ev = evaluate_clustering(ds_eval.x_train, ds_eval.x_test, last.centroids)
        time_med, time_std = _median(times)
        del last
        torch.cuda.empty_cache()
        return {
            "status": "ok",
            "budget": budget,
            "n_seeds": 1,
            "time_ms_med": time_med,
            "time_ms_std": time_std,
            "test_mse_med": ev.test_mse,
            "test_mse_std": 0.0,
            "ns_per_row_per_pass": time_med * 1e6 / (float(x.shape[0]) * budget),
        }
    except Exception as exc:  # keep gaps explicit instead of silently dropping a solver
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def summarise(per_seed: list[dict]) -> dict:
    ok = [r for r in per_seed if r.get("status") == "ok"]
    if not ok:
        return {"status": "error", "errors": sorted({r.get("error", "?") for r in per_seed})}
    out = {"status": "ok", "n_seeds": len(ok)}
    for field in ("time_ms_med", "test_mse_med", "ns_per_row_per_pass"):
        vals = [r[field] for r in ok]
        med, std = _median(vals)
        key = field[:-4] if field.endswith("_med") else field
        out[f"{key}_med"] = med
        out[f"{key}_std"] = std
    out["budget"] = ok[0]["budget"]
    return out


def run_real(seeds: list[int], repeat: int, out: dict) -> None:
    ds = load_real_dataset("deep10m", n_train=DEEP_SIZES[-1], n_val=10_000, n_test=10_000,
                           seed=42, device="cuda")
    have = int(ds.x_train.shape[0])
    d = int(ds.x_train.shape[1])
    out["real"]["deep10m"] = {"d": d, "by_k": {}}
    for k in (1024, 4096):
        cell: dict[str, dict[str, dict]] = {}
        for n_req in DEEP_SIZES:
            n_use = min(n_req, have)
            view = type(ds)(name=ds.name, x_train=ds.x_train[:n_use], x_val=ds.x_val,
                            x_test=ds.x_test, k=ds.k, true_centers=None)
            for method in METHODS:
                rows = [measure(view.x_train, k, d, s, method, view, repeat) for s in seeds]
                rec = summarise(rows)
                cell.setdefault(method, {})[str(n_use)] = rec
                if rec["status"] == "ok":
                    print(f"  K={k:5d} {method:8s} n={n_use:>10,}  "
                          f"{rec['time_ms_med']:9.1f} ms  mse={rec['test_mse_med']:.6g}  "
                          f"{rec['ns_per_row_per_pass_med']:6.2f} ns/row/pass", flush=True)
                else:
                    print(f"  K={k:5d} {method:8s} n={n_use:>10,}  ERROR {rec['errors']}", flush=True)
        out["real"]["deep10m"]["by_k"][str(k)] = cell
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps(out, indent=2), encoding="utf-8")
    del ds
    torch.cuda.empty_cache()
    gc.collect()


def run_synthetic(seeds: list[int], repeat: int, out: dict) -> None:
    for kind in SYNTHETIC:
        print(f"\n===== synthetic:{kind} (d=128, K=1024) =====", flush=True)
        out["synthetic"][kind] = {"d": 128, "by_k": {}}
        for n_use in SYN_SIZES:
            ds = make_dataset(kind, n_train=n_use, n_eval=10_000, d=128, k=1024,
                              seed=42, device="cuda")
            d = int(ds.x_train.shape[1])
            cell = out["synthetic"][kind]["by_k"].setdefault("1024", {})
            for method in METHODS:
                rows = [measure(ds.x_train, 1024, d, s, method, ds, repeat) for s in seeds]
                rec = summarise(rows)
                cell.setdefault(method, {})[str(n_use)] = rec
                if rec["status"] == "ok":
                    print(f"  {method:8s} n={n_use:>10,}  {rec['time_ms_med']:9.1f} ms  "
                          f"mse={rec['test_mse_med']:.6g}  "
                          f"{rec['ns_per_row_per_pass_med']:6.2f} ns/row/pass", flush=True)
                else:
                    print(f"  {method:8s} n={n_use:>10,}  ERROR {rec['errors']}", flush=True)
            del ds
            torch.cuda.empty_cache()
            gc.collect()
            Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
            Path(OUT_PATH).write_text(json.dumps(out, indent=2), encoding="utf-8")


OUT_PATH = "results/scaling_references.json"


def main() -> None:
    global OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()
    OUT_PATH = args.out

    assert torch.cuda.is_available()
    warmup("cuda")
    out = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seeds": args.seeds,
            "repeats": args.repeat,
            "methods": [LABELS[m] for m in METHODS],
            "method_budgets": METHODS,
            "grid": {"deep10m": DEEP_SIZES, "synthetic": SYN_SIZES},
            "synthetic_recipe": "make_dataset(kind, n_train=N, n_eval=10000, d=128, k=1024, "
                                "seed=42, device='cuda'); CPU torch.Generator seeded with `seed`",
            "note": "Non-EMA references for the e-means/MA scaling study; each solver at its "
                    "own published budget. Exact-FP64 held-out MSE.",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "real": {},
        "synthetic": {},
    }
    if not args.skip_real:
        run_real(args.seeds, args.repeat, out)
    if not args.skip_synthetic:
        run_synthetic(args.seeds, args.repeat, out)
    Path(OUT_PATH).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
