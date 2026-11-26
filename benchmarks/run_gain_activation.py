"""Measure the activation statistic of Theorem 4 on real data.

Theorem 4 gives an exact identity

    min_alpha sum_j w_j R_j(alpha) - sum_j w_j R_j(alpha_j^*) = (sum_j w_j E_j) Var_{w~}(alpha_j^*)

so the per-cluster gain can only beat the best uniform schedule when the
realized gains actually *disperse* across clusters.  This script records the
per-cluster gain the solver applies at every step and reports that dispersion,
regime by regime, so the theorem's own predictor can be checked rather than
inferred from end-to-end accuracy.

The Layer-1 ``torch_fp32`` path is used because the gain is materialised in
Python there; the Layer-2 Triton kernel computes the identical quantity
on-device.  ``kalman_direct_gain`` + a negligible lower clamp are set so the
recorded vector is the unclamped posterior of Theorem 2.2, not the historical
``[0.70, 1.75] * alpha_base`` bracket.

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

from mameans import MAMeans, MAMeansConfig, load_real_dataset  # noqa: E402
from mameans.memory.tables import ClusterMemoryTable  # noqa: E402

_LOG: list[dict] = []


def _install_hook() -> None:
    original = ClusterMemoryTable.record_innovation_and_compute_kalman_weights

    def patched(self, *args, **kwargs):
        w_vec, alpha_vec = original(self, *args, **kwargs)
        counts = kwargs.get("batch_counts")
        base = kwargs.get("base_alpha")
        if counts is not None and base is not None:
            touch = counts > 0
            if bool(touch.any()):
                _LOG.append({
                    "base": float(base),
                    "alpha": alpha_vec[touch].detach().to("cpu", torch.float32).clone(),
                    "counts": counts[touch].detach().to("cpu", torch.float32).clone(),
                })
        return w_vec, alpha_vec

    ClusterMemoryTable.record_innovation_and_compute_kalman_weights = patched


def _dispersion(entries: list[dict], min_base: float = 0.0) -> dict:
    """Count-weighted moments of the realized per-cluster gain."""
    num = den = 0.0
    vals: list[torch.Tensor] = []
    for e in entries:
        if e["base"] < min_base:
            continue
        a, n = e["alpha"], e["counts"]
        num += float((a * n).sum())
        den += float(n.sum())
        vals.append(a)
    if den <= 0:
        return {}
    mean = num / den
    var = 0.0
    for e in entries:
        if e["base"] < min_base:
            continue
        a, n = e["alpha"], e["counts"]
        var += float((((a - mean) ** 2) * n).sum())
    allv = torch.cat(vals) if vals else torch.zeros(1)
    q = torch.quantile(allv, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])).tolist()
    return {
        "n_steps": len(vals),
        "mean_gain": mean,
        "var_gain": var / den,
        "sd_gain": (var / den) ** 0.5,
        "frac_below_0.95": float((allv < 0.95).double().mean()),
        "frac_below_0.50": float((allv < 0.50).double().mean()),
        "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
        "p90_minus_p10": float(torch.quantile(allv, 0.95) - torch.quantile(allv, 0.05)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["sift1m", "deep10m", "cohere10m", "imagenet-clip", "nyc-taxi-4d"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1024])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--nepochs", type=float, default=5.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", type=str, default="results/gain_activation.json")
    args = ap.parse_args()

    _install_hook()
    out: dict = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "nepochs": args.nepochs,
            "seeds": args.seeds,
            "layer": "Layer-1 torch_fp32 (gain materialised in Python; same formula as the Triton path)",
            "config": "kalman_direct_gain=True, kalman_gain_lo=1e-4 (unclamped Thm 2.2 posterior)",
            "statistic": "Var_{n_j}(alpha_j*) = sum_j n_j (alpha_j* - mean)^2 / sum_j n_j",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "by_dataset": {},
    }

    for key in args.datasets:
        ds = load_real_dataset(key, n_train=args.n_train, n_val=10_000, n_test=10_000, seed=42, device="cuda")
        n, d = ds.x_train.shape
        for k in args.ks:
            per_seed = []
            for seed in args.seeds:
                _LOG.clear()
                cfg = MAMeansConfig(
                    nepochs=args.nepochs, precision="torch_fp32",
                    enable_ward_surgery=False, enable_teleport_merge_split=False,
                    enable_velocity_memory=False, enable_neyman_sampling=False,
                    enable_exact_tile_bypass=False, enable_kalman_step=True,
                    enable_dead_revival=True, seed=seed,
                    kalman_direct_gain=True, kalman_gain_lo=1e-4,
                )
                MAMeans(d, k, cfg).fit(ds.x_train)
                per_seed.append({
                    "all_steps": _dispersion(list(_LOG)),
                    "late_steps": _dispersion(list(_LOG), min_base=0.9),
                })
            agg = {}
            for tag in ("all_steps", "late_steps"):
                keys = ("mean_gain", "var_gain", "sd_gain", "frac_below_0.95",
                        "frac_below_0.50", "q05", "q50", "q95", "p90_minus_p10", "n_steps")
                agg[tag] = ({kk: statistics.fmean(r[tag][kk] for r in per_seed if r[tag]) for kk in keys}
                            if any(r[tag] for r in per_seed) else {})
            out["by_dataset"].setdefault(key, {"n_train": n, "d": d, "by_k": {}})["by_k"][str(k)] = agg
            a = agg["all_steps"]
            late = agg.get("late_steps") or {}
            print(f"{key:14s} K={k:5d}  D={d:4d}  mean_gain={a['mean_gain']:.4f}  "
                  f"sd_gain={a['sd_gain']:.4f}  q05={a['q05']:.4f} q50={a['q50']:.4f} q95={a['q95']:.4f}  "
                  f"frac<0.95={a['frac_below_0.95']:.4f}  "
                  f"late_steps={'n/a' if not late else format(late['sd_gain'], '.4f')}", flush=True)
        del ds
        torch.cuda.empty_cache()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
