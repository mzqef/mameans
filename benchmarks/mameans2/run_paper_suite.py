from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import torch
from scipy import stats as scipy_stats

from mameans.baselines.meta_emeans import fit_meta_emeans
from mameans.baselines.official_emeans import fit_official_emeans
from mameans.config import MAMeansConfig
from mameans.datasets import make_dataset
from mameans.datasets_real import load_real_dataset
from mameans.metrics import evaluate_clustering
from mameans.solver import MAMeans
from mameans2 import MAMeans2, MAMeans2Config


RESULTS_DIR = Path("results")


def paired_stats(base_vals: list[float], cand_vals: list[float]) -> dict:
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    wins = sum(1 for b, c in zip(base_vals, cand_vals) if c < b)
    med_b = statistics.median(base_vals)
    med_c = statistics.median(cand_vals)
    delta_pct = 100.0 * (med_c - med_b) / med_b if med_b != 0 else 0.0
    if len(diffs) >= 2 and statistics.stdev(diffs) > 0:
        _, pval = scipy_stats.ttest_rel(cand_vals, base_vals)
        pval = float(pval)
    else:
        pval = 1.0
    return {"delta_pct": delta_pct, "wins": wins, "n_seeds": len(base_vals), "p_value": pval}


def run_ma_core(x: torch.Tensor, k: int, nepochs: float, seed: int, precision: str = "bf16"):
    d = int(x.shape[1])
    return MAMeans(
        d,
        k,
        MAMeansConfig(
            nepochs=nepochs,
            precision=precision,  # type: ignore[arg-type]
            seed=seed,
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
        ),
    ).fit(x)


def run_ma2(x: torch.Tensor, k: int, nepochs: float, seed: int, precision: str = "bf16", cycles: int = 3):
    d = int(x.shape[1])
    return MAMeans2(d, k, MAMeans2Config.default(nepochs=nepochs, seed=seed, precision=precision, cycles=cycles)).fit(x)


def _summarize(mses, times, effs, deads, exps, mems) -> dict:
    return {
        "mse_med": statistics.median(mses),
        "mse_std": statistics.stdev(mses) if len(mses) > 1 else 0.0,
        "mse_per_seed": mses,
        "time_ms_med": statistics.median(times),
        "time_ms_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "eff_ep_med": statistics.median(effs),
        "dead_med": statistics.median(deads),
        "expands_med": statistics.median(exps),
        "aux_kb": statistics.median(mems) / 1024.0,
    }


def _eval_method(x_train, x_test, k, seeds, fn) -> dict:
    n = int(x_train.shape[0])
    # Warmup
    _ = fn(seeds[0])
    mses, times, effs, deads, exps, mems = [], [], [], [], [], []
    for s in seeds:
        r = fn(s)
        ev = evaluate_clustering(x_train, x_test, r.centroids)
        mses.append(ev.test_mse)
        times.append(r.wall_time_sec * 1e3)
        effs.append(r.distance_evals / max(1.0, n * k))
        deads.append(ev.dead_clusters)
        exps.append((r.extra or {}).get("expands", 0))
        mems.append(r.memory_table_bytes)
    return _summarize(mses, times, effs, deads, exps, mems)


# ---------------------------------------------------------------------------
# SUITE A: 10-Seed Real-World Public Benchmarks (Layer 2 BF16)
# ---------------------------------------------------------------------------
def run_suite_a() -> None:
    print("\n================ SUITE A: 10-Seed Public Benchmarks (Layer 2 BF16) ================", flush=True)
    seeds = list(range(42, 52))
    jobs = [
        ("sift1m", 980_000, [1024, 4096]),
        ("deep10m", 1_000_000, [1024, 4096]),
        ("cohere10m", 980_000, [1024, 4096]),
        ("imagenet-clip", 1_000_000, [1024, 4096]),
        ("nyc-taxi-4d", None, [1024, 4096]),
    ]
    out: dict = {"seeds": seeds, "cells": {}}
    for key, n_tr, ks in jobs:
        ds = load_real_dataset(key, n_train=n_tr, seed=0, device="cuda")
        for k in ks:
            cell = f"{key}_k{k}"
            r_em = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: fit_official_emeans(ds.x_train, k, nepochs=5.0, seed=s))
            r_v1 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma_core(ds.x_train, k, 5.0, s, "bf16"))
            r_m3 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma2(ds.x_train, k, 3.0, s, "bf16", cycles=2))
            r_m5 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma2(ds.x_train, k, 5.0, s, "bf16", cycles=3))

            st_m5_em = paired_stats(r_em["mse_per_seed"], r_m5["mse_per_seed"])
            st_m5_v1 = paired_stats(r_v1["mse_per_seed"], r_m5["mse_per_seed"])
            st_m3_em = paired_stats(r_em["mse_per_seed"], r_m3["mse_per_seed"])

            out["cells"][cell] = {
                "n": int(ds.x_train.shape[0]),
                "d": int(ds.x_train.shape[1]),
                "k": k,
                "e_means_5ep": r_em,
                "ma_core_v1_5ep": r_v1,
                "ma2_3ep": r_m3,
                "ma2_5ep": r_m5,
                "ma2_5ep_vs_emeans": st_m5_em,
                "ma2_5ep_vs_v1": st_m5_v1,
                "ma2_3ep_vs_emeans": st_m3_em,
            }
            print(
                f"  {cell:20s} | em5={r_em['mse_med']:10.5f} ({r_em['time_ms_med']:5.1f}ms) "
                f"| v1={r_v1['mse_med']:10.5f} ({r_v1['time_ms_med']:5.1f}ms) "
                f"| MA2(3ep)={r_m3['mse_med']:10.5f} ({st_m3_em['delta_pct']:+6.3f}%, {r_m3['time_ms_med']:5.1f}ms) "
                f"| MA2(5ep)={r_m5['mse_med']:10.5f} ({st_m5_em['delta_pct']:+6.3f}%, {st_m5_em['wins']}/10, p={st_m5_em['p_value']:.2e}, {r_m5['time_ms_med']:5.1f}ms)",
                flush=True,
            )
            (RESULTS_DIR / "mameans2_real_10seed.json").write_text(json.dumps(out, indent=2))
        del ds
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# SUITE B: Full Layer-1 Operator-Neutral PyTorch FP32 (INCLUDING FULL 9.97M Deep10M!)
# ---------------------------------------------------------------------------
def run_suite_b() -> None:
    print("\n================ SUITE B: Layer-1 Operator-Neutral FP32 (incl. FULL 10M Deep10M) ================", flush=True)
    seeds = [42, 43, 44, 45, 46]
    out: dict = {"seeds": seeds, "real": {}, "synthetic": {}}

    # Real datasets in pure PyTorch FP32 (identical cuBLAS GEMMs, zero Triton kernels!)
    real_jobs = [
        ("sift1m", 980_000, [1024]),
        ("deep10m", 1_000_000, [1024]),
        ("deep10m", None, [1024, 4096]),  # FULL 9.97M Deep10M in Layer-1 FP32!
        ("cohere10m", 980_000, [1024]),
        ("imagenet-clip", 1_000_000, [1024, 4096]),
        ("nyc-taxi-4d", None, [1024]),  # FULL 19.98M NYC-Taxi in Layer-1 FP32!
    ]
    for key, n_tr, ks in real_jobs:
        ds = load_real_dataset(key, n_train=n_tr, seed=0, device="cuda")
        tag = f"{key}_{'full' if n_tr is None else n_tr}"
        for k in ks:
            cell = f"{tag}_k{k}"
            r_em = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: fit_meta_emeans(ds.x_train, k, nepochs=5.0, precision="torch_fp32", seed=s))
            r_v1 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma_core(ds.x_train, k, 5.0, s, "torch_fp32"))
            r_m3 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma2(ds.x_train, k, 3.0, s, "torch_fp32", cycles=2))
            r_m5 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: run_ma2(ds.x_train, k, 5.0, s, "torch_fp32", cycles=3))
            st5 = paired_stats(r_em["mse_per_seed"], r_m5["mse_per_seed"])
            st3 = paired_stats(r_em["mse_per_seed"], r_m3["mse_per_seed"])
            out["real"][cell] = {
                "n": int(ds.x_train.shape[0]),
                "d": int(ds.x_train.shape[1]),
                "k": k,
                "e_means_L1_5ep": r_em,
                "ma_core_v1_L1_5ep": r_v1,
                "ma2_L1_3ep": r_m3,
                "ma2_L1_5ep": r_m5,
                "ma2_5ep_vs_emeans": st5,
                "ma2_3ep_vs_emeans": st3,
            }
            print(
                f"  [L1] {cell:24s} | em5={r_em['mse_med']:10.5f} ({r_em['time_ms_med']:6.1f}ms) "
                f"| v1={r_v1['mse_med']:10.5f} ({r_v1['time_ms_med']:6.1f}ms) "
                f"| MA2(3ep)={r_m3['mse_med']:10.5f} ({st3['delta_pct']:+6.3f}%, {r_m3['time_ms_med']:6.1f}ms) "
                f"| MA2(5ep)={r_m5['mse_med']:10.5f} ({st5['delta_pct']:+6.3f}%, {st5['wins']}/5, {r_m5['time_ms_med']:6.1f}ms)",
                flush=True,
            )
            (RESULTS_DIR / "mameans2_layer1_fp32.json").write_text(json.dumps(out, indent=2))
        del ds
        torch.cuda.empty_cache()

    # Synthetic 4 suites in Layer-1 FP32
    for kind in ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]:
        ds = make_dataset(kind, n_train=200_000, n_eval=10_000, d=128, k=1024, seed=42, device="cuda")
        r_em = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: fit_meta_emeans(ds.x_train, 1024, nepochs=5.0, precision="torch_fp32", seed=s))
        r_v1 = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: run_ma_core(ds.x_train, 1024, 5.0, s, "torch_fp32"))
        r_m3 = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: run_ma2(ds.x_train, 1024, 3.0, s, "torch_fp32", cycles=2))
        r_m5 = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: run_ma2(ds.x_train, 1024, 5.0, s, "torch_fp32", cycles=3))
        st5 = paired_stats(r_em["mse_per_seed"], r_m5["mse_per_seed"])
        out["synthetic"][kind] = {
            "e_means_L1_5ep": r_em,
            "ma_core_v1_L1_5ep": r_v1,
            "ma2_L1_3ep": r_m3,
            "ma2_L1_5ep": r_m5,
            "ma2_5ep_vs_emeans": st5,
        }
        print(
            f"  [L1-syn] {kind:20s} | em5={r_em['mse_med']:8.4f} ({r_em['time_ms_med']:5.1f}ms) "
            f"| v1={r_v1['mse_med']:8.4f} ({r_v1['time_ms_med']:5.1f}ms) "
            f"| MA2(5ep)={r_m5['mse_med']:8.4f} ({st5['delta_pct']:+7.2f}%, {r_m5['time_ms_med']:5.1f}ms)",
            flush=True,
        )
        (RESULTS_DIR / "mameans2_layer1_fp32.json").write_text(json.dumps(out, indent=2))
        del ds
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# SUITE C: 10M Row-Count Scaling Grid (Deep10M doubling + 10M Synthetic Suites)
# ---------------------------------------------------------------------------
def _fit_line(pts: list[tuple[float, float]]) -> tuple[float, float]:
    m = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    slope = (m * sxy - sx * sy) / (m * sxx - sx * sx)
    return (sy - slope * sx) / m, slope


def run_suite_c() -> None:
    print("\n================ SUITE C: 10M Scaling Doubling Grid & 10M Synthetic Suites ================", flush=True)
    seeds = [42, 43, 44, 45, 46]
    out: dict = {"seeds": seeds, "deep10m_grid": {}, "synthetic_10m": {}}

    ds_full = load_real_dataset("deep10m", n_train=None, seed=0, device="cuda")
    n_max = int(ds_full.x_train.shape[0])
    sizes = [1_000_000, 2_000_000, 4_000_000, 8_000_000, n_max]

    for k in [1024, 4096]:
        for n_sub in sizes:
            x_sub = ds_full.x_train[:n_sub]
            key = f"k{k}_n{n_sub}"
            em_pts, ma2_pts = [], []
            em5 = ma2_5 = ma2_3 = None
            for ep in [1.0, 3.0, 5.0]:
                r_e = _eval_method(x_sub, ds_full.x_test, k, seeds, lambda s, _ep=ep: fit_official_emeans(x_sub, k, nepochs=_ep, seed=s))
                cyc = 1 if ep <= 1.5 else (2 if ep <= 3.5 else 3)
                r_m = _eval_method(x_sub, ds_full.x_test, k, seeds, lambda s, _ep=ep, _c=cyc: run_ma2(x_sub, k, _ep, s, "bf16", cycles=_c))
                em_pts.append((ep, r_e["time_ms_med"]))
                ma2_pts.append((ep, r_m["time_ms_med"]))
                if ep == 5.0:
                    em5, ma2_5 = r_e, r_m
                elif ep == 3.0:
                    ma2_3 = r_m
            s_em, tep_em = _fit_line(em_pts)
            s_m2, tep_m2 = _fit_line(ma2_pts)
            out["deep10m_grid"][key] = {
                "n": n_sub,
                "k": k,
                "em5": em5,
                "ma2_3ep": ma2_3,
                "ma2_5ep": ma2_5,
                "S_em_ms": s_em,
                "tau_em_ns": tep_em * 1e6 / n_sub,
                "S_ma2_ms": s_m2,
                "tau_ma2_ns": tep_m2 * 1e6 / n_sub,
            }
            print(
                f"  Deep10M K={k} n={n_sub:9d} | em5={em5['time_ms_med']:5.1f}ms ({em5['mse_med']:.5f}, τ={tep_em*1e6/n_sub:.2f}ns) "
                f"| MA2(5ep)={ma2_5['time_ms_med']:5.1f}ms ({ma2_5['mse_med']:.5f}, ratio={ma2_5['time_ms_med']/em5['time_ms_med']:.2f}x, τ={tep_m2*1e6/n_sub:.2f}ns) "
                f"| MA2(3ep)={ma2_3['time_ms_med']:5.1f}ms ({ma2_3['mse_med']:.5f}, ratio={ma2_3['time_ms_med']/em5['time_ms_med']:.2f}x)",
                flush=True,
            )
            (RESULTS_DIR / "mameans2_scaling_10m.json").write_text(json.dumps(out, indent=2))
    del ds_full
    torch.cuda.empty_cache()

    # 10M synthetic suites (all 4 distributions!)
    for kind in ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]:
        ds = make_dataset(kind, n_train=10_000_000, n_eval=10_000, d=128, k=1024, seed=42, device="cuda")
        r_em = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: fit_official_emeans(ds.x_train, 1024, nepochs=5.0, seed=s))
        r_v1 = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: run_ma_core(ds.x_train, 1024, 5.0, s, "bf16"))
        r_m5 = _eval_method(ds.x_train, ds.x_test, 1024, seeds, lambda s: run_ma2(ds.x_train, 1024, 5.0, s, "bf16", cycles=3))
        st5 = paired_stats(r_em["mse_per_seed"], r_m5["mse_per_seed"])
        out["synthetic_10m"][kind] = {
            "em5": r_em,
            "v1_5ep": r_v1,
            "ma2_5ep": r_m5,
            "ma2_vs_em5": st5,
            "time_ratio": r_m5["time_ms_med"] / r_em["time_ms_med"],
        }
        print(
            f"  [Syn-10M] {kind:20s} | em5={r_em['mse_med']:7.3f} ({r_em['time_ms_med']:5.1f}ms) "
            f"| v1={r_v1['mse_med']:7.3f} ({r_v1['time_ms_med']:5.1f}ms) "
            f"| MA2(5ep)={r_m5['mse_med']:7.3f} ({st5['delta_pct']:+6.2f}%, {r_m5['time_ms_med']:5.1f}ms = {r_m5['time_ms_med']/r_em['time_ms_med']:.2f}x)",
            flush=True,
        )
        (RESULTS_DIR / "mameans2_scaling_10m.json").write_text(json.dumps(out, indent=2))
        del ds
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# SUITE D: Equal-Distortion Time-to-Accuracy Sweep (5 seeds, budgets {1..7})
# ---------------------------------------------------------------------------
def _interp_time_to_target(curve: list[tuple[float, float]], target: float) -> float | None:
    """Linear interpolation in (time_ms, mse) to find earliest wall clock reaching target MSE."""
    # Sort by time ascending
    pts = sorted(curve, key=lambda x: x[0])
    if pts[0][1] <= target:
        return pts[0][0]
    for i in range(1, len(pts)):
        t0, m0 = pts[i - 1]
        t1, m1 = pts[i]
        if m1 <= target < m0:
            frac = (m0 - target) / max(m0 - m1, 1e-12)
            return t0 + frac * (t1 - t0)
    return None


def run_suite_d() -> None:
    print("\n================ SUITE D: Equal-Distortion Time-to-Accuracy Sweep ================", flush=True)
    seeds = [42, 43, 44, 45, 46]
    budgets = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]
    jobs = [
        ("sift1m", 980_000, [1024, 4096]),
        ("deep10m", 1_000_000, [1024, 4096]),
        ("cohere10m", 980_000, [1024, 4096]),
        ("imagenet-clip", 1_000_000, [1024, 4096]),
        ("nyc-taxi-4d", None, [1024, 4096]),
    ]
    out: dict = {"seeds": seeds, "budgets": budgets, "cells": {}}
    for key, n_tr, ks in jobs:
        ds = load_real_dataset(key, n_train=n_tr, seed=0, device="cuda")
        for k in ks:
            cell = f"{key}_k{k}"
            em5 = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s: fit_official_emeans(ds.x_train, k, nepochs=5.0, seed=s))
            target_mse = em5["mse_med"]
            em5_t = em5["time_ms_med"]
            ma2_curve = []
            ma2_points = {}
            for ep in budgets:
                cyc = 1 if ep <= 1.5 else (2 if ep <= 3.5 else 3)
                r = _eval_method(ds.x_train, ds.x_test, k, seeds, lambda s, _ep=ep, _c=cyc: run_ma2(ds.x_train, k, _ep, s, "bf16", cycles=_c))
                ma2_curve.append((r["time_ms_med"], r["mse_med"]))
                ma2_points[str(ep)] = {"time_ms": r["time_ms_med"], "mse": r["mse_med"], "eff_ep": r["eff_ep_med"]}
            t_hit = _interp_time_to_target(ma2_curve, target_mse)
            speedup = (em5_t / t_hit) if (t_hit is not None and t_hit > 0) else None
            met_at_min = ma2_curve[0][1] <= target_mse
            out["cells"][cell] = {
                "target_mse": target_mse,
                "em5_time_ms": em5_t,
                "ma2_time_to_target_ms": t_hit,
                "met_at_1ep": met_at_min,
                "equal_distortion_speedup": speedup,
                "curve": ma2_points,
            }
            sp_str = f"{'>' if met_at_min else ''}{speedup:.2f}x" if speedup else "never"
            print(
                f"  [EqDist] {cell:20s} | target={target_mse:10.5f} (em5={em5_t:5.1f}ms) | MA2 hit={t_hit if t_hit else -1:6.1f}ms -> speedup={sp_str}",
                flush=True,
            )
            (RESULTS_DIR / "mameans2_equal_distortion.json").write_text(json.dumps(out, indent=2))
        del ds
        torch.cuda.empty_cache()


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    t_start = time.perf_counter()
    run_suite_a()
    run_suite_b()
    run_suite_c()
    run_suite_d()
    print(f"\nALL SUITES COMPLETE in {(time.perf_counter() - t_start) / 60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
