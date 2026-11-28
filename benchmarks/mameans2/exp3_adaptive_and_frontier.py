from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from mameans.baselines.official_emeans import fit_official_emeans
from mameans.config import MAMeansConfig
from mameans.datasets import make_dataset
from mameans.datasets_real import load_real_dataset
from mameans.metrics import evaluate_clustering
from mameans.solver import MAMeans
from mameans2 import MAMeans2, MAMeans2Config


def run_ablation(
    name: str,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    k: int,
    seeds: list[int],
    nepochs: float = 5.0,
) -> dict:
    d = int(x_train.shape[1])
    n = int(x_train.shape[0])

    variants: list[tuple[str, object]] = [
        ("e-means(5ep)", lambda s: fit_official_emeans(x_train, k, nepochs=nepochs, seed=s)),
        ("e-means(25ep)", lambda s: fit_official_emeans(x_train, k, nepochs=25.0, seed=s)),
        (
            "MA-Core-v1(5ep)",
            lambda s: MAMeans(
                d,
                k,
                MAMeansConfig(
                    nepochs=nepochs,
                    precision="bf16",
                    seed=s,
                    enable_neyman_sampling=False,
                    enable_exact_tile_bypass=False,
                    enable_hetero_cpu_shadow=False,
                ),
            ).fit(x_train),
        ),
        # No bimodal reset + earlier contraction (0.55 -> 2.25 ep post-merge refine + closing)
        (
            "MA2-El25-NoReset",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.25,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.18,
                    overcluster_contract_at_frac=0.55,
                    overcluster_cycles=1,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        # Adaptive SSE-gated expansion (mult=1.5, 2.0, 2.5) + CoordOR + 2 cycles!
        (
            "MA2-Adap(1.5,1c)+COR",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.18,
                    overcluster_contract_at_frac=0.58,
                    overcluster_adaptive_sse_mult=1.5,
                    overcluster_cycles=1,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        (
            "MA2-Adap(2.0,1c)+COR",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.18,
                    overcluster_contract_at_frac=0.58,
                    overcluster_adaptive_sse_mult=2.0,
                    overcluster_cycles=1,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        (
            "MA2-Adap(2.0,2c)+COR",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.15,
                    overcluster_contract_at_frac=0.68,
                    overcluster_adaptive_sse_mult=2.0,
                    overcluster_cycles=2,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        (
            "MA2-Adap(2.0,3c)+COR",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.12,
                    overcluster_contract_at_frac=0.72,
                    overcluster_adaptive_sse_mult=2.0,
                    overcluster_cycles=3,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        (
            "MA2-Adap(2.5,2c)+COR",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=nepochs,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.15,
                    overcluster_contract_at_frac=0.68,
                    overcluster_adaptive_sse_mult=2.5,
                    overcluster_cycles=2,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
        # Also test 3.0-epoch budget of our best candidate to check EQUAL-DISTORTION SPEEDUP!
        (
            "MA2-Adap(2.0,2c)@3ep",
            lambda s: MAMeans2(
                d,
                k,
                MAMeans2Config(
                    nepochs=3.0,
                    seed=s,
                    overcluster_ratio=0.30,
                    overcluster_mode="expand_contract",
                    overcluster_expand_at_frac=0.18,
                    overcluster_contract_at_frac=0.65,
                    overcluster_adaptive_sse_mult=2.0,
                    overcluster_cycles=2,
                    post_contract_bimodal_reset=False,
                    enable_overrelax=True,
                    overrelax_coord_wise=True,
                ),
            ).fit(x_train),
        ),
    ]

    _ = variants[0][1](seeds[0])
    _ = variants[3][1](seeds[0])

    print(f"\n==================== {name} (n={n}, D={d}, K={k}, seeds={seeds}) ====================")
    print(f"{'Method':<22} {'Test MSE (med±std)':>22} {'Δ vs em5':>9} {'Δ vs em25':>10} {'EffEp':>6} {'Time(ms)':>9} {'Exp':>5}")
    print("-" * 92)

    out = {}
    em5_med = None
    em25_med = None

    for label, fn in variants:
        mses, times, effs, exps = [], [], [], []
        for s in seeds:
            res = fn(s)
            ev = evaluate_clustering(x_train, x_test, res.centroids)
            mses.append(ev.test_mse)
            times.append(res.wall_time_sec * 1e3)
            effs.append(res.distance_evals / max(1.0, n * k))
            exps.append((res.extra or {}).get("expands", 0))

        med_mse = statistics.median(mses)
        std_mse = statistics.stdev(mses) if len(mses) > 1 else 0.0
        med_t = statistics.median(times)
        med_ep = statistics.median(effs)
        med_exp = statistics.median(exps)

        if label == "e-means(5ep)":
            em5_med = med_mse
        elif label == "e-means(25ep)":
            em25_med = med_mse

        d5 = 100.0 * (med_mse - em5_med) / em5_med if em5_med else 0.0
        d25 = 100.0 * (med_mse - em25_med) / em25_med if em25_med else 0.0
        print(
            f"{label:<22} {med_mse:13.5f} ± {std_mse:7.5f} {d5:+8.3f}% {d25:+9.3f}% {med_ep:6.2f} {med_t:9.1f} {med_exp:5.0f}"
        )
        out[label] = {
            "mse_med": med_mse,
            "mse_std": std_mse,
            "delta_em5_pct": d5,
            "delta_em25_pct": d25,
            "eff_ep": med_ep,
            "time_ms": med_t,
            "expands": med_exp,
        }
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds = [42, 43, 44, 45, 46]  # 5 paired seeds for solid signal!
    all_res = {}

    for kind in ["gaussian_balanced", "multiscale_trap"]:
        ds = make_dataset(kind, n_train=200_000, n_eval=10_000, d=128, k=1024, seed=42, device="cuda")
        all_res[kind] = run_ablation(kind, ds.x_train, ds.x_test, 1024, seeds)
        del ds
        torch.cuda.empty_cache()

    real_jobs = [
        ("sift1m", 980_000, 1024),
        ("deep10m", 1_000_000, 1024),
        ("cohere10m", 980_000, 1024),
        ("imagenet-clip", 1_000_000, 1024),
        ("imagenet-clip", 1_000_000, 4096),
        ("nyc-taxi-4d", 2_000_000, 1024),
    ]
    for key, n_tr, k in real_jobs:
        ds = load_real_dataset(key, n_train=n_tr, seed=0, device="cuda")
        all_res[f"{key}_k{k}"] = run_ablation(f"{key} (K={k})", ds.x_train, ds.x_test, k, seeds)
        del ds
        torch.cuda.empty_cache()

    out_path = Path("benchmarks/mameans2/exp3_adaptive_and_frontier.json")
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
