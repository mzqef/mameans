from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from mameans.baselines.meta_emeans import fit_meta_emeans
from mameans.baselines.official_emeans import fit_official_emeans
from mameans.config import MAMeansConfig
from mameans.datasets import make_dataset
from mameans.datasets_real import load_real_dataset
from mameans.metrics import evaluate_clustering
from mameans.solver import MAMeans
from mameans2 import MAMeans2, MAMeans2Config


def make_ma2_default(nepochs: float, seed: int, precision: str = "bf16", cycles: int = 3) -> MAMeans2Config:
    """Single globally fixed MA-Means 2 configuration across all benchmarks (zero per-dataset tuning)."""
    return MAMeans2Config(
        nepochs=nepochs,
        precision=precision,  # type: ignore[arg-type]
        seed=seed,
        overcluster_ratio=0.30,
        overcluster_mode="expand_contract",
        overcluster_expand_at_frac=0.14,
        overcluster_contract_at_frac=0.72,
        overcluster_adaptive_sse_mult=1.75,
        overcluster_cycles=cycles,
        overcluster_budget_equalize=True,
        post_contract_bimodal_reset=False,
        enable_overrelax=True,
        overrelax_coord_wise=True,
        overrelax_max_w=1.85,
        overrelax_min_w=0.25,
        enable_distortion_revival=True,
    )


def eval_block(
    name: str,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    k: int,
    seeds: list[int],
    include_em25: bool = True,
    layer1_fp32: bool = False,
) -> dict:
    d = int(x_train.shape[1])
    n = int(x_train.shape[0])

    if layer1_fp32:
        variants: list[tuple[str, object]] = [
            ("e-means-L1(5ep)", lambda s: fit_meta_emeans(x_train, k, nepochs=5.0, precision="torch_fp32", seed=s)),
            (
                "MA-Core-v1-L1(5ep)",
                lambda s: MAMeans(
                    d,
                    k,
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        seed=s,
                        enable_neyman_sampling=False,
                        enable_exact_tile_bypass=False,
                        enable_hetero_cpu_shadow=False,
                    ),
                ).fit(x_train),
            ),
            ("MA2-L1(3ep)", lambda s: MAMeans2(d, k, make_ma2_default(3.0, s, precision="torch_fp32", cycles=2)).fit(x_train)),
            ("MA2-L1(5ep)", lambda s: MAMeans2(d, k, make_ma2_default(5.0, s, precision="torch_fp32", cycles=3)).fit(x_train)),
        ]
    else:
        variants = [
            ("e-means(5ep)", lambda s: fit_official_emeans(x_train, k, nepochs=5.0, seed=s)),
        ]
        if include_em25:
            variants.append(("e-means(25ep)", lambda s: fit_official_emeans(x_train, k, nepochs=25.0, seed=s)))
        variants.extend(
            [
                (
                    "MA-Core-v1(5ep)",
                    lambda s: MAMeans(
                        d,
                        k,
                        MAMeansConfig(
                            nepochs=5.0,
                            precision="bf16",
                            seed=s,
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            enable_hetero_cpu_shadow=False,
                        ),
                    ).fit(x_train),
                ),
                ("MA2-2c(3ep)", lambda s: MAMeans2(d, k, make_ma2_default(3.0, s, cycles=2)).fit(x_train)),
                ("MA2-2c(5ep)", lambda s: MAMeans2(d, k, make_ma2_default(5.0, s, cycles=2)).fit(x_train)),
                ("MA2-3c(5ep)", lambda s: MAMeans2(d, k, make_ma2_default(5.0, s, cycles=3)).fit(x_train)),
            ]
        )

    # Warmup first and last variant once
    _ = variants[0][1](seeds[0])
    _ = variants[-1][1](seeds[0])

    tag = "Layer-1 FP32" if layer1_fp32 else "Layer-2 BF16 (Fused Triton CoordOR)"
    print(f"\n==================== {name} [{tag}] (n={n}, D={d}, K={k}, seeds={len(seeds)}) ====================")
    print(f"{'Method':<20} {'Test MSE (med±std)':>22} {'Δ vs em5':>9} {'vs v1':>8} {'EffEp':>6} {'Time(ms)':>9} {'Ratio':>7} {'Exp':>5}")
    print("-" * 94)

    out = {}
    em5_med = None
    em5_t = None
    v1_med = None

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

        if label in ("e-means(5ep)", "e-means-L1(5ep)"):
            em5_med = med_mse
            em5_t = med_t
        elif label in ("MA-Core-v1(5ep)", "MA-Core-v1-L1(5ep)"):
            v1_med = med_mse

        d5 = 100.0 * (med_mse - em5_med) / em5_med if em5_med else 0.0
        dv1 = 100.0 * (med_mse - v1_med) / v1_med if v1_med else 0.0
        tr = med_t / em5_t if em5_t else 1.0
        print(
            f"{label:<20} {med_mse:13.5f} ± {std_mse:7.5f} {d5:+8.3f}% {dv1:+7.3f}% {med_ep:6.2f} {med_t:9.1f} {tr:6.2f}x {med_exp:5.0f}"
        )
        out[label] = {
            "mse_med": med_mse,
            "mse_std": std_mse,
            "delta_em5_pct": d5,
            "delta_v1_pct": dv1,
            "eff_ep": med_ep,
            "time_ms": med_t,
            "time_ratio_em5": tr,
            "expands": med_exp,
        }
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds = [42, 43, 44, 45, 46]
    all_res = {}

    # Part A: Pure Layer-1 (Operator-Neutral FP32) algorithmic verification
    for kind in ["gaussian_balanced", "multiscale_trap"]:
        ds = make_dataset(kind, n_train=200_000, n_eval=10_000, d=128, k=1024, seed=42, device="cuda")
        all_res[f"L1_{kind}"] = eval_block(kind, ds.x_train, ds.x_test, 1024, seeds, layer1_fp32=True)
        del ds
        torch.cuda.empty_cache()

    ds_clip = load_real_dataset("imagenet-clip", n_train=1_000_000, seed=0, device="cuda")
    all_res["L1_imagenet-clip_k1024"] = eval_block("imagenet-clip", ds_clip.x_train, ds_clip.x_test, 1024, seeds, layer1_fp32=True)
    # Also run Layer-2 on same loaded CLIP tensor for K=1024 and K=4096
    all_res["L2_imagenet-clip_k1024"] = eval_block("imagenet-clip", ds_clip.x_train, ds_clip.x_test, 1024, seeds)
    all_res["L2_imagenet-clip_k4096"] = eval_block("imagenet-clip", ds_clip.x_train, ds_clip.x_test, 4096, seeds)
    del ds_clip
    torch.cuda.empty_cache()

    # Part B: All other real benchmarks (Layer-2 BF16) including FULL 9.97M Deep10M and FULL 19.98M NYC-Taxi!
    real_jobs = [
        ("sift1m", 980_000, [1024, 4096], True),
        ("cohere10m", 980_000, [1024, 4096], True),
        ("deep10m", 1_000_000, [1024, 4096], True),
        ("deep10m", None, [1024, 4096], False),  # FULL 9.97M!
        ("nyc-taxi-4d", None, [1024, 4096], False),  # FULL 19.98M!
    ]
    for key, n_tr, ks, inc25 in real_jobs:
        ds = load_real_dataset(key, n_train=n_tr, seed=0, device="cuda")
        tag = f"{key}_{'full' if n_tr is None else n_tr}"
        for k in ks:
            all_res[f"L2_{tag}_k{k}"] = eval_block(tag, ds.x_train, ds.x_test, k, seeds, include_em25=inc25)
        del ds
        torch.cuda.empty_cache()

    out_path = Path("benchmarks/mameans2/exp4_full_benchmark.json")
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()
