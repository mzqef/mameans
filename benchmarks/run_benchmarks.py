from __future__ import annotations

import json
from pathlib import Path
import statistics

import torch

from mameans import (
    MAMeans,
    MAMeansConfig,
    evaluate_clustering,
    fit_lloyd,
    fit_meta_emeans,
    fit_minibatch_kmeans,
    fit_srmbatch_kmeans,
    make_dataset,
)


def _agg(vals: list[float]) -> tuple[float, float]:
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.median(vals), statistics.stdev(vals)


def run_all() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running benchmarks on device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    # Warmup CUDA/Triton/C++ engine once
    ds_warm = make_dataset("gaussian_balanced", n_train=8192, n_eval=1024, d=128, k=128, seed=0, device=device)
    _ = fit_meta_emeans(ds_warm.x_train, 128, nepochs=2.0, precision="torch_fp32")
    _ = fit_meta_emeans(ds_warm.x_train, 128, nepochs=2.0, precision="bf16")
    _ = MAMeans(128, 128, MAMeansConfig(nepochs=2.0, precision="torch_fp32", enable_hetero_cpu_shadow=True)).fit(ds_warm.x_train)
    _ = MAMeans(128, 128, MAMeansConfig(nepochs=2.0, precision="bf16", enable_hetero_cpu_shadow=True)).fit(ds_warm.x_train)

    # 10 paired seeds: `multiscale_trap` has an across-seed spread of 2.5-5.9 MSE
    # units on 5 seeds, which swamps every effect of interest.
    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    distributions = ["gaussian_balanced", "gaussian_zipf", "stretched_embedding", "multiscale_trap"]
    results: dict = {
        "suite1_main": {},
        "suite2_ablation": {},
        "suite3_layer1_fp32_k4096": {},
        "suite3_layer2_hetero_k4096": {},
        "suite3_scale_hetero": {},
    }

    # =========================================================================
    # SUITE 1: Operator-Neutral PyTorch FP32 Head-to-Head (5 seeds x 4 datasets)
    # =========================================================================
    n1, d1, k1 = 200_000, 128, 1024
    nk1 = n1 * k1
    for kind in distributions:
        print(f"\n[Suite 1] Dataset: {kind} (n={n1}, d={d1}, k={k1}, {len(seeds)} seeds)")
        per_method: dict[str, list[dict]] = {}
        for sd in seeds:
            ds = make_dataset(kind, n_train=n1, n_eval=20_000, d=d1, k=k1, seed=sd, device=device)
            runs = [
                ("Lloyd-Random (25ep)", fit_lloyd(ds.x_train, k1, nepochs=25, init="random", precision="torch_fp32", seed=sd)),
                ("Lloyd-k-means++ (25ep)", fit_lloyd(ds.x_train, k1, nepochs=25, init="kmeans++", precision="torch_fp32", seed=sd)),
                ("Sculley-MBKM (3ep)", fit_minibatch_kmeans(ds.x_train, k1, nepochs=3.0, precision="torch_fp32", seed=sd)),
                ("Sculley-MBKM (5ep)", fit_minibatch_kmeans(ds.x_train, k1, nepochs=5.0, precision="torch_fp32", seed=sd)),
                ("SR-MBKM O(n) (3ep)", fit_srmbatch_kmeans(ds.x_train, k1, nepochs=3.0, precision="torch_fp32", seed=sd)),
                ("Meta e-means (3ep)", fit_meta_emeans(ds.x_train, k1, nepochs=3.0, precision="torch_fp32", seed=sd)),
                ("Meta e-means (5ep, default)", fit_meta_emeans(ds.x_train, k1, nepochs=5.0, precision="torch_fp32", seed=sd)),
                (
                    "MA-Means-Fast (1.0ep)",
                    MAMeans(
                        d1,
                        k1,
                        MAMeansConfig(
                            nepochs=1.0,
                            batch_size=8192,
                            precision="torch_fp32",
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            seed=sd,
                        ),
                    ).fit(ds.x_train),
                ),
                (
                    "MA-Means-Fast (1.4ep)",
                    MAMeans(
                        d1,
                        k1,
                        MAMeansConfig(
                            nepochs=1.4,
                            batch_size=8192,
                            precision="torch_fp32",
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            seed=sd,
                        ),
                    ).fit(ds.x_train),
                ),
                (
                    "MA-Means (3.0ep)",
                    MAMeans(d1, k1, MAMeansConfig(nepochs=3.0, precision="torch_fp32", seed=sd)).fit(ds.x_train),
                ),
                (
                    "MA-Means (5.0ep)",
                    MAMeans(d1, k1, MAMeansConfig(nepochs=5.0, precision="torch_fp32", seed=sd)).fit(ds.x_train),
                ),
            ]
            for label, r in runs:
                ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                per_method.setdefault(label, []).append(
                    {
                        "eff_ep": r.distance_evals / nk1,
                        "ms": r.wall_time_sec * 1000.0,
                        "train_mse": ev.train_mse,
                        "test_mse": ev.test_mse,
                        "dead": ev.dead_clusters,
                        "imb": ev.imbalance_factor,
                        "mem_kb": r.memory_table_bytes / 1024.0,
                        "byp_ep": getattr(r, "n_bypassed_rows", 0) / n1,
                    }
                )

        summary_kind = {}
        for label, recs in per_method.items():
            med_mse, std_mse = _agg([x["test_mse"] for x in recs])
            med_tr, _ = _agg([x["train_mse"] for x in recs])
            med_ms, _ = _agg([x["ms"] for x in recs])
            med_ep, _ = _agg([x["eff_ep"] for x in recs])
            med_dead, _ = _agg([float(x["dead"]) for x in recs])
            med_imb, _ = _agg([x["imb"] for x in recs])
            med_byp, _ = _agg([x["byp_ep"] for x in recs])
            mem_kb = recs[0]["mem_kb"]
            summary_kind[label] = {
                "eff_ep": round(med_ep, 3),
                "time_ms": round(med_ms, 2),
                "train_mse": round(med_tr, 4),
                "test_mse_med": round(med_mse, 4),
                "test_mse_std": round(std_mse, 4),
                "dead_med": round(med_dead, 1),
                "imb_med": round(med_imb, 3),
                "byp_ep": round(med_byp, 3),
                "mem_kb": round(mem_kb, 1),
            }
            print(
                f"  {label:28s} | EffEp={med_ep:5.2f} | {med_ms:6.1f}ms | TestMSE={med_mse:8.4f}±{std_mse:6.4f} | Dead={med_dead:4.1f} | Byp={med_byp:4.2f}ep | Mem={mem_kb:6.1f}KB"
            )
        results["suite1_main"][kind] = summary_kind

    # =========================================================================
    # SUITE 2: Pillar-by-Pillar Theoretical Ablation (5 seeds x ALL 4 datasets, 5.0 epochs)
    # =========================================================================
    for kind in distributions:
        print(f"\n[Suite 2 Ablation @ 5.0ep] Dataset: {kind}")
        abl_recs: dict[str, list[dict]] = {}
        for sd in seeds:
            ds = make_dataset(kind, n_train=n1, n_eval=20_000, d=d1, k=k1, seed=sd, device=device)
            configs = [
                ("0. Meta e-means Baseline", None),
                (
                    "1. +Pillar 1 (Huygens-Ward Surgery)",
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        enable_ward_surgery=True,
                        enable_kalman_step=False,
                        enable_neyman_sampling=False,
                        enable_exact_tile_bypass=False,
                        seed=sd,
                    ),
                ),
                (
                    "2. +Pillar 2a (Cross-Step Kalman Step)",
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        enable_ward_surgery=True,
                        enable_kalman_step=True,
                        enable_neyman_sampling=False,
                        enable_exact_tile_bypass=False,
                        seed=sd,
                    ),
                ),
                (
                    "3. +Pillar 2b (Cluster-Coherent Neyman)",
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        enable_ward_surgery=True,
                        enable_kalman_step=True,
                        enable_neyman_sampling=True,
                        enable_exact_tile_bypass=False,
                        seed=sd,
                    ),
                ),
                (
                    "4. +Pillar 3 (Exact Chord Tile Bypass)",
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        enable_ward_surgery=True,
                        enable_kalman_step=True,
                        enable_neyman_sampling=True,
                        enable_exact_tile_bypass=True,
                        enable_hetero_cpu_shadow=False,
                        seed=sd,
                    ),
                ),
                (
                    "5. +Async HeteroCPU Shadow Pipeline",
                    MAMeansConfig(
                        nepochs=5.0,
                        precision="torch_fp32",
                        enable_ward_surgery=True,
                        enable_kalman_step=True,
                        enable_neyman_sampling=True,
                        enable_exact_tile_bypass=True,
                        enable_hetero_cpu_shadow=True,
                        seed=sd,
                    ),
                ),
            ]
            for name, cfg in configs:
                if cfg is None:
                    r = fit_meta_emeans(ds.x_train, k1, nepochs=5.0, precision="torch_fp32", seed=sd)
                else:
                    r = MAMeans(d1, k1, cfg).fit(ds.x_train)
                ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
                abl_recs.setdefault(name, []).append(
                    {
                        "eff_ep": r.distance_evals / nk1,
                        "ms": r.wall_time_sec * 1000.0,
                        "test_mse": ev.test_mse,
                        "byp_ep": getattr(r, "n_bypassed_rows", 0) / n1,
                        "splits": r.n_splits,
                        "teleports": r.n_teleports,
                    }
                )
        abl_sum = {}
        for name, recs in abl_recs.items():
            med_mse, std_mse = _agg([x["test_mse"] for x in recs])
            med_ep, _ = _agg([x["eff_ep"] for x in recs])
            med_ms, _ = _agg([x["ms"] for x in recs])
            med_byp, _ = _agg([x["byp_ep"] for x in recs])
            med_sp, _ = _agg([float(x["splits"]) for x in recs])
            med_tp, _ = _agg([float(x["teleports"]) for x in recs])
            abl_sum[name] = {
                "eff_ep": round(med_ep, 3),
                "time_ms": round(med_ms, 2),
                "test_mse_med": round(med_mse, 4),
                "test_mse_std": round(std_mse, 4),
                "byp_ep": round(med_byp, 3),
                "splits": round(med_sp, 1),
                "teleports": round(med_tp, 1),
            }
            print(
                f"  {name:40s} | EffEp={med_ep:5.2f} (Byp={med_byp:4.2f}) | {med_ms:6.1f}ms | TestMSE={med_mse:8.4f}±{std_mse:6.4f} | sp/tp={med_sp:4.0f}/{med_tp:3.0f}"
            )
        results["suite2_ablation"][kind] = abl_sum

    # =========================================================================
    # SUITE 3: Large-Scale (n=500k, d=256, k=4096, 5 seeds x ALL 4 datasets)
    # Strictly separated into Layer 1 (Operator-Neutral FP32) & Layer 2 (HeteroCPU / Triton BF16)
    # =========================================================================
    n3, d3, k3 = 500_000, 256, 4096
    nk3 = n3 * k3
    layer1_labels = {
        "Lloyd-Random (25ep, FP32)",
        "Sculley-MBKM (5ep, FP32)",
        "SR-MBKM O(n) (3ep, FP32)",
        "Meta e-means (5ep, FP32)",
        "MA-Means-Fast (1.4ep, FP32)",
        "MA-Means-Full (5ep, Sync FP32)",
    }
    for s3_kind in distributions:
        print(f"\n[Suite 3 Headline Scale] {s3_kind} (n={n3}, d={d3}, k={k3}, {len(seeds)} seeds)")
        scale_recs: dict[str, list[dict]] = {}
        for sd in seeds:
            ds3 = make_dataset(s3_kind, n_train=n3, n_eval=20_000, d=d3, k=k3, seed=sd, device=device)
            s_runs = [
                # --- LAYER 1: 100% Operator-Neutral PyTorch FP32 (Sync GPU only) ---
                ("Lloyd-Random (25ep, FP32)", fit_lloyd(ds3.x_train, k3, nepochs=25, init="random", precision="torch_fp32", seed=sd)),
                ("Sculley-MBKM (5ep, FP32)", fit_minibatch_kmeans(ds3.x_train, k3, nepochs=5.0, precision="torch_fp32", seed=sd)),
                ("SR-MBKM O(n) (3ep, FP32)", fit_srmbatch_kmeans(ds3.x_train, k3, nepochs=3.0, precision="torch_fp32", seed=sd)),
                ("Meta e-means (5ep, FP32)", fit_meta_emeans(ds3.x_train, k3, nepochs=5.0, precision="torch_fp32", seed=sd)),
                (
                    "MA-Means-Fast (1.4ep, FP32)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(
                            nepochs=1.4,
                            batch_size=16384,
                            precision="torch_fp32",
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            enable_hetero_cpu_shadow=False,
                            seed=sd,
                        ),
                    ).fit(ds3.x_train),
                ),
                (
                    "MA-Means-Full (5ep, Sync FP32)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(
                            nepochs=5.0,
                            precision="torch_fp32",
                            max_tiles=16384,
                            ckpt_mode="int8_chord",
                            enable_hetero_cpu_shadow=False,
                            seed=sd,
                        ),
                    ).fit(ds3.x_train),
                ),
                # --- LAYER 2: Async C++17 HeteroCPU Shadow & Fused Triton BF16 ---
                (
                    "MA-Means-Full (5ep, FP32 + Async HeteroCPU)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(
                            nepochs=5.0,
                            precision="torch_fp32",
                            max_tiles=16384,
                            ckpt_mode="int8_chord",
                            enable_hetero_cpu_shadow=True,
                            seed=sd,
                        ),
                    ).fit(ds3.x_train),
                ),
                ("Meta e-means (5ep, Triton BF16)", fit_meta_emeans(ds3.x_train, k3, nepochs=5.0, precision="bf16", seed=sd)),
                (
                    "MA-Means-Fast (1.4ep, Triton BF16)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(
                            nepochs=1.4,
                            batch_size=16384,
                            precision="bf16",
                            enable_neyman_sampling=False,
                            enable_exact_tile_bypass=False,
                            enable_hetero_cpu_shadow=False,
                            seed=sd,
                        ),
                    ).fit(ds3.x_train),
                ),
                (
                    "MA-Means-Full (5ep, Sync GPU, Triton BF16)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(nepochs=5.0, precision="bf16", max_tiles=16384, ckpt_mode="int8_chord", enable_hetero_cpu_shadow=False, seed=sd),
                    ).fit(ds3.x_train),
                ),
                (
                    "MA-Means-Full (5ep, Async HeteroCPU+GPU BF16)",
                    MAMeans(
                        d3,
                        k3,
                        MAMeansConfig(nepochs=5.0, precision="bf16", max_tiles=16384, ckpt_mode="int8_chord", enable_hetero_cpu_shadow=True, seed=sd),
                    ).fit(ds3.x_train),
                ),
            ]
            for label, r in s_runs:
                ev = evaluate_clustering(ds3.x_train, ds3.x_test, r.centroids)
                scale_recs.setdefault(label, []).append(
                    {
                        "eff_ep": r.distance_evals / nk3,
                        "ms": r.wall_time_sec * 1000.0,
                        "train_mse": ev.train_mse,
                        "test_mse": ev.test_mse,
                        "dead": float(ev.dead_clusters),
                        "imb": ev.imbalance_factor,
                        "byp_ep": getattr(r, "n_bypassed_rows", 0) / n3,
                        "mem_kb": r.memory_table_bytes / 1024.0,
                        "mem_mb": r.memory_table_bytes / (1024.0 * 1024.0),
                    }
                )
        results["suite3_layer1_fp32_k4096"][s3_kind] = {}
        results["suite3_layer2_hetero_k4096"][s3_kind] = {}
        results["suite3_scale_hetero"][s3_kind] = {}
        for label, recs in scale_recs.items():
            med_mse, std_mse = _agg([x["test_mse"] for x in recs])
            med_tr, _ = _agg([x["train_mse"] for x in recs])
            med_ep, _ = _agg([x["eff_ep"] for x in recs])
            med_ms, std_ms = _agg([x["ms"] for x in recs])
            med_byp, std_byp = _agg([x["byp_ep"] for x in recs])
            med_dead, _ = _agg([x["dead"] for x in recs])
            med_imb, _ = _agg([x["imb"] for x in recs])
            mem_kb = recs[0]["mem_kb"]
            mem_mb = recs[0]["mem_mb"]
            entry = {
                "eff_ep": round(med_ep, 3),
                "byp_ep": round(med_byp, 3),
                "byp_ep_std": round(std_byp, 3),
                "time_ms": round(med_ms, 2),
                "time_ms_std": round(std_ms, 2),
                "train_mse": round(med_tr, 4),
                "test_mse_med": round(med_mse, 4),
                "test_mse_std": round(std_mse, 4),
                "dead_med": round(med_dead, 1),
                "imb_med": round(med_imb, 3),
                "mem_kb": round(mem_kb, 1),
                "mem_mb": round(mem_mb, 2),
            }
            results["suite3_scale_hetero"][s3_kind][label] = entry
            if label in layer1_labels:
                results["suite3_layer1_fp32_k4096"][s3_kind][label] = entry
                tag = "[L1-FP32]  "
            else:
                results["suite3_layer2_hetero_k4096"][s3_kind][label] = entry
                tag = "[L2-Hetero]"
            print(
                f"  {tag} {label:44s} | EffEp={med_ep:5.2f} (Byp={med_byp:4.2f}) | {med_ms:7.1f}ms | TestMSE={med_mse:8.4f}±{std_mse:6.4f} | Dead={med_dead:4.1f} | Mem={mem_mb:5.2f}MB"
            )

    # =========================================================================
    # SUITE 4: Empirical Memory Table Scaling vs Dataset Size n (d=128, k=1024, max_tiles=4096)
    # =========================================================================
    print("\n[Suite 4 Empirical Memory Table Scaling] (d=128, k=1024, max_tiles=4096)")
    n_grid = [25_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]
    mem_scaling = []
    for n_val in n_grid:
        ds_m = make_dataset("gaussian_balanced", n_train=n_val, n_eval=1_000, d=128, k=1024, seed=42, device=device)
        r_meta_m = fit_meta_emeans(ds_m.x_train, 1024, nepochs=2.0, precision="torch_fp32", seed=42)
        r_sr_m = fit_srmbatch_kmeans(ds_m.x_train, 1024, nepochs=2.0, precision="torch_fp32", seed=42)
        r_fast_m = MAMeans(
            128,
            1024,
            MAMeansConfig(
                nepochs=2.0,
                precision="torch_fp32",
                enable_neyman_sampling=False,
                enable_exact_tile_bypass=False,
                max_tiles=4096,
                seed=42,
            ),
        ).fit(ds_m.x_train)
        r_full_i8 = MAMeans(
            128,
            1024,
            MAMeansConfig(nepochs=3.0, precision="torch_fp32", max_tiles=4096, ckpt_mode="int8_chord", seed=42),
        ).fit(ds_m.x_train)
        r_full_py = MAMeans(
            128,
            1024,
            MAMeansConfig(nepochs=3.0, precision="torch_fp32", max_tiles=4096, ckpt_mode="pyth_sketch", seed=42),
        ).fit(ds_m.x_train)
        row = {
            "n": n_val,
            "meta_emeans_kb": round(r_meta_m.memory_table_bytes / 1024.0, 2),
            "mameans_fast_kb": round(r_fast_m.memory_table_bytes / 1024.0, 2),
            "mameans_full_pyth_kb": round(r_full_py.memory_table_bytes / 1024.0, 2),
            "mameans_full_int8_kb": round(r_full_i8.memory_table_bytes / 1024.0, 2),
            "window8_centroids_kb": round(8 * 1024 * 128 * 4 / 1024.0, 2),
            "srmbkm_on_kb": round(r_sr_m.memory_table_bytes / 1024.0, 2),
        }
        mem_scaling.append(row)
        print(
            f"  n={n_val:9d} | Meta={row['meta_emeans_kb']:5.1f}KB | MA-Fast={row['mameans_fast_kb']:6.1f}KB | MA-Pyth={row['mameans_full_pyth_kb']:6.1f}KB | MA-INT8={row['mameans_full_int8_kb']:6.1f}KB | Win8={row['window8_centroids_kb']:6.1f}KB | SR-MBKM O(n)={row['srmbkm_on_kb']:7.1f}KB"
        )
    results["suite4_memory_scaling"] = mem_scaling

    # =========================================================================
    # SUITE 5: 5-Seed Deterministic Checkpoint Mode Audit (fp32_chord vs int8_chord vs pyth_sketch)
    # =========================================================================
    print(f"\n[Suite 5 Deterministic Checkpoint Mode Audit @ 5.0ep, {len(seeds)} seeds]")
    results["suite5_ckpt_modes"] = {}
    for kind in distributions:
        mode_recs: dict[str, list[dict]] = {}
        for sd in seeds:
            ds_c = make_dataset(kind, n_train=n1, n_eval=20_000, d=d1, k=k1, seed=sd, device=device)
            for m_name in ["fp32_chord", "int8_chord", "pyth_sketch"]:
                rc = MAMeans(d1, k1, MAMeansConfig(nepochs=5.0, precision="torch_fp32", ckpt_mode=m_name, seed=sd)).fit(
                    ds_c.x_train
                )
                evc = evaluate_clustering(ds_c.x_train, ds_c.x_test, rc.centroids)
                mode_recs.setdefault(m_name, []).append(
                    {
                        "byp_ep": rc.n_bypassed_rows / n1,
                        "eff_ep": rc.distance_evals / nk1,
                        "test_mse": evc.test_mse,
                        "mem_kb": rc.memory_table_bytes / 1024.0,
                    }
                )
        results["suite5_ckpt_modes"][kind] = {}
        ref_b = _agg([x["byp_ep"] for x in mode_recs["fp32_chord"]])[0]
        for m_name, recs in mode_recs.items():
            mb, sb = _agg([x["byp_ep"] for x in recs])
            me, _ = _agg([x["eff_ep"] for x in recs])
            mm, sm = _agg([x["test_mse"] for x in recs])
            mkb = recs[0]["mem_kb"]
            ret_pct = (mb / ref_b * 100.0) if ref_b > 1e-6 else 0.0
            results["suite5_ckpt_modes"][kind][m_name] = {
                "mem_kb": round(mkb, 1),
                "byp_ep_med": round(mb, 3),
                "byp_ep_std": round(sb, 3),
                "retention_pct": round(ret_pct, 1),
                "eff_ep_med": round(me, 3),
                "test_mse_med": round(mm, 4),
                "test_mse_std": round(sm, 4),
            }
            print(
                f"  {kind:20s} | {m_name:11s} | Mem={mkb:6.1f}KB | Byp={mb:5.3f}±{sb:5.3f}ep ({ret_pct:5.1f}% ret) | EffEp={me:5.3f} | TestMSE={mm:8.4f}±{sm:6.4f}"
            )

    out_path = Path(__file__).resolve().parent / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path}")
    return results


if __name__ == "__main__":
    run_all()
