#!/usr/bin/env python
"""Real-world embedding benchmark for MA-Means and official external baselines.

Runs the operator-neutral Layer-1 protocol (PyTorch FP32) plus the Layer-2
heterogeneous/Triton variants on SIFT1M / Deep10M / ImageNet-1.28M / Cohere-10M,
and reports FP64 Test MSE, dead clusters, imbalance, effective epochs, wall
time, peak VRAM and FAISS IVF-Flat Recall@10 at fixed ``nprobe`` values.

Example
-------
    # headline table: 1M rows, K=1024/4096, two seeds, all methods
    python benchmarks/run_real_benchmarks.py --datasets sift1m deep10m \
        --k 1024 4096 --seeds 42 43 --out benchmarks/real_benchmark_results.json

    # 10M-row scale check on the full Deep10M base
    python benchmarks/run_real_benchmarks.py --datasets deep10m --n-train 0 \
        --k 4096 --seeds 42 --methods meta_port meta_official ma_fast ma_full faiss_gpu \
        --out benchmarks/real_scale_deep10m.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mameans import (  # noqa: E402
    MAMeans,
    MAMeansConfig,
    build_groundtruth,
    evaluate_clustering,
    fit_faiss_kmeans,
    fit_flash_kmeans,
    fit_geometric_kmeans,
    fit_lloyd,
    fit_meta_emeans,
    fit_minibatch_kmeans,
    fit_official_emeans,
    fit_srmbatch_kmeans,
    flash_kmeans_available,
    ivf_recall_at_k,
    load_real_base,
    load_real_dataset,
    load_real_queries,
    query_exclude_ids,
)
from mameans.baselines.faiss_kmeans import find_faiss_gpu_python, fit_faiss_gpu_kmeans  # noqa: E402
from _warmup import warmup  # noqa: E402
from mameans.datasets_real import REAL_DATASETS, is_prepared  # noqa: E402

ALL_METHODS = [
    "lloyd_pp",
    "lloyd_rand",
    "mbkm",
    "srmbkm",
    "meta_port",
    "meta_port_bf16",
    "meta_official",
    "faiss_gpu",
    "faiss_cpu",
    "flash",
    "elkan",
    "hamerly",
    "ball",
    "ma_fast",
    "ma_core",
    "ma_full",
    "ma_full_hetero",
    "ma_fast_bf16",
    "ma_core_bf16",
    "ma_full_bf16",
]

# faiss_cpu is exact but takes minutes per run at 1M x 4096 x 768; opt in explicitly.
DEFAULT_METHODS = [m for m in ALL_METHODS if m != "faiss_cpu"]

LABELS = {
    "lloyd_pp": "Lloyd-k-means++ (25ep)",
    "lloyd_rand": "Lloyd-Random (25ep)",
    "mbkm": "Sculley-MBKM (5ep)",
    "srmbkm": "SR-MBKM O(n) (3ep)",
    "meta_port": "Meta e-means port (5ep, FP32)",
    "meta_port_bf16": "Meta e-means port (5ep, BF16)",
    "meta_official": "Official Meta e-means (5ep, BF16)",
    "faiss_gpu": "FAISS GpuKmeans (25it)",
    "faiss_cpu": "FAISS Kmeans CPU (25it)",
    "flash": "Flash-KMeans (25it)",
    "elkan": "Elkan k-means (25ep)",
    "hamerly": "Hamerly k-means (25ep)",
    "ball": "Ball k-means (25ep)",
    "ma_fast": "MA-Means-Fast (1.4ep, FP32)",
    "ma_core": "MA-Means-Core (5ep, FP32)",
    "ma_full": "MA-Means-Full (5ep, FP32)",
    "ma_full_hetero": "MA-Means-Full (5ep, Async HeteroCPU)",
    "ma_fast_bf16": "MA-Means-Fast (1.4ep, Triton BF16)",
    "ma_core_bf16": "MA-Means-Core (5ep, Triton BF16)",
    "ma_full_bf16": "MA-Means-Full (5ep, Triton BF16)",
}


def _median(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.median(vals)), float(statistics.stdev(vals))


def build_call(label: str, x: torch.Tensor, k: int, seed: int, d: int, x_path: Path | None = None, batch_size: int | None = None):
    n = int(x.shape[0])
    if label == "lloyd_pp":
        return lambda: fit_lloyd(x, k, nepochs=25, init="kmeans++", precision="torch_fp32", seed=seed)
    if label == "lloyd_rand":
        return lambda: fit_lloyd(x, k, nepochs=25, init="random", precision="torch_fp32", seed=seed)
    if label == "mbkm":
        return lambda: fit_minibatch_kmeans(x, k, nepochs=5.0, precision="torch_fp32", seed=seed)
    if label == "srmbkm":
        return lambda: fit_srmbatch_kmeans(x, k, nepochs=3.0, precision="torch_fp32", seed=seed)
    if label == "meta_port":
        return lambda: fit_meta_emeans(x, k, nepochs=5.0, batch_size=batch_size, precision="torch_fp32", seed=seed)
    if label == "meta_port_bf16":
        return lambda: fit_meta_emeans(x, k, nepochs=5.0, batch_size=batch_size, precision="bf16", seed=seed)
    if label == "meta_official":
        return lambda: fit_official_emeans(x, k, nepochs=5.0, seed=seed, batch_size=batch_size)
    if label == "faiss_gpu":
        return lambda: fit_faiss_gpu_kmeans(x, k, nepochs=25, seed=seed, x_path=x_path)
    if label == "faiss_cpu":
        return lambda: fit_faiss_kmeans(x, k, nepochs=25, seed=seed, use_gpu=False)
    if label == "flash":
        return lambda: fit_flash_kmeans(x, k, niter=25, seed=seed)
    if label in {"elkan", "hamerly", "ball"}:
        return lambda: fit_geometric_kmeans(x, k, nepochs=25, variant=label, seed=seed, init="kmeans++")
    if label == "ma_fast":
        cfg = MAMeansConfig(
            nepochs=1.4,
            batch_size=batch_size,
            precision="torch_fp32",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_core":
        cfg = MAMeansConfig(
            nepochs=5.0,
            batch_size=batch_size,
            precision="torch_fp32",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_full":
        cfg = MAMeansConfig(
            nepochs=5.0,
            batch_size=batch_size,
            precision="torch_fp32",
            max_tiles=65536,
            ckpt_mode="int8_chord",
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_full_hetero":
        cfg = MAMeansConfig(
            nepochs=5.0,
            batch_size=batch_size,
            precision="torch_fp32",
            max_tiles=65536,
            ckpt_mode="int8_chord",
            enable_hetero_cpu_shadow=True,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_fast_bf16":
        cfg = MAMeansConfig(
            nepochs=1.4,
            batch_size=batch_size,
            precision="bf16",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_core_bf16":
        cfg = MAMeansConfig(
            nepochs=5.0,
            batch_size=batch_size,
            precision="bf16",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    if label == "ma_full_bf16":
        cfg = MAMeansConfig(
            nepochs=5.0,
            batch_size=batch_size,
            precision="bf16",
            max_tiles=65536,
            ckpt_mode="int8_chord",
            enable_hetero_cpu_shadow=False,
            seed=seed,
        )
        return lambda: MAMeans(d, k, cfg).fit(x)
    raise KeyError(label)


def run_one(label: str, ds, k: int, seed: int, recall_ctx: dict | None, x_path: Path | None = None, repeat: int = 2, batch_size: int | None = None) -> dict:
    x = ds.x_train
    n, d = x.shape
    device = x.device
    torch.cuda.empty_cache()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_build = time.perf_counter()
    fn = build_call(label, x, k, seed, d, x_path=x_path, batch_size=batch_size)
    try:
        # repeat once so Triton/JIT kernel compilation is not charged to the timed run
        for _ in range(max(1, repeat)):
            torch.manual_seed(seed)
            r = fn()
            if _ < repeat - 1:
                del r
                torch.cuda.empty_cache()
    except Exception as exc:  # record and continue; skipped configs are part of the table
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=3),
        }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ev = evaluate_clustering(ds.x_train, ds.x_test, r.centroids)
    rec = {
        "status": "ok",
        "n": int(n),
        "d": int(d),
        "k": int(k),
        "seed": int(seed),
        "eff_ep": r.distance_evals / float(n * k),
        "time_ms": r.wall_time_sec * 1000.0,
        "train_mse": ev.train_mse,
        "test_mse": ev.test_mse,
        "dead": int(ev.dead_clusters),
        "imb": ev.imbalance_factor,
        "mem_kb": r.memory_table_bytes / 1024.0,
        "byp_ep": getattr(r, "n_bypassed_rows", 0) / float(n),
        "n_splits": int(getattr(r, "n_splits", 0)),
        "extra": {kk: vv for kk, vv in (getattr(r, "extra", {}) or {}).items() if isinstance(vv, (int, float, str, bool, type(None)))},
    }
    if device.type == "cuda":
        rec["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    if recall_ctx is not None:
        try:
            rec["ivf"] = ivf_recall_at_k(
                recall_ctx["base"],
                recall_ctx["queries"],
                recall_ctx["gt"],
                r.centroids,
                nprobe=(1, 8, 16, 64),
                k=10,
                exclude_ids=recall_ctx.get("exclude"),
            )
        except Exception as exc:
            rec["ivf_error"] = f"{type(exc).__name__}: {exc}"
    del r
    torch.cuda.empty_cache()
    gc.collect()
    return rec


def summarise(records: list[dict]) -> dict:
    ok = [r for r in records if r.get("status") == "ok"]
    if not ok:
        return {"status": "error", "errors": sorted({r.get("error", "?") for r in records})}
    out = {"status": "ok", "n_seeds": len(ok)}
    for field in ["eff_ep", "time_ms", "train_mse", "test_mse", "dead", "imb", "mem_kb", "byp_ep", "peak_vram_gb"]:
        vals = [r[field] for r in ok if field in r]
        if vals:
            med, std = _median(vals)
            out[f"{field}_med"] = round(med, 6)
            out[f"{field}_std"] = round(std, 6)
    ivf_keys = sorted({k for r in ok for k in (r.get("ivf") or {}) if k.startswith("recall@")})
    if ivf_keys:
        out["ivf"] = {}
        for key in ivf_keys:
            vals = [r["ivf"][key] for r in ok if "ivf" in r and key in r["ivf"]]
            med, std = _median(vals)
            out["ivf"][key] = {"med": round(med, 4), "std": round(std, 4)}
    extras = [r.get("extra") for r in ok if r.get("extra")]
    if extras:
        out["extra_example"] = extras[0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=list(REAL_DATASETS))
    ap.add_argument("--k", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--n-train", type=int, default=1_000_000, help="0 uses every remaining row")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--no-recall", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/real_benchmark_results.json"))
    ap.add_argument("--tag", type=str, default="real")
    ap.add_argument("--repeat", type=int, default=2, help="runs per configuration; the last is timed (JIT warmup)")
    ap.add_argument("--batch-size", type=int, default=0, help="explicit mini-batch size (0 = upstream e-means batch law)")
    ap.add_argument("--no-merge-existing", dest="merge_existing", action="store_false", default=True,
                    help="replace the output file instead of merging into existing dataset blocks")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    warmup(device)
    if "faiss_gpu" in args.methods and find_faiss_gpu_python() is None:
        print("[warn] no faiss-gpu interpreter found (set MAMEANS_FAISS_GPU_PYTHON); skipping GpuKmeans")
        args.methods = [m for m in args.methods if m != "faiss_gpu"]
    results: dict = {
        "tag": args.tag,
        "faiss_gpu_available": find_faiss_gpu_python() is not None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_train": args.n_train,
        "k": args.k,
        "seeds": args.seeds,
        "methods": args.methods,
        "datasets": {},
    }
    if args.out.exists() and args.merge_existing:
        try:
            prev = json.loads(args.out.read_text())
            results["datasets"] = prev.get("datasets", {})
            print(f"[merge] kept {len(results['datasets'])} dataset block(s) from {args.out}")
        except Exception:
            pass
    t_start = time.time()

    for key in args.datasets:
        if not is_prepared(key, args.data_root):
            print(f"[skip] {key}: not prepared (run benchmarks/prepare_real_datasets.py)")
            continue
        spec = REAL_DATASETS[key]
        print(f"\n=== {key}: {spec.display_name} ===")
        ds = load_real_dataset(
            key,
            root=args.data_root,
            n_train=None if args.n_train == 0 else args.n_train,
            n_val=10_000,
            n_test=10_000,
            seed=42,
            device=device,
        )
        recall_ctx = None
        if not args.no_recall:
            base = load_real_base(key, args.data_root)
            queries = load_real_queries(key, args.data_root)[: args.n_queries]
            gt = build_groundtruth(key, root=args.data_root, k=10)[: args.n_queries]
            recall_ctx = {"base": base, "queries": queries, "gt": gt, "exclude": query_exclude_ids(key, args.data_root)}
            print(f"  IVF recall context: base={base.shape}, queries={queries.shape}")

        x_cache: dict[int, Path] = {}
        for k in args.k:
            if k > 16 * ds.x_train.shape[0]:
                print(f"  [skip] K={k} is too large for n={ds.x_train.shape[0]}")
                continue
            print(f"\n  -- K={k} --")
            per_method: dict[str, list[dict]] = {}
            for seed in args.seeds:
                faiss_path = None
                if "faiss_gpu" in args.methods:
                    faiss_path = x_cache.get(seed)
                    if faiss_path is None:
                        import numpy as np

                        shm = Path("/dev/shm")
                        faiss_path = (shm if os.access(shm, os.W_OK) else Path(tempfile.gettempdir())) / (
                            f"mameans_{key}_seed{seed}_n{ds.x_train.shape[0]}.npy"
                        )
                        if not faiss_path.exists():
                            np.save(faiss_path, ds.x_train.detach().to("cpu", torch.float32).numpy())
                        x_cache[seed] = faiss_path
                for method in args.methods:
                    label = LABELS[method]
                    torch.manual_seed(seed)
                    # FAISS CPU has no JIT and is slow: a single run is enough
                    repeat = 1 if method == "faiss_cpu" else args.repeat
                    rec = run_one(method, ds, k, seed, recall_ctx, x_path=faiss_path, repeat=repeat, batch_size=args.batch_size or None)
                    per_method.setdefault(method, []).append(rec)
                    if rec.get("status") != "ok":
                        print(f"    {label:52s} | SKIP: {rec.get('error', '?')[:110]}")
                    else:
                        ivf_s = ""
                        if "ivf" in rec:
                            ivf_s = f" | R@10(nprobe16)={rec['ivf'].get('recall@10@nprobe16', float('nan')):.3f}"
                        print(
                            f"    {label:52s} | EffEp={rec['eff_ep']:6.2f} | {rec['time_ms']:9.1f}ms | "
                            f"TestMSE={rec['test_mse']:10.4f} | Dead={rec['dead']:4d} | "
                            f"VRAM={rec.get('peak_vram_gb', 0):5.2f}GB{ivf_s}"
                        )
            summary = {method: summarise(recs) for method, recs in per_method.items()}
            existing_k = results["datasets"].setdefault(key, {}).get(str(k), {})
            if args.merge_existing and isinstance(existing_k, dict):
                existing_k.update(summary)
                results["datasets"][key][str(k)] = existing_k
            else:
                results["datasets"][key][str(k)] = summary
            results["elapsed_sec"] = round(time.time() - t_start, 1)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"  [saved] {args.out}")
        for p in x_cache.values():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        del ds
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\nDone in {time.time() - t_start:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
