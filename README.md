# MA-Means (`mameans`): Bounded Memory-Augmented Means with Heterogeneous GPU–CPU Co-Execution

`mameans` is a clean-room research framework and reference implementation of **Memory-Augmented Means (MA-Means)**, together with operator-neutral implementations of four canonical baselines:

1. **Full-Batch Lloyd's $k$-Means** (`random` and Greedy `k-means++` seeding) — [src/mameans/baselines/lloyd.py](./src/mameans/baselines/lloyd.py)
2. **Sculley Mini-Batch $k$-Means** (MacQueen cumulative statistics + batch-farther reassignment) — [src/mameans/baselines/minibatch.py](./src/mameans/baselines/minibatch.py)
3. **Staleness-Reduction Mini-Batch $k$-Means (`SR-MBKM`)** ($O(n)$ per-sample assignment memory table, Zhu et al., IEEE TNNLS 2024) — [src/mameans/baselines/srmbatch.py](./src/mameans/baselines/srmbatch.py)
4. **Meta FAIR `e-means`** (exact shipped scaling laws, cosine annealing, proportional Gumbel-Max donor split, closing-mean / slow-EMA finalization, Bessa et al., 2026, arXiv:2611.09501) — [src/mameans/baselines/meta_emeans.py](./src/mameans/baselines/meta_emeans.py), plus the upstream `faiss.contrib.e_means.Emeans` — [src/mameans/baselines/official_emeans.py](./src/mameans/baselines/official_emeans.py)
5. **Official FAISS `Kmeans` / `GpuKmeans`** — [src/mameans/baselines/faiss_kmeans.py](./src/mameans/baselines/faiss_kmeans.py)
6. **Flash-KMeans** (Triton FlashAssign + sort-inverse update, `arXiv:2603.09229`) — [src/mameans/baselines/flash_kmeans.py](./src/mameans/baselines/flash_kmeans.py)
7. **Exact geometric-pruning k-means** (Elkan, Hamerly, Ball) with distance-evaluation accounting — [src/mameans/baselines/geometric_pruning.py](./src/mameans/baselines/geometric_pruning.py)

## Current Release: `mameans2` (Adaptive Elastic Contraction + Fused Coordinate-Wise Over-Relaxation)

The latest implementation lives in [src/mameans2/](./src/mameans2) and extends `e-means`' scaling-law and `closing_mean` foundation beyond fixed-$K$, linear convex ($w \in [0, 1]$) updates while keeping strictly $O(1)$-in-$n$ auxiliary memory:

- **Adaptive Elastic Multi-Candidate Pool ($K \to K' \to K$)** ([src/mameans2/solver.py](./src/mameans2/solver.py)): Spawns candidate centroids on high-distortion clusters via Poisson-calibrated SSE gating and vectorized 2-step local 2-means, co-evolves $K'$ candidates across non-monotone barriers, and contracts $K' \to K$ in $O(\log(K'-K))$ GPU waves via Benzécri reciprocal-nearest-neighbor (RNN) Huygens–Ward merging (`~1.5–4 ms`), with strict `EffEp <= nepochs` budget equalization.
- **Single-Kernel Fused Triton Coordinate-Wise Over-Relaxation (`CoordOR-EMA`)** ([src/mameans2/triton_coord_or.py](./src/mameans2/triton_coord_or.py)): Tracks per-coordinate residual persistence to compute anisotropic Aitken diagonal weights $w_{j,d} \in [0.25\,w_{\text{ema}}, 1.85]$ ($w_{j,d} > 1$ along smoothly shifting Voronoi walls, damped on noisy axes) in a single warp-safe CTA kernel (`< 7.6e-6` FP32 parity, `~12–40 µs/step`).
- **Unified Global Default (`MAMeans2Config.default`)** ([src/mameans2/config.py](./src/mameans2/config.py)): Zero per-dataset tuning across all nine real and synthetic benchmarks; verified by 41 automated `pytest` tests ([tests/test_mameans2.py](./tests/test_mameans2.py) + core/out-of-core suite).

```bash
# Run the full 41-test suite (32 core/OOC/baseline tests + 9 mameans2 theory/Triton/Ward tests)
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m pytest -v tests

# Reproduce all MA-Means v2 paper JSONs (10-seed real, Layer-1 FP32 incl. 10M Deep10M, 10M scaling, equal-distortion)
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/mameans2/run_paper_suite.py

# Regenerate figures into results/figures/
PYTHONPATH=src python benchmarks/mameans2/generate_v2_figures.py --outdir results/figures
```

## Core Architecture (Out-of-Core Engine & Multi-Horizon Memory)

- **Bounded Multi-Horizon Memory Tables** ([src/mameans/memory/tables.py](./src/mameans/memory/tables.py)):
  - $\mathcal{M}_{\text{cluster}}$: $O(K H r + K H_c D + K D)$ bounded table of anchor-aligned isometric innovation sketches, cross-step inner products, GPU-resident directional centroid velocity memory $\mathcal{M}_{\text{vel}}$ (gated by dimension-invariant alignment $z_k = \sqrt{D}\cos(\delta_k, v_k)$), per-cluster EMA distortion $E_j$, multi-step raw hit counts, exact GPU $(K \times K)$ Huygens–Ward competitor graph $\mathcal{M}_{\text{ward}}$, cooldown locks, and 2-slot compressed Euclidean chord checkpoints (`int8_chord` default with IEEE-754 subnormal-safe FP32 scales + exact `nextafter(+inf)` rounding radius, or `pyth_sketch` with deterministic orthogonal path-sum `cum_perp`).
  - $\mathcal{M}_{\text{tile}}$: $O(P r)$ fixed-cap fingerprint-only spatial micro-tile table (`80 B/tile`, zero `(P, D)` vector duplication) storing compact `FP16` tile sketches $\tilde{\mu}_p$, scalar invariants $(\mathrm{SSE}_p, R_p, f_p)$, Madow-PPS Neyman innovation weights, and exact Voronoi margin certificates.
  - $\mathcal{M}_{\text{policy}}$: $O(L)$ episodic trajectory ledger ($L = 128$, `4.0 KB`) driving adaptive teleport-probe backoff on smooth uniform manifolds.
- **Heterogeneous C++17 / OpenMP Control & Out-of-Core Streaming Engine** ([src/mameans/cpu_engine/](./src/mameans/cpu_engine)):
  - GIL-free native planner (`_hetero_core.cpp`) executing block-permuted Madow (1949) Systematic PPS Neyman tile sampling and disjoint $O(K \log K)$ Huygens–Ward merge-split matching (gated by Lemma 1.2's $\frac{2}{\pi - 2}$ projected Fisher certificate + distortion-aware starvation & Neyman $\sqrt{E_j u_j}$ Gumbel-Max revival) asynchronously on a background CPU thread overlapped via CUDA streams/events with dense GPU matrix kernels.
  - Out-of-Core Host-RAM streaming (`MAMeans.fit_out_of_core`, `out_of_core_filter_and_pack`, `build_host_tiles_omp`) executing multi-core OpenMP Theorem 3 zero-error bypass and exact Huygens–Steiner aggregation directly on host RAM with **zero PCIe transfer** for bypassed tiles.
- **Strict Two-Layer Evaluation Protocol**:
  - **Layer 1 (`precision="torch_fp32"`, `enable_hetero_cpu_shadow=False`)**: 100% operator-neutral standard PyTorch FP32 primitives shared across all algorithms, accounting for every inner product (`#DistEvals` / `Effective Epochs`).
  - **Layer 2 (`precision="bf16"` + `enable_cuda_graph=True` / `fit_out_of_core`)**: Zero-copy indexed `FULL_D` ($1 \le D \le 128$) & tiled ($D > 128$) Triton BF16 assignment kernels ([src/mameans/kernels/triton_assign.py](./src/mameans/kernels/triton_assign.py)), zero-copy indexed Triton scatter-add reduction & 3-kernel fused Triton Kalman–Velocity–EMA update ([src/mameans/kernels/triton_kalman_ema.py](./src/mameans/kernels/triton_kalman_ema.py)), single-graph `CUDA Graph Replay`, plus asynchronous GPU–CPU shadow co-execution and Zero-PCIe out-of-core streaming.

## Reproducing Tests, Benchmarks, and Figures

```bash
# 1. Run all 41 theoretical invariant, adversarial boundary, Triton/CoordOR/CUDA-Graph parity & real-data tests
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m pytest -v tests

# 2. Run 10-seed multi-suite synthetic benchmark across K=1024 and K=4096 (writes benchmarks/benchmark_results.json)
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_benchmarks.py

# 3. Run 10-seed real-world benchmarks across SIFT1M, Deep10M, ImageNet-CLIP, Cohere-10M, and NYC-Taxi-20M (4D)
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_10seed.py \
    --datasets sift1m deep10m imagenet-clip cohere10m --ks 1024 4096 --out results/real_10seed_benchmarks.json
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_10seed.py \
    --datasets nyc-taxi-4d --n-train 20000000 --ks 1024 4096 --out results/nyc_taxi_10seed_benchmarks.json

# 4. Equal-distortion time-to-accuracy sweep for MA-Means vs. e-means (writes results/real_time_to_accuracy.json)
#    Budget grids up to 50 epochs, 5 paired seeds (42-46) in Layer 2, plus 10-seed direct epoch-grid frontier.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_time_to_accuracy.py --layers layer2 --seeds 42 43 44 45 46
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_frontier_sweep.py \
    --datasets sift1m deep10m imagenet-clip cohere10m nyc-taxi-4d --ks 1024 4096 --epochs 1 2 3 4 5 7 \
    --seeds 42 43 44 45 46 47 48 49 50 51 --repeats 3 --out results/real_frontier_sweep.json

# 5. Complete the 5-seed 15-method real-world baseline matrix (benchmarks/real_benchmark_results_5seed.json).
#    Elkan's K>=4096 and 20M cells are recorded as OOM rather than omitted.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_benchmarks.py \
    --datasets sift1m deep10m imagenet-clip cohere10m --k 1024 4096 --n-train 1000000 \
    --seeds 42 43 44 45 46 --out benchmarks/real_benchmark_results_5seed.json --no-merge-existing
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_benchmarks.py \
    --datasets nyc-taxi-4d --k 1024 4096 --n-train 0 \
    --seeds 42 43 44 45 46 --out benchmarks/real_benchmark_results_5seed.json

# 5b. 5-seed Out-of-Core Host-RAM streaming benchmark verifying Theorem 5 (writes results/out_of_core_5seed.json)
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_out_of_core_benchmark.py

# 6. Generate publication-ready SVG & PNG figures in results/figures/
PYTHONPATH=src python benchmarks/generate_figures.py            # Figures 1-4 (synthetic)
PYTHONPATH=src python benchmarks/generate_real_tta_figures.py   # Figures 5-6 (real MSE-vs-time)
PYTHONPATH=src python benchmarks/generate_frontier_figures.py     # frontier + equal-distortion ratio (MA vs e-means)
PYTHONPATH=src python benchmarks/generate_crossmethod_references.py # SAME two figures with the other 7 solvers overlaid
PYTHONPATH=src python benchmarks/generate_scaling_figures.py \
    --input results/scaling_study.json --references results/scaling_references.json \
    --matrix benchmarks/real_benchmark_results_5seed.json   # row-count crossover + non-EMA references

# 6b. Multi-budget curves for the classical baselines (Lloyd++/Sculley/SR-MBKM/FAISS/Flash/Hamerly/Ball),
#     overlaid on Figures 5-6 so every method spans both short and long wall-clock times.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_real_baseline_curves.py

# 7. Render the full result tables (all methods, both layers)
PYTHONPATH=src python benchmarks/summarize_real_baselines.py
PYTHONPATH=src python benchmarks/summarize_real_tta.py

# 8. Equal-quality frontier against the shipped Meta e-means on R1 (sift1m / deep10m / cohere10m,
#    K=1024 and K=4096, 10 seeds). Wall clock is a min-of-R repeat, so the ratio is steady state.
#    Writes results/ma_frontier_10seed.json.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_ma_frontier_10seed.py \
    --datasets sift1m deep10m cohere10m --ks 1024 4096 --seeds 42 43 44 45 46 47 48 49 50 51

# 9. Doubling-grid scaling study, Layer 2 (n = 1M, 2M, 4M, 8M, 10M): e-means vs the MA family only.
#    Fits T(e) = S + e*T_ep and reports the marginal per-row cost, the 5-epoch ratio and the
#    overtake epoch.  Real sources: deep10m (up to 9.97M), nyc-taxi-4d (up to 19.98M),
#    cohere10m (980k rows in the prepared base), imagenet-clip and sift1m (single point).
#    Synthetic sources come from mameans.datasets.make_dataset(kind, n_train, n_eval=10_000,
#    d=128, k=1024, seed, device) -- a CPU torch.Generator seeded with `seed`, so every cell is
#    reproducible from that one call and the resolved recipe is stored in the JSON.
#    Writes results/scaling_study.json.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_scaling_study.py \
    --out results/scaling_study.json

# 9a. Layer-1 re-run of the same grid in operator-neutral PyTorch FP32
#     (`precision="torch_fp32"` on both sides, no Triton/CUDA-Graph/async CPU),
#     so the row-count trend is free of kernel-engineering confounds.
#     Resumable: finished cells are reused on restart.
#     Writes results/scaling_study_layer1.json.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_scaling_study_layer1.py \
    --seeds 42 43 44 --epochs 1 3 5 --out results/scaling_study_layer1.json

# 9b. Non-EMA reference solvers on the same doubling grid (Flash 25it, Lloyd++ 25ep, MBKM 5ep,
#     SR-MBKM 3ep), each at its published budget.  This run does not modify scaling_study.json;
#     it supplies the reference curves in Figure 4 and Appendix Table 7L.
#     Writes results/scaling_references.json.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python benchmarks/run_scaling_references.py \
    --out results/scaling_references.json
PYTHONPATH=src python benchmarks/summarize_scaling_references.py

# 10. Theorem 4 activation statistic: records the per-cluster gain the solver actually applies and
#     reports its population dispersion per regime.  Writes results/gain_activation.json.
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python benchmarks/run_gain_activation.py \
    --datasets sift1m deep10m cohere10m imagenet-clip nyc-taxi-4d --ks 1024

# 11. Render Table 6C (all 15 methods) and the equal-distortion / cost-attribution tables.
PYTHONPATH=src python benchmarks/summarize_real_baselines.py \
    --input benchmarks/real_benchmark_results_5seed.json
PYTHONPATH=src python benchmarks/summarize_frontier.py
```

## Real-World Embedding Benchmarks

Five public real-world benchmarks are supported out of the box (four high-D vision/language embedding corpora plus one extreme low-D, extreme high-$n$ 20M-row telemetry benchmark); the preprocessor converts each into memory-mapped FP32 arrays under `data/processed/<key>/` (`base.npy`, `query.npy`, `meta.json`, plus cached exact `gt_top10.npy`):

| key | source | shape | notes |
|---|---|---|---|
| `sift1m` | TEXMEX SIFT1M (HF mirror) | 1,000,000 × 128 | 10k official queries + ivecs ground truth |
| `deep10m` | ANN-Benchmarks `deep-image-96-angular` (Deep1B base subset) | 9,990,000 × 96 | 10k queries, official 100-NN ground truth |
| `imagenet-clip` | ImageNet-1k SigLIP-base-patch16-224 embeddings | 1,281,167 × 768 | L2-normalised; 1,000 semantic object classes |
| `cohere10m` | Cohere Wikipedia v3 10M fbin | 10,000,000 × 768 | deterministic strided subset (default 1M rows) downloaded via HTTP ranges |
| `nyc-taxi-4d` | Official NYC TLC Yellow Taxi 2015-01 & 2015-02 | **20,000,000 × 4** | extreme low-$d$/high-$n$ ($n/d = 5\times 10^6$), z-scored continuous trip telemetry |

```bash
# 0. one-time extras (FAISS, Flash-KMeans, HDF5, plotting)
python -m pip install -e ".[real]"

# 1. download + preprocess (resumable, parallel range downloads)
python benchmarks/prepare_real_datasets.py --list
python benchmarks/prepare_real_datasets.py --datasets sift1m deep10m imagenet-clip cohere10m

# 2. head-to-head table + FAISS IVF-Flat Recall@10 (writes benchmarks/real_benchmark_results.json)
python benchmarks/run_real_benchmarks.py --datasets sift1m deep10m imagenet-clip cohere10m \
    --k 1024 4096 --seeds 42 43

# 3. Equal-wall-clock-time / equal-FLOPs Pareto curves (writes benchmarks/real_pareto_results.json)
python benchmarks/run_pareto.py --datasets sift1m --k 1024 --seeds 42 43

# 4. H / r / P_max / epsilon_u / eta_conf sensitivity sweeps (writes benchmarks/real_sensitivity_results.json)
python benchmarks/run_sensitivity.py --datasets sift1m --n-train 200000 --k 1024 --seeds 42 43 44

# 5. publication figures -> results/figures/
python benchmarks/generate_real_figures.py
```

Additional official baselines live next to the existing ones:

- [src/mameans/baselines/faiss_kmeans.py](./src/mameans/baselines/faiss_kmeans.py) — official
  `faiss.Kmeans`, plus `GpuKmeans` driven through an isolated interpreter
  ([benchmarks/_faiss_gpu_worker.py](./benchmarks/_faiss_gpu_worker.py)) because `faiss-gpu`
  and `faiss-cpu` cannot be imported in one process. Set `MAMEANS_FAISS_GPU_PYTHON` (or create
  `~/.venvs/faiss-gpu`) to enable it.
- [src/mameans/baselines/official_emeans.py](./src/mameans/baselines/official_emeans.py) — upstream
  Meta FAIR `faiss.contrib.e_means.Emeans`.
- [src/mameans/baselines/flash_kmeans.py](./src/mameans/baselines/flash_kmeans.py) — the official
  Flash-KMeans package (`arXiv:2603.09229`).
- [src/mameans/baselines/geometric_pruning.py](./src/mameans/baselines/geometric_pruning.py) — exact
  Elkan, Hamerly and Ball k-means with real per-point distance-evaluation accounting.

Evaluation protocol: FP64 Test MSE on 10k held-out base rows, dead clusters and imbalance as in
Meta e-means, effective epochs `#DistEvals / (nK)`, wall-clock time, peak VRAM, and
**IVF-Flat Recall@10** with the method's own centroids as the coarse quantizer
(`nprobe in {1, 8, 16, 64}`). Real-data loaders, ground truth and recall live in
[src/mameans/datasets_real.py](./src/mameans/datasets_real.py).

Results snapshot (full tables, per-dataset numbers and interpretation live in the
[roadmap execution log](./NEURIPS_2027_ROADMAP.md#execution-log--delegatable-track-nov-2026)):

- `real_benchmark_results.json` — SIFT1M / ImageNet-1.28M / Cohere-10M / Deep10M at K=1024 & 4096,
  all methods, IVF recall at four `nprobe` values.
- `real_benchmark_scale_deep10m.json` — 9.97M-row Deep10M scale check.
- `real_pareto_results.json` + `results/figures/real_pareto_*.svg` — equal-wall-clock-time and
  equal-FLOPs frontiers.
- `real_sensitivity_results.json` + `results/figures/real_sensitivity_*.svg` — H / r / P_max /
  epsilon_u / eta_conf sweeps.

```bash
# render Markdown tables from the saved JSONs
PYTHONPATH=src python benchmarks/summarize_real_results.py
```

## Paper

The manuscript is maintained **outside this repository** and released separately (arXiv
`[preprint]` build and a double-blind conference submission). This repository ships the
code-and-evidence half of the release:

- every number reported in the paper is backed by a version-controlled JSON under
  `results/` or `benchmarks/`;
- every figure and table is regenerated from those JSONs by the `benchmarks/generate_*.py`
  and `benchmarks/summarize_*.py` scripts documented above, which write to
  `results/figures/` by default.

## License

Released under the [MIT License](./LICENSE). You are free to use, modify and
redistribute this code, including commercially, provided the copyright notice
and permission notice are retained.
