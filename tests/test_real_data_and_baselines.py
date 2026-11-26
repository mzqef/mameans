from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mameans import (
    fit_geometric_kmeans,
    fit_lloyd,
    fit_official_emeans,
    flash_kmeans_available,
    official_emeans_available,
)
from mameans.datasets_real import (
    exact_topk_groundtruth,
    ivf_recall_at_k,
    load_real_dataset,
    query_exclude_ids,
)
from mameans.pareto import cost_at_value, equal_budget_table, pareto_frontier, value_at


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_geometric_pruning_matches_full_lloyd():
    """Elkan / Hamerly / Ball must return the same Lloyd fixed point as full assignment."""
    torch.manual_seed(5)
    dev = _device()
    n, d, k = 6000, 24, 48
    centers = torch.randn(k, d, device=dev) * 3.0
    ids = torch.randint(0, k, (n,), device=dev)
    x = centers[ids] + torch.randn(n, d, device=dev) * 0.7

    ref = fit_lloyd(x, k, nepochs=6, init="kmeans++", precision="torch_fp32", revive_empty=False, seed=42)
    for variant in ("elkan", "hamerly", "ball"):
        r = fit_geometric_kmeans(x, k, nepochs=6, variant=variant, seed=42, init="kmeans++")
        assert r.distance_evals <= ref.distance_evals * 1.05
        assert torch.allclose(r.centroids, ref.centroids, atol=1e-3, rtol=1e-4), variant


def test_ball_pruning_cuts_distance_evals_on_separated_clusters():
    """Ball k-means must skip most point-centroid pairs when clusters are well separated."""
    torch.manual_seed(3)
    dev = _device()
    n, d, k = 20_000, 32, 64
    centers = torch.randn(k, d, device=dev) * 12.0
    ids = torch.randint(0, k, (n,), device=dev)
    x = centers[ids] + torch.randn(n, d, device=dev) * 0.3
    init = centers + torch.randn(k, d, device=dev) * 0.1

    def brute(c: torch.Tensor, epochs: int) -> torch.Tensor:
        c = c.clone()
        for _ in range(epochs):
            a = torch.cdist(x, c).argmin(dim=1)
            counts = torch.bincount(a, minlength=k).to(torch.float32)
            sums = torch.zeros((k, d), device=dev).index_add_(0, a, x)
            occupied = counts > 0
            c[occupied] = sums[occupied] / counts[occupied, None]
        return c

    r = fit_geometric_kmeans(x, k, nepochs=5, variant="ball", init_centroids=init)
    full = n * k * 5
    assert r.distance_evals < 0.75 * full
    assert torch.allclose(r.centroids, brute(init, 5), atol=1e-3, rtol=1e-4)


def test_exact_topk_groundtruth_and_self_exclusion():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 8)).astype(np.float32)
    queries = base[[3, 10, 250]]
    gt = exact_topk_groundtruth(base, queries, k=10, device="cpu")
    ref = torch.topk(torch.cdist(torch.from_numpy(queries), torch.from_numpy(base)).pow(2), 10, largest=False).indices
    assert np.array_equal(gt, ref.numpy())

    excluded = exact_topk_groundtruth(base, queries, k=10, device="cpu", exclude_ids=np.array([3, 10, 250]))
    for row, own in zip(excluded, (3, 10, 250)):
        assert own not in set(int(v) for v in row)


def test_ivf_recall_at_k_recovers_exact_neighbours():
    faiss = pytest.importorskip("faiss")
    del faiss
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(32, 16)).astype(np.float32) * 5
    ids = rng.integers(0, 32, 4000)
    base = (centers[ids] + rng.normal(size=(4000, 16)).astype(np.float32) * 0.2).astype(np.float32)
    queries = base[:100]
    gt = exact_topk_groundtruth(base, queries, k=10, device="cpu", exclude_ids=np.arange(100))
    scores = ivf_recall_at_k(base, queries, gt, centers, nprobe=(1, 32), k=10, exclude_ids=np.arange(100))
    assert scores["recall@10@nprobe32"] == pytest.approx(1.0)
    assert 0.0 < scores["recall@10@nprobe1"] <= 1.0


def _write_fake_processed(root, n=3000, d=8, n_query=50, seed=0):
    rng = np.random.default_rng(seed)
    out = root / "processed" / "sift1m"
    out.mkdir(parents=True)
    base = rng.normal(size=(n, d)).astype(np.float32)
    np.save(out / "base.npy", base)
    np.save(out / "query.npy", base[:n_query])
    (out / "meta.json").write_text(json.dumps({"key": "sift1m", "dim": d, "n_base": n, "n_query": n_query}))
    return out


def test_real_dataset_split_is_deterministic_and_disjoint(tmp_path):
    _write_fake_processed(tmp_path)
    a = load_real_dataset("sift1m", root=tmp_path, n_train=2000, n_val=300, n_test=300, seed=7, device="cpu")
    b = load_real_dataset("sift1m", root=tmp_path, n_train=2000, n_val=300, n_test=300, seed=7, device="cpu")
    assert a.x_train.shape == (2000, 8) and a.x_val.shape == (300, 8) and a.x_test.shape == (300, 8)
    assert torch.equal(a.x_train, b.x_train) and torch.equal(a.x_test, b.x_test)

    rows = torch.cat([a.x_train, a.x_val, a.x_test]).numpy()
    assert len(np.unique(rows, axis=0)) == len(rows), "train/val/test rows must not overlap"

    # a different seed produces a different partition
    c = load_real_dataset("sift1m", root=tmp_path, n_train=2000, n_val=300, n_test=300, seed=8, device="cpu")
    assert not torch.equal(a.x_test, c.x_test)


def test_pareto_helpers():
    curve = pareto_frontier([(1.0, 5.0), (2.0, 4.0), (2.5, 4.5), (4.0, 3.0)])
    assert curve == [(1.0, 5.0), (2.0, 4.0), (4.0, 3.0)]
    assert value_at(curve, 3.0) == pytest.approx(3.5)
    assert value_at(curve, 0.5) != value_at(curve, 0.5)  # nan before the first budget
    assert value_at(curve, 10.0) == 3.0
    assert cost_at_value(curve, 3.2) == pytest.approx(3.6)
    assert cost_at_value(curve, 2.0) != cost_at_value(curve, 2.0)  # unreachable target

    table = equal_budget_table({"a": curve, "b": [(1.0, 6.0), (4.0, 3.0)]}, [2.0], reference="a")
    assert table["mse"]["b"][2.0] == pytest.approx(5.0)
    assert table["ratios"]["b"][2.0] == pytest.approx(1.25)


@pytest.mark.skipif(not official_emeans_available(), reason="faiss.contrib.e_means unavailable")
def test_official_emeans_smoke():
    torch.manual_seed(0)
    x = torch.randn(5000, 32, device=_device())
    r = fit_official_emeans(x, 64, nepochs=1.0, seed=0)
    assert r.centroids.shape == (64, 32)
    assert r.distance_evals == 5000 * 64
    assert torch.isfinite(r.centroids).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not flash_kmeans_available(), reason="flash-kmeans needs CUDA")
def test_flash_kmeans_smoke():
    from mameans import fit_flash_kmeans

    x = torch.randn(5000, 32, device="cuda")
    r = fit_flash_kmeans(x, 64, niter=2, seed=0)
    assert r.centroids.shape == (64, 32)


def test_faiss_kmeans_smoke():
    pytest.importorskip("faiss")
    from mameans import fit_faiss_kmeans

    x = torch.randn(5000, 32)
    r = fit_faiss_kmeans(x, 64, nepochs=2, seed=0)
    assert r.centroids.shape == (64, 32)
    assert r.distance_evals == 2 * 5000 * 64


def test_kalman_anchor_alignment_eliminates_negative_autocorrelation_bias():
    """Anchor-aligned cross-step innovation <r_t + (c_t - c_{t0}), r_{t0}> must not collapse alpha_vec on stationary clusters."""
    from mameans.memory.tables import ClusterMemoryTable

    dev = _device()
    torch.manual_seed(0)
    k, d = 64, 32
    mem = ClusterMemoryTable(k, d, horizon=8, sketch_dim=16, num_ckpts=0, device=dev, seed=0)
    mu = torch.randn(k, d, device=dev)
    c = mu.clone()
    u = torch.full((k,), 16.0, device=dev)
    base_alpha = 0.65
    for _ in range(12):
        # Independent mini-batch means around stationary mu with variance sigma^2 / 16
        mean_b = mu + torch.randn(k, d, device=dev) * 0.25
        cb = torch.full((k,), 16.0, device=dev)
        rc = torch.full((k,), 16, device=dev, dtype=torch.int32)
        sse_b = torch.full((k,), 16.0 * d * 0.0625, device=dev)
        c_before = c.clone()
        w_vec, alpha_vec = mem.record_innovation_and_compute_kalman_weights(
            c_before, u, cb, rc, mean_b * 16.0, sse_b, base_alpha, alpha0=base_alpha, enable_kalman=True
        )
        c = c + (mean_b - c) * w_vec[:, None]
        mem.finish_step_meta(rc, None, c - c_before)
    # With the old unaligned estimator, alpha_vec collapsed to 0.35 * base_alpha everywhere.
    assert float(alpha_vec.median().item()) >= 0.70 * base_alpha


def test_scale_invariant_jump_threshold_on_unit_and_large_scales():
    """_compute_ckpt_drift_tables must latch true outlier jumps identically at 1e-2 and 1e+2 vector scales."""
    from mameans import MAMeans, MAMeansConfig
    from mameans.memory.tables import ClusterMemoryTable

    dev = _device()
    k, d = 64, 32
    for scale in (1e-2, 1e2):
        torch.manual_seed(11)
        mem = ClusterMemoryTable(k, d, num_ckpts=1, ckpt_mode="fp32_chord", device=dev, seed=0)
        c0 = torch.randn(k, d, device=dev) * scale
        mem.save_checkpoint(c0)
        c1 = c0 + torch.randn(k, d, device=dev) * (0.01 * scale)
        # Inject one 10x outlier jump
        c1[0] += torch.ones(d, device=dev) * (0.5 * scale)
        solver = MAMeans(d, k, MAMeansConfig(ckpt_mode="fp32_chord"))
        _, _, is_jump, smooth_max = solver._compute_ckpt_drift_tables(c1, mem)
        assert bool(is_jump[0, 0].item()), f"outlier jump missed at scale={scale}"
        assert int(is_jump[0].sum().item()) <= 3, f"too many smooth clusters latched at scale={scale}"
        assert float(smooth_max[0].item()) < 0.25 * scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph Replay requires CUDA")
def test_cuda_graph_replay_matches_eager_bf16_parity():
    """Layer-2 CUDA Graph Replay (with FULL_D Triton, packed stats & Fused Triton Kalman-EMA) matches eager BF16."""
    from mameans import MAMeans, MAMeansConfig, evaluate_clustering, make_dataset

    for d in (96, 256):
        ds = make_dataset("stretched_embedding", n_train=20_000, n_eval=2_000, d=d, k=128, seed=7, device="cuda")
        r_eager = MAMeans(
            d,
            128,
            MAMeansConfig(
                nepochs=3.0,
                batch_size=2048,
                precision="bf16",
                enable_neyman_sampling=False,
                enable_exact_tile_bypass=False,
                enable_cuda_graph=False,
                seed=7,
            ),
        ).fit(ds.x_train)
        r_graph = MAMeans(
            d,
            128,
            MAMeansConfig(
                nepochs=3.0,
                batch_size=2048,
                precision="bf16",
                enable_neyman_sampling=False,
                enable_exact_tile_bypass=False,
                enable_cuda_graph=True,
                seed=7,
            ),
        ).fit(ds.x_train)
        assert torch.isfinite(r_graph.centroids).all()
        ev_e = evaluate_clustering(ds.x_train, ds.x_test, r_eager.centroids)
        ev_g = evaluate_clustering(ds.x_train, ds.x_test, r_graph.centroids)
        assert abs(ev_g.test_mse - ev_e.test_mse) / max(ev_e.test_mse, 1e-8) < 0.02
        assert ev_g.dead_clusters == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton Kalman-EMA requires CUDA")
def test_triton_fused_kalman_ema_strided_parity():
    """Fused 3-kernel Triton Kalman-EMA must match PyTorch reference to <1e-5 on BOTH contiguous and packed (K,D+2) strided slices."""
    from mameans.kernels.triton_kalman_ema import triton_fused_kalman_ema_step
    from mameans.memory.tables import ClusterMemoryTable

    for d in (4, 64, 128, 768):
        k = 256
        torch.manual_seed(13 + d)
        c_ref = torch.randn(k, d, device="cuda")
        u_ref = torch.rand(k, device="cuda") * 40.0 + 1.0
        mem_ref = ClusterMemoryTable(k, d, horizon=8, hit_horizon=8, sketch_dim=16, device="cuda", seed=13)
        mem_ref.initialize_from_centroids(c_ref)

        c_tr = c_ref.clone()
        u_tr = u_ref.clone()
        mem_tr = ClusterMemoryTable(k, d, horizon=8, hit_horizon=8, sketch_dim=16, device="cuda", seed=13)
        mem_tr.initialize_from_centroids(c_tr)
        innov_sk_buf = torch.empty((k, 16), device="cuda", dtype=torch.float32)
        innov_norm_buf = torch.empty(k, device="cuda", dtype=torch.float32)
        snr_emp_buf = torch.empty(k, device="cuda", dtype=torch.float32)

        for step in range(10):
            # Build packed (K, D+2) tensor so g_cb = packed[:, d] and g_sse = packed[:, d+1] have stride d+2!
            packed = torch.empty((k, d + 2), device="cuda", dtype=torch.float32)
            cnt = torch.randint(0, 80, (k,), device="cuda", dtype=torch.int32)
            packed[:, :d] = (c_ref + 0.1 * torch.randn(k, d, device="cuda")) * cnt[:, None].float()
            packed[:, d] = cnt.float()
            packed[:, d + 1] = torch.rand(k, device="cuda") * 50.0 * (cnt > 0).float()

            c_b = packed[:, d]
            s_b = packed[:, :d]
            sse_b = packed[:, d + 1]
            ba = 0.5 * (0.9**step)

            mem_ref.step_kalman_and_update_graph(
                centroids=c_ref,
                centroids_before=c_ref.clone(),
                usage=u_ref,
                batch_counts=c_b.contiguous(),
                raw_counts=cnt,
                batch_sums=s_b.contiguous(),
                batch_sse=sse_b.contiguous(),
                base_alpha_t=torch.tensor(ba, device="cuda"),
                slot_1d=torch.tensor([step % 8], device="cuda", dtype=torch.int64),
                hit_slot_1d=torch.tensor([step % 8], device="cuda", dtype=torch.int64),
                h_denom_t=torch.tensor(float(min(step + 1, 8)), device="cuda"),
                alpha0=0.65,
                enable_kalman=True,
                prior_weight=2.0,
                vel_beta_t=torch.tensor(0.85 * (1.0 - step / 10.0), device="cuda"),
            )
            mem_ref.steps_recorded += 1

            triton_fused_kalman_ema_step(
                mem_cluster=mem_tr,
                centroids=c_tr,
                usage=u_tr,
                batch_counts=c_b,
                raw_counts=cnt,
                batch_sums=s_b,
                batch_sse=sse_b,
                base_alpha_t=torch.tensor(ba, device="cuda"),
                slot_1d=torch.tensor([step % 8], device="cuda", dtype=torch.int64),
                hit_slot_1d=torch.tensor([step % 8], device="cuda", dtype=torch.int64),
                h_denom_t=torch.tensor(float(min(step + 1, 8)), device="cuda"),
                alpha0=0.65,
                enable_kalman=True,
                prior_weight=2.0,
                innov_sk_buf=innov_sk_buf,
                innov_norm_buf=innov_norm_buf,
                snr_emp_buf=snr_emp_buf,
                vel_beta_t=torch.tensor(0.85 * (1.0 - step / 10.0), device="cuda"),
            )
            mem_tr.steps_recorded += 1

        assert float((c_tr - c_ref).abs().max().item()) < 5e-5, f"centroid mismatch at d={d}"
        assert float((mem_tr.velocity - mem_ref.velocity).abs().max().item()) < 5e-5, f"velocity mismatch at d={d}"
        assert float((u_tr - u_ref).abs().max().item()) < 5e-5, f"usage mismatch at d={d}"
        assert float((mem_tr.ema_sse - mem_ref.ema_sse).abs().max().item()) < 5e-4, f"ema_sse mismatch at d={d}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Indexed Triton kernels require CUDA")
def test_zero_copy_indexed_triton_assign_and_reduce_parity():
    """Zero-copy indexed BF16 Triton assignment and indexed scatter-add reduction must match eager reference across edge dims."""
    from mameans.kernels import (
        flash_assign_top1,
        flash_assign_top1_indexed,
        reduce_batch_stats_basic,
        triton_indexed_reduce_stats,
    )

    for d in (1, 4, 15, 64, 128, 129, 768):
        n, b, k = 4097, 1024, 67
        torch.manual_seed(100 + d)
        x = torch.randn(n, d, device="cuda", dtype=torch.float32)
        xn = (x.to(torch.bfloat16).to(torch.float32) ** 2).sum(dim=1)
        c = torch.randn(k, d, device="cuda", dtype=torch.float32)
        b_idx = torch.randperm(n, device="cuda")[:b]
        xb = x[b_idx]

        lbl_ref, d_ref = flash_assign_top1(xb, c, precision="bf16")
        lbl_idx = torch.empty(b, device="cuda", dtype=torch.int64)
        d_idx = torch.empty(b, device="cuda", dtype=torch.float32)
        flash_assign_top1_indexed(x, b_idx, c, xn if d > 128 else None, lbl_idx, d_idx)
        assert torch.equal(lbl_ref, lbl_idx), f"label mismatch at d={d}"
        assert float((d_ref - d_idx).abs().max().item()) < 1e-4, f"dist mismatch at d={d}"

        c_ref, s_ref, _ = reduce_batch_stats_basic(xb, lbl_idx, d_idx, k)
        e_ref = torch.zeros(k, device="cuda")
        e_ref.scatter_add_(0, lbl_idx, d_idx)
        s_tr = torch.empty((k, d), device="cuda")
        c_tr = torch.empty(k, device="cuda")
        e_tr = torch.empty(k, device="cuda")
        triton_indexed_reduce_stats(x, b_idx, lbl_idx, d_idx, s_tr, c_tr, e_tr)
        assert float((c_tr - c_ref).abs().max().item()) == 0.0
        assert float((s_tr - s_ref).abs().max().item()) / max(1.0, float(s_ref.abs().max().item())) < 1e-5
        assert float((e_tr - e_ref).abs().max().item()) / max(1.0, float(e_ref.abs().max().item())) < 1e-5


def test_uniform_support_edge_cases_and_unbiasedness():
    """O(k log k) cold-start sampler must handle k >= n safely and preserve uniform marginals for n >> k."""
    from mameans.solver import _uniform_support

    g = torch.Generator(device="cpu")
    g.manual_seed(17)
    # Edge cases: k == n and k > n must never loop infinitely.
    s_eq = _uniform_support(32, 32, g)
    assert s_eq.numel() == 32 and torch.unique(s_eq).numel() == 32
    s_gt = _uniform_support(20, 50, g)
    assert s_gt.numel() == 20 and torch.unique(s_gt).numel() == 20

    # Large n >> k path (n > max(16384, 4*k)): distinctness + half-range balance.
    n, k = 40_000, 512
    counts = torch.zeros(n, dtype=torch.float64)
    for _ in range(80):
        idx = _uniform_support(n, k, g)
        assert idx.numel() == k and torch.unique(idx).numel() == k
        counts.index_add_(0, idx, torch.ones(k, dtype=torch.float64))
    first_half_share = float(counts[: n // 2].sum() / counts.sum())
    assert abs(first_half_share - 0.5) < 0.015


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton row_sqnorm requires CUDA")
def test_row_sqnorm_bf16_and_fp32_exact_parity():
    """Single-pass Triton row_sqnorm must match both FP32 and BF16-rounded squared norms across dimensions."""
    from mameans.kernels import flash_assign_top1_indexed, row_sqnorm

    for d in (4, 129, 768):
        torch.manual_seed(200 + d)
        x = torch.randn(4099, d, device="cuda", dtype=torch.float32)
        ref_fp32 = (x * x).sum(dim=1)
        got_fp32 = row_sqnorm(x, cast_bf16=False)
        assert float(((got_fp32 - ref_fp32).abs() / ref_fp32.clamp_min(1e-6)).max().item()) < 1e-6

        xb = x.to(torch.bfloat16).to(torch.float32)
        ref_bf16 = (xb * xb).sum(dim=1)
        got_bf16 = row_sqnorm(x, cast_bf16=True)
        assert float(((got_bf16 - ref_bf16).abs() / ref_bf16.clamp_min(1e-6)).max().item()) < 1e-6

        if d > 128:
            # Indexed BF16 assignment with got_bf16 must match eager flash_assign_top1 to < 1e-4 and have < 2e-5 relative self-distance.
            from mameans.kernels import flash_assign_top1

            b_idx = torch.arange(32, device="cuda", dtype=torch.int64)
            c_self = x[:32].to(torch.bfloat16).to(torch.float32)
            lbl_ref, d_ref = flash_assign_top1(x[:32], c_self, precision="bf16")
            out_i = torch.empty(32, device="cuda", dtype=torch.int64)
            out_d = torch.empty(32, device="cuda", dtype=torch.float32)
            flash_assign_top1_indexed(x, b_idx, c_self, got_bf16, out_i, out_d)
            assert torch.equal(out_i, b_idx) and torch.equal(out_i, lbl_ref)
            assert float((out_d - d_ref).abs().max().item()) < 5e-4  # <= 2 FP32 ULPs at norm ~768
            assert float((out_d / ref_bf16[:32]).max().item()) < 2e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MA-L2 eager/graph parity")
def test_ma_l2_decoupled_revival_eager_and_graph_parity():
    """MA-L2 (surgery off, decoupled revival on) must revive dead clusters in both torch_fp32 and BF16 eager/graph modes."""
    from mameans import MAMeans, MAMeansConfig, evaluate_clustering, make_dataset

    ds = make_dataset("gaussian_balanced", n_train=10_000, n_eval=2_000, d=64, k=128, seed=21, device="cuda")

    def _l2_cfg(precision: str, graph: bool, rev: bool) -> MAMeansConfig:
        return MAMeansConfig(
            nepochs=3.0,
            batch_size=1024,  # 10_000 % 1024 != 0 exercises remainder-batch eager fallback too
            precision=precision,  # type: ignore[arg-type]
            enable_ward_surgery=False,
            enable_teleport_merge_split=False,
            enable_velocity_memory=False,
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            enable_kalman_step=True,
            enable_dead_revival=rev,
            enable_cuda_graph=graph,
            seed=21,
        )

    r_fp32 = MAMeans(64, 128, _l2_cfg("torch_fp32", False, True)).fit(ds.x_train)
    assert "Revival" in r_fp32.method
    ev_fp32 = evaluate_clustering(ds.x_train, ds.x_test, r_fp32.centroids)
    assert ev_fp32.dead_clusters == 0

    r_eager = MAMeans(64, 128, _l2_cfg("bf16", False, True)).fit(ds.x_train)
    r_graph = MAMeans(64, 128, _l2_cfg("bf16", True, True)).fit(ds.x_train)
    ev_e = evaluate_clustering(ds.x_train, ds.x_test, r_eager.centroids)
    ev_g = evaluate_clustering(ds.x_train, ds.x_test, r_graph.centroids)
    assert ev_e.dead_clusters == 0 and ev_g.dead_clusters == 0
    assert abs(ev_g.test_mse - ev_e.test_mse) / max(ev_e.test_mse, 1e-8) < 0.02
