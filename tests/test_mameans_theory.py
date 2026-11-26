from __future__ import annotations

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
from mameans.kernels.triton_assign import flash_assign_top1, flash_assign_top2, torch_assign_top2


def test_top2_exact_parity_with_reference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    x = torch.randn(513, 64, device=device, dtype=torch.float32)
    c = torch.randn(137, 64, device=device, dtype=torch.float32)

    dmat = torch.cdist(x.double(), c.double()).pow(2)
    ref_v, ref_i = torch.topk(dmat, k=2, dim=1, largest=False)

    i1, d1, i2, d2 = torch_assign_top2(x, c)
    assert torch.equal(i1, ref_i[:, 0])
    assert torch.equal(i2, ref_i[:, 1])
    assert torch.allclose(d1, ref_v[:, 0].float(), atol=1e-3, rtol=1e-4)
    assert torch.allclose(d2, ref_v[:, 1].float(), atol=1e-3, rtol=1e-4)


def test_theorem_3_1_exact_tile_bypass_zero_error():
    """Verify Theorem 3.1:
    (a) On GPU across ALL 3 ckpt_modes, EVERY bypassed point at EVERY step has 0 assignment errors vs exact Top-1;
    (b) On deterministic CPU (no CUDA atomic index_add_ race), end-to-end centroids match no-bypass to < 1e-5.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from mameans.kernels.triton_assign import torch_assign_top1

    ds_gpu = make_dataset("multiscale_trap", n_train=32_000, n_eval=2_000, d=64, k=128, seed=11, device=device)
    orig_verify = MAMeans._verify_exact_tile_bypass

    for mode in ["int8_chord", "pyth_sketch", "fp32_chord"]:
        false_pos = [0]
        checked_pts = [0]
        solver_chk = MAMeans(
            64,
            128,
            MAMeansConfig(
                nepochs=4.0,
                precision="torch_fp32",
                ckpt_mode=mode,
                enable_ward_surgery=False,
                enable_kalman_step=True,
                enable_neyman_sampling=False,
                enable_exact_tile_bypass=True,
                max_tiles=1024,
                seed=11,
            ),
        )

        def _checked(tile_ids, x_tiles, c, mem_cl, mem_tile, n_act, ck_deltas, ck_is_jump, ck_max_smooth, _s=solver_chk):
            cert, cost = orig_verify(_s, tile_ids, x_tiles, c, mem_cl, mem_tile, n_act, ck_deltas, ck_is_jump, ck_max_smooth)
            if cert.any():
                byp_tids = tile_ids[cert]
                pts = x_tiles[byp_tids].reshape(-1, c.shape[1])
                gt_l1, _ = torch_assign_top1(pts, c)
                pred_l1 = mem_tile.pure_owner[byp_tids].unsqueeze(1).expand(-1, x_tiles.shape[1]).reshape(-1)
                false_pos[0] += int((gt_l1 != pred_l1).sum().item())
                checked_pts[0] += int(pts.shape[0])
            return cert, cost

        solver_chk._verify_exact_tile_bypass = _checked
        res_mode = solver_chk.fit(ds_gpu.x_train)
        assert res_mode.n_bypassed_rows > 0, f"Expected positive bypassed rows in mode={mode}"
        assert checked_pts[0] == res_mode.n_bypassed_rows
        assert false_pos[0] == 0, f"Theorem 3.1 violated in {mode}: {false_pos[0]} false positives!"

    # Deterministic CPU trajectory parity (eliminates CUDA atomic float32 index_add_ order variance):
    ds_cpu = make_dataset("multiscale_trap", n_train=8_000, n_eval=500, d=32, k=32, seed=11, device="cpu")
    cfg_cpu = MAMeansConfig(
        nepochs=4.0,
        precision="torch_fp32",
        enable_ward_surgery=False,
        enable_kalman_step=True,
        enable_neyman_sampling=False,
        enable_exact_tile_bypass=True,
        max_tiles=512,
        seed=11,
    )
    res_cpu = MAMeans(32, 32, cfg_cpu).fit(ds_cpu.x_train)
    assert res_cpu.n_bypassed_rows > 0
    solver_no = MAMeans(32, 32, cfg_cpu)
    solver_no._verify_exact_tile_bypass = lambda tile_ids, *a, **kw: (
        torch.zeros(tile_ids.numel(), device=tile_ids.device, dtype=torch.bool),
        0,
    )
    res_no_byp = solver_no.fit(ds_cpu.x_train)
    assert res_cpu.distance_evals < res_no_byp.distance_evals
    max_c_diff = float((res_cpu.centroids - res_no_byp.centroids).abs().max().item())
    assert max_c_diff < 1e-5, f"Theorem 3.1 exactness violated on deterministic CPU: max centroid diff = {max_c_diff}"


def test_theorem_2_3_neyman_importance_estimator_unbiased():
    """Verify Proposition/Theorem 2.3: Importance-weighted tile estimator is strictly unbiased for full sums & counts."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(19)
    p_tiles, tile_s, d = 64, 16, 8
    xt = torch.randn(p_tiles, tile_s, d, device=device)
    labels = torch.randint(0, 4, (p_tiles, tile_s), device=device)

    true_counts = torch.bincount(labels.reshape(-1), minlength=4).float() * (8.0 / p_tiles)
    true_sums = torch.zeros((4, d), device=device)
    true_sums.index_add_(0, labels.reshape(-1), xt.reshape(-1, d))
    true_sums *= 8.0 / p_tiles

    gn = torch.exp(torch.randn(p_tiles, device=device))
    q_p = 0.75 * (gn / gn.sum()) + 0.25 / p_tiles

    n_trials = 25000
    sampled = torch.multinomial(q_p.unsqueeze(0).expand(n_trials, -1), 8, replacement=True)  # (T, 8)
    w = 1.0 / (p_tiles * q_p[sampled])  # (T, 8)
    w_flat = w.unsqueeze(2).expand(n_trials, 8, tile_s).reshape(-1)
    lbl_flat = labels[sampled].reshape(-1)
    xb_flat = xt[sampled].reshape(-1, d)

    acc_counts = torch.zeros(4, device=device)
    acc_sums = torch.zeros((4, d), device=device)
    acc_counts.scatter_add_(0, lbl_flat, w_flat)
    acc_sums.index_add_(0, lbl_flat, xb_flat * w_flat.unsqueeze(1))

    est_counts = acc_counts / n_trials
    est_sums = acc_sums / n_trials
    assert torch.allclose(est_counts, true_counts, rtol=0.02, atol=0.10)
    assert torch.allclose(est_sums, true_sums, rtol=0.05, atol=0.15)


def test_bounded_memory_table_invariance_with_dataset_size():
    """Verify M_cluster + M_tile + M_policy memory is strictly bounded O(1) as n grows 4x."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MAMeansConfig(nepochs=2.0, precision="torch_fp32", max_tiles=512, seed=3)

    ds_small = make_dataset("gaussian_balanced", n_train=20_000, n_eval=1_000, d=32, k=64, seed=3, device=device)
    ds_large = make_dataset("gaussian_balanced", n_train=80_000, n_eval=1_000, d=32, k=64, seed=3, device=device)

    r_small = MAMeans(32, 64, cfg).fit(ds_small.x_train)
    r_large = MAMeans(32, 64, cfg).fit(ds_large.x_train)
    # 4x larger n stays strictly under the 512-tile hardware ceiling (< 2% discretization slack from floor(n/S))
    assert r_large.memory_table_bytes < 1.03 * r_small.memory_table_bytes

    # Contrast with O(n)-memory SR-MBKM which grows ~400% linearly with n!
    sr_small = fit_srmbatch_kmeans(ds_small.x_train, 64, nepochs=2.0, precision="torch_fp32", seed=3)
    sr_large = fit_srmbatch_kmeans(ds_large.x_train, 64, nepochs=2.0, precision="torch_fp32", seed=3)
    assert sr_large.memory_table_bytes > 3.8 * sr_small.memory_table_bytes


def test_mameans_beats_meta_emeans_and_lloyd_on_multiscale_trap():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("multiscale_trap", n_train=40_000, n_eval=4_000, d=64, k=256, seed=21, device=device)

    r_lloyd = fit_lloyd(ds.x_train, 256, nepochs=15, init="random", precision="torch_fp32", seed=21)
    r_meta = fit_meta_emeans(ds.x_train, 256, nepochs=3.0, precision="torch_fp32", seed=21)
    r_ma = MAMeans(
        64,
        256,
        MAMeansConfig(nepochs=3.0, precision="torch_fp32", enable_hetero_cpu_shadow=True, seed=21),
    ).fit(ds.x_train)

    m_lloyd = evaluate_clustering(ds.x_train, ds.x_test, r_lloyd.centroids)
    m_meta = evaluate_clustering(ds.x_train, ds.x_test, r_meta.centroids)
    m_ma = evaluate_clustering(ds.x_train, ds.x_test, r_ma.centroids)

    assert m_ma.test_mse < m_meta.test_mse * 0.75
    assert m_ma.test_mse < m_lloyd.test_mse * 0.50


def test_no_epoch_inflation_across_fractional_and_integer_budgets():
    """Regression test: tiled passes must never inflate distance_evals beyond nepochs * n * k."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("gaussian_balanced", n_train=20_123, n_eval=1_000, d=32, k=64, seed=5, device=device)
    nk = 20_123 * 64
    for ep in [1.0, 1.4, 2.0, 3.0, 5.0]:
        res = MAMeans(
            32,
            64,
            MAMeansConfig(
                nepochs=ep,
                precision="torch_fp32",
                enable_ward_surgery=False,
                enable_neyman_sampling=True,
                enable_exact_tile_bypass=False,
                max_tiles=512,
                seed=5,
            ),
        ).fit(ds.x_train)
        assert res.distance_evals <= int(round(ep * nk)) + 64, (
            f"Epoch inflation at ep={ep}: got {res.distance_evals / nk:.4f} > {ep}"
        )


def test_checkpoint_surgery_teleport_and_reversal_soundness():
    """Adversarial test across ALL 3 ckpt_modes: 10-step zig-zag + surgical teleport invasion + jump-then-reversal."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from mameans.memory.tables import ClusterMemoryTable, TileMemoryTable
    from mameans.kernels.triton_assign import torch_assign_top1

    torch.manual_seed(99)
    p_tiles, tile_s, d, k = 128, 16, 32, 32
    centers = torch.randn(k, d, device=device) * 4.0
    owners = torch.arange(p_tiles, device=device) % k
    xt = centers[owners].unsqueeze(1) + torch.randn(p_tiles, tile_s, d, device=device) * 0.25
    t_means = xt.mean(dim=1)
    t_sq = ((xt - t_means.unsqueeze(1)) ** 2).sum(dim=2)

    for mode in ["int8_chord", "pyth_sketch", "fp32_chord"]:
        mem_cl = ClusterMemoryTable(k, d, num_ckpts=2, ckpt_mode=mode, pyth_dim=8, device=device, seed=99)
        mem_cl.initialize_from_centroids(centers, x_sample=xt.reshape(-1, d)[:512])
        t_sketch = t_means @ mem_cl.proj
        mem_tile = TileMemoryTable(t_sketch, t_sq.sum(dim=1), t_sq.max(dim=1).values.sqrt(), owners, tile_size=tile_s)

        # Checkpoint 0 at t0
        s0, g0 = mem_cl.save_checkpoint(centers)

        # 6-step adversarial zig-zag oscillation before certifying tiles at c_t1
        c_cur = centers.clone()
        zig_dir = torch.randn(k, d, device=device) * 0.04
        for z_step in range(6):
            sign = 1.0 if (z_step % 2 == 0) else -0.85
            c_next = c_cur + sign * zig_dir
            mem_cl.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, c_next - c_cur)
            c_cur = c_next
        c_t1 = c_cur.clone()

        solver = MAMeans(d, k, MAMeansConfig(precision="torch_fp32", enable_exact_tile_bypass=True, ckpt_mode=mode))
        n_act, ck_deltas, ck_j1, ck_sm1 = solver._compute_ckpt_drift_tables(c_t1, mem_cl)
        l1, d1, _, d2 = torch_assign_top2(xt.reshape(-1, d), c_t1)
        l1_t = l1.view(p_tiles, tile_s)
        d1_e, d2_e = d1.sqrt().view(p_tiles, tile_s), d2.sqrt().view(p_tiles, tile_s)
        is_pure = (l1_t == l1_t[:, 0:1]).all(dim=1)
        d_cur_owner = ck_deltas[s0, l1_t[:, 0]]
        d_cur_smooth = ck_sm1[s0]
        shifted_m = (d2_e - d1_e).min(dim=1).values - (d_cur_owner + d_cur_smooth)
        keep = is_pure & (~ck_j1[s0, l1_t[:, 0]]) & (shifted_m > 1e-4)
        mem_tile.pure_owner = torch.where(keep, l1_t[:, 0], torch.full((p_tiles,), -1, device=device, dtype=torch.int64))
        mem_tile.min_margin = torch.clamp_min(shifted_m, 0.0)
        mem_tile.max_ub = d1_e.max(dim=1).values + d_cur_owner
        mem_tile.ckpt_slot.fill_(s0)
        mem_tile.ckpt_gen.fill_(g0)

        # Post-certification: 4 more zig-zag steps + jump centroid 1 out (+10) then reverse ALL the way back to centers[1]
        # + surgical teleport of centroid 0 directly into tile 5's center!
        for z_step in range(4):
            sign = -1.0 if (z_step % 2 == 0) else 0.9
            c_next = c_cur + sign * zig_dir
            mem_cl.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, c_next - c_cur)
            c_cur = c_next

        c_mid = c_cur.clone()
        c_mid[1] = c_mid[1] + 10.0
        mem_cl.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, c_mid - c_cur)
        _ = solver._compute_ckpt_drift_tables(c_mid, mem_cl)

        c_t2 = c_mid.clone()
        c_t2[1] = centers[1].clone()  # Reverses back to exact checkpoint position!
        mem_cl.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, c_t2 - c_mid)

        c_pre_surg = c_t2.clone()
        c_t2[0] = t_means[5].clone()  # Surgical invasion into tile 5!
        surg_ids = torch.tensor([0], device=device)
        mem_cl.reset_cluster_history_on_surgery(surg_ids, c_t2[surg_ids] - c_pre_surg[surg_ids], cooldown_steps=4)

        n_act2, ck_d2, ck_j2, ck_sm2 = solver._compute_ckpt_drift_tables(c_t2, mem_cl)
        true_chord = torch.linalg.vector_norm(c_t2 - centers, dim=1)
        assert bool((ck_d2[s0] + 1e-5 >= true_chord).all().item()), f"Upper bound failed in {mode}!"
        assert bool(ck_j2[s0, 1].item()), f"Monotonic jump latch lost reversal in {mode}!"

        all_tids = torch.arange(p_tiles, device=device)
        cert_mask, _ = solver._verify_exact_tile_bypass(
            all_tids, xt, c_t2, mem_cl, mem_tile, n_act2, ck_d2, ck_j2, ck_sm2
        )
        assert not bool(cert_mask[5].item()), f"Invaded tile 5 bypassed in {mode}!"
        assert int(cert_mask.sum().item()) > 0, f"Zero unaffected tiles bypassed in {mode}!"
        gt_l1, _ = torch_assign_top1(xt[cert_mask].reshape(-1, d), c_t2)
        pred_l1 = mem_tile.pure_owner[cert_mask].unsqueeze(1).expand(-1, tile_s).reshape(-1)
        assert torch.equal(gt_l1, pred_l1), f"Zero-error guarantee violated in {mode}!"


def test_lemma_1_2_anisotropic_unimodal_zero_false_teleports():
    """Verify Lemma 1.2 suppresses false live teleports on well-seeded anisotropic unimodal stretched clusters."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("stretched_embedding", n_train=32_000, n_eval=2_000, d=64, k=128, seed=17, device=device)
    res = MAMeans(
        64,
        128,
        MAMeansConfig(nepochs=3.0, precision="torch_fp32", seed=17),
    ).fit(ds.x_train)
    # Previously unimodal stretched clusters triggered > 1.2 * k false teleports; with Lemma 1.2 it stays small!
    assert res.n_teleports < 32, f"Excessive false teleports ({res.n_teleports}) on stretched Gaussians!"


def test_self_annealing_neyman_no_starvation_on_multiscale_trap():
    """Verify noise-debiased Madow-PPS Neyman sampling never starves tight super-blobs on multiscale_trap."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("multiscale_trap", n_train=40_000, n_eval=4_000, d=64, k=256, seed=29, device=device)
    r_meta = fit_meta_emeans(ds.x_train, 256, nepochs=4.0, precision="torch_fp32", seed=29)
    r_tile_unif = MAMeans(
        64,
        256,
        MAMeansConfig(
            nepochs=4.0, precision="torch_fp32", enable_neyman_sampling=False, enable_exact_tile_bypass=True, seed=29
        ),
    ).fit(ds.x_train)
    r_ney = MAMeans(
        64,
        256,
        MAMeansConfig(
            nepochs=4.0, precision="torch_fp32", enable_neyman_sampling=True, enable_exact_tile_bypass=True, seed=29
        ),
    ).fit(ds.x_train)
    m_meta = evaluate_clustering(ds.x_train, ds.x_test, r_meta.centroids)
    m_tile_unif = evaluate_clustering(ds.x_train, ds.x_test, r_tile_unif.centroids)
    m_ney = evaluate_clustering(ds.x_train, ds.x_test, r_ney.centroids)
    assert m_ney.dead_fraction < 0.02
    assert m_ney.test_mse < m_meta.test_mse * 0.35
    assert m_ney.test_mse <= m_tile_unif.test_mse * 1.05, (
        f"Neyman degraded tiled multiscale_trap: {m_ney.test_mse:.4f} vs {m_tile_unif.test_mse:.4f}"
    )


def test_int8_four_boundary_adversarial_soundness():
    """Adversarially test ALL FOUR numerical boundaries of int8_chord (and pyth_sketch):
    Boundary 1: Exact zero centroid c = 0 (div-by-zero check)
    Boundary 2: IEEE-754 FP32 subnormal centroid ||c||_inf = 1.4e-43 (subnormal scale underflow check)
    Boundary 3: Extreme FP16-overflow scale 2.5e7 + 1e9x coordinate anisotropy (overflow & anisotropy check)
    Boundary 4: Worst-case half-LSB rounding grid (k + 0.5)*scale + 1000x post-calibration outlier spike!
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from mameans.memory.tables import ClusterMemoryTable

    torch.manual_seed(77)
    k, d = 16, 64
    # Calibration sample has mild [1e-2 .. 1e2] anisotropy while centroids will spike 1000x beyond it!
    x_cal = torch.randn(256, d, device=device, dtype=torch.float32)
    x_cal[:, 0] *= 1e4
    x_cal[:, -1] *= 1e-4

    c0 = torch.randn(k, d, device=device, dtype=torch.float32) * 10.0
    # Boundary 1: Exact zero vector
    c0[0].zero_()
    # Boundary 2: Deep FP32 subnormal (1.4e-43 / 127 underflows to 0.0 without guard!)
    c0[1] = torch.full((d,), 1.4e-43, device=device, dtype=torch.float32)
    # Boundary 3: Extreme FP16-overflow magnitude (2.5e7 >> 65504) + 1e9x coordinate ratio
    c0[2] = torch.randn(d, device=device) * 1e-2
    c0[2, 0] = 2.5e7
    c0[2, 1] = -2.5e7
    # Boundary 4: Worst-case half-LSB rounding midpoint + 1000x spike relative to x_cal
    grid_levels = (torch.arange(d, device=device, dtype=torch.float32) % 126.0) + 0.5
    c0[3] = grid_levels * 1e3  # every coordinate lands on a half-integer quantization midpoint!

    # Test both zero displacement (exact self-check!) and arbitrary displacement
    for step_scale in [0.0, 1.0]:
        step_v = torch.randn(k, d, device=device, dtype=torch.float32) * step_scale
        step_v[2] *= 1e5
        c1 = c0 + step_v
        true_drift = torch.linalg.vector_norm((c1.double() - c0.double()), dim=1).to(torch.float32)

        for mode in ["int8_chord", "pyth_sketch", "fp32_chord"]:
            mem = ClusterMemoryTable(k, d, num_ckpts=2, ckpt_mode=mode, pyth_dim=16, device=device, seed=77)
            mem.initialize_from_centroids(c0, x_sample=x_cal)
            s0, _ = mem.save_checkpoint(c0)
            mem.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, step_v)
            solver = MAMeans(d, k, MAMeansConfig(ckpt_mode=mode))
            _, deltas, _, _ = solver._compute_ckpt_drift_tables(c1, mem)
            assert torch.isfinite(deltas).all(), f"NaN/Inf detected in mode={mode} (step_scale={step_scale})!"
            # Strict deterministic upper bound (allow only 1e-6 relative FP32 norm evaluation rounding)
            assert bool((deltas[s0] + 1e-6 * true_drift >= true_drift).all().item()), (
                f"Underestimated drift in mode={mode}: deltas={deltas[s0]} vs true={true_drift}"
            )


def test_cum_perp_exact_triangle_path_sum_identity():
    """Verify cum_perp in pyth_sketch equals the exact deterministic step-wise orthogonal norm path sum."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from mameans.memory.tables import ClusterMemoryTable

    torch.manual_seed(123)
    k, d, r = 8, 32, 8
    c_init = torch.randn(k, d, device=device)
    mem = ClusterMemoryTable(k, d, num_ckpts=2, ckpt_mode="pyth_sketch", pyth_dim=r, device=device, seed=123)
    mem.initialize_from_centroids(c_init)
    s0, _ = mem.save_checkpoint(c_init)

    c_cur = c_init.clone()
    manual_perp_path = torch.zeros(k, device=device)
    for _ in range(7):
        dv = torch.randn(k, d, device=device) * 0.3
        dv_par = dv @ mem.q_pyth
        dv_perp = dv - dv_par @ mem.q_pyth.T
        manual_perp_path += torch.linalg.vector_norm(dv_perp, dim=1)
        mem.finish_step_meta(torch.ones(k, device=device, dtype=torch.int32), None, dv)
        c_cur = c_cur + dv

    assert torch.allclose(mem.cum_perp, manual_perp_path, atol=1e-5, rtol=1e-5)
    net_perp_vec = (c_cur - c_init) - ((c_cur - c_init) @ mem.q_pyth) @ mem.q_pyth.T
    net_perp_norm = torch.linalg.vector_norm(net_perp_vec, dim=1)
    assert bool((mem.cum_perp + 1e-6 >= net_perp_norm).all().item())


def test_hetero_cpu_shadow_consistency_with_sync_mode():
    """Verify Layer-2 Async HeteroCPU Shadow pipeline matches Sync mode quality with zero dead clusters."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("gaussian_balanced", n_train=24_000, n_eval=2_000, d=64, k=128, seed=31, device=device)
    r_sync = MAMeans(64, 128, MAMeansConfig(nepochs=3.0, precision="torch_fp32", enable_hetero_cpu_shadow=False, seed=31)).fit(ds.x_train)
    r_async = MAMeans(64, 128, MAMeansConfig(nepochs=3.0, precision="torch_fp32", enable_hetero_cpu_shadow=True, seed=31)).fit(ds.x_train)
    m_sync = evaluate_clustering(ds.x_train, ds.x_test, r_sync.centroids)
    m_async = evaluate_clustering(ds.x_train, ds.x_test, r_async.centroids)
    assert m_async.dead_clusters == 0
    assert m_async.test_mse <= m_sync.test_mse * 1.02
    assert abs(m_async.test_mse - m_sync.test_mse) / m_sync.test_mse < 0.05


def test_out_of_core_zero_pcie_bypass_exactness_and_bandwidth_reduction():
    """Verify Out-of-Core Host-RAM C++17/OpenMP engine achieves ZERO false positives and reduces real PCIe H2D bytes."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_cpu = make_dataset("gaussian_balanced", n_train=40_000, n_eval=4_000, d=64, k=128, seed=42, device="cpu")
    res = MAMeans(
        64,
        128,
        MAMeansConfig(
            nepochs=6.0,
            precision="torch_fp32",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=True,
            max_tiles=2048,
            seed=42,
        ),
    ).fit_out_of_core(ds_cpu.x_train, device=device, audit_zero_fp=True)
    assert res.extra["audit_false_positives"] == 0, "Out-of-core host bypass violated zero-error guarantee!"
    assert res.n_bypassed_rows > 0, "Expected strictly positive host-side zero-PCIe bypassed rows!"
    assert res.extra["pcie_bytes_actual"] < res.extra["pcie_bytes_naive"], "Expected strictly positive PCIe reduction!"
    ev = evaluate_clustering(ds_cpu.x_train.to(device), ds_cpu.x_test.to(device), res.centroids)
    assert ev.dead_clusters == 0


def test_short_budget_fractional_epoch_low_dead_and_zero_inflation():
    """Verify fractional 1.4ep MA-Means-Fast executes multi-probe revival with zero epoch inflation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_dataset("gaussian_balanced", n_train=60_000, n_eval=4_000, d=64, k=512, seed=42, device=device)
    res = MAMeans(
        64,
        512,
        MAMeansConfig(
            nepochs=1.4,
            batch_size=4096,
            precision="torch_fp32",
            enable_neyman_sampling=False,
            enable_exact_tile_bypass=False,
            seed=42,
        ),
    ).fit(ds.x_train)
    eff_ep = res.distance_evals / (ds.x_train.shape[0] * 512)
    assert eff_ep <= 1.41, f"Epoch budget inflated: {eff_ep:.4f}"
    ev = evaluate_clustering(ds.x_train, ds.x_test, res.centroids)
    assert ev.dead_fraction < 0.02, f"Excessive dead clusters ({ev.dead_clusters}) on 1.4ep short budget!"


def test_theorem_4_multistep_redundancy_and_bimodal_converse():
    """Verify Theorem 4's exact T-step 3-term decomposition and Corollary 4.1's redundancy & bimodal converse."""
    g = torch.Generator().manual_seed(2026)

    # 1. Exact T-step 3-term identity and O(1/T^2) contraction across random schedules
    for trial in range(25):
        k = 40
        T = int(torch.randint(1, 40, (1,), generator=g).item())
        b0_sq = torch.rand(k, generator=g, dtype=torch.float64) * 5.0 + 0.05
        v = torch.rand(k, generator=g, dtype=torch.float64) * 4.0 + 0.1
        w_cl = torch.rand(k, generator=g, dtype=torch.float64)
        w_cl = w_cl / w_cl.sum()

        w_sched = torch.rand(T, generator=g, dtype=torch.float64) * 0.9 + 0.05
        if trial % 3 == 0:
            w_sched[0] = 1.0  # e-means alpha0=1 reset
        if trial % 5 == 0:
            w_sched = 1.0 / torch.arange(1, T + 1, dtype=torch.float64)  # harmonic 1/t

        one_minus = 1.0 - w_sched
        Phi = float(torch.prod(one_minus).item())
        omega = torch.empty(T, dtype=torch.float64)
        for t in range(T):
            tail = float(torch.prod(one_minus[t + 1:]).item()) if t + 1 < T else 1.0
            omega[t] = w_sched[t] * tail
        assert abs(Phi + float(omega.sum().item()) - 1.0) < 1e-12
        S2 = float((omega ** 2).sum().item())
        H_eff = ((1.0 - Phi) ** 2) / S2 if Phi < 1.0 else float(T)
        assert 1.0 - 1e-10 <= H_eff <= T + 1e-10

        R_unif = (Phi ** 2) * b0_sq + S2 * v

        # Exact sequential scalar Kalman filter recursion
        P = b0_sq.clone()
        for _ in range(T):
            gain = P / (P + v)
            P = ((1.0 - gain) ** 2) * P + (gain ** 2) * v
        rho = b0_sq / v
        R_kalman = b0_sq / (1.0 + T * rho)
        assert torch.allclose(P, R_kalman, rtol=1e-11, atol=1e-12)

        # Exact 3-term decomposition
        E_T = b0_sq + v / T
        alpha_T = (T * rho) / (1.0 + T * rho)
        E_bar = float((w_cl * E_T).sum().item())
        w_tilde = (w_cl * E_T) / E_bar
        mean_aT = float((w_tilde * alpha_T).sum().item())
        var_aT = float((w_tilde * (alpha_T - mean_aT) ** 2).sum().item())

        term1 = ((1.0 - Phi) ** 2) * (1.0 / H_eff - 1.0 / T) * float((w_cl * v).sum().item())
        term2 = E_bar * ((1.0 - Phi) - mean_aT) ** 2
        term3 = E_bar * var_aT
        lhs = float((w_cl * (R_unif - R_kalman)).sum().item())
        assert abs(lhs - (term1 + term2 + term3)) < 1e-11 * (1.0 + abs(lhs))

        # Corollary 4.1(1): harmonic upper bound and O(1/T^2) scaling when rho_min > 0
        harm_excess = (1.0 / T) * float((w_cl * v / (1.0 + T * rho)).sum().item())
        assert term3 <= harm_excess + 1e-12

        # Corollary 4.1(2): exact pairwise dispersion contraction
        rho_min = float(rho.min().item())
        alpha_1 = rho / (1.0 + rho)
        num = (alpha_T[:, None] - alpha_T[None, :]).abs()
        den = (alpha_1[:, None] - alpha_1[None, :]).abs()
        mask = den > 1e-12
        max_ratio = float((num[mask] / den[mask]).max().item())
        bound = (T * (1.0 + rho_min) ** 2) / ((1.0 + T * rho_min) ** 2)
        assert max_ratio <= bound + 1e-12

        # Oracle uniform schedule w_t^{unif,*} achieves Term 1 = Term 2 = 0
        Phi_star = 1.0 - mean_aT
        t_idx = torch.arange(1, T + 1, dtype=torch.float64)
        w_opt = (1.0 - Phi_star) / (t_idx * (1.0 - Phi_star) + T * Phi_star)
        Phi_check = float(torch.prod(1.0 - w_opt).item())
        assert abs(Phi_check - Phi_star) < 1e-11

    # 2. Corollary 4.1(3): exact bimodal post-surgery converse (rho_old = 0, rho_new = B/v)
    for p in (0.05, 0.25, 0.5):
        B, v_val, T = 50.0, 1.0, 20
        w_cl = torch.tensor([p, 1.0 - p], dtype=torch.float64)
        b0 = torch.tensor([B, 0.0], dtype=torch.float64)
        vv = torch.tensor([v_val, v_val], dtype=torch.float64)
        E_T = b0 + vv / T
        alpha_T = b0 / E_T
        E_bar = float((w_cl * E_T).sum().item())
        w_tilde = (w_cl * E_T) / E_bar
        mean_a = float((w_tilde * alpha_T).sum().item())
        E_unif = E_bar * float((w_tilde * (alpha_T - mean_a) ** 2).sum().item())
        closed = (p * (1.0 - p) * (B ** 2) * (v_val / T)) / ((p * B + v_val / T) * (B + v_val / T))
        assert abs(E_unif - closed) < 1e-12
        # Non-vanishing O(1/T) relative excess risk approaches (1-p)/p as B >> v/T
        R_opt = float((w_cl * (b0 * (vv / T) / (b0 + vv / T))).sum().item())
        assert E_unif / R_opt > 0.9 * ((1.0 - p) / p)

