from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kalman_innov_sketch_kernel(
    batch_sums_ptr,
    centroids_ptr,
    batch_counts_ptr,
    proj_ptr,
    out_innov_sk_ptr,
    out_innov_norm_ptr,
    K,
    D,
    R,
    stride_sk,
    stride_sd,
    stride_ck,
    stride_cd,
    stride_pd,
    stride_pr,
    stride_ok,
    stride_or,
    stride_cnt,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused (K, D) -> (K, R) isometric innovation sketch + ||innov||_2 kernel.

    Computes innov = where(cnt > 0, batch_sums / cnt - centroids, 0) in registers,
    projects onto `proj` (D, R), and accumulates ||innov||_2 without materializing
    any (K, D) intermediate tensor in HBM.
    """
    pid = tl.program_id(0)
    offs_k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R

    cnt = tl.load(batch_counts_ptr + offs_k * stride_cnt, mask=mask_k, other=0.0)
    touched = cnt > 0.0
    inv_cnt = tl.where(touched, 1.0 / tl.maximum(cnt, 1.0), 0.0)

    sk_acc = tl.zeros([BLOCK_K, BLOCK_R], dtype=tl.float32)
    norm_sq = tl.zeros([BLOCK_K], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s_tile = tl.load(
            batch_sums_ptr + offs_k[:, None] * stride_sk + offs_d[None, :] * stride_sd,
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        c_tile = tl.load(
            centroids_ptr + offs_k[:, None] * stride_ck + offs_d[None, :] * stride_cd,
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        innov = tl.where(touched[:, None] & mask_d[None, :], s_tile * inv_cnt[:, None] - c_tile, 0.0)
        norm_sq += tl.sum(innov * innov, axis=1)

        p_tile = tl.load(
            proj_ptr + offs_d[:, None] * stride_pd + offs_r[None, :] * stride_pr,
            mask=mask_d[:, None] & mask_r[None, :],
            other=0.0,
        )
        sk_acc += tl.dot(innov, p_tile, input_precision="ieee")

    tl.store(
        out_innov_sk_ptr + offs_k[:, None] * stride_ok + offs_r[None, :] * stride_or,
        sk_acc,
        mask=mask_k[:, None] & mask_r[None, :],
    )
    tl.store(out_innov_norm_ptr + offs_k, tl.sqrt(tl.maximum(norm_sq, 0.0)), mask=mask_k)


@triton.jit
def _fused_kalman_stats_kernel(
    batch_counts_ptr,
    raw_counts_ptr,
    batch_sse_ptr,
    ema_sse_ptr,
    ema_raw_n_ptr,
    innov_sk_ptr,
    last_innov_sk_ptr,
    cum_step_sk_ptr,
    obs_count_ptr,
    cross_ip_ring_ptr,
    base_alpha_ptr,
    slot_ptr,
    h_denom_ptr,
    out_snr_emp_ptr,
    K,
    R,
    stride_ring_h,
    stride_isk_k,
    stride_isk_r,
    stride_msk_k,
    stride_msk_r,
    stride_cnt,
    stride_raw,
    stride_sse,
    HORIZON: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused (K,) anchor-aligned Kalman innovation statistics update.

    Replaces ~18 small PyTorch elementwise/ring-buffer kernels with a single launch.
    """
    pid = tl.program_id(0)
    offs_k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R

    base_alpha = tl.load(base_alpha_ptr)
    one_minus_ba = 1.0 - base_alpha
    slot = tl.load(slot_ptr)
    h_denom = tl.load(h_denom_ptr)

    cnt = tl.load(batch_counts_ptr + offs_k * stride_cnt, mask=mask_k, other=0.0)
    raw_c = tl.load(raw_counts_ptr + offs_k * stride_raw, mask=mask_k, other=0).to(tl.float32)
    sse_b = tl.load(batch_sse_ptr + offs_k * stride_sse, mask=mask_k, other=0.0)
    touched = cnt > 0.0

    ema_sse = tl.load(ema_sse_ptr + offs_k, mask=mask_k, other=0.0) * one_minus_ba + sse_b * base_alpha
    ema_raw_n = tl.load(ema_raw_n_ptr + offs_k, mask=mask_k, other=1.0) * one_minus_ba + raw_c * base_alpha
    tl.store(ema_sse_ptr + offs_k, ema_sse, mask=mask_k)
    tl.store(ema_raw_n_ptr + offs_k, ema_raw_n, mask=mask_k)

    # Anchor-aligned inner product: <(r_t + cum_step_sketch), last_innov_sketch>
    isk = tl.load(
        innov_sk_ptr + offs_k[:, None] * stride_isk_k + offs_r[None, :] * stride_isk_r,
        mask=mask_k[:, None] & mask_r[None, :],
        other=0.0,
    )
    lsk = tl.load(
        last_innov_sk_ptr + offs_k[:, None] * stride_msk_k + offs_r[None, :] * stride_msk_r,
        mask=mask_k[:, None] & mask_r[None, :],
        other=0.0,
    )
    csk = tl.load(
        cum_step_sk_ptr + offs_k[:, None] * stride_msk_k + offs_r[None, :] * stride_msk_r,
        mask=mask_k[:, None] & mask_r[None, :],
        other=0.0,
    )
    cross_ip = tl.sum((isk + csk) * lsk, axis=1)

    obs_c = tl.load(obs_count_ptr + offs_k, mask=mask_k, other=0)
    has_prev = touched & (obs_c >= 1)

    # Compute previous ring sum & mean, then update slot and compute updated b_sq
    ring_sum = tl.zeros([BLOCK_K], dtype=tl.float32)
    old_slot_val = tl.zeros([BLOCK_K], dtype=tl.float32)
    for h in tl.static_range(0, HORIZON):
        rv = tl.load(cross_ip_ring_ptr + h * stride_ring_h + offs_k, mask=mask_k, other=0.0)
        ring_sum += rv
        old_slot_val = tl.where(h == slot, rv, old_slot_val)

    prev_ring_mean = ring_sum / float(HORIZON)
    new_slot_val = tl.where(has_prev, cross_ip, prev_ring_mean)
    tl.store(cross_ip_ring_ptr + slot * stride_ring_h + offs_k, new_slot_val, mask=mask_k)

    new_ring_sum = ring_sum - old_slot_val + new_slot_val
    b_sq = tl.maximum(new_ring_sum / h_denom, 0.0)

    # Update last_innov_sketch, cum_step_sketch, obs_count in place
    new_lsk = tl.where(touched[:, None], isk, lsk)
    new_csk = tl.where(touched[:, None], 0.0, csk)
    tl.store(
        last_innov_sk_ptr + offs_k[:, None] * stride_msk_k + offs_r[None, :] * stride_msk_r,
        new_lsk,
        mask=mask_k[:, None] & mask_r[None, :],
    )
    tl.store(
        cum_step_sk_ptr + offs_k[:, None] * stride_msk_k + offs_r[None, :] * stride_msk_r,
        new_csk,
        mask=mask_k[:, None] & mask_r[None, :],
    )
    tl.store(obs_count_ptr + offs_k, obs_c + touched.to(tl.int32), mask=mask_k)

    safe_n = tl.maximum(ema_raw_n, 1.0)
    sigma_sq = ema_sse / safe_n
    nu_sq = tl.maximum(sigma_sq / safe_n, 1e-8)
    snr_emp = b_sq / nu_sq
    tl.store(out_snr_emp_ptr + offs_k, snr_emp, mask=mask_k)


@triton.jit
def _fused_kalman_ema_apply_kernel(
    centroids_ptr,
    batch_sums_ptr,
    velocity_ptr,
    vel_sk_ptr,
    usage_ptr,
    batch_counts_ptr,
    raw_counts_ptr,
    ema_raw_n_ptr,
    obs_count_ptr,
    snr_emp_ptr,
    med_snr_ptr,
    cooldown_ptr,
    innov_sk_ptr,
    cum_step_sk_ptr,
    innov_norm_ptr,
    last_step_disp_ptr,
    hits_ring_ptr,
    base_alpha_ptr,
    hit_slot_ptr,
    vel_beta_ptr,
    alpha0,
    eff_pw,
    sqrt_d,
    gain_lo,
    K,
    D,
    R,
    stride_ck,
    stride_cd,
    stride_sk,
    stride_sd,
    stride_vk,
    stride_vd,
    stride_isk_k,
    stride_isk_r,
    stride_msk_k,
    stride_msk_r,
    stride_hits_h,
    stride_cnt,
    stride_raw,
    HORIZON: tl.constexpr,
    ENABLE_KALMAN: tl.constexpr,
    ENABLE_VEL: tl.constexpr,
    DIRECT_GAIN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused per-cluster Kalman gain + GPU-Resident Directional Velocity M_vel + Usage/Centroid EMA kernel.

    One Triton program per cluster k (grid=(K,)): computes w_k, evaluates exact full-D directional
    alignment z_k = sqrt(D) * cos(delta_k, v_k) in registers, applies adaptive-restart directional
    momentum, and updates centroids[k, :], velocity[k, :], usage[k], and sketches in place with
    ZERO intermediate (K, D) writes!
    """
    k_id = tl.program_id(0)
    if k_id >= K:
        return

    base_alpha = tl.load(base_alpha_ptr)
    one_minus_ba = 1.0 - base_alpha
    hit_slot = tl.load(hit_slot_ptr)

    cnt = tl.load(batch_counts_ptr + k_id * stride_cnt)
    raw_c = tl.load(raw_counts_ptr + k_id * stride_raw)
    u_old = tl.load(usage_ptr + k_id)
    cd = tl.load(cooldown_ptr + k_id)
    touched = cnt > 0.0

    if not ENABLE_KALMAN:
        denom_p = one_minus_ba * u_old + base_alpha * cnt
        w_k = tl.where(touched, (base_alpha * cnt) / tl.maximum(denom_p, 1e-12), 0.0)
    else:
        obs_c = tl.load(obs_count_ptr + k_id).to(tl.float32)
        h_eff = tl.minimum(tl.maximum(obs_c - 1.0, 0.0), float(HORIZON))
        ema_n = tl.load(ema_raw_n_ptr + k_id)
        snr_emp = tl.load(snr_emp_ptr + k_id)
        med_snr = tl.maximum(tl.load(med_snr_ptr), 0.10)

        snr_prior = (base_alpha * ema_n) / tl.maximum(one_minus_ba * u_old, 1e-8)
        ratio = tl.minimum(tl.maximum(snr_emp / med_snr, 0.55), 3.0)
        snr_rel = snr_prior * ratio
        snr_post = (eff_pw * snr_prior + h_eff * snr_rel) / (eff_pw + h_eff)

        odds = snr_post * (u_old / tl.maximum(ema_n, 1e-4))
        alpha_k = odds / (1.0 + odds)
        a_lo = tl.maximum(gain_lo * base_alpha, 1e-4)
        a_hi = tl.minimum(1.75 * base_alpha, 1.0)
        alpha_k = tl.minimum(tl.maximum(alpha_k, a_lo), a_hi)

        cd_floor = tl.minimum(tl.maximum(base_alpha, 0.45 * alpha0), 1.0)
        alpha_k = tl.where(cd > 0, tl.maximum(alpha_k, cd_floor), alpha_k)

        if DIRECT_GAIN:
            # Theorem 2.2 posterior: c <- (1 - alpha*) c + alpha* mean_b, i.e. w_k = alpha*.
            # The EMA mass renormalisation below would instead collapse w_k to 1 whenever
            # base_alpha == 1 (the fitted alpha0 for every R1 cell), disabling the gain.
            w_k = tl.where(touched, alpha_k, 0.0)
        else:
            denom = (1.0 - alpha_k) * u_old + alpha_k * cnt
            w_k = tl.where(touched, (alpha_k * cnt) / tl.maximum(denom, 1e-12), 0.0)

    # Do NOT write in-place to usage_ptr / cooldown_ptr before all warps have loaded u_old / cd!
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = (offs_r < R) & touched
    isk = tl.load(innov_sk_ptr + k_id * stride_isk_k + offs_r * stride_isk_r, mask=mask_r, other=0.0)
    csk = tl.load(cum_step_sk_ptr + k_id * stride_msk_k + offs_r * stride_msk_r, mask=mask_r, other=0.0)

    inv_cnt = tl.where(touched, 1.0 / tl.maximum(cnt, 1.0), 0.0)

    if ENABLE_VEL:
        vel_beta = tl.load(vel_beta_ptr)
        vsk = tl.load(vel_sk_ptr + k_id * stride_msk_k + offs_r * stride_msk_r, mask=mask_r, other=0.0)

        # Pass 1: exact full-D alignment z_k = sqrt(D) * <delta, v> / (||delta|| ||v||) in registers
        dot_dv = 0.0
        dn_sq = 0.0
        vn_sq = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            mask_d = (offs_d < D) & touched
            c_v = tl.load(centroids_ptr + k_id * stride_ck + offs_d * stride_cd, mask=mask_d, other=0.0)
            s_v = tl.load(batch_sums_ptr + k_id * stride_sk + offs_d * stride_sd, mask=mask_d, other=0.0)
            v_v = tl.load(velocity_ptr + k_id * stride_vk + offs_d * stride_vd, mask=mask_d, other=0.0)
            delta = w_k * (s_v * inv_cnt - c_v)
            dot_dv += tl.sum(delta * v_v, axis=0)
            dn_sq += tl.sum(delta * delta, axis=0)
            vn_sq += tl.sum(v_v * v_v, axis=0)

        denom_dv = tl.sqrt(tl.maximum(dn_sq, 1e-12)) * tl.sqrt(tl.maximum(vn_sq, 1e-12))
        z_sc = sqrt_d * (dot_dv / denom_dv)
        gate = tl.minimum(tl.maximum((z_sc - 0.8) / 2.2, 0.0), 1.0)
        beta_k = vel_beta * gate
        v_reset = z_sc < 0.0

        # Pass 2: L1-resident in-place centroid + velocity update
        step_sq = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            mask_d = (offs_d < D) & touched
            c_v = tl.load(centroids_ptr + k_id * stride_ck + offs_d * stride_cd, mask=mask_d, other=0.0)
            s_v = tl.load(batch_sums_ptr + k_id * stride_sk + offs_d * stride_sd, mask=mask_d, other=0.0)
            v_v = tl.load(velocity_ptr + k_id * stride_vk + offs_d * stride_vd, mask=mask_d, other=0.0)
            delta = w_k * (s_v * inv_cnt - c_v)
            step_v = delta + beta_k * v_v
            step_sq += tl.sum(step_v * step_v, axis=0)
            v_next = tl.where(v_reset, delta, 0.5 * v_v + 0.5 * delta)
            tl.store(centroids_ptr + k_id * stride_ck + offs_d * stride_cd, c_v + step_v, mask=mask_d)
            tl.store(velocity_ptr + k_id * stride_vk + offs_d * stride_vd, v_next, mask=mask_d)

        disp_val = tl.where(touched, tl.sqrt(tl.maximum(step_sq, 0.0)), 0.0)
        dsk = w_k * isk
        csk_new = csk + dsk + beta_k * vsk
        vsk_new = tl.where(v_reset, dsk, 0.5 * vsk + 0.5 * dsk)
    else:
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            mask_d = (offs_d < D) & touched
            c_v = tl.load(centroids_ptr + k_id * stride_ck + offs_d * stride_cd, mask=mask_d, other=0.0)
            s_v = tl.load(batch_sums_ptr + k_id * stride_sk + offs_d * stride_sd, mask=mask_d, other=0.0)
            c_new = c_v + w_k * (s_v * inv_cnt - c_v)
            tl.store(centroids_ptr + k_id * stride_ck + offs_d * stride_cd, c_new, mask=mask_d)
        inorm = tl.load(innov_norm_ptr + k_id)
        disp_val = w_k * inorm
        csk_new = csk + w_k * isk

    decayed_u = u_old * one_minus_ba
    u_new = tl.where(touched, decayed_u + base_alpha * cnt, decayed_u)

    # Barrier guarantees every warp finished reading u_old / cd / csk / vsk before in-place scalar/sketch writes
    tl.debug_barrier()
    tl.store(cum_step_sk_ptr + k_id * stride_msk_k + offs_r * stride_msk_r, csk_new, mask=mask_r)
    if ENABLE_VEL:
        tl.store(vel_sk_ptr + k_id * stride_msk_k + offs_r * stride_msk_r, vsk_new, mask=mask_r)
    tl.store(usage_ptr + k_id, u_new)
    tl.store(hits_ring_ptr + hit_slot * stride_hits_h + k_id, raw_c)
    tl.store(cooldown_ptr + k_id, tl.maximum(cd - 1, 0))
    tl.store(last_step_disp_ptr + k_id, disp_val)


@torch.no_grad()
def triton_fused_kalman_ema_step(
    mem_cluster,
    centroids: torch.Tensor,
    usage: torch.Tensor,
    batch_counts: torch.Tensor,
    raw_counts: torch.Tensor,
    batch_sums: torch.Tensor,
    batch_sse: torch.Tensor,
    base_alpha_t: torch.Tensor,
    slot_1d: torch.Tensor,
    hit_slot_1d: torch.Tensor,
    h_denom_t: torch.Tensor,
    alpha0: float,
    enable_kalman: bool,
    prior_weight: float,
    innov_sk_buf: torch.Tensor,
    innov_norm_buf: torch.Tensor,
    snr_emp_buf: torch.Tensor,
    vel_beta_t: torch.Tensor | None = None,
    gain_lo_mult: float = 0.70,
    direct_gain: bool = False,
) -> None:
    """3-kernel fused Triton Kalman-EMA update (100% CUDA-Graph capturable, zero (K,D) temporaries!)."""
    k, d = centroids.shape
    r = mem_cluster.sketch_dim
    horizon = mem_cluster.horizon
    block_r = 16 if r <= 16 else (32 if r <= 32 else 64)

    stride_cnt = batch_counts.stride(0)
    stride_raw = raw_counts.stride(0)
    stride_sse = batch_sse.stride(0)

    # 1. Fused (K, D) -> (K, R) innovation sketch + ||innov||_2
    block_k1 = 32
    block_d1 = 64
    _fused_kalman_innov_sketch_kernel[(triton.cdiv(k, block_k1),)](
        batch_sums,
        centroids,
        batch_counts,
        mem_cluster.proj,
        innov_sk_buf,
        innov_norm_buf,
        k,
        d,
        r,
        batch_sums.stride(0),
        batch_sums.stride(1),
        centroids.stride(0),
        centroids.stride(1),
        mem_cluster.proj.stride(0),
        mem_cluster.proj.stride(1),
        innov_sk_buf.stride(0),
        innov_sk_buf.stride(1),
        stride_cnt,
        BLOCK_K=block_k1,
        BLOCK_D=block_d1,
        BLOCK_R=block_r,
        num_warps=4,
    )

    # 2. Fused (K,) Kalman ring-buffer + SNR statistics
    block_k2 = 64 if block_r >= 32 else 128
    _fused_kalman_stats_kernel[(triton.cdiv(k, block_k2),)](
        batch_counts,
        raw_counts,
        batch_sse,
        mem_cluster.ema_sse,
        mem_cluster.ema_raw_n,
        innov_sk_buf,
        mem_cluster.last_innov_sketch,
        mem_cluster.cum_step_sketch,
        mem_cluster.obs_count,
        mem_cluster.cross_ip_ring,
        base_alpha_t,
        slot_1d,
        h_denom_t,
        snr_emp_buf,
        k,
        r,
        mem_cluster.cross_ip_ring.stride(0),
        innov_sk_buf.stride(0),
        innov_sk_buf.stride(1),
        mem_cluster.last_innov_sketch.stride(0),
        mem_cluster.last_innov_sketch.stride(1),
        stride_cnt,
        stride_raw,
        stride_sse,
        HORIZON=horizon,
        BLOCK_K=block_k2,
        BLOCK_R=block_r,
        num_warps=4,
    )

    # 3. Population median SNR (1 tiny K-element op) + Fused (K, D) Kalman-Velocity-EMA update
    med_snr_t = snr_emp_buf.median()
    block_d3 = 128 if d <= 128 else 256
    enable_vel = vel_beta_t is not None
    vel_beta_arg = vel_beta_t if vel_beta_t is not None else base_alpha_t
    _fused_kalman_ema_apply_kernel[(k,)](
        centroids,
        batch_sums,
        mem_cluster.velocity,
        mem_cluster.vel_sketch,
        usage,
        batch_counts,
        raw_counts,
        mem_cluster.ema_raw_n,
        mem_cluster.obs_count,
        snr_emp_buf,
        med_snr_t,
        mem_cluster.cooldown,
        innov_sk_buf,
        mem_cluster.cum_step_sketch,
        innov_norm_buf,
        mem_cluster.last_step_disp,
        mem_cluster.hits_ring,
        base_alpha_t,
        hit_slot_1d,
        vel_beta_arg,
        float(alpha0),
        float(max(prior_weight, 4.0)),
        float(d**0.5),
        float(gain_lo_mult),
        k,
        d,
        r,
        centroids.stride(0),
        centroids.stride(1),
        batch_sums.stride(0),
        batch_sums.stride(1),
        mem_cluster.velocity.stride(0),
        mem_cluster.velocity.stride(1),
        innov_sk_buf.stride(0),
        innov_sk_buf.stride(1),
        mem_cluster.cum_step_sketch.stride(0),
        mem_cluster.cum_step_sketch.stride(1),
        mem_cluster.hits_ring.stride(0),
        stride_cnt,
        stride_raw,
        HORIZON=horizon,
        ENABLE_KALMAN=enable_kalman,
        ENABLE_VEL=enable_vel,
        DIRECT_GAIN=direct_gain,
        BLOCK_D=block_d3,
        BLOCK_R=block_r,
        num_warps=4,
    )


@triton.jit
def _fused_indexed_reduce_stats_kernel(
    x_ptr,
    b_idx_ptr,
    lbl_ptr,
    d1_ptr,
    out_sums_ptr,
    out_cnt_ptr,
    out_sse_ptr,
    B,
    D,
    stride_xb,
    stride_xd,
    stride_sk,
    stride_sd,
    BLOCK_D: tl.constexpr,
):
    """Zero-copy indexed reduction directly from x[b_idx[m], :] into contiguous (sums, counts, sse)."""
    m = tl.program_id(0)
    d_blk = tl.program_id(1)
    if m >= B:
        return
    row_id = tl.load(b_idx_ptr + m)
    lbl = tl.load(lbl_ptr + m)
    offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    xv = tl.load(x_ptr + row_id * stride_xb + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
    tl.atomic_add(out_sums_ptr + lbl * stride_sk + offs_d * stride_sd, xv, mask=mask_d)
    if d_blk == 0:
        d1 = tl.load(d1_ptr + m)
        tl.atomic_add(out_cnt_ptr + lbl, 1.0)
        tl.atomic_add(out_sse_ptr + lbl, d1)


@torch.no_grad()
def triton_indexed_reduce_stats(
    x: torch.Tensor,
    b_idx: torch.Tensor,
    labels: torch.Tensor,
    dists: torch.Tensor,
    out_sums: torch.Tensor,
    out_counts: torch.Tensor,
    out_sse: torch.Tensor,
) -> None:
    """Zero-copy CUDA-Graph-safe indexed scatter-add for batch (sums, counts, sse)."""
    b = int(b_idx.shape[0])
    d = int(x.shape[1])
    out_sums.zero_()
    out_counts.zero_()
    out_sse.zero_()
    block_d = 16 if d <= 16 else (64 if d <= 64 else (128 if d <= 128 else 256))
    grid = (b, triton.cdiv(d, block_d))
    _fused_indexed_reduce_stats_kernel[grid](
        x,
        b_idx,
        labels,
        dists,
        out_sums,
        out_counts,
        out_sse,
        b,
        d,
        x.stride(0),
        x.stride(1),
        out_sums.stride(0),
        out_sums.stride(1),
        BLOCK_D=block_d,
        num_warps=4 if block_d >= 128 else 2,
    )

