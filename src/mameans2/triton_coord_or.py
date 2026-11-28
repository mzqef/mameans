from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_coord_overrelax_ema_kernel(
    centroids_ptr,
    usage_ptr,
    ema_sse_ptr,
    ema_raw_n_ptr,
    zero_streak_ptr,
    cooldown_ptr,
    post_merge_cd_ptr,
    prev_g_ptr,
    has_prev_g_ptr,
    coord_prod_ptr,
    coord_sq_ptr,
    batch_sums_ptr,
    batch_counts_ptr,
    batch_sse_ptr,
    K,
    D,
    stride_ck,
    stride_cd,
    stride_sk,
    stride_sd,
    base_alpha,
    post_merge_alpha,
    or_min_w,
    or_max_w,
    allow_extrap: tl.constexpr,
    enable_coord_or: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-kernel fused EMA + Coordinate-Wise Statistic-Driven Over-Relaxation (w_{j,d} > 1).

    Replaces ~15 eager PyTorch ops per mini-batch step with ONE L1-resident Triton kernel.
    Each program handles one cluster k_id in [0, K).
    """
    k_id = tl.program_id(0)
    if k_id >= K:
        return

    cnt = tl.load(batch_counts_ptr + k_id)
    b_sse = tl.load(batch_sse_ptr + k_id)
    u_old = tl.load(usage_ptr + k_id)
    e_old = tl.load(ema_sse_ptr + k_id)
    rn_old = tl.load(ema_raw_n_ptr + k_id)
    zs_old = tl.load(zero_streak_ptr + k_id)
    cd_old = tl.load(cooldown_ptr + k_id)
    pm_old = tl.load(post_merge_cd_ptr + k_id)
    has_prev = tl.load(has_prev_g_ptr + k_id) != 0
    # Wait for all warps in the CTA to finish loading scalar state before any in-place scalar store
    tl.debug_barrier()

    touched = cnt > 0.0
    safe_cnt = tl.maximum(cnt, 1.0)
    inv_cnt = tl.where(touched, 1.0 / safe_cnt, 0.0)

    # Bimodal per-cluster alpha (optional boost for post-merge/split clusters)
    alpha_k = tl.where(pm_old > 0, tl.maximum(base_alpha, post_merge_alpha), base_alpha)
    decay_k = 1.0 - alpha_k

    # Update scalar cluster statistics
    e_new = e_old * (1.0 - base_alpha) + base_alpha * b_sse
    rn_new = rn_old * (1.0 - base_alpha) + base_alpha * cnt
    zs_new = tl.where(touched, 0, zs_old + 1)
    cd_new = tl.maximum(cd_old - 1, 0)
    pm_new = tl.maximum(pm_old - 1, 0)

    u_decayed = tl.where(touched, u_old * decay_k + alpha_k * cnt, u_old * decay_k)
    u_full = tl.where(touched, cnt, u_old)
    u_new = tl.where(alpha_k < 1.0, u_decayed, u_full)

    w_ema = tl.where(touched, (alpha_k * cnt) / tl.maximum(u_new, 1e-12), 0.0)

    tl.store(usage_ptr + k_id, u_new)
    tl.store(ema_sse_ptr + k_id, e_new)
    tl.store(ema_raw_n_ptr + k_id, rn_new)
    tl.store(zero_streak_ptr + k_id, zs_new)
    tl.store(cooldown_ptr + k_id, cd_new)
    tl.store(post_merge_cd_ptr + k_id, pm_new)

    if not touched:
        return

    w_lo = or_min_w * w_ema

    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        c_off = k_id * stride_ck + offs_d * stride_cd
        s_off = k_id * stride_sk + offs_d * stride_sd

        c_v = tl.load(centroids_ptr + c_off, mask=mask_d, other=0.0)
        s_v = tl.load(batch_sums_ptr + s_off, mask=mask_d, other=0.0)
        mean_v = s_v * inv_cnt
        g_now = mean_v - c_v

        if enable_coord_or:
            pg_v = tl.load(prev_g_ptr + c_off, mask=mask_d, other=0.0)
            tl.store(prev_g_ptr + c_off, g_now, mask=mask_d)

            if allow_extrap:
                cp_old = tl.load(coord_prod_ptr + c_off, mask=mask_d, other=0.0)
                cs_old = tl.load(coord_sq_ptr + c_off, mask=mask_d, other=0.0)
                cp_new = tl.where(has_prev, 0.6 * cp_old + 0.4 * (g_now * pg_v), cp_old)
                cs_new = tl.where(has_prev, 0.6 * cs_old + 0.4 * (pg_v * pg_v), cs_old)
                tl.store(coord_prod_ptr + c_off, cp_new, mask=mask_d)
                tl.store(coord_sq_ptr + c_off, cs_new, mask=mask_d)

                lam_d = cp_new / tl.maximum(cs_new, 1e-8)
                lam_d = tl.minimum(tl.maximum(lam_d, -0.6), 0.55)
                mult_d = tl.where(has_prev & (cp_new > 0.0), 1.0 / (1.0 - lam_d), 1.0)
                w_d = tl.minimum(tl.maximum(w_ema * mult_d, w_lo), or_max_w)
                c_next = c_v + w_d * g_now
            else:
                c_next = c_v + w_ema * g_now
        else:
            c_next = c_v + w_ema * g_now

        tl.store(centroids_ptr + c_off, c_next, mask=mask_d)

    if enable_coord_or:
        tl.debug_barrier()
        tl.store(has_prev_g_ptr + k_id, 1)


@torch.no_grad()
def triton_fused_coord_overrelax_ema_step(
    centroids: torch.Tensor,
    usage: torch.Tensor,
    ema_sse: torch.Tensor,
    ema_raw_n: torch.Tensor,
    zero_streak: torch.Tensor,
    cooldown: torch.Tensor,
    post_merge_cd: torch.Tensor,
    prev_g: torch.Tensor | None,
    has_prev_g: torch.Tensor | None,
    coord_prod: torch.Tensor | None,
    coord_sq: torch.Tensor | None,
    batch_sums: torch.Tensor,
    batch_counts: torch.Tensor,
    batch_sse: torch.Tensor,
    base_alpha: float,
    post_merge_alpha: float,
    allow_extrap: bool,
    enable_coord_or: bool,
    or_min_w: float = 0.25,
    or_max_w: float = 1.85,
) -> None:
    k, d = centroids.shape
    block_d = 16 if d <= 16 else (64 if d <= 64 else (128 if d <= 128 else 256))
    dummy_2d = centroids
    dummy_1d = cooldown
    _fused_coord_overrelax_ema_kernel[(k,)](
        centroids,
        usage,
        ema_sse,
        ema_raw_n,
        zero_streak,
        cooldown,
        post_merge_cd,
        prev_g if prev_g is not None else dummy_2d,
        has_prev_g if has_prev_g is not None else dummy_1d,
        coord_prod if coord_prod is not None else dummy_2d,
        coord_sq if coord_sq is not None else dummy_2d,
        batch_sums,
        batch_counts,
        batch_sse,
        k,
        d,
        centroids.stride(0),
        centroids.stride(1),
        batch_sums.stride(0),
        batch_sums.stride(1),
        float(base_alpha),
        float(post_merge_alpha),
        float(or_min_w),
        float(or_max_w),
        allow_extrap=bool(allow_extrap),
        enable_coord_or=bool(enable_coord_or),
        BLOCK_D=block_d,
        num_warps=4 if block_d >= 128 else 2,
    )
