from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_assign_top1_kernel(
    x_ptr,
    c_ptr,
    cnorm_ptr,
    xnorm_ptr,
    out_idx_ptr,
    out_dist_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)

    best_score = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best_idx = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + offs_d_base
            mask_d = offs_d < D
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xb + offs_d[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            c_tile = tl.load(
                c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, tl.trans(c_tile))

        c_norm = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = c_norm[None, :] - 2.0 * acc
        scores = tl.where(mask_n[None, :], scores, float("inf"))

        tile_min, tile_arg = tl.min(scores, axis=1, return_indices=True)
        better = tile_min < best_score
        best_score = tl.where(better, tile_min, best_score)
        best_idx = tl.where(better, n0 + tile_arg.to(tl.int32), best_idx)

    x_norm = tl.load(xnorm_ptr + offs_m, mask=mask_m, other=0.0)
    sq_dist = tl.maximum(x_norm + best_score, 0.0)
    tl.store(out_idx_ptr + offs_m, best_idx.to(tl.int64), mask=mask_m)
    tl.store(out_dist_ptr + offs_m, sq_dist, mask=mask_m)


@triton.jit
def _flash_assign_top1_fulld_kernel(
    x_ptr,
    c_ptr,
    cnorm_ptr,
    out_idx_ptr,
    out_dist_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """FULL_D register-resident Top-1 kernel for D <= 128:
    loads each x tile ONCE into registers, computes ||x||^2 in registers, and streams centroids across K.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_n_base = tl.arange(0, BLOCK_N)

    x_tile = tl.load(
        x_ptr + offs_m[:, None] * stride_xb + offs_d[None, :] * stride_xd,
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )
    x_f32 = x_tile.to(tl.float32)
    x_norm = tl.sum(x_f32 * x_f32, axis=1)

    best_score = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best_idx = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K
        c_tile = tl.load(
            c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = tl.dot(x_tile, tl.trans(c_tile))
        c_norm = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = tl.where(mask_n[None, :], c_norm[None, :] - 2.0 * acc, float("inf"))
        tile_min, tile_arg = tl.min(scores, axis=1, return_indices=True)
        better = tile_min < best_score
        best_score = tl.where(better, tile_min, best_score)
        best_idx = tl.where(better, n0 + tile_arg.to(tl.int32), best_idx)

    sq_dist = tl.maximum(x_norm + best_score, 0.0)
    tl.store(out_idx_ptr + offs_m, best_idx.to(tl.int64), mask=mask_m)
    tl.store(out_dist_ptr + offs_m, sq_dist, mask=mask_m)


@triton.jit
def _flash_assign_top2_fulld_kernel(
    x_ptr,
    c_ptr,
    cnorm_ptr,
    out_idx1_ptr,
    out_dist1_ptr,
    out_idx2_ptr,
    out_dist2_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """FULL_D register-resident Top-2 kernel for D <= 128."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_n_base = tl.arange(0, BLOCK_N)

    x_tile = tl.load(
        x_ptr + offs_m[:, None] * stride_xb + offs_d[None, :] * stride_xd,
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )
    x_f32 = x_tile.to(tl.float32)
    x_norm = tl.sum(x_f32 * x_f32, axis=1)

    best1_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best1_i = tl.zeros([BLOCK_M], dtype=tl.int32)
    best2_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best2_i = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K
        c_tile = tl.load(
            c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = tl.dot(x_tile, tl.trans(c_tile))
        c_norm = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = tl.where(mask_n[None, :], c_norm[None, :] - 2.0 * acc, float("inf"))

        m1_s, m1_loc = tl.min(scores, axis=1, return_indices=True)
        scores_2 = tl.where(offs_n_base[None, :] == m1_loc[:, None], float("inf"), scores)
        m2_s, m2_loc = tl.min(scores_2, axis=1, return_indices=True)

        m1_i = n0 + m1_loc.to(tl.int32)
        m2_i = n0 + m2_loc.to(tl.int32)

        b1 = m1_s < best1_s
        new_best2_s = tl.where(b1, best1_s, tl.where(m1_s < best2_s, m1_s, best2_s))
        new_best2_i = tl.where(b1, best1_i, tl.where(m1_s < best2_s, m1_i, best2_i))
        best1_s = tl.where(b1, m1_s, best1_s)
        best1_i = tl.where(b1, m1_i, best1_i)
        best2_s = new_best2_s
        best2_i = new_best2_i

        b2 = m2_s < best2_s
        best2_s = tl.where(b2, m2_s, best2_s)
        best2_i = tl.where(b2, m2_i, best2_i)

    d1 = tl.maximum(x_norm + best1_s, 0.0)
    d2 = tl.maximum(x_norm + best2_s, d1)
    tl.store(out_idx1_ptr + offs_m, best1_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist1_ptr + offs_m, d1, mask=mask_m)
    tl.store(out_idx2_ptr + offs_m, best2_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist2_ptr + offs_m, d2, mask=mask_m)


@triton.jit
def _flash_assign_top2_kernel(
    x_ptr,
    c_ptr,
    cnorm_ptr,
    xnorm_ptr,
    out_idx1_ptr,
    out_dist1_ptr,
    out_idx2_ptr,
    out_dist2_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)

    best1_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best1_i = tl.zeros([BLOCK_M], dtype=tl.int32)
    best2_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best2_i = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + offs_d_base
            mask_d = offs_d < D
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xb + offs_d[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            c_tile = tl.load(
                c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, tl.trans(c_tile))

        c_norm = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = c_norm[None, :] - 2.0 * acc
        scores = tl.where(mask_n[None, :], scores, float("inf"))

        m1_s, m1_loc = tl.min(scores, axis=1, return_indices=True)
        scores_2 = tl.where(offs_n_base[None, :] == m1_loc[:, None], float("inf"), scores)
        m2_s, m2_loc = tl.min(scores_2, axis=1, return_indices=True)

        m1_i = n0 + m1_loc.to(tl.int32)
        m2_i = n0 + m2_loc.to(tl.int32)

        # Merge (m1_s, m1_i) into (best1, best2)
        b1 = m1_s < best1_s
        new_best2_s = tl.where(b1, best1_s, tl.where(m1_s < best2_s, m1_s, best2_s))
        new_best2_i = tl.where(b1, best1_i, tl.where(m1_s < best2_s, m1_i, best2_i))
        best1_s = tl.where(b1, m1_s, best1_s)
        best1_i = tl.where(b1, m1_i, best1_i)
        best2_s = new_best2_s
        best2_i = new_best2_i

        # Merge (m2_s, m2_i) into best2 (since m2_s >= m1_s >= best1_s is guaranteed!)
        b2 = m2_s < best2_s
        best2_s = tl.where(b2, m2_s, best2_s)
        best2_i = tl.where(b2, m2_i, best2_i)

    x_norm = tl.load(xnorm_ptr + offs_m, mask=mask_m, other=0.0)
    d1 = tl.maximum(x_norm + best1_s, 0.0)
    d2 = tl.maximum(x_norm + best2_s, d1)
    tl.store(out_idx1_ptr + offs_m, best1_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist1_ptr + offs_m, d1, mask=mask_m)
    tl.store(out_idx2_ptr + offs_m, best2_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist2_ptr + offs_m, d2, mask=mask_m)


@triton.jit
def _pruned_tile_assign_top2_kernel(
    x_ptr,
    c_ptr,
    cnorm_ptr,
    xnorm_ptr,
    cand_ptr,
    out_idx1_ptr,
    out_dist1_ptr,
    out_idx2_ptr,
    out_dist2_ptr,
    B,
    K,
    D,
    M_CAND,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    stride_cg,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Divergence-free heterogeneous pruned kernel:
    Each program `pid` owns one spatial micro-tile of `BLOCK_M` points and scans ONLY
    the `M_CAND` CPU-compiled candidate centroid IDs for that tile.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)

    best1_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best1_i = tl.zeros([BLOCK_M], dtype=tl.int32)
    best2_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best2_i = tl.zeros([BLOCK_M], dtype=tl.int32)

    cand_row_ptr = cand_ptr + pid * stride_cg

    for m0 in range(0, M_CAND, BLOCK_N):
        offs_cm = m0 + offs_n_base
        mask_cm = offs_cm < M_CAND
        cids = tl.load(cand_row_ptr + offs_cm * stride_cm, mask=mask_cm, other=-1)
        valid_c = mask_cm & (cids >= 0) & (cids < K)
        safe_cids = tl.where(valid_c, cids, 0)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + offs_d_base
            mask_d = offs_d < D
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xb + offs_d[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            c_tile = tl.load(
                c_ptr + safe_cids[:, None] * stride_ck + offs_d[None, :] * stride_cd,
                mask=valid_c[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, tl.trans(c_tile))

        c_norm = tl.load(cnorm_ptr + safe_cids, mask=valid_c, other=float("inf"))
        scores = c_norm[None, :] - 2.0 * acc
        scores = tl.where(valid_c[None, :], scores, float("inf"))

        m1_s, m1_loc = tl.min(scores, axis=1, return_indices=True)
        scores_2 = tl.where(offs_n_base[None, :] == m1_loc[:, None], float("inf"), scores)
        m2_s, m2_loc = tl.min(scores_2, axis=1, return_indices=True)

        m1_i = tl.load(cand_row_ptr + (m0 + m1_loc) * stride_cm, mask=mask_m, other=0).to(tl.int32)
        m2_i = tl.load(cand_row_ptr + (m0 + m2_loc) * stride_cm, mask=mask_m, other=0).to(tl.int32)

        b1 = m1_s < best1_s
        new_best2_s = tl.where(b1, best1_s, tl.where(m1_s < best2_s, m1_s, best2_s))
        new_best2_i = tl.where(b1, best1_i, tl.where(m1_s < best2_s, m1_i, best2_i))
        best1_s = tl.where(b1, m1_s, best1_s)
        best1_i = tl.where(b1, m1_i, best1_i)
        best2_s = new_best2_s
        best2_i = new_best2_i

        b2 = m2_s < best2_s
        best2_s = tl.where(b2, m2_s, best2_s)
        best2_i = tl.where(b2, m2_i, best2_i)

    x_norm = tl.load(xnorm_ptr + offs_m, mask=mask_m, other=0.0)
    d1 = tl.maximum(x_norm + best1_s, 0.0)
    d2 = tl.maximum(x_norm + best2_s, d1)
    tl.store(out_idx1_ptr + offs_m, best1_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist1_ptr + offs_m, d1, mask=mask_m)
    tl.store(out_idx2_ptr + offs_m, best2_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist2_ptr + offs_m, d2, mask=mask_m)


def _prepare_operands(
    x: torch.Tensor,
    centroids: torch.Tensor,
    precision: str = "bf16",
    x_cast_cached: torch.Tensor | None = None,
    x_norm_cached: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast x and centroids consistently and compute norms from the CAST values (Meta Appendix J Eq. 10)."""
    if precision == "bf16" and x.is_cuda:
        xc = x_cast_cached if x_cast_cached is not None else (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
        cc = centroids if centroids.dtype == torch.bfloat16 else centroids.to(torch.bfloat16)
        if x_norm_cached is not None:
            xn = x_norm_cached
        else:
            xf = xc.to(torch.float32)
            xn = (xf * xf).sum(dim=1)
        cf = cc.to(torch.float32)
        cn = (cf * cf).sum(dim=1)
        return xc, cc, xn, cn

    xc = x.to(torch.float32)
    cc = centroids.to(torch.float32)
    xn = x_norm_cached if x_norm_cached is not None else (xc * xc).sum(dim=1)
    cn = (cc * cc).sum(dim=1)
    return xc, cc, xn, cn


def _choose_block_d(d: int, is_fp32: bool = False) -> int:
    if d <= 32:
        return 32
    return 64


@torch.no_grad()
def torch_assign_top1(
    x: torch.Tensor,
    centroids: torch.Tensor,
    x_norm_cached: torch.Tensor | None = None,
    col_chunk: int = 4096,
    row_chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% Operator-Neutral Standard PyTorch FP32 exact assignment primitive.

    Both the row and the centroid axis are tiled so the transient score matrix
    never exceeds ``row_chunk * min(k, col_chunk)`` elements.  Tiling is exact:
    each row's argmin and minimum are computed independently, so the result is
    bit-identical to the single-shot expression while allowing the upstream
    batch-size law to stay untouched at multi-million-row scale.
    """
    xf = x if x.dtype == torch.float32 else x.to(torch.float32)
    cf = centroids if centroids.dtype == torch.float32 else centroids.to(torch.float32)
    xn = x_norm_cached if x_norm_cached is not None else (xf * xf).sum(dim=1)
    cn = (cf * cf).sum(dim=1)
    k = cf.shape[0]
    b = xf.shape[0]
    if row_chunk is None:
        # ~0.5 GiB of FP32 scores per tile.
        row_chunk = max(1, (1 << 27) // max(1, min(k, col_chunk)))
    if b <= row_chunk:
        rows = [(0, b)]
    else:
        rows = [(r0, min(r0 + row_chunk, b)) for r0 in range(0, b, row_chunk)]

    out_i: list[torch.Tensor] = []
    out_s: list[torch.Tensor] = []
    for r0, r1 in rows:
        xr = xf[r0:r1]
        if k <= col_chunk:
            scores = cn.unsqueeze(0) - 2.0 * (xr @ cf.T)
            min_s, idx = scores.min(dim=1)
            out_i.append(idx.to(torch.int64))
            out_s.append(torch.clamp_min(xn[r0:r1] + min_s, 0.0))
            continue
        bb = r1 - r0
        best_s = torch.full((bb,), float("inf"), device=xf.device, dtype=torch.float32)
        best_i = torch.zeros((bb,), device=xf.device, dtype=torch.int64)
        for c0 in range(0, k, col_chunk):
            c1 = min(c0 + col_chunk, k)
            scores = cn[c0:c1].unsqueeze(0) - 2.0 * (xr @ cf[c0:c1].T)
            ms, mi = scores.min(dim=1)
            better = ms < best_s
            best_s = torch.where(better, ms, best_s)
            best_i = torch.where(better, mi + c0, best_i)
        out_i.append(best_i)
        out_s.append(torch.clamp_min(xn[r0:r1] + best_s, 0.0))

    if len(out_i) == 1:
        return out_i[0], out_s[0]
    return torch.cat(out_i), torch.cat(out_s)


@torch.no_grad()
def torch_assign_top2(
    x: torch.Tensor,
    centroids: torch.Tensor,
    x_norm_cached: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% Operator-Neutral Standard PyTorch FP32 Top-2 exact assignment primitive."""
    xf = x if x.dtype == torch.float32 else x.to(torch.float32)
    cf = centroids if centroids.dtype == torch.float32 else centroids.to(torch.float32)
    xn = x_norm_cached if x_norm_cached is not None else (xf * xf).sum(dim=1)
    cn = (cf * cf).sum(dim=1)
    scores = cn.unsqueeze(0) - 2.0 * (xf @ cf.T)
    if cf.shape[0] >= 2:
        s1, i1 = scores.min(dim=1)
        scores.scatter_(1, i1.unsqueeze(1), float("inf"))
        s2, i2 = scores.min(dim=1)
        d1 = torch.clamp_min(xn + s1, 0.0)
        d2 = torch.maximum(xn + s2, d1)
        return i1.to(torch.int64), d1, i2.to(torch.int64), d2
    ms, mi = scores.min(dim=1)
    d1 = torch.clamp_min(xn + ms, 0.0)
    return mi.to(torch.int64), d1, mi.to(torch.int64), d1


@torch.no_grad()
def flash_assign_top1(
    x: torch.Tensor,
    centroids: torch.Tensor,
    precision: str = "bf16",
    x_cast_cached: torch.Tensor | None = None,
    x_norm_cached: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
    out_dist: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, d = x.shape
    k = centroids.shape[0]
    if precision == "torch_fp32" or not x.is_cuda or (precision != "bf16" and d < 16):
        xc, cc, xn, cn = _prepare_operands(x, centroids, precision, x_cast_cached, x_norm_cached)
        idx, dist = torch_assign_top1(x, centroids, x_norm_cached=xn)
        if out_idx is not None:
            out_idx.copy_(idx)
            idx = out_idx
        if out_dist is not None:
            out_dist.copy_(dist)
            dist = out_dist
        return idx, dist

    if out_idx is None:
        out_idx = torch.empty(b, device=x.device, dtype=torch.int64)
    if out_dist is None:
        out_dist = torch.empty(b, device=x.device, dtype=torch.float32)

    # Fast FULL_D register-resident BF16 path for 1 <= D <= 128 (zero x re-reads, zero x_norm HBM read!)
    if precision == "bf16" and d <= 128:
        xc = x_cast_cached if x_cast_cached is not None else (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
        cc = centroids if centroids.dtype == torch.bfloat16 else centroids.to(torch.bfloat16)
        cf = cc.to(torch.float32)
        cn = (cf * cf).sum(dim=1)
        block_d = 16 if d <= 16 else (32 if d <= 32 else (64 if d <= 64 else 128))
        block_m = 64
        block_n = 64
        grid = (triton.cdiv(b, block_m),)
        _flash_assign_top1_fulld_kernel[grid](
            xc,
            cc,
            cn,
            out_idx,
            out_dist,
            b,
            k,
            d,
            xc.stride(0),
            xc.stride(1),
            cc.stride(0),
            cc.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=3,
        )
        return out_idx, out_dist

    xc, cc, xn, cn = _prepare_operands(x, centroids, precision, x_cast_cached, x_norm_cached)
    is_fp32 = xc.dtype == torch.float32
    block_m = 64 if is_fp32 else 128
    block_n = 64
    block_d = _choose_block_d(d, is_fp32=is_fp32)
    grid = (triton.cdiv(b, block_m),)
    _flash_assign_top1_kernel[grid](
        xc,
        cc,
        cn,
        xn,
        out_idx,
        out_dist,
        b,
        k,
        d,
        xc.stride(0),
        xc.stride(1),
        cc.stride(0),
        cc.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2 if is_fp32 else 3,
    )
    return out_idx, out_dist


@torch.no_grad()
def flash_assign_top2(
    x: torch.Tensor,
    centroids: torch.Tensor,
    precision: str = "bf16",
    x_cast_cached: torch.Tensor | None = None,
    x_norm_cached: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, d = x.shape
    k = centroids.shape[0]
    if precision == "torch_fp32" or not x.is_cuda or (precision != "bf16" and d < 16) or k < 2:
        xc, cc, xn, cn = _prepare_operands(x, centroids, precision, x_cast_cached, x_norm_cached)
        return torch_assign_top2(x, centroids, x_norm_cached=xn)

    out_idx1 = torch.empty(b, device=x.device, dtype=torch.int64)
    out_dist1 = torch.empty(b, device=x.device, dtype=torch.float32)
    out_idx2 = torch.empty(b, device=x.device, dtype=torch.int64)
    out_dist2 = torch.empty(b, device=x.device, dtype=torch.float32)

    if precision == "bf16" and d <= 128:
        xc = x_cast_cached if x_cast_cached is not None else (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
        cc = centroids if centroids.dtype == torch.bfloat16 else centroids.to(torch.bfloat16)
        cf = cc.to(torch.float32)
        cn = (cf * cf).sum(dim=1)
        block_d = 16 if d <= 16 else (32 if d <= 32 else (64 if d <= 64 else 128))
        block_m = 64
        block_n = 64
        grid = (triton.cdiv(b, block_m),)
        _flash_assign_top2_fulld_kernel[grid](
            xc,
            cc,
            cn,
            out_idx1,
            out_dist1,
            out_idx2,
            out_dist2,
            b,
            k,
            d,
            xc.stride(0),
            xc.stride(1),
            cc.stride(0),
            cc.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=3,
        )
        return out_idx1, out_dist1, out_idx2, out_dist2

    xc, cc, xn, cn = _prepare_operands(x, centroids, precision, x_cast_cached, x_norm_cached)
    is_fp32 = xc.dtype == torch.float32
    block_m = 64 if is_fp32 else 128
    block_n = 64
    block_d = _choose_block_d(d, is_fp32=is_fp32)
    grid = (triton.cdiv(b, block_m),)
    _flash_assign_top2_kernel[grid](
        xc,
        cc,
        cn,
        xn,
        out_idx1,
        out_dist1,
        out_idx2,
        out_dist2,
        b,
        k,
        d,
        xc.stride(0),
        xc.stride(1),
        cc.stride(0),
        cc.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2 if is_fp32 else 3,
    )
    return out_idx1, out_dist1, out_idx2, out_dist2


@torch.no_grad()
def pruned_tile_assign_top2(
    x: torch.Tensor,
    centroids: torch.Tensor,
    cand_ids: torch.Tensor,
    tile_size: int = 64,
    precision: str = "bf16",
    x_cast_cached: torch.Tensor | None = None,
    x_norm_cached: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign a batch composed of contiguous `tile_size` micro-tiles against CPU-compiled `cand_ids` (G_B, M_cand)."""
    b, d = x.shape
    k = centroids.shape[0]
    n_tiles, m_cand = cand_ids.shape
    assert tile_size in (32, 64, 128), f"tile_size must be 32/64/128, got {tile_size}"
    assert n_tiles * tile_size >= b, f"cand_ids rows ({n_tiles}) * tile_size ({tile_size}) < B ({b})"

    if not x.is_cuda or d < 16 or m_cand >= k:
        return flash_assign_top2(x, centroids, precision, x_cast_cached, x_norm_cached)

    xc, cc, xn, cn = _prepare_operands(x, centroids, precision, x_cast_cached, x_norm_cached)
    out_idx1 = torch.empty(b, device=x.device, dtype=torch.int64)
    out_dist1 = torch.empty(b, device=x.device, dtype=torch.float32)
    out_idx2 = torch.empty(b, device=x.device, dtype=torch.int64)
    out_dist2 = torch.empty(b, device=x.device, dtype=torch.float32)

    is_fp32 = xc.dtype == torch.float32
    block_m = tile_size
    block_n = 64 if m_cand >= 64 else 32
    block_d = _choose_block_d(d, is_fp32=is_fp32)
    grid = (triton.cdiv(b, block_m),)
    _pruned_tile_assign_top2_kernel[grid](
        xc,
        cc,
        cn,
        xn,
        cand_ids,
        out_idx1,
        out_dist1,
        out_idx2,
        out_dist2,
        b,
        k,
        d,
        m_cand,
        xc.stride(0),
        xc.stride(1),
        cc.stride(0),
        cc.stride(1),
        cand_ids.stride(0),
        cand_ids.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2 if is_fp32 else 3,
    )
    return out_idx1, out_dist1, out_idx2, out_dist2


@triton.jit
def _flash_assign_top1_fulld_indexed_kernel(
    x_ptr,
    b_idx_ptr,
    c_ptr,
    cnorm_ptr,
    out_idx_ptr,
    out_dist_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-copy indexed FULL_D (1 <= D <= 128) BF16 assignment: gathers x[b_idx] & casts in registers."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    row_ids = tl.load(b_idx_ptr + offs_m, mask=mask_m, other=0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    offs_n_base = tl.arange(0, BLOCK_N)

    x_tile = tl.load(
        x_ptr + row_ids[:, None] * stride_xb + offs_d[None, :] * stride_xd,
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.bfloat16)
    xf = x_tile.to(tl.float32)
    x_norm = tl.sum(xf * xf, axis=1)

    best_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best_i = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K
        c_tile = tl.load(
            c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = tl.dot(x_tile, tl.trans(c_tile))
        cn = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = tl.where(mask_n[None, :], cn[None, :] - 2.0 * acc, float("inf"))
        ms, mloc = tl.min(scores, axis=1, return_indices=True)
        better = ms < best_s
        best_s = tl.where(better, ms, best_s)
        best_i = tl.where(better, n0 + mloc.to(tl.int32), best_i)

    tl.store(out_idx_ptr + offs_m, best_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist_ptr + offs_m, tl.maximum(x_norm + best_s, 0.0), mask=mask_m)


@triton.jit
def _flash_assign_top1_indexed_kernel(
    x_ptr,
    b_idx_ptr,
    c_ptr,
    cnorm_ptr,
    xnorm_ptr,
    out_idx_ptr,
    out_dist_ptr,
    B,
    K,
    D,
    stride_xb,
    stride_xd,
    stride_ck,
    stride_cd,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-copy indexed BF16 assignment for D > 128: gathers x[b_idx] & casts to BF16 in registers."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < B
    row_ids = tl.load(b_idx_ptr + offs_m, mask=mask_m, other=0)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)

    best_s = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
    best_i = tl.zeros([BLOCK_M], dtype=tl.int32)

    for n0 in range(0, K, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < K
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + offs_d_base
            mask_d = offs_d < D
            x_tile = tl.load(
                x_ptr + row_ids[:, None] * stride_xb + offs_d[None, :] * stride_xd,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            c_tile = tl.load(
                c_ptr + offs_n[:, None] * stride_ck + offs_d[None, :] * stride_cd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, tl.trans(c_tile))
        cn = tl.load(cnorm_ptr + offs_n, mask=mask_n, other=float("inf"))
        scores = tl.where(mask_n[None, :], cn[None, :] - 2.0 * acc, float("inf"))
        ms, mloc = tl.min(scores, axis=1, return_indices=True)
        better = ms < best_s
        best_s = tl.where(better, ms, best_s)
        best_i = tl.where(better, n0 + mloc.to(tl.int32), best_i)

    xn = tl.load(xnorm_ptr + row_ids, mask=mask_m, other=0.0)
    tl.store(out_idx_ptr + offs_m, best_i.to(tl.int64), mask=mask_m)
    tl.store(out_dist_ptr + offs_m, tl.maximum(xn + best_s, 0.0), mask=mask_m)


@torch.no_grad()
def flash_assign_top1_indexed(
    x: torch.Tensor,
    b_idx: torch.Tensor,
    centroids: torch.Tensor,
    x_norm: torch.Tensor | None,
    out_idx: torch.Tensor,
    out_dist: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy indexed BF16 Top-1 assignment directly from full dataset `x` via `b_idx` (CUDA-Graph safe)."""
    b = int(b_idx.shape[0])
    d = int(x.shape[1])
    k = int(centroids.shape[0])
    cc = centroids if centroids.dtype == torch.bfloat16 else centroids.to(torch.bfloat16)
    cf = cc.to(torch.float32)
    cn = (cf * cf).sum(dim=1)

    if d <= 128:
        block_d = 16 if d <= 16 else (32 if d <= 32 else (64 if d <= 64 else 128))
        block_m = 64
        block_n = 64
        _flash_assign_top1_fulld_indexed_kernel[(triton.cdiv(b, block_m),)](
            x,
            b_idx,
            cc,
            cn,
            out_idx,
            out_dist,
            b,
            k,
            d,
            x.stride(0),
            x.stride(1),
            cc.stride(0),
            cc.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=3,
        )
        return out_idx, out_dist

    assert x_norm is not None, "x_norm required for indexed BF16 assignment when D > 128"
    block_m = 128
    block_n = 64
    block_d = 64
    _flash_assign_top1_indexed_kernel[(triton.cdiv(b, block_m),)](
        x,
        b_idx,
        cc,
        cn,
        x_norm,
        out_idx,
        out_dist,
        b,
        k,
        d,
        x.stride(0),
        x.stride(1),
        cc.stride(0),
        cc.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out_idx, out_dist
