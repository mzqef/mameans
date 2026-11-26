from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class ClusterBatchStats:
    counts: torch.Tensor  # (K,) float32 (weighted if importance-sampled, raw otherwise)
    raw_counts: torch.Tensor  # (K,) int32 raw hit counts
    sums: torch.Tensor  # (K, D) float32 (weighted if importance-sampled)
    sse: torch.Tensor  # (K,) float32 cluster quantization error sum
    margin_sum: torch.Tensor  # (K,) float32 sum of relative margins (d2 - d1) / (d1 + eps)
    competitor_id: torch.Tensor  # (K,) int32 representative nearest-competitor cluster ID
    batch_objective: torch.Tensor  # 0-dim float32 GPU tensor (zero host-sync stall!)


@torch.no_grad()
def reduce_batch_stats_basic(
    x: torch.Tensor,
    labels: torch.Tensor,
    sq_dists: torch.Tensor,
    k: int,
    sums_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fast GPU reduction for standard baselines: returns (counts_f32, sums_f32, total_sq_dist)."""
    xf = x if x.dtype == torch.float32 else x.to(torch.float32)
    counts = torch.bincount(labels, minlength=k).to(torch.float32)
    if sums_buf is None:
        sums = torch.zeros((k, xf.shape[1]), device=x.device, dtype=torch.float32)
    else:
        sums = sums_buf.zero_()
    sums.index_add_(0, labels, xf)
    obj = sq_dists.sum()
    return counts, sums, obj


@torch.no_grad()
def reduce_batch_stats_memory(
    x: torch.Tensor,
    labels1: torch.Tensor,
    dists1: torch.Tensor,
    labels2: torch.Tensor,
    dists2: torch.Tensor,
    k: int,
    sample_weights: torch.Tensor | None = None,
    sums_buf: torch.Tensor | None = None,
) -> ClusterBatchStats:
    """Fused GPU reduction of 0th/1st/2nd-order, margin, and Voronoi competitor statistics for MA-Means."""
    xf = x if x.dtype == torch.float32 else x.to(torch.float32)
    raw_counts_i64 = torch.bincount(labels1, minlength=k)
    raw_counts = raw_counts_i64.to(torch.int32)

    if sums_buf is None:
        sums = torch.zeros((k, xf.shape[1]), device=x.device, dtype=torch.float32)
    else:
        sums = sums_buf.zero_()

    rel_margin = (dists2 - dists1) / (dists1 + 1e-6)
    rel_margin = torch.clamp(rel_margin, 0.0, 10.0)

    if sample_weights is None:
        counts = raw_counts_i64.to(torch.float32)
        sums.index_add_(0, labels1, xf)
        w_d1 = dists1
        w_margin = rel_margin
    else:
        w = sample_weights.to(torch.float32)
        counts = torch.zeros(k, device=x.device, dtype=torch.float32)
        counts.scatter_add_(0, labels1, w)
        sums.index_add_(0, labels1, xf * w.unsqueeze(1))
        w_d1 = dists1 * w
        w_margin = rel_margin * w

    sse = torch.zeros(k, device=x.device, dtype=torch.float32)
    sse.scatter_add_(0, labels1, w_d1)

    margin_sum = torch.zeros(k, device=x.device, dtype=torch.float32)
    margin_sum.scatter_add_(0, labels1, w_margin)

    # Extract sharpest boundary competitor per cluster: for each cluster j, the point with
    # the smallest (d2 - d1) gap reveals the closest Voronoi wall neighbor q_j!
    # Using scatter_reduce('amin') on packed (gap_fp32_bits << 32 | label2) gives exact argmin in O(B)!
    gap = torch.clamp_min(dists2 - dists1, 0.0)
    gap_u32 = gap.view(torch.int32).to(torch.int64) & 0x7FFFFFFF  # positive floats preserve order as int32!
    packed = (gap_u32 << 32) | (labels2.to(torch.int64) & 0xFFFFFFFF)
    init_val = (0x7F7FFFFF << 32) | 0xFFFFFFFF
    best_packed = torch.full((k,), init_val, device=x.device, dtype=torch.int64)
    best_packed.scatter_reduce_(0, labels1, packed, reduce="amin", include_self=True)
    has_hit = raw_counts > 0
    comp_id = torch.where(has_hit, (best_packed & 0xFFFFFFFF).to(torch.int32), torch.full((k,), -1, device=x.device, dtype=torch.int32))

    obj = w_d1.sum()
    return ClusterBatchStats(
        counts=counts,
        raw_counts=raw_counts,
        sums=sums,
        sse=sse,
        margin_sum=margin_sum,
        competitor_id=comp_id,
        batch_objective=obj,
    )

@triton.jit
def _row_sqnorm_kernel(x_ptr, out_ptr, n, d, stride_xn, stride_xd,
                       BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, CAST_BF16: tl.constexpr):
    """Single-pass row squared norms: reads X once, accumulates in FP32 registers."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < n
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for d0 in range(0, d, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask = mask_m[:, None] & (offs_d[None, :] < d)
        raw = tl.load(
            x_ptr + rows[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mask, other=0.0
        )
        v = raw.to(tl.bfloat16).to(tl.float32) if CAST_BF16 else raw.to(tl.float32)
        acc += tl.sum(v * v, axis=1)
    tl.store(out_ptr + rows, acc, mask=mask_m)


def row_sqnorm(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    cast_bf16: bool = False,
) -> torch.Tensor:
    """``(x ** 2).sum(dim=1)`` in one HBM pass (no FP32 temporaries).

    When ``cast_bf16=True``, each element is rounded to BF16 in registers before
    squaring so the norm matches BF16 tensor-core inner products identically.
    The eager expression materialises a full FP32 copy of ``x`` plus a
    full-size squared temporary; on 1M x 768d that is ~22 GB of traffic
    versus ~3 GB here.
    """
    n, d = x.shape
    if out is None:
        out = torch.empty(n, device=x.device, dtype=torch.float32)
    if not x.is_cuda:
        xf = (
            (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).to(torch.float32)
            if cast_bf16
            else x.to(torch.float32)
        )
        out.copy_((xf * xf).sum(dim=1))
        return out
    block_m = 64
    block_d = 64 if d <= 64 else (128 if d <= 128 else 256)
    _row_sqnorm_kernel[(triton.cdiv(n, block_m),)](
        x,
        out,
        n,
        d,
        x.stride(0),
        x.stride(1),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        CAST_BF16=bool(cast_bf16 and x.dtype != torch.bfloat16),
        num_warps=4,
    )
    return out
