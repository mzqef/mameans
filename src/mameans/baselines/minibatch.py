from __future__ import annotations

import math
import time

import torch

from ..config import RunResult, resolve_emeans_recipe
from ..kernels import flash_assign_top1, reduce_batch_stats_basic


@torch.no_grad()
def fit_minibatch_kmeans(
    x: torch.Tensor,
    k: int,
    nepochs: float = 3.0,
    batch_size: int | None = None,
    reassignment_ratio: float = 0.01,
    precision: str = "bf16",
    seed: int = 42,
) -> RunResult:
    """Sculley (2010) Mini-Batch K-Means with MacQueen cumulative running averages and batch-resample revival."""
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()

    n, d = x.shape
    if batch_size is None:
        batch_size, _, _ = resolve_emeans_recipe(n, k, d, nepochs, batch_law="auto")

    g = torch.Generator(device=x.device if x.is_cuda else "cpu")
    g.manual_seed(seed)
    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)

    init_idx = torch.randperm(n, generator=g_cpu)[:k].to(x.device)
    centroids = x[init_idx].to(torch.float32).clone()
    counts = torch.ones(k, device=x.device, dtype=torch.float32)  # MacQueen count starts at 1 per initial seed
    sums = centroids.clone()

    use_bf16 = precision == "bf16" and x.is_cuda
    x_cast = x.to(torch.bfloat16) if use_bf16 else x.to(torch.float32)
    xf_norm = x_cast.to(torch.float32)
    x_norm = (xf_norm * xf_norm).sum(dim=1)

    total_rows = int(round(nepochs * n))
    done_rows = 0
    step = 0
    dist_evals = 0
    n_splits = 0
    batch_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)

    while done_rows < total_rows:
        rem_epoch = n - (done_rows % n)
        if done_rows % n == 0:
            perm = torch.randperm(n, generator=g, device=x.device)
        pos = done_rows % n
        cur_b = min(batch_size, total_rows - done_rows, rem_epoch)
        b_idx = perm[pos : pos + cur_b]

        xb = x[b_idx]
        xc = x_cast[b_idx]
        xn = x_norm[b_idx]

        labels, sq_d = flash_assign_top1(xb, centroids, precision=precision, x_cast_cached=xc, x_norm_cached=xn)
        dist_evals += cur_b * k
        c_b, s_b, _ = reduce_batch_stats_basic(xb, labels, sq_d, k, sums_buf=batch_sums)

        counts += c_b
        sums += s_b
        touched = c_b > 0
        centroids[touched] = sums[touched] / counts[touched, None]

        # Scikit-learn style reassignment of starving centroids from high-loss batch samples
        if reassignment_ratio > 0 and (step + 1) % 5 == 0 and cur_b >= 16:
            max_cnt = float(counts.max().item())
            low_mask = counts < (reassignment_ratio * max_cnt)
            n_low = int(low_mask.sum().item())
            if n_low > 0:
                n_replace = min(n_low, max(1, cur_b // 8))
                low_ids = torch.nonzero(low_mask, as_tuple=False).squeeze(1)[:n_replace]
                # Pick farthest points in batch
                _, far_pos = torch.topk(sq_d, k=n_replace, largest=True)
                new_pts = xb[far_pos].to(torch.float32)
                mean_cnt = max(1.0, float(counts.mean().item()) * 0.1)
                centroids[low_ids] = new_pts
                counts[low_ids] = mean_cnt
                sums[low_ids] = new_pts * mean_cnt
                n_splits += n_replace

        done_rows += cur_b
        step += 1

    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0
    return RunResult(
        method=f"Sculley-MBKM(B={batch_size})",
        centroids=centroids,
        labels=None,
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=k * 4,
        n_splits=n_splits,
    )
