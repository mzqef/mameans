from __future__ import annotations

import time

import torch

from ..config import EMEANS_SPLIT_EPSILON, RunResult, resolve_emeans_recipe
from ..kernels import flash_assign_top1, reduce_batch_stats_basic


@torch.no_grad()
def fit_srmbatch_kmeans(
    x: torch.Tensor,
    k: int,
    nepochs: float = 3.0,
    batch_size: int | None = None,
    staleness_Keep: float = 0.02,
    precision: str = "bf16",
    seed: int = 42,
) -> RunResult:
    """Staleness-Reduction Mini-Batch K-Means (Zhu et al., IEEE TNNLS 2024, `srmbatch`).

    Represents the O(n)-table Memory-Augmented paradigm: stores every sample's last cluster
    assignment `prev_labels[0..n-1]` (an O(n) table that grows linearly with dataset size!),
    subtracting stale assignments when revisiting samples so only each sample's most recent
    assignment participates in (S_j, N_j).
    """
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()

    n, d = x.shape
    if batch_size is None:
        batch_size, _, _ = resolve_emeans_recipe(n, k, d, nepochs, batch_law="auto")

    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)
    init_idx = torch.randperm(n, generator=g_cpu)[:k].to(x.device)
    centroids = x[init_idx].to(torch.float32).clone()

    # O(n) per-sample assignment memory table (-1 = never assigned yet)
    prev_labels = torch.full((n,), -1, device=x.device, dtype=torch.int32)
    counts = torch.full((k,), staleness_Keep, device=x.device, dtype=torch.float32)
    sums = centroids * staleness_Keep

    use_bf16 = precision == "bf16" and x.is_cuda
    x_cast = x.to(torch.bfloat16) if use_bf16 else x.to(torch.float32)
    xf_norm = x_cast.to(torch.float32)
    x_norm = (xf_norm * xf_norm).sum(dim=1)

    total_rows = int(round(nepochs * n))
    done_rows = 0
    dist_evals = 0
    n_splits = 0
    batch_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)
    old_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)

    sign = torch.ones(d, device=x.device, dtype=torch.float32)
    sign[1::2] = -1.0
    offset = EMEANS_SPLIT_EPSILON * sign

    step = 0
    while done_rows < total_rows:
        # srmbatch uses sequential block traversal over pre-shuffled dataset to maximize memory bandwidth
        pos = done_rows % n
        cur_b = min(batch_size, total_rows - done_rows, n - pos)

        xb = x[pos : pos + cur_b]
        xc = x_cast[pos : pos + cur_b]
        xn = x_norm[pos : pos + cur_b]

        new_labels, sq_d = flash_assign_top1(xb, centroids, precision=precision, x_cast_cached=xc, x_norm_cached=xn)
        dist_evals += cur_b * k

        # Subtract stale contributions of previously visited samples in this slice
        old_lbl = prev_labels[pos : pos + cur_b]
        has_old = old_lbl >= 0
        if has_old.any():
            valid_old = old_lbl[has_old].to(torch.int64)
            xb_old = xb[has_old].to(torch.float32)
            old_cnt = torch.bincount(valid_old, minlength=k).to(torch.float32)
            old_sums.zero_()
            old_sums.index_add_(0, valid_old, xb_old)
            counts = torch.clamp_min(counts - old_cnt, 0.0)
            sums = sums - old_sums

        c_new, s_new, _ = reduce_batch_stats_basic(xb, new_labels, sq_d, k, sums_buf=batch_sums)
        counts += c_new
        sums += s_new
        prev_labels[pos : pos + cur_b] = new_labels.to(torch.int32)

        occupied = counts > 1e-4
        centroids[occupied] = sums[occupied] / counts[occupied, None]

        #Revive empty clusters if any appear
        if (step + 1) % 5 == 0:
            thresh = 0.05 * float(counts.mean().item())
            dead = counts < thresh
            live = (~dead) & (counts > 1.0)
            nsplit = min(int(dead.sum().item()), int(live.sum().item()))
            if nsplit > 0:
                live_ids = torch.nonzero(live, as_tuple=False).squeeze(1)
                dead_ids = torch.nonzero(dead, as_tuple=False).squeeze(1)[:nsplit]
                probs = (counts[live_ids] / counts[live_ids].sum()).cpu()
                pick = torch.multinomial(probs, nsplit, replacement=False, generator=g_cpu).to(x.device)
                donors = live_ids[pick]
                c_don = centroids[donors]
                half_n = counts[donors] * 0.5
                centroids[donors] = c_don * (1.0 - offset)
                centroids[dead_ids] = c_don * (1.0 + offset)
                counts[donors] = half_n
                counts[dead_ids] = half_n
                sums[donors] = centroids[donors] * half_n[:, None]
                sums[dead_ids] = centroids[dead_ids] * half_n[:, None]
                n_splits += nsplit

        done_rows += cur_b
        step += 1

    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0
    return RunResult(
        method=f"SR-MBKM-O(n)(B={batch_size})",
        centroids=centroids,
        labels=prev_labels.to(torch.int64),
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=n * 4 + k * 4,  # O(n) int32 table!
        n_splits=n_splits,
    )
