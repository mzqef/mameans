from __future__ import annotations

import math
import time

import torch

from ..config import EMEANS_SPLIT_EPSILON, RunResult
from ..kernels import flash_assign_top1, reduce_batch_stats_basic


@torch.no_grad()
def greedy_kmeans_plusplus_init(
    x: torch.Tensor,
    k: int,
    seed: int = 42,
    n_local_trials: int | None = None,
    max_init_samples: int = 65536,
) -> tuple[torch.Tensor, int]:
    """Scikit-learn style Greedy k-means++ initialization (capped sample for tractability at large n)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    n, d = x.shape
    if n > max_init_samples:
        sub_idx = torch.randperm(n, generator=g)[:max_init_samples].to(x.device)
        xs = x[sub_idx].to(torch.float32)
    else:
        xs = x.to(torch.float32)

    m = xs.shape[0]
    if n_local_trials is None:
        n_local_trials = 2 + int(math.log(max(2, k)))

    centers = torch.empty((k, d), device=x.device, dtype=torch.float32)
    first = int(torch.randint(0, m, (1,), generator=g).item())
    centers[0] = xs[first]

    x_norm = (xs * xs).sum(dim=1)
    c0_norm = (centers[0] * centers[0]).sum()
    closest_dist_sq = torch.clamp_min(x_norm + c0_norm - 2.0 * (xs @ centers[0]), 0.0)
    current_pot = float(closest_dist_sq.sum().item())
    dist_evals = m

    for c_id in range(1, k):
        probs = closest_dist_sq / max(current_pot, 1e-12)
        cand_ids = torch.multinomial(probs.cpu(), n_local_trials, replacement=True, generator=g).to(x.device)
        cands = xs[cand_ids]  # (L, d)
        cand_norms = (cands * cands).sum(dim=1)  # (L,)
        # (L, m) distances
        d_cand = torch.clamp_min(cand_norms[:, None] + x_norm[None, :] - 2.0 * (cands @ xs.T), 0.0)
        dist_evals += n_local_trials * m
        new_dists = torch.minimum(closest_dist_sq[None, :], d_cand)
        pots = new_dists.sum(dim=1)
        best_local = int(torch.argmin(pots).item())
        centers[c_id] = cands[best_local]
        closest_dist_sq = new_dists[best_local]
        current_pot = float(pots[best_local].item())

    return centers, dist_evals


@torch.no_grad()
def fit_lloyd(
    x: torch.Tensor,
    k: int,
    nepochs: int = 25,
    init: str = "random",
    precision: str = "bf16",
    chunk_size: int = 65536,
    revive_empty: bool = True,
    seed: int = 42,
) -> RunResult:
    """Flash-KMeans style chunked exact full-batch Lloyd's algorithm."""
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()

    n, d = x.shape
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    dist_evals = 0

    if init == "kmeans++":
        centroids, init_evals = greedy_kmeans_plusplus_init(x, k, seed=seed)
        dist_evals += init_evals
    else:
        perm = torch.randperm(n, generator=g)[:k].to(x.device)
        centroids = x[perm].to(torch.float32).clone()

    use_bf16 = precision == "bf16" and x.is_cuda
    x_cast = x.to(torch.bfloat16) if use_bf16 else x.to(torch.float32)
    xf_for_norm = x_cast.to(torch.float32)
    x_norm = (xf_for_norm * xf_for_norm).sum(dim=1)

    total_counts = torch.zeros(k, device=x.device, dtype=torch.float32)
    total_sums = torch.zeros((k, d), device=x.device, dtype=torch.float32)
    chunk_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)
    labels = torch.empty(n, device=x.device, dtype=torch.int64)
    n_splits = 0

    sign = torch.ones(d, device=x.device, dtype=torch.float32)
    sign[1::2] = -1.0
    offset = EMEANS_SPLIT_EPSILON * sign

    for _ in range(nepochs):
        total_counts.zero_()
        total_sums.zero_()
        for r0 in range(0, n, chunk_size):
            r1 = min(r0 + chunk_size, n)
            idx, sq_d = flash_assign_top1(
                x[r0:r1],
                centroids,
                precision=precision,
                x_cast_cached=x_cast[r0:r1],
                x_norm_cached=x_norm[r0:r1],
            )
            labels[r0:r1] = idx
            c_part, s_part, _ = reduce_batch_stats_basic(x[r0:r1], idx, sq_d, k, sums_buf=chunk_sums)
            total_counts += c_part
            total_sums += s_part
        dist_evals += n * k

        occupied = total_counts > 0
        centroids[occupied] = total_sums[occupied] / total_counts[occupied, None]

        if revive_empty and (~occupied).any() and occupied.any():
            dead_idx = torch.nonzero(~occupied, as_tuple=False).squeeze(1)
            live_idx = torch.nonzero(occupied, as_tuple=False).squeeze(1)
            nsplit = min(dead_idx.numel(), live_idx.numel())
            if nsplit > 0:
                probs = (total_counts[live_idx] / total_counts[live_idx].sum()).cpu()
                chosen = torch.multinomial(probs, nsplit, replacement=False, generator=g).to(x.device)
                donors = live_idx[chosen]
                targets = dead_idx[:nsplit]
                base_c = centroids[donors]
                centroids[donors] = base_c * (1.0 - offset)
                centroids[targets] = base_c * (1.0 + offset)
                n_splits += nsplit

    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0
    return RunResult(
        method=f"Lloyd-{init}({nepochs}ep)",
        centroids=centroids,
        labels=labels,
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=k * 4,  # only per-cluster count vector
        n_splits=n_splits,
    )
