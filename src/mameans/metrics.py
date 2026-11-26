from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EvalMetrics:
    train_mse: float
    test_mse: float
    dead_clusters: int
    dead_fraction: float
    imbalance_factor: float


@torch.no_grad()
def exact_mse_and_counts(
    x: torch.Tensor,
    centroids: torch.Tensor,
    row_chunk: int = 16384,
    col_chunk: int = 4096,
) -> tuple[float, torch.Tensor]:
    """Compute exact double-precision MSE and cluster assignment counts (matching Meta e-means Appendix J.2)."""
    n, _ = x.shape
    k = centroids.shape[0]
    c64 = centroids.to(dtype=torch.float64)
    c_norm = (c64 * c64).sum(dim=1)  # (k,)
    counts = torch.zeros(k, device=x.device, dtype=torch.int64)
    total_sq_err = torch.zeros((), device=x.device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        xb = x[r0:r1].to(dtype=torch.float64)
        x_norm = (xb * xb).sum(dim=1)  # (m,)

        best_score = torch.full((r1 - r0,), float("inf"), device=x.device, dtype=torch.float64)
        best_idx = torch.zeros((r1 - r0,), device=x.device, dtype=torch.int64)

        for c0 in range(0, k, col_chunk):
            c1 = min(c0 + col_chunk, k)
            cb = c64[c0:c1]
            # score = ||c||^2 - 2 x . c
            scores = c_norm[c0:c1].unsqueeze(0) - 2.0 * (xb @ cb.T)
            min_s, min_j = scores.min(dim=1)
            better = min_s < best_score
            best_score = torch.where(better, min_s, best_score)
            best_idx = torch.where(better, min_j + c0, best_idx)

        sq_dist = torch.clamp_min(x_norm + best_score, 0.0)
        total_sq_err += sq_dist.sum()
        counts.scatter_add_(0, best_idx, torch.ones_like(best_idx))

    mse = float((total_sq_err / max(1, n)).item())
    return mse, counts


@torch.no_grad()
def evaluate_clustering(
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    centroids: torch.Tensor,
    max_train_eval: int = 200_000,
) -> EvalMetrics:
    """Evaluate centroids in FP64 on train (up to 200k subset, matching Meta Table 1) and full test set."""
    n_train = x_train.shape[0]
    k = centroids.shape[0]
    if n_train > max_train_eval:
        # Deterministic strided/prefix slice (data is already shuffled in make_dataset)
        x_tr_sub = x_train[:max_train_eval]
    else:
        x_tr_sub = x_train

    train_mse, counts = exact_mse_and_counts(x_tr_sub, centroids)
    test_mse, _ = exact_mse_and_counts(x_test, centroids)

    # Meta e-means definition: dead cluster has < max(1, 0.001 * (N_eval / k)) assigned points
    n_eval = x_tr_sub.shape[0]
    dead_thresh = max(1.0, 1e-3 * (n_eval / max(1, k)))
    dead_clusters = int((counts.to(torch.float64) < dead_thresh).sum().item())
    probs = counts.to(torch.float64) / max(1, n_eval)
    imbalance = float((k * (probs * probs).sum()).item())

    return EvalMetrics(
        train_mse=train_mse,
        test_mse=test_mse,
        dead_clusters=dead_clusters,
        dead_fraction=dead_clusters / max(1, k),
        imbalance_factor=imbalance,
    )
