from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ClusteringDataset:
    name: str
    x_train: torch.Tensor
    x_val: torch.Tensor
    x_test: torch.Tensor
    k: int
    true_centers: torch.Tensor | None = None


def make_dataset(
    kind: str,
    n_train: int = 200_000,
    n_eval: int = 20_000,
    d: int = 128,
    k: int = 1024,
    seed: int = 0,
    device: str = "cuda",
) -> ClusteringDataset:
    """Generate synthetic & realistic embedding benchmarks aligned with Meta e-means (arXiv:2611.09501)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    n_total = n_train + 2 * n_eval

    if kind == "gaussian_balanced":
        # Exact Meta e-means Appendix D.2: sigma_w^2 = 1/3, sigma_mu^2 = 2/3
        sigma_mu = (2.0 / 3.0) ** 0.5
        sigma_w = (1.0 / 3.0) ** 0.5
        centers = torch.randn((k, d), generator=g, dtype=torch.float32) * sigma_mu
        ids = torch.randint(0, k, (n_total,), generator=g)
        x = centers[ids] + torch.randn((n_total, d), generator=g, dtype=torch.float32) * sigma_w

    elif kind == "gaussian_zipf":
        # Exact Meta e-means Appendix D.2 Zipf-weighted GMM: p_g proportional to 1 / g
        sigma_mu = (2.0 / 3.0) ** 0.5
        sigma_w = (1.0 / 3.0) ** 0.5
        centers = torch.randn((k, d), generator=g, dtype=torch.float32) * sigma_mu
        ranks = torch.arange(1, k + 1, dtype=torch.float64)
        probs = (1.0 / ranks)
        probs = (probs / probs.sum()).to(torch.float32)
        ids = torch.multinomial(probs, n_total, replacement=True, generator=g)
        x = centers[ids] + torch.randn((n_total, d), generator=g, dtype=torch.float32) * sigma_w

    elif kind == "stretched_embedding":
        # Realistic transformer-like embedding distribution:
        # Hierarchical macro-topics -> elongated anisotropic sub-clusters with power-law spectrum i^-1
        n_macro = max(8, k // 16)
        macro_centers = torch.randn((n_macro, d), generator=g, dtype=torch.float32) * 0.9
        macro_of_cluster = torch.randint(0, n_macro, (k,), generator=g)
        idx = torch.arange(1, d + 1, dtype=torch.float32)
        spectrum = idx.pow(-1.0)
        spectrum = (spectrum * (d / spectrum.sum())).sqrt()

        sub_offsets = torch.randn((k, d), generator=g, dtype=torch.float32) * (0.45 * spectrum)
        centers = macro_centers[macro_of_cluster] + sub_offsets
        # Log-normal cluster popularities + per-cluster anisotropic spread
        pop = torch.exp(torch.randn((k,), generator=g) * 0.85)
        pop = pop / pop.sum()
        cluster_scales = 0.18 + 0.25 * torch.rand((k, 1), generator=g)
        ids = torch.multinomial(pop, n_total, replacement=True, generator=g)
        noise = torch.randn((n_total, d), generator=g, dtype=torch.float32) * spectrum
        x = centers[ids] + noise * cluster_scales[ids]

    elif kind == "multiscale_trap":
        # High-dimensional generalization of Meta e-means local-minima traps:
        # Half the true clusters live inside tight dense super-blobs (attracting excess initial seeds),
        # while the other half are well-separated medium/wide clusters that get starved of centroids!
        k_dense_super = max(4, k // 32)
        k_in_super = k // 2
        k_isolated = k - k_in_super

        super_centers = torch.randn((k_dense_super, d), generator=g, dtype=torch.float32) * 1.4
        super_assign = torch.arange(k_in_super) % k_dense_super
        dense_centers = super_centers[super_assign] + torch.randn((k_in_super, d), generator=g) * 0.08
        iso_centers = torch.randn((k_isolated, d), generator=g, dtype=torch.float32) * 1.8 + 2.5
        centers = torch.cat([dense_centers, iso_centers], dim=0)

        # Dense super-blobs contain 65% of points -> random initialization puts ~65% of centroids
        # inside tiny 0.08-radius regions while isolated wide clusters lack centroids!
        weights = torch.empty(k, dtype=torch.float32)
        weights[:k_in_super] = 0.65 / max(1, k_in_super)
        weights[k_in_super:] = 0.35 / max(1, k_isolated)
        spreads = torch.empty((k, 1), dtype=torch.float32)
        spreads[:k_in_super] = 0.06
        spreads[k_in_super:] = 0.38

        ids = torch.multinomial(weights, n_total, replacement=True, generator=g)
        x = centers[ids] + torch.randn((n_total, d), generator=g, dtype=torch.float32) * spreads[ids]

    else:
        raise ValueError(f"Unknown dataset kind: {kind}")

    perm = torch.randperm(n_total, generator=g)
    x = x[perm].contiguous()
    x_train = x[:n_train].to(device=device, non_blocking=True).contiguous()
    x_val = x[n_train : n_train + n_eval].to(device=device, non_blocking=True).contiguous()
    x_test = x[n_train + n_eval :].to(device=device, non_blocking=True).contiguous()
    centers_dev = centers.to(device=device) if centers is not None else None
    return ClusteringDataset(
        name=f"{kind}(n={n_train},d={d},k={k})",
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        k=k,
        true_centers=centers_dev,
    )
