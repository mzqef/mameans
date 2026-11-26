"""One-shot warmup of every backend so the first measured run is not paying JIT costs."""

from __future__ import annotations

import torch


def warmup(device: str | torch.device = "cuda") -> None:
    from mameans import MAMeans, MAMeansConfig, fit_flash_kmeans, fit_geometric_kmeans, fit_lloyd, fit_meta_emeans, fit_official_emeans

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    x = torch.randn(2048, 64, device=dev)
    _ = fit_lloyd(x, 32, nepochs=1, init="random", precision="torch_fp32", seed=0)
    _ = fit_meta_emeans(x, 32, nepochs=0.5, precision="torch_fp32", seed=0)
    try:
        _ = fit_official_emeans(x, 32, nepochs=0.5, seed=0)
    except Exception:
        pass
    if dev.type == "cuda":
        try:
            _ = fit_flash_kmeans(x, 32, niter=1, seed=0)
        except Exception:
            pass
    for variant in ("elkan", "hamerly", "ball"):
        _ = fit_geometric_kmeans(x, 32, nepochs=2, variant=variant, seed=0)
    _ = MAMeans(64, 32, MAMeansConfig(nepochs=0.5, precision="torch_fp32", max_tiles=1024, enable_hetero_cpu_shadow=False, seed=0)).fit(x)
    if dev.type == "cuda":
        _ = MAMeans(64, 32, MAMeansConfig(nepochs=0.5, precision="bf16", max_tiles=1024, enable_hetero_cpu_shadow=False, seed=0)).fit(x)
    torch.cuda.empty_cache() if dev.type == "cuda" else None
