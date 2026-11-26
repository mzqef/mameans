from __future__ import annotations

import importlib.util
import time

import torch

from ..config import RunResult


def flash_kmeans_available() -> bool:
    return importlib.util.find_spec("flash_kmeans") is not None


def fit_flash_kmeans(
    x: torch.Tensor,
    k: int,
    niter: int = 25,
    seed: int = 42,
    use_triton: bool = True,
) -> RunResult:
    """Official Flash-KMeans baseline (arXiv:2603.09229, ``svg-project/flash-kmeans``).

    The package's Triton kernels fuse distance computation with an online
    argmin and replace atomic centroid scatters with a sort-inverse segmented
    reduction.  ``niter`` is a fixed Lloyd-iteration budget.
    """
    try:
        from flash_kmeans import FlashKMeans
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("flash-kmeans is required: python -m pip install flash-kmeans") from exc

    device = x.device if x.is_cuda else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("flash-kmeans requires CUDA")
    if x.device != device:
        x = x.to(device)
    if x.is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    model = FlashKMeans(
        int(x.shape[1]),
        int(k),
        niter=int(niter),
        seed=int(seed),
        use_triton=bool(use_triton),
        device=device,
    )
    model.train(x)
    if x.is_cuda:
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0

    centroids = model.centroids_b
    if centroids is None:
        raise RuntimeError("flash-kmeans produced no centroids")
    cents = centroids.reshape(-1, int(x.shape[1])).to(torch.float32)
    n = int(x.shape[0])
    return RunResult(
        method=f"Flash-KMeans ({niter}it)",
        centroids=cents,
        labels=None,
        wall_time_sec=wall,
        distance_evals=int(niter) * n * int(k),
        memory_table_bytes=int(k * x.shape[1] * 4),
        extra={"use_triton": bool(getattr(model, "use_triton", use_triton))},
    )
