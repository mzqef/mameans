from __future__ import annotations

import time

import torch

from ..config import RunResult


def official_emeans_available() -> bool:
    try:
        from faiss.contrib.e_means import Emeans  # noqa: F401

        return True
    except Exception:
        return False


def fit_official_emeans(
    x: torch.Tensor,
    k: int,
    nepochs: float = 5.0,
    seed: int = 42,
    assignment_backend: str = "auto",
    batch_size: int | None = None,
) -> RunResult:
    """Official Meta FAIR ``faiss.contrib.e_means.Emeans`` baseline.

    This is the shipped upstream implementation of arXiv:2611.09501
    (``E-Means: Scaling Laws for Mini-Batch K-Means``), used alongside the
    operator-neutral port in :func:`mameans.fit_meta_emeans`.
    """
    try:
        from faiss.contrib.e_means import Emeans
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("faiss >= 1.16 with contrib.e_means is required") from exc

    if x.device.type != "cuda":
        x = x.to("cpu")
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()
    em = Emeans(
        int(x.shape[1]),
        int(k),
        nepochs=float(nepochs),
        seed=int(seed),
        batch_size=batch_size,
        assignment_backend=assignment_backend,
        capture_assignments=False,
    )
    centroids, _labels = em.train(x)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0

    n = int(x.shape[0])
    recipe = dict(em.recipe or {})
    return RunResult(
        method=f"Official Meta e-means ({nepochs}ep)",
        centroids=centroids.detach().to(torch.float32),
        labels=None,
        wall_time_sec=wall,
        distance_evals=int(round(n * float(nepochs))) * int(k),
        memory_table_bytes=int(k * x.shape[1] * 4),
        extra={
            "batch_size": recipe.get("batch_size"),
            "alpha0": recipe.get("alpha0"),
            "assignment_backend": em.assignment_recipe or recipe.get("assignment_backend"),
            "objective": float(em.obj[-1]) if em.obj is not None and len(em.obj) > 0 else None,
            "n_splits": int(getattr(em, "n_splits", 0)),
        },
    )
