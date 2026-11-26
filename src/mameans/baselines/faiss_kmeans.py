from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ..config import RunResult


def faiss_gpu_available() -> bool:
    try:
        import faiss

        return hasattr(faiss, "StandardGpuResources") and int(faiss.get_num_gpus()) > 0
    except Exception:
        return False


def _as_numpy(x: torch.Tensor) -> np.ndarray:
    if x.is_cuda:
        return x.detach().to("cpu", torch.float32).contiguous().numpy()
    return x.detach().to(torch.float32).contiguous().numpy()


def fit_faiss_kmeans(
    x: torch.Tensor,
    k: int,
    nepochs: int = 25,
    seed: int = 42,
    use_gpu: bool = False,
    precision: str = "fp32",
) -> RunResult:
    """Official FAISS ``Kmeans`` (optionally ``GpuKmeans``) baseline.

    FAISS's default ``max_points_per_centroid=256`` silently subsamples the
    training set; we disable it so that every row is used, matching the other
    baselines.  ``nepochs`` maps to FAISS's integer ``niter``.
    """
    import faiss

    if use_gpu and not faiss_gpu_available():
        raise RuntimeError("faiss has no GPU support in this environment (install faiss-gpu-cu12)")
    if precision != "fp32":
        raise ValueError("FAISS Kmeans baseline only supports fp32")

    x_np = _as_numpy(x)
    n, d = x_np.shape
    niter = max(1, int(round(nepochs)))
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()
    km = faiss.Kmeans(
        d,
        k,
        niter=niter,
        verbose=False,
        gpu=bool(use_gpu),
        seed=int(seed),
        nredo=1,
        min_points_per_centroid=1,
        max_points_per_centroid=max(n, k),
    )
    km.train(x_np)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0

    centroids = torch.from_numpy(np.asarray(km.centroids, dtype=np.float32).copy()).to(x.device)
    backend = "GpuKmeans" if use_gpu else "faiss.Kmeans(CPU)"
    return RunResult(
        method=f"FAISS {backend} ({niter}it)",
        centroids=centroids,
        labels=None,
        wall_time_sec=wall,
        distance_evals=niter * n * k,
        memory_table_bytes=int(k * d * 4),
        extra={"backend": backend, "objective": float(km.obj[-1]), "niter": niter},
    )


def find_faiss_gpu_python() -> str | None:
    env = os.environ.get("MAMEANS_FAISS_GPU_PYTHON")
    candidates = [env] if env else []
    candidates += [
        str(Path.home() / ".venvs" / "faiss-gpu" / "bin" / "python"),
        "/usr/bin/python3",
        sys.executable,
    ]
    for cand in candidates:
        if not cand or not Path(cand).exists():
            continue
        probe = subprocess.run(
            [cand, "-c", "import faiss,sys; sys.exit(0 if faiss.get_num_gpus()>0 else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return cand
    return None


def fit_faiss_gpu_kmeans(
    x: torch.Tensor,
    k: int,
    nepochs: int = 25,
    seed: int = 42,
    python: str | None = None,
    x_path: Path | None = None,
) -> RunResult:
    """Official FAISS ``GpuKmeans`` executed in an isolated interpreter.

    ``faiss-gpu`` and ``faiss-cpu`` ship the same top-level package and cannot
    be imported in one process, so the GPU baseline runs through
    ``benchmarks/_faiss_gpu_worker.py`` while sharing an ``.npy`` memmap.
    """
    interp = python or find_faiss_gpu_python()
    if interp is None:
        raise RuntimeError(
            "no interpreter with faiss GPU support found; set MAMEANS_FAISS_GPU_PYTHON "
            "or create ~/.venvs/faiss-gpu with `pip install faiss-gpu-cu12`"
        )
    n, d = x.shape
    niter = max(1, int(round(nepochs)))
    tmp_files: list[Path] = []
    if x_path is None:
        shm = Path("/dev/shm")
        fd, name = tempfile.mkstemp(prefix="mameans_faiss_", suffix=".npy", dir=str(shm if os.access(shm, os.W_OK) else Path(tempfile.gettempdir())))
        os.close(fd)
        x_path = Path(name)
        np.save(x_path, _as_numpy(x))
        tmp_files.append(x_path)
    out_path = x_path.with_suffix(".faiss_gpu_centroids.npy")
    worker = Path(__file__).resolve().parents[3] / "benchmarks" / "_faiss_gpu_worker.py"
    if not worker.exists():
        worker = Path("benchmarks/_faiss_gpu_worker.py").resolve()
    cmd = [
        interp,
        str(worker),
        "--x",
        str(x_path),
        "--k",
        str(int(k)),
        "--niter",
        str(niter),
        "--seed",
        str(int(seed)),
        "--out",
        str(out_path),
    ]
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FAISS GpuKmeans worker failed: {proc.stderr[-2000:]}")
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    cents = torch.from_numpy(np.load(out_path).astype(np.float32)).to(x.device)
    for p in tmp_files + [out_path]:
        p.unlink(missing_ok=True)
    return RunResult(
        method=f"FAISS GpuKmeans ({niter}it)",
        centroids=cents,
        labels=None,
        wall_time_sec=float(payload["wall_time_sec"]),
        distance_evals=niter * n * int(k),
        memory_table_bytes=int(k * d * 4),
        extra={
            "backend": "faiss.Kmeans(gpu=True)",
            "objective": payload.get("objective"),
            "niter": niter,
            "interpreter": interp,
        },
    )
