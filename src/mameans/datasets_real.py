from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .datasets import ClusteringDataset

# ---------------------------------------------------------------------------
# Registry of public real-world embedding benchmarks.
#
# `benchmarks/prepare_real_datasets.py` downloads and converts each entry into
# `<data-root>/processed/<key>/{base.npy,query.npy,meta.json}` where the arrays
# are C-order float32 memory maps.  Nothing in this module performs network I/O.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealDatasetSpec:
    key: str
    display_name: str
    dim: int
    url: str
    kind: str
    approx_bytes: int
    note: str = ""
    extra_urls: tuple[tuple[str, str], ...] = field(default_factory=tuple)


REAL_DATASETS: dict[str, RealDatasetSpec] = {
    "sift1m": RealDatasetSpec(
        key="sift1m",
        display_name="SIFT1M (128d, 1M base / 10k query)",
        dim=128,
        url="https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs",
        kind="sift_fvecs",
        approx_bytes=516_000_000,
        note="TEXMEX SIFT1M mirrored on the Hugging Face Hub (fvecs base + query + official ivecs ground truth).",
        extra_urls=(
            ("query", "https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs"),
            ("groundtruth", "https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs"),
        ),
    ),
    "deep10m": RealDatasetSpec(
        key="deep10m",
        display_name="Deep10M (Deep1B 10M subset, 96d / 10k query)",
        dim=96,
        url="https://ann-benchmarks.com/deep-image-96-angular.hdf5",
        kind="deep_hdf5",
        approx_bytes=3_848_008_288,
        note="ANN-Benchmarks deep-image-96-angular: 9.99M train (Deep1B base subset), 10k test queries.",
    ),
    "imagenet-clip": RealDatasetSpec(
        key="imagenet-clip",
        display_name="ImageNet-1.28M SigLIP/CLIP (768d)",
        dim=768,
        url="https://huggingface.co/datasets/mlnomad/imagenet-1k-224-clip-embeddings/resolve/main/train_embeddings.npz",
        kind="imagenet_npz",
        approx_bytes=3_426_505_979,
        note="Precomputed L2-normalised SigLIP-base-patch16-224 image embeddings for all 1,281,167 ImageNet-1k train images.",
    ),
    "cohere10m": RealDatasetSpec(
        key="cohere10m",
        display_name="Cohere-10M (768d, 10M base / 1k query)",
        dim=768,
        url="https://huggingface.co/datasets/makneeee/cohere_large_10m/resolve/main/fbin/base.fbin",
        kind="cohere_fbin",
        approx_bytes=30_720_000_008,
        note="Cohere Wikipedia v3 10M x 768 fbin. The preprocessor downloads a deterministic strided subset (default 1M vectors) via HTTP ranges.",
        extra_urls=(
            (
                "queries",
                "https://huggingface.co/datasets/makneeee/cohere_large_10m/resolve/main/fbin/queries.fbin",
            ),
        ),
    ),
    "nyc-taxi-4d": RealDatasetSpec(
        key="nyc-taxi-4d",
        display_name="NYC-Taxi-20M (4d, 20M base / 10k query)",
        dim=4,
        url="https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2015-01.parquet",
        kind="nyc_taxi_parquet",
        approx_bytes=326_576_854,
        note="Official NYC TLC Yellow Taxi 2015-01 & 2015-02 continuous 4D trip telemetry [duration_min, distance_mi, fare_usd, tip_usd], z-scored FP32 (20M train / 10k query).",
        extra_urls=(
            ("feb", "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2015-02.parquet"),
        ),
    ),
}

PROCESSED_ARRAYS = ("base", "query")


def default_data_root() -> Path:
    env = os.environ.get("MAMEANS_DATA")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "data"


def dataset_dir(key: str, root: str | Path | None = None) -> Path:
    root = Path(root) if root is not None else default_data_root()
    return root / "processed" / key


def is_prepared(key: str, root: str | Path | None = None) -> bool:
    d = dataset_dir(key, root)
    return all((d / f"{name}.npy").exists() for name in PROCESSED_ARRAYS) and (d / "meta.json").exists()


def read_meta(key: str, root: str | Path | None = None) -> dict:
    with open(dataset_dir(key, root) / "meta.json", encoding="utf-8") as f:
        return json.load(f)


def load_real_base(key: str, root: str | Path | None = None) -> np.memmap:
    """Open the raw (unshuffled) float32 base matrix as a read-only memory map."""
    path = dataset_dir(key, root) / "base.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python benchmarks/prepare_real_datasets.py --datasets {key}` first."
        )
    return np.load(path, mmap_mode="r")


def load_real_queries(key: str, root: str | Path | None = None) -> np.ndarray:
    path = dataset_dir(key, root) / "query.npy"
    arr = np.load(path)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _gather_rows(base: np.memmap, ids: np.ndarray) -> torch.Tensor:
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    rows = np.empty((len(sorted_ids), base.shape[1]), dtype=np.float32)
    step = 65_536
    for start in range(0, len(sorted_ids), step):
        stop = min(start + step, len(sorted_ids))
        rows[start:stop] = base[sorted_ids[start:stop]]
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return torch.from_numpy(rows[inv])


def load_real_dataset(
    key: str,
    root: str | Path | None = None,
    n_train: int | None = 1_000_000,
    n_val: int = 10_000,
    n_test: int = 10_000,
    seed: int = 0,
    device: str | torch.device = "cuda",
) -> ClusteringDataset:
    """Split a prepared real benchmark into deterministic train / val / test tensors.

    Rows are partitioned by a seeded permutation of the base matrix.  ``n_train=None``
    uses every remaining row (useful for the 10M-scale run).
    """
    base = load_real_base(key, root)
    n_base, dim = base.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_base)

    if n_test + n_val >= n_base:
        raise ValueError(f"{key}: base has {n_base} rows, cannot hold val+test={n_val + n_test}")
    test_ids = perm[:n_test]
    val_ids = perm[n_test:n_test + n_val]
    pool = perm[n_test + n_val:]
    if n_train is None:
        train_ids = pool
    else:
        # small bases (e.g. SIFT1M with val/test held out) use every remaining row
        train_ids = pool[: min(n_train, len(pool))]

    x_train = _gather_rows(base, train_ids).to(device=device, non_blocking=True).contiguous()
    x_val = _gather_rows(base, val_ids).to(device=device, non_blocking=True).contiguous()
    x_test = _gather_rows(base, test_ids).to(device=device, non_blocking=True).contiguous()
    return ClusteringDataset(
        name=f"{key}(n={len(train_ids)},d={dim})",
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        k=0,
        true_centers=None,
    )


@torch.no_grad()
def exact_topk_groundtruth(
    base: np.memmap,
    queries: np.ndarray,
    k: int = 10,
    device: str | torch.device = "cuda",
    row_chunk: int | None = None,
    exclude_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Exact brute-force squared-L2 top-k over the full base matrix.

    Returns an int64 array (n_queries, k) of base row ids.  Uses the same
    squared-L2 expansion as the rest of the package (||x||^2 - 2 x.c + ||c||^2).
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    q = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).to(dev)
    q_norm = (q * q).sum(dim=1)
    n_base, dim = base.shape
    assert q.shape[1] == dim

    if row_chunk is None:
        # keep the (n_queries, chunk) score buffer around 64M elements
        row_chunk = int(max(4096, min(131_072, 64_000_000 // max(1, q.shape[0]))))
    best_d = torch.full((q.shape[0], k), float("inf"), device=dev, dtype=torch.float32)
    best_i = torch.full((q.shape[0], k), -1, device=dev, dtype=torch.int64)
    q_rows = torch.arange(q.shape[0], device=dev)
    for start in range(0, n_base, row_chunk):
        stop = min(start + row_chunk, n_base)
        xb = torch.from_numpy(np.array(base[start:stop], dtype=np.float32, copy=True)).to(dev)
        scores = q_norm[:, None] + (xb * xb).sum(dim=1)[None, :] - 2.0 * (q @ xb.T)
        if exclude_ids is not None:
            rel = torch.from_numpy(exclude_ids).to(dev) - start
            hit = (rel >= 0) & (rel < (stop - start))
            if hit.any():
                scores[q_rows[hit], rel[hit]] = float("inf")
        d_chunk, i_chunk = torch.topk(scores, k=min(k, scores.shape[1]), dim=1, largest=False)
        i_chunk = i_chunk + start
        merged_d = torch.cat([best_d, d_chunk], dim=1)
        merged_i = torch.cat([best_i, i_chunk], dim=1)
        best_d, sel = torch.topk(merged_d, k=k, dim=1, largest=False)
        best_i = torch.gather(merged_i, 1, sel)
    return best_i.cpu().numpy().astype(np.int64)


def ivf_recall_at_k(
    base: np.memmap | np.ndarray,
    queries: np.ndarray,
    groundtruth: np.ndarray,
    centroids: torch.Tensor | np.ndarray,
    nprobe: int | tuple[int, ...] = 16,
    k: int = 10,
    exclude_ids: np.ndarray | None = None,
) -> dict[str, float | int]:
    """FAISS IVF-Flat Recall@k using a *given* k-means partition as coarse quantizer.

    The IVF lists are exactly the Voronoi cells of ``centroids`` (no extra
    training), so the metric isolates coarse-partition quality rather than
    conflating it with FAISS's own k-means.
    """
    import faiss  # imported lazily: only real-data evaluation needs it

    if isinstance(centroids, torch.Tensor):
        cents = centroids.detach().to("cpu", dtype=torch.float32).contiguous().numpy()
    else:
        cents = np.ascontiguousarray(centroids, dtype=np.float32)
    xb = base if isinstance(base, np.ndarray) else np.asarray(base)
    xb = np.ascontiguousarray(xb, dtype=np.float32)
    xq = np.ascontiguousarray(queries, dtype=np.float32)
    nlist = int(cents.shape[0])

    quantizer = faiss.IndexFlatL2(cents.shape[1])
    index = faiss.IndexIVFFlat(quantizer, cents.shape[1], nlist, faiss.METRIC_L2)
    quantizer.add(cents)
    index.is_trained = True
    index.add(xb)

    probes = (nprobe,) if isinstance(nprobe, int) else tuple(nprobe)
    out: dict[str, float | int] = {"nlist": nlist, "k": k}
    fetch = k if exclude_ids is None else k + 1
    for p in probes:
        index.nprobe = int(p)
        _, ids = index.search(xq, fetch)
        if exclude_ids is not None:
            filtered = np.full((ids.shape[0], k), -1, dtype=ids.dtype)
            for row, (found, own) in enumerate(zip(ids, exclude_ids)):
                keep = found[found != own][:k]
                filtered[row, : len(keep)] = keep
            ids = filtered
        hits = 0
        total = 0
        for row, gt in zip(ids, groundtruth):
            valid = set(int(v) for v in gt)
            hits += sum(1 for v in row if int(v) in valid)
            total += len(valid)
        out[f"recall@{k}@nprobe{p}"] = hits / max(1, total)
    return out


def query_exclude_ids(key: str, root: str | Path | None = None) -> np.ndarray | None:
    path = dataset_dir(key, root) / "query_base_ids.npy"
    return np.load(path) if path.exists() else None


def build_groundtruth(
    key: str,
    root: str | Path | None = None,
    k: int = 10,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Compute (and cache) exact top-k ids for the prepared query set."""
    out = dataset_dir(key, root) / f"gt_top{k}.npy"
    if out.exists():
        return np.load(out)
    base = load_real_base(key, root)
    queries = load_real_queries(key, root)
    ids_path = dataset_dir(key, root) / "query_base_ids.npy"
    exclude = np.load(ids_path) if ids_path.exists() else None
    gt = exact_topk_groundtruth(base, queries, k=k, device=device, exclude_ids=exclude)
    np.save(out, gt)
    return gt


def describe_real_datasets(root: str | Path | None = None) -> list[dict]:
    rows = []
    for key, spec in REAL_DATASETS.items():
        entry = {
            "key": key,
            "name": spec.display_name,
            "dim": spec.dim,
            "prepared": is_prepared(key, root),
        }
        if entry["prepared"]:
            entry.update(read_meta(key, root))
        rows.append(entry)
    return rows
