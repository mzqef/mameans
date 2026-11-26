#!/usr/bin/env python
"""Download and preprocess the public real-world embedding benchmarks.

Examples
--------
    # everything (SIFT1M, Deep10M, ImageNet-1.28M, Cohere-10M subset)
    python benchmarks/prepare_real_datasets.py --datasets sift1m deep10m imagenet-clip cohere10m

    # just SIFT, six parallel HTTP/FTP ranges per file
    python benchmarks/prepare_real_datasets.py --datasets sift1m --connections 6

    python benchmarks/prepare_real_datasets.py --list

Each dataset lands in ``<data-root>/processed/<key>/`` as C-order float32
memory maps (``base.npy``, ``query.npy``) plus ``meta.json``.  Downloads are
resumable: completed 32/64 MiB range chunks are kept next to the destination
file and skipped on a re-run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mameans.datasets_real import (  # noqa: E402
    REAL_DATASETS,
    dataset_dir,
    default_data_root,
    describe_real_datasets,
)

USER_AGENT = "mameans-dataset-prep/1.0"
CHUNK_BYTES = 32 * 1024 * 1024


# ---------------------------------------------------------------------------
# Download helpers (parallel HTTP/FTP ranges through curl, resumable)
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def remote_size(url: str) -> int:
    out = _run(
        [
            "curl",
            "-sL",
            "-I",
            "--max-time",
            "120",
            "-A",
            USER_AGENT,
            url,
        ]
    )
    sizes = []
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if line.lower().startswith("content-length:"):
            sizes.append(int(line.split(":", 1)[1].strip()))
    if not sizes:
        raise RuntimeError(f"could not determine remote size for {url}: {out.stderr.decode()[:300]}")
    return sizes[-1]


def _fetch_range(url: str, path: Path, start: int, end: int, retries: int = 5) -> int:
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return expected
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        if path.exists():
            path.unlink()
        cmd = [
            "curl",
            "-sL",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "40",
            "--max-time",
            "1800",
            "-A",
            USER_AGENT,
            "-r",
            f"{start}-{end}",
            "-o",
            str(path),
            url,
        ]
        try:
            proc = _run(cmd, timeout=1900)
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode == 0 and path.exists() and path.stat().st_size == expected:
            return expected
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(
        f"failed to fetch bytes {start}-{end} of {url} after {retries} attempts "
        f"({proc.stderr.decode('utf-8', 'replace')[:300]})"
    )


def _download_ranges(url: str, ranges: list[tuple[int, int]], out_paths: list[Path], connections: int, label: str) -> None:
    t0 = time.time()
    done_before = sum(p.stat().st_size for p in out_paths if p.exists())
    total = sum(e - s + 1 for s, e in ranges)
    pending = [
        (s, e, p) for (s, e), p in zip(ranges, out_paths) if not (p.exists() and p.stat().st_size == e - s + 1)
    ]
    print(f"  [{label}] {len(pending)}/{len(ranges)} ranges pending, {total / 1e9:.2f} GB total")
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=connections) as ex:
        futures = {ex.submit(_fetch_range, url, p, s, e): (s, e, p) for s, e, p in pending}
        next_report = t0 + 10.0
        for fut in as_completed(futures):
            fut.result()
            now = time.time()
            if now >= next_report:
                got = sum(p.stat().st_size for p in out_paths if p.exists())
                rate = (got - done_before) / max(1e-6, now - t0)
                print(
                    f"  [{label}] {got / 1e9:6.2f}/{total / 1e9:6.2f} GB "
                    f"({100.0 * got / max(1, total):5.1f}%) {rate / 1e6:5.2f} MB/s"
                )
                next_report = now + 15.0
    got = sum(p.stat().st_size for p in out_paths if p.exists())
    if got != total:
        raise RuntimeError(f"[{label}] assembled {got} bytes, expected {total}")


def download_file(url: str, dest: Path, connections: int = 6, expected_size: int | None = None) -> Path:
    """Parallel, resumable download of a single URL."""
    if dest.exists():
        size = dest.stat().st_size
        if expected_size is None or size == expected_size:
            print(f"  [cache] {dest.name} ({size / 1e9:.2f} GB)")
            return dest
        dest.unlink()
    size = expected_size or remote_size(url)
    try:
        server_size = remote_size(url)
    except Exception as exc:
        print(f"  [warn] HEAD failed for {url}: {exc}; trusting {size} bytes")
        server_size = size
    if size != server_size:
        print(f"  [warn] registry size {size} != server size {server_size} for {url}; using the server value")
        size = server_size
    parts_dir = dest.parent / f".{dest.name}.parts"
    ranges = [(s, min(s + CHUNK_BYTES - 1, size - 1)) for s in range(0, size, CHUNK_BYTES)]
    out_paths = [parts_dir / f"part{i:05d}" for i in range(len(ranges))]
    _download_ranges(url, ranges, out_paths, connections, dest.name)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".assembling")
    with open(tmp, "wb") as out:
        for p in out_paths:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
    tmp.replace(dest)
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"  [done] {dest} ({dest.stat().st_size / 1e9:.2f} GB)")
    return dest


# ---------------------------------------------------------------------------
# Vector-format parsers
# ---------------------------------------------------------------------------


def _fvecs_to_npy(src: Path, dst: Path, dim: int) -> int:
    record = 4 + 4 * dim
    size = src.stat().st_size
    n = size // record
    assert n * record == size, f"{src}: size {size} is not a whole number of {dim}-d fvecs records"
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=(n, dim))
    buf = np.empty((min(n, 100_000), record), dtype=np.uint8)
    with open(src, "rb") as f:
        done = 0
        while done < n:
            rows = min(len(buf), n - done)
            raw = np.frombuffer(f.read(rows * record), dtype=np.uint8).reshape(rows, record)
            dims = raw[:, :4].copy().view(np.int32)
            if not np.all(dims == dim):
                raise ValueError(f"{src}: inconsistent fvecs dimension {sorted(set(dims.tolist()))[:4]}")
            out[done:done + rows] = raw[:, 4:].copy().view(np.float32).reshape(rows, dim)
            done += rows
    out.flush()
    return n


def _ivecs_to_npy(src: Path, dst: Path, dim: int) -> int:
    record = 4 + 4 * dim
    size = src.stat().st_size
    n = size // record
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.int32, shape=(n, dim))
    with open(src, "rb") as f:
        done = 0
        while done < n:
            rows = min(100_000, n - done)
            raw = np.frombuffer(f.read(rows * record), dtype=np.uint8).reshape(rows, record)
            out[done:done + rows] = raw[:, 4:].copy().view(np.int32).reshape(rows, dim)
            done += rows
    out.flush()
    return n


def _write_meta(out_dir: Path, key: str, dim: int, n_base: int, n_query: int, extra: dict) -> None:
    spec = REAL_DATASETS[key]
    meta = {
        "key": key,
        "display_name": spec.display_name,
        "dim": dim,
        "n_base": n_base,
        "n_query": n_query,
        "dtype": "float32",
        "metric": "l2",
        "source_url": spec.url,
        "source_note": spec.note,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta.update(extra)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Per-dataset builders
# ---------------------------------------------------------------------------


def build_sift(root: Path, connections: int, keep_raw: bool) -> None:
    out_dir = dataset_dir("sift1m", root)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = REAL_DATASETS["sift1m"]
    extra = dict(spec.extra_urls)
    raw = root / "raw" / "sift_base.fvecs"
    download_file(spec.url, raw, connections=connections, expected_size=spec.approx_bytes)
    q_raw = root / "raw" / "sift_query.fvecs"
    download_file(extra["query"], q_raw, connections=connections, expected_size=5_160_000)
    gt_raw = root / "raw" / "sift_groundtruth.ivecs"
    download_file(extra["groundtruth"], gt_raw, connections=connections, expected_size=4_040_000)
    n_base = _fvecs_to_npy(raw, out_dir / "base.npy", 128)
    n_query = _fvecs_to_npy(q_raw, out_dir / "query.npy", 128)
    _ivecs_to_npy(gt_raw, out_dir / "official_gt_100.npy", 100)
    _write_meta(out_dir, "sift1m", 128, n_base, n_query, {"official_groundtruth": "official_gt_100.npy"})
    if not keep_raw:
        for p in (raw, q_raw, gt_raw):
            p.unlink(missing_ok=True)


def build_deep(root: Path, connections: int, keep_raw: bool) -> None:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit("deep10m needs h5py: python -m pip install h5py") from exc
    out_dir = dataset_dir("deep10m", root)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = root / "raw" / "deep-image-96-angular.hdf5"
    download_file(REAL_DATASETS["deep10m"].url, raw, connections=connections,
                  expected_size=REAL_DATASETS["deep10m"].approx_bytes)
    with h5py.File(raw, "r") as f:
        train = f["train"]
        test = f["test"]
        n_base, dim = train.shape
        n_query = test.shape[0]
        print(f"  [parse] deep train={train.shape} test={test.shape}")
        out = np.lib.format.open_memmap(out_dir / "base.npy", mode="w+", dtype=np.float32, shape=(n_base, dim))
        step = 250_000
        for start in range(0, n_base, step):
            stop = min(start + step, n_base)
            out[start:stop] = train[start:stop]
        out.flush()
        q = np.lib.format.open_memmap(out_dir / "query.npy", mode="w+", dtype=np.float32, shape=(n_query, dim))
        q[:] = test[:]
        q.flush()
        if "neighbors" in f:
            np.save(out_dir / "official_gt_100.npy", np.asarray(f["neighbors"][:], dtype=np.int32))
    _write_meta(out_dir, "deep10m", dim, n_base, n_query, {"official_groundtruth": "official_gt_100.npy"})
    if not keep_raw:
        raw.unlink(missing_ok=True)


def build_imagenet_clip(root: Path, connections: int, keep_raw: bool, n_query_rows: int = 1000) -> None:
    out_dir = dataset_dir("imagenet-clip", root)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = root / "raw" / "imagenet_clip.npz"
    download_file(REAL_DATASETS["imagenet-clip"].url, raw, connections=connections,
                  expected_size=REAL_DATASETS["imagenet-clip"].approx_bytes)
    print("  [parse] decompressing npz ...")
    with np.load(raw) as z:
        keys = list(z.keys())
        print(f"  [parse] keys={keys} embeddings={z['embeddings'].shape} {z['embeddings'].dtype}")
        emb = z["embeddings"]
        n_base, dim = emb.shape
        out = np.lib.format.open_memmap(out_dir / "base.npy", mode="w+", dtype=np.float32, shape=(n_base, dim))
        step = 200_000
        for start in range(0, n_base, step):
            stop = min(start + step, n_base)
            out[start:stop] = emb[start:stop]
        out.flush()
        if "labels" in z:
            np.save(out_dir / "labels.npy", np.asarray(z["labels"], dtype=np.int32))
    rng = np.random.default_rng(2027)
    q_ids = np.sort(rng.choice(n_base, size=n_query_rows, replace=False))
    np.save(out_dir / "query.npy", np.asarray(np.load(out_dir / "base.npy", mmap_mode="r")[q_ids]))
    np.save(out_dir / "query_base_ids.npy", q_ids)
    _write_meta(
        out_dir,
        "imagenet-clip",
        768,
        n_base,
        n_query_rows,
        {
            "query_protocol": "random base rows (no official query split); exact GT excludes the query row itself",
            "query_base_ids": "query_base_ids.npy",
            "encoder": "SigLIP-base-patch16-224 (precomputed, L2-normalised)",
        },
    )
    if not keep_raw:
        raw.unlink(missing_ok=True)


def build_cohere(root: Path, connections: int, keep_raw: bool, n_vectors: int = 1_000_000, n_blocks: int = 50) -> None:
    out_dir = dataset_dir("cohere10m", root)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = REAL_DATASETS["cohere10m"]
    size = remote_size(spec.url)
    head = _fetch_range(spec.url, root / "raw" / "cohere_header.bin", 0, 7)
    assert head == 8
    npts, dim = np.fromfile(root / "raw" / "cohere_header.bin", dtype="<i4")
    npts, dim = int(npts), int(dim)
    print(f"  [cohere] base.fbin npts={npts} dim={dim} ({size / 1e9:.2f} GB)")

    n_blocks = max(1, min(n_blocks, n_vectors))
    block = max(1, n_vectors // n_blocks)
    n_vectors = block * n_blocks
    block_bytes = block * dim * 4
    starts = [
        int(round(i * (npts - block) / max(1, n_blocks - 1))) for i in range(n_blocks)
    ]
    # de-duplicate in the (unlikely) case the stride rounds to the same offset
    seen: set[int] = set()
    starts = [s for s in starts if not (s in seen or seen.add(s))]
    starts.sort()
    ranges = [(8 + s * dim * 4, 8 + s * dim * 4 + block_bytes - 1) for s in starts]
    out_paths = [root / "raw" / "cohere_blocks" / f"block{i:03d}.bin" for i in range(len(starts))]
    _download_ranges(spec.url, ranges, out_paths, connections, "cohere-blocks")
    base = np.lib.format.open_memmap(out_dir / "base.npy", mode="w+", dtype=np.float32, shape=(len(starts) * block, dim))
    for i, p in enumerate(out_paths):
        base[i * block:(i + 1) * block] = np.fromfile(p, dtype="<f4").reshape(block, dim)
    base.flush()
    np.save(out_dir / "sample_block_starts.npy", np.asarray(starts, dtype=np.int64))

    q_raw = root / "raw" / "cohere_queries.fbin"
    download_file(dict(spec.extra_urls)["queries"], q_raw, connections=connections, expected_size=1_000 * dim * 4 + 8)
    q_arr = np.fromfile(q_raw, dtype="<i4", count=2)
    nq, qdim = int(q_arr[0]), int(q_arr[1])
    q = np.lib.format.open_memmap(out_dir / "query.npy", mode="w+", dtype=np.float32, shape=(nq, qdim))
    q[:] = np.fromfile(q_raw, dtype="<f4", offset=8).reshape(nq, qdim)
    q.flush()
    _write_meta(
        out_dir,
        "cohere10m",
        dim,
        base.shape[0],
        nq,
        {
            "sampling": f"{len(starts)} evenly spaced contiguous blocks x {block} vectors from the 10M-row fbin",
            "block_starts": "sample_block_starts.npy",
            "full_base_rows": npts,
        },
    )
    if not keep_raw:
        shutil.rmtree(root / "raw" / "cohere_blocks", ignore_errors=True)
        for p in (q_raw, root / "raw" / "cohere_header.bin"):
            p.unlink(missing_ok=True)


BUILDERS = {
    "sift1m": build_sift,
    "deep10m": build_deep,
    "imagenet-clip": build_imagenet_clip,
    "cohere10m": build_cohere,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=default_data_root())
    ap.add_argument("--datasets", nargs="+", default=list(REAL_DATASETS), choices=list(REAL_DATASETS))
    ap.add_argument("--connections", type=int, default=6, help="parallel range downloads per file")
    ap.add_argument("--keep-raw", action="store_true", help="keep downloaded archives after conversion")
    ap.add_argument("--cohere-vectors", type=int, default=1_000_000, help="rows sampled from Cohere-10M")
    ap.add_argument("--list", action="store_true", help="print the registry and exit")
    ap.add_argument("--force", action="store_true", help="rebuild datasets that are already prepared")
    args = ap.parse_args()

    if args.list:
        for row in describe_real_datasets(args.data_root):
            print(json.dumps(row, ensure_ascii=False))
        return 0

    args.data_root.mkdir(parents=True, exist_ok=True)
    (args.data_root / "raw").mkdir(parents=True, exist_ok=True)
    for key in args.datasets:
        out_dir = dataset_dir(key, args.data_root)
        if (out_dir / "meta.json").exists() and not args.force:
            print(f"[skip] {key} already prepared at {out_dir}")
            continue
        print(f"[build] {key}: {REAL_DATASETS[key].display_name}")
        t0 = time.time()
        if key == "cohere10m":
            build_cohere(args.data_root, args.connections, args.keep_raw, n_vectors=args.cohere_vectors)
        else:
            BUILDERS[key](args.data_root, args.connections, args.keep_raw)
        print(f"[done] {key} in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
