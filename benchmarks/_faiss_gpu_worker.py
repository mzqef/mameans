#!/usr/bin/env python
"""Isolated-process FAISS GpuKmeans worker (used by mameans.baselines.faiss_kmeans)."""

from __future__ import annotations

import argparse
import json
import time

import faiss
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--niter", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x = np.load(args.x, mmap_mode="r")
    n, d = x.shape
    x = np.ascontiguousarray(x)
    t0 = time.perf_counter()
    km = faiss.Kmeans(
        d,
        args.k,
        niter=args.niter,
        verbose=False,
        gpu=True,
        seed=args.seed,
        nredo=1,
        min_points_per_centroid=1,
        max_points_per_centroid=max(n, args.k),
    )
    km.train(x)
    wall = time.perf_counter() - t0
    np.save(args.out, np.asarray(km.centroids, dtype=np.float32))
    print(json.dumps({"wall_time_sec": wall, "objective": float(km.obj[-1]), "n": int(n), "d": int(d)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
