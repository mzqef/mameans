"""Render the complete real-world baseline matrix (all methods x all datasets).

Reads ``benchmarks/real_benchmark_results.json`` and prints a Markdown table in
which every cell reports ``test MSE / wall-clock ms``.  Cells that were never
run show ``--``; runs that failed (e.g. ``Elkan`` out of memory at K=4096) show
``OOM`` so no method silently disappears from the table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "benchmarks" / "real_benchmark_results.json"

# (json key, short column header)
COLUMNS = [
    ("lloyd_pp", "Lloyd-k-means++ (25ep)"),
    ("lloyd_rand", "Lloyd-Random (25ep)"),
    ("mbkm", "Sculley-MBKM (5ep)"),
    ("srmbkm", "SR-MBKM (3ep)"),
    ("meta_port", "Meta e-means (5ep, FP32)"),
    ("meta_official", "Official e-means (5ep, BF16)"),
    ("faiss_gpu", "FAISS GpuKmeans (25it)"),
    ("flash", "Flash-KMeans (25it)"),
    ("elkan", "Elkan (25ep)"),
    ("hamerly", "Hamerly (25ep)"),
    ("ball", "Ball (25ep)"),
    ("ma_fast", "MA-Fast (1.4ep, FP32)"),
    ("ma_core", "MA-Core (5ep, FP32)"),
    ("ma_full", "MA-Full (5ep, FP32)"),
    ("ma_core_bf16", "MA-Core (5ep, BF16)"),
]

ORDER = ["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"]
SHAPE = {
    "sift1m": "$980\\text{k}\\times 128$",
    "deep10m": "$1\\text{M}\\times 96$",
    "imagenet-clip": "$1\\text{M}\\times 768$",
    "cohere10m": "$1\\text{M}\\times 768$",
    "nyc-taxi-4d": "$20\\text{M}\\times 4$",
}
PRETTY = {
    "sift1m": "`sift1m`",
    "deep10m": "`deep10m`",
    "imagenet-clip": "`imagenet-clip`",
    "cohere10m": "`cohere10m`",
    "nyc-taxi-4d": "`nyc-taxi-4d`",
}


def _cell(rec: dict | None) -> str:
    if rec is None:
        return "--"
    status = rec.get("status")
    if status != "ok":
        err = str(rec.get("error", "")) + " " + " ".join(map(str, rec.get("errors", [])))
        if any(t in err.lower() for t in ("out of memory", "oom", "memoryerror")):
            return "OOM"
        return "err"
    mse = rec.get("test_mse_med")
    ms = rec.get("time_ms_med")
    if mse is None:
        return "--"
    if mse >= 100.0:
        return f"{mse:,.0f} / {ms:,.0f}"
    if mse >= 1.0:
        return f"{mse:.3f} / {ms:,.0f}"
    return f"{mse:.5f} / {ms:,.0f}"


def _val(rec: dict | None, field: str) -> str:
    if rec is None:
        return "--"
    if rec.get("status") != "ok":
        err = str(rec.get("error", "")) + " " + " ".join(map(str, rec.get("errors", [])))
        if any(t in err.lower() for t in ("out of memory", "oom", "memoryerror")):
            return "OOM"
        return "err"
    v = rec.get(field)
    if v is None:
        return "--"
    if field == "test_mse_med":
        if v >= 100.0:
            return f"{v:,.0f}"
        if v >= 1.0:
            return f"{v:.3f}"
        return f"{v:.5f}"
    return f"{v:,.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=SRC)
    ap.add_argument("--seeds-label", default=None,
                    help="caption suffix, e.g. '5 Seeds'; inferred from the file when omitted")
    args = ap.parse_args()
    blob = json.loads(args.input.read_text())
    data = blob["datasets"]
    n_seeds = len(blob.get("seeds") or []) or 1
    label = args.seeds_label or f"{n_seeds} Seed" + ("" if n_seeds == 1 else "s")
    # Transposed layout: methods as rows, (dataset, K) as columns, one table per
    # metric, so each cell stays narrow enough to be legible after rotation.
    cells = [(ds, k) for ds in ORDER for k in ("1024", "4096")
             if data.get(ds, {}).get(k)]
    head = "| Method | " + " | ".join(f"{PRETTY[ds]} $K{{=}}{k}$" for ds, k in cells) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in cells) + " |"
    for field, title in (("test_mse_med", "Test MSE"), ("time_ms_med", "Wall-clock ms")):
        tag = "a" if field == "test_mse_med" else "b"
        print(f"\n**Table 6C({tag}) — {title} ({label}, median over seeds)**\n")
        print(head)
        print(sep)
        for key, name in COLUMNS:
            row = [name] + [_val(data.get(ds, {}).get(k, {}).get(key), field) for ds, k in cells]
            print("| " + " | ".join(row) + " |")
    print()


if __name__ == "__main__":
    main()
