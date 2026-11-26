"""Render the equal-distortion time-to-accuracy tables from the TTA sweep."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "real_time_to_accuracy.json"

ORDER = ["sift1m", "deep10m", "imagenet-clip", "cohere10m", "nyc-taxi-4d"]
LABEL = {
    "sift1m": "`sift1m`",
    "deep10m": "`deep10m`",
    "imagenet-clip": "`imagenet-clip`",
    "cohere10m": "`cohere10m`",
    "nyc-taxi-4d": "`nyc-taxi-4d`",
}


def _f(v, nd=0) -> str:
    if v is None:
        return "--"
    if nd == 0:
        return f"{v:,.0f}"
    return f"{v:,.{nd}f}"


def main() -> None:
    res = json.loads(SRC.read_text())
    for layer, title in (("layer2", "Layer 2 (BF16 + Triton + CUDA Graph)"),
                         ("layer1", "Layer 1 (operator-neutral torch_fp32)")):
        print(f"\n## {title}\n")
        print("| Dataset ($n\\times D$) | $K$ | Equal-accuracy target (5ep `e-means` MSE) | "
              "`e-means` time-to-target (ms) | `MA-Core` time-to-target (ms) | "
              "**Equal-accuracy speed-up** | `MA-Core` MSE inside the `e-means` 5ep budget | "
              "$\\Delta$ MSE at equal time |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ds in ORDER:
            cell = res.get("benchmarks", {}).get(ds, {}).get("by_k", {})
            for k in ["1024", "4096"]:
                lay = (cell.get(k) or {}).get(layer)
                if lay is None:
                    continue
                tgt = lay["reference_mse"]
                em = lay["emeans_tta_ms_median"]
                ma = lay["ma_tta_ms_median"]
                sp = lay["tta_speedup"]
                eq_ma = lay["best_mse_at_ref_time_ma"]
                eq_de = lay["equal_time_mse_delta_pct"]
                fl = lay["floor_tta_speedup"]
                tgt_s = f"{tgt:,.0f}" if tgt >= 100 else (f"{tgt:.4f}" if tgt < 1 else f"{tgt:.3f}")
                over = lay.get("equal_time_ma_over_budget")
                if eq_ma is None:
                    eq_s = "--"
                else:
                    eq_s = f"{eq_ma:,.0f}" if eq_ma >= 100 else f"{eq_ma:.4f}"
                    if over:
                        eq_s = "none$^{\\dagger}$"
                print(f"| {LABEL[ds]} | {k} | {tgt_s} | {_f(em)} | {_f(ma)} | "
                      f"**{_f(sp,2)}$\\times$** | {eq_s} | "
                      f"{'--' if eq_de is None else (f'{eq_de:+.2f}%' + ('$^{\\dagger}$' if over else ''))} |")


if __name__ == "__main__":
    main()
