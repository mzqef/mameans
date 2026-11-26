from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch


# Exact shipped Meta FAIR e-means constants (faiss/contrib/e_means/base.py)
EMEANS_ALPHA_MIN_FACTOR = 0.1
EMEANS_CHECK_UNUSED_EVERY = 5
EMEANS_INIT_USAGE = 2.0**-16
EMEANS_SPLIT_EPSILON = 1e-4
EMEANS_UNUSED_THRESHOLD = 0.1
EMEANS_NO_REVIVAL_MAX_D = 2
EMEANS_AUTO_QUALITY_MAX_D = 16

EMEANS_BATCH_LAWS: dict[str, tuple[float, float, float, float]] = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}
EMEANS_ALPHA_LAW: tuple[float, float, float, float, float] = (
    0.8244,
    -0.4617,
    0.9003,
    -0.4498,
    -0.1057,
)


def round_power_of_two(value: float) -> int:
    if value <= 1.0:
        return 1
    import math

    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if (value / low) < (high / value) else high


def resolve_emeans_recipe(
    n: int,
    k: int,
    d: int,
    nepochs: float,
    batch_law: Literal["auto", "throughput", "quality"] = "auto",
    batch_size: int | None = None,
    alpha0: float | None = None,
) -> tuple[int, float, str]:
    resolved_law = batch_law
    if batch_law == "auto":
        resolved_law = "quality" if d <= EMEANS_AUTO_QUALITY_MAX_D else "throughput"

    if batch_size is None:
        c_b, b_k, b_n, b_t = EMEANS_BATCH_LAWS[resolved_law]
        raw_b = c_b * (k**b_k) * (n**b_n) * (nepochs**b_t)
        b = round_power_of_two(raw_b)
        if resolved_law == "throughput":
            b = min(b, round_power_of_two(n / 2))
        else:
            b = min(b, max(1, n // 2))
        b = max(1, min(b, n))
    else:
        b = max(1, min(int(batch_size), n))

    if alpha0 is None:
        c_a, a_k, a_b, a_n, a_t = EMEANS_ALPHA_LAW
        raw_a = c_a * (k**a_k) * (b**a_b) * (n**a_n) * (nepochs**a_t)
        a0 = float(min(max(raw_a, 1e-4), 1.0))
    else:
        a0 = float(alpha0)

    return b, a0, resolved_law


def scheduled_alpha(alpha0: float, step: int, total_steps: int, eps: float = EMEANS_ALPHA_MIN_FACTOR) -> float:
    import math

    frac = min(step, total_steps) / max(1, total_steps)
    cos_val = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(alpha0 * (eps + (1.0 - eps) * cos_val))


@dataclass
class RunResult:
    method: str
    centroids: torch.Tensor
    labels: torch.Tensor | None
    wall_time_sec: float
    distance_evals: int
    memory_table_bytes: int
    n_splits: int = 0
    n_teleports: int = 0
    n_bypassed_rows: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MAMeansConfig:
    nepochs: float = 3.0
    batch_law: Literal["auto", "throughput", "quality"] = "auto"
    batch_size: int | None = None
    alpha0: float | None = None
    # Default "torch_fp32" guarantees 100% operator-neutral comparison across all baselines!
    precision: Literal["torch_fp32", "bf16", "fp32"] = "torch_fp32"
    finalization: Literal["closing_mean", "slow_ema", "none"] = "closing_mean"
    slow_ema_mult: float = 0.5
    seed: int = 42

    # Bounded Memory Table capacities (strictly O(1) w.r.t. dataset size n and total steps M)
    horizon: int = 8  # H: multi-round ring-buffer depth in M_cluster
    sketch_dim: int = 16  # r << d: isometric projection sketch dim in M_cluster
    max_tiles: int = 8192  # P: fixed cap on spatial micro-tiles in M_tile
    policy_capacity: int = 128  # L: episodic policy ledger capacity

    # O(k log k) uniform support sampling for the cold start instead of
    # torch.randperm(n): 4-7 ms at n=1e6 and 124 ms at n=1e7, all on the CPU,
    # versus 0.32 ms independent of n.  Statistically identical draw.
    fast_init_sample: bool = True
    # Single-pass FP32 row norms for D > 128 instead of the eager
    # cast->square->sum chain (~22 GB of HBM traffic at 1M x 768d -> ~3 GB).
    fast_row_norm: bool = True

    # Pillar 1: Certified Huygens-Ward Non-Local Reallocation (Theorem 1)
    enable_ward_surgery: bool = True
    # Opt-in decoupling of the O(K) distortion-aware dead-cluster revival from the
    # O(K^2) Huygens-Ward surgery path.  ``None`` keeps the historical coupling
    # (revival iff surgery is on) so every existing configuration and result file
    # is bit-identical; set True to run revival on its own.
    enable_dead_revival: bool | None = None
    probe_every: int = 5  # period for Top-2 Voronoi competitor & surgery check
    split_cooldown: int = 4
    enable_teleport_merge_split: bool = True
    ward_confidence_eta: float = 2.0  # finite-sample safety factor on G(j*) > eta * W(j1, j2)
    max_teleports_per_check: int | None = None  # None -> auto max(24, k // 8)

    # Pillar 2: Cross-Step Innovation Kalman Step + GPU-Resident Velocity Memory + Neyman Sampling (Theorem 2)
    enable_kalman_step: bool = True
    kalman_prior_weight: float = 2.0
    # Lower clamp on the per-cluster Kalman gain, as a multiple of the scheduled
    # base step.  0.70 is the historical bracket; the posterior gain of Thm 2.2
    # lives in (0, 1], so a looser floor is needed for it to bind.
    kalman_gain_lo: float = 0.70
    # Apply the Thm 2.2 posterior weight w = alpha_j* directly instead of the
    # EMA mass renormalisation alpha*n/((1-alpha)N + alpha*n), which collapses to
    # w = 1 (gain disabled) on every step where the scheduled base step is 1.
    kalman_direct_gain: bool = False
    enable_velocity_memory: bool = True  # O(KD) GPU-resident directional velocity M_vel fused into update kernel
    velocity_beta_max: float = 0.85
    enable_neyman_sampling: bool = True
    uniform_explore_floor: float = 0.50  # epsilon_u floor ensuring tightly bounded importance weight w_p in [0.5, 2.0]

    # Pillar 3: Exact Drift-Bounded Tile Bypass + Heterogeneous CPU Shadow Pipeline (Theorem 3)
    enable_exact_tile_bypass: bool = True
    ckpt_mode: Literal["int8_chord", "pyth_sketch", "fp32_chord"] = "int8_chord"
    pyth_sketch_dim: int = 32
    enable_hetero_cpu_shadow: bool = False  # Layer-2 heterogeneous CPU-GPU async overlap switch
    enable_cuda_graph: bool = True  # Layer-2 CUDA Graph Replay for BF16 non-tiled steady-state steps
    coarse_partition_size: int = 64  # K_coarse for initial micro-tiling (fully counted in #DistEvals!)
