from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class MAMeans2Config:
    """Configuration for MA-Means 2 (beyond linear w in [0, 1] single-trajectory EMA).

    Every mechanism is strictly O(1)-in-n memory and can be ablated independently.
    """

    nepochs: float = 5.0
    batch_law: Literal["auto", "throughput", "quality"] = "auto"
    batch_size: int | None = None
    alpha0: float | None = None
    precision: Literal["torch_fp32", "bf16", "fp32"] = "bf16"
    finalization: Literal["closing_mean", "none"] = "closing_mean"
    seed: int = 42

    # --- Mechanism 1: Multi-Step History Extrapolation (Anderson Acceleration / AA-m) ---
    # Stores m past (centroid, residual) pairs per cluster: O(m * K * D).
    # Allows negative and >1 weights computed directly from the m x m residual Gram statistics.
    enable_anderson: bool = False
    anderson_m: int = 4
    anderson_reg: float = 1e-2  # Tikhonov damping relative to trace(G)
    anderson_max_beta: float = 2.5  # safety clamp on extrapolation norm
    anderson_warmup_steps: int = 3
    anderson_apply_until_frac: float = 0.80  # stop extrapolating before final closing pass

    # --- Mechanism 1b: Statistic-Gated Aitken / Secant Over-Relaxation (w_j > 1) ---
    # Estimates per-cluster boundary contraction lambda_j = <g_t, g_{t-1}> / ||g_{t-1}||^2
    # (noise-debiased) and sets w_j = 1 / (1 - lambda_j) in [w_min, w_max].
    enable_overrelax: bool = False
    overrelax_max_w: float = 1.85
    overrelax_min_w: float = 0.25
    overrelax_cos_thresh: float = 0.10  # require positive directional alignment before w > 1
    overrelax_coord_wise: bool = False  # if True, compute diagonal D-dim vector weights w_j in R^D

    # --- Mechanism 2: Per-Cluster Multi-Candidate Bank + Zero-FLOP Out-of-Sample Selection ---
    # Maintains M candidate centroids per cluster (EMA, Over-relaxed/AA, Slow/Buffered)
    # and scores them on the NEXT independent mini-batch via unbiased Huygens risk
    # n_{j,t} * ||bar_x_j^(t) - c_{j,m}^(t-1)||^2.
    enable_candidate_bank: bool = False
    candidate_mode: Literal["hard", "hedge"] = "hedge"
    candidate_eta: float = 2.0  # inverse temperature for Hedge softmax (normalized by variance)
    candidate_ema_decay: float = 0.65  # decay for out-of-sample candidate loss accumulator
    candidate_switch_every: int = 2  # commit winning/blended candidate to active centroid

    # --- Mechanism 3: Over-Parameterized Global Candidate Pool (K' > K -> Exact Ward Contraction) ---
    # Modes:
    #   "init_over": initialize directly at K' = ceil((1 + ratio)*K), evolve, contract K' -> K.
    #   "expand_contract": warm-start at K, actively expand K -> K' by splitting top-distortion
    #       clusters (2-step local 2-means on batch), co-evolve K', then contract K' -> K!
    overcluster_ratio: float = 0.0  # e.g., 0.25 -> K' = 1.25 * K
    overcluster_mode: Literal["init_over", "expand_contract"] = "init_over"
    overcluster_expand_at_frac: float = 0.20  # when to expand K -> K' in expand_contract mode
    overcluster_contract_at_frac: float = 0.65  # contract K' -> K after this fraction of budget
    overcluster_expand_rank: Literal["sse", "neyman"] = "sse"
    overcluster_cycles: int = 1  # number of expand->evolve->contract breathing cycles
    overcluster_adaptive_sse_mult: float = 0.0  # if >0, only expand clusters with E_j > mult * median(E)
    overcluster_budget_equalize: bool = True  # equalize total distance evals to nepochs * n * K!
    post_contract_bimodal_reset: bool = False  # optional bimodal reset on merged clusters only
    post_contract_usage_scale: float = 0.50  # scale usage of newly merged clusters
    post_contract_alpha_floor: float = 0.20  # boosted alpha floor for newly merged clusters

    # --- Mechanism 4: Statistic-Driven Nonlinear / Robust Reweighting ---
    # Down-weights extreme batch outliers during exploration via Huber-like weight on
    # standardized residual r_i / sigma_j; exact unweighted closing_mean restores exact SSE.
    enable_robust_weights: bool = False
    robust_huber_k: float = 3.0

    # --- Inherited v1 Distortion-Aware Revival (O(K), protects heavy-tail modes) ---
    enable_distortion_revival: bool = True
    revival_check_every: int = 5
    revival_cooldown: int = 4

    @classmethod
    def default(cls, nepochs: float = 5.0, seed: int = 42, precision: Literal["torch_fp32", "bf16", "fp32"] = "bf16", cycles: int = 3) -> "MAMeans2Config":
        """Recommended MA-Means 2 preset: Adaptive Elastic Expand-Evolve-Contract + Fused CoordOR."""
        return cls(
            nepochs=nepochs,
            precision=precision,
            seed=seed,
            overcluster_ratio=0.30,
            overcluster_mode="expand_contract",
            overcluster_expand_at_frac=0.14,
            overcluster_contract_at_frac=0.72,
            overcluster_adaptive_sse_mult=1.75,
            overcluster_cycles=cycles,
            overcluster_budget_equalize=True,
            post_contract_bimodal_reset=False,
            enable_overrelax=True,
            overrelax_coord_wise=True,
            overrelax_max_w=1.85,
            overrelax_min_w=0.25,
            enable_distortion_revival=True,
        )
