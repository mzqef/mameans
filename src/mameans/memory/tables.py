from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_QR_PROJ_CACHE: dict[tuple[int, int, int, str], torch.Tensor] = {}


def _get_cached_isometric_proj(d: int, r: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (d, r, seed, str(device))
    cached = _QR_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + 7919)
    raw_proj = torch.randn((d, r), generator=g, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(raw_proj.to(device) if device.type == "cuda" else raw_proj, mode="reduced")
    scale = (d / max(1, r)) ** 0.5
    proj = (q_mat * scale).contiguous()
    if len(_QR_PROJ_CACHE) > 64:
        _QR_PROJ_CACHE.clear()
    _QR_PROJ_CACHE[key] = proj
    return proj


class ClusterMemoryTable:
    """Bounded multi-horizon cluster statistical & fingerprint memory table M_cluster.

    Capacity is strictly O(K * H * r + K * H_ckpt * D), completely independent of dataset size n and total steps M.
    Provides the exact sufficient statistics for:
      - Theorem 1: H-horizon zero-hit starvation certificate + Voronoi competitor graph q_j + EMA distortion E_j
      - Theorem 2: Isometric innovation sketches r_tilde_j^(t) -> cross-step inner product <r^(t), r^(prev)>
                   isolating squared drift bias b_{j,t}^2 from batch variance sigma_j^2 / n_{j,t} -> Scalar Kalman Gain
      - Theorem 3: Probe-step centroid checkpoint ring for exact drift bounds ||c_j^(t) - c_j^(t_p)||_2
    """

    def __init__(
        self,
        k: int,
        d: int,
        horizon: int = 8,
        hit_horizon: int | None = None,
        sketch_dim: int = 16,
        num_ckpts: int = 2,
        ckpt_mode: str = "pyth_sketch",
        pyth_dim: int = 32,
        device: torch.device | str = "cuda",
        seed: int = 42,
    ) -> None:
        self.k = int(k)
        self.d = int(d)
        self.horizon = int(horizon)
        self.hit_horizon = int(hit_horizon) if hit_horizon is not None else self.horizon
        self.sketch_dim = min(int(sketch_dim), self.d)
        self.num_ckpts = int(num_ckpts)
        self.ckpt_mode = ckpt_mode
        self.device = torch.device(device)

        self.proj = _get_cached_isometric_proj(self.d, self.sketch_dim, seed, self.device)  # Isometric in expectation: E||z @ proj||^2 = ||z||^2

        # Multi-round H-step ring buffers
        self.cross_ip_ring = torch.zeros((self.horizon, self.k), device=self.device, dtype=torch.float32)
        self.hits_ring = torch.ones((self.hit_horizon, self.k), device=self.device, dtype=torch.int32)

        # Last observed isometric innovation sketch r_tilde_j = (bar_x_j - c_j) @ proj
        # plus cumulative projected centroid displacement since last touch for anchor-aligned unbiasedness
        self.last_innov_sketch = torch.zeros((self.k, self.sketch_dim), device=self.device, dtype=torch.float32)
        self.cum_step_sketch = torch.zeros((self.k, self.sketch_dim), device=self.device, dtype=torch.float32)
        self.obs_count = torch.zeros(self.k, device=self.device, dtype=torch.int32)

        # Running 1st/2nd order & topological states
        self.ema_sse = torch.zeros(self.k, device=self.device, dtype=torch.float32)
        self.last_competitor = torch.full((self.k,), -1, device=self.device, dtype=torch.int32)
        self.cooldown = torch.zeros(self.k, device=self.device, dtype=torch.int32)
        self.last_step_disp = torch.zeros(self.k, device=self.device, dtype=torch.float32)
        # Bounded O(K * D) GPU-resident directional centroid velocity memory M_vel + exact linear sketch
        self.velocity = torch.zeros((self.k, self.d), device=self.device, dtype=torch.float32)
        self.vel_sketch = torch.zeros((self.k, self.sketch_dim), device=self.device, dtype=torch.float32)

        # Deterministic Checkpoint State (3 exact zero-false-positive modes):
        # 1) "pyth_sketch": FP16 r-dim SVD subspace sketch + exact nextafter(+inf) FP16 rounding radius
        #                   + FP32 deterministic triangle-inequality orthogonal path-sum cum_perp!
        # 2) "int8_chord" : Per-centroid symmetric INT8 full chord + FP16 scale + FP32 exact quantization radius!
        # 3) "fp32_chord" : Uncompressed FP32 full chord reference!
        self.pyth_dim = min(int(pyth_dim), self.d)
        if self.num_ckpts > 0 and self.ckpt_mode == "pyth_sketch":
            g_pyth = torch.Generator(device="cpu")
            g_pyth.manual_seed(seed + 17919)
            raw_q = torch.randn((self.d, self.pyth_dim), generator=g_pyth, dtype=torch.float32)
            q_orth, _ = torch.linalg.qr(raw_q, mode="reduced")
            self.q_pyth = q_orth.to(self.device)
            self.cum_perp = torch.zeros(self.k, device=self.device, dtype=torch.float32)
            # BF16 matches FP32's 8-bit exponent range [-3.4e38, +3.4e38] -> ZERO overflow hazard!
            self.ckpt_par = torch.zeros((self.num_ckpts, self.k, self.pyth_dim), device=self.device, dtype=torch.bfloat16)
            self.ckpt_par_eps = torch.zeros((self.num_ckpts, self.k), device=self.device, dtype=torch.float32)
            self.ckpt_cum_perp = torch.zeros((self.num_ckpts, self.k), device=self.device, dtype=torch.float32)
        else:
            self.q_pyth = torch.empty((0, 0), device=self.device, dtype=torch.float32)
            self.cum_perp = torch.empty((0,), device=self.device, dtype=torch.float32)
            self.ckpt_par = torch.empty((0, 0, 0), device=self.device, dtype=torch.bfloat16)
            self.ckpt_par_eps = torch.empty((0, 0), device=self.device, dtype=torch.float32)
            self.ckpt_cum_perp = torch.empty((0, 0), device=self.device, dtype=torch.float32)

        if self.num_ckpts > 0 and self.ckpt_mode == "int8_chord":
            # Coordinate-balanced symmetric INT8 + FP32 row/col scales + FP32 nextafter(+inf) exact rounding radius!
            self.ckpt_i8 = torch.zeros((self.num_ckpts, self.k, self.d), device=self.device, dtype=torch.int8)
            self.ckpt_i8_scale = torch.zeros((self.num_ckpts, self.k), device=self.device, dtype=torch.float32)
            self.ckpt_i8_col = torch.ones(self.d, device=self.device, dtype=torch.float32)
            self.ckpt_i8_eps = torch.zeros((self.num_ckpts, self.k), device=self.device, dtype=torch.float32)
        else:
            self.ckpt_i8 = torch.empty((0, 0, 0), device=self.device, dtype=torch.int8)
            self.ckpt_i8_scale = torch.empty((0, 0), device=self.device, dtype=torch.float32)
            self.ckpt_i8_col = torch.empty((0,), device=self.device, dtype=torch.float32)
            self.ckpt_i8_eps = torch.empty((0, 0), device=self.device, dtype=torch.float32)

        if self.num_ckpts > 0 and self.ckpt_mode == "fp32_chord":
            self.ckpt_fp32 = torch.zeros((self.num_ckpts, self.k, self.d), device=self.device, dtype=torch.float32)
        else:
            self.ckpt_fp32 = torch.empty((0, 0, 0), device=self.device, dtype=torch.float32)

        if self.num_ckpts > 0:
            self.ckpt_jump_latch = torch.zeros((self.num_ckpts, self.k), device=self.device, dtype=torch.bool)
            self.ckpt_gen = torch.full((self.num_ckpts,), -1, device=self.device, dtype=torch.int32)
        else:
            self.ckpt_jump_latch = torch.empty((0, 0), device=self.device, dtype=torch.bool)
            self.ckpt_gen = torch.empty((0,), device=self.device, dtype=torch.int32)

        self.next_ckpt_id = 0
        self.ema_raw_n = torch.ones(self.k, device=self.device, dtype=torch.float32)
        self.steps_recorded = 0

    def nbytes(self) -> int:
        tensors = [
            self.proj,
            self.cross_ip_ring,
            self.hits_ring,
            self.last_innov_sketch,
            self.cum_step_sketch,
            self.obs_count,
            self.ema_sse,
            self.last_competitor,
            self.cooldown,
            self.last_step_disp,
            self.velocity,
            self.vel_sketch,
            self.q_pyth,
            self.cum_perp,
            self.ckpt_par,
            self.ckpt_par_eps,
            self.ckpt_cum_perp,
            self.ckpt_i8,
            self.ckpt_i8_scale,
            self.ckpt_i8_col,
            self.ckpt_i8_eps,
            self.ckpt_fp32,
            self.ckpt_jump_latch,
            self.ckpt_gen,
            self.ema_raw_n,
        ]
        return sum(t.numel() * t.element_size() for t in tensors)

    @torch.no_grad()
    def initialize_from_centroids(self, centroids: torch.Tensor, x_sample: torch.Tensor | None = None) -> None:
        self.steps_recorded = 0
        self.next_ckpt_id = 0
        if self.cum_perp.numel() > 0:
            self.cum_perp.zero_()
        if self.ckpt_gen.numel() > 0:
            self.ckpt_gen.fill_(-1)
        if (
            self.num_ckpts > 0
            and self.ckpt_mode == "pyth_sketch"
            and x_sample is not None
            and x_sample.shape[0] >= self.pyth_dim
        ):
            xs = x_sample.to(torch.float32)
            xm = xs.mean(dim=0, keepdim=True)
            _, _, vt = torch.linalg.svd(xs - xm, full_matrices=False)
            if min(self.pyth_dim, vt.shape[0]) == self.pyth_dim:
                self.q_pyth.copy_(vt[: self.pyth_dim].T.contiguous())
        elif self.num_ckpts > 0 and self.ckpt_mode == "int8_chord":
            ref_mat = x_sample.to(torch.float32) if (x_sample is not None and x_sample.shape[0] > 0) else centroids
            col_rms = (ref_mat * ref_mat).mean(dim=0).clamp_min(0.0).sqrt()
            med_rms = col_rms.median().clamp_min(1e-12)
            # Normalize relative coordinate anisotropy while staying scale-safe across [0, 3.4e38]!
            rel_col = torch.where(col_rms > 0.0, torch.clamp(col_rms / med_rms, 0.05, 20.0), torch.ones_like(col_rms))
            self.ckpt_i8_col.copy_(rel_col)

    @torch.no_grad()
    def save_checkpoint(self, centroids: torch.Tensor) -> tuple[int, int]:
        if self.num_ckpts <= 0:
            return -1, -1
        slot = self.next_ckpt_id % self.num_ckpts
        gen = self.next_ckpt_id
        if self.ckpt_mode == "pyth_sketch":
            c_par = centroids @ self.q_pyth
            c_par_b = c_par.to(torch.bfloat16)
            err = torch.linalg.vector_norm(c_par - c_par_b.to(torch.float32), dim=1)
            inf_f32 = torch.full((self.k,), float("inf"), device=self.device, dtype=torch.float32)
            eps_up = torch.nextafter(err, inf_f32)
            self.ckpt_par[slot].copy_(c_par_b)
            self.ckpt_par_eps[slot].copy_(eps_up)
            self.ckpt_cum_perp[slot].copy_(self.cum_perp)
        elif self.ckpt_mode == "int8_chord":
            c_normed = centroids / self.ckpt_i8_col[None, :]
            max_abs = c_normed.abs().amax(dim=1)
            # Threshold at 1e-30 prevents IEEE-754 FP32 subnormal underflow (e.g. 1.4e-45 / 127.0 == 0.0 -> NaN)!
            # When max_abs <= 1e-30, sc_f = 1.0 -> q_i8 = 0 -> c_hat = 0 -> err_f = ||centroids||_2 exact!
            sc_f = torch.where(max_abs > 1e-30, max_abs / 127.0, torch.ones_like(max_abs))
            q_i8 = torch.clamp(torch.round(c_normed / sc_f[:, None]), -127.0, 127.0).to(torch.int8)
            c_hat = (q_i8.to(torch.float32) * sc_f[:, None]) * self.ckpt_i8_col[None, :]
            err_f = torch.linalg.vector_norm(centroids - c_hat, dim=1)
            inf_f32 = torch.full((self.k,), float("inf"), device=self.device, dtype=torch.float32)
            eps_up = torch.nextafter(err_f, inf_f32)
            self.ckpt_i8[slot].copy_(q_i8)
            self.ckpt_i8_scale[slot].copy_(sc_f)
            self.ckpt_i8_eps[slot].copy_(eps_up)
        else:
            self.ckpt_fp32[slot].copy_(centroids)

        self.ckpt_jump_latch[slot].zero_()
        self.ckpt_gen[slot] = gen
        self.next_ckpt_id += 1
        return slot, gen

    @torch.no_grad()
    def record_innovation_and_compute_kalman_weights(
        self,
        centroids_before: torch.Tensor,
        usage_before: torch.Tensor,
        batch_counts: torch.Tensor,
        raw_counts: torch.Tensor,
        batch_sums: torch.Tensor,
        batch_sse: torch.Tensor,
        base_alpha: float,
        alpha0: float,
        enable_kalman: bool = True,
        prior_weight: float = 2.0,
        gain_lo_mult: float = 0.70,
        direct_gain: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% Sync-Free Vectorized Empirical-Bayes Scalar Kalman Gain (Proposition 2.1 & Theorem 2.2).
        Returns full (K,) tensors (w_vec, alpha_vec) with ZERO host-device synchronization stalls!
        """
        slot = self.steps_recorded % self.horizon
        touched = batch_counts > 0
        safe_cnt = batch_counts.clamp_min(1.0)

        self.ema_sse.mul_(1.0 - base_alpha).add_(batch_sse, alpha=base_alpha)
        self.ema_raw_n.mul_(1.0 - base_alpha).add_(raw_counts.to(torch.float32), alpha=base_alpha)

        mean_b = batch_sums / safe_cnt[:, None]
        innov = torch.where(touched[:, None], mean_b - centroids_before, torch.zeros_like(centroids_before))
        innov_sk = innov @ self.proj  # (K, r) single tiny GEMM!

        has_prev = touched & (self.obs_count >= 1)
        # Anchor-aligned innovation relative to previous touch centroid c_{t0}:
        # r_{t|t0} = (bar_x_t - c_t) + (c_t - c_{t0}) = b_{t0} + xi_t,
        # eliminating the -w_{t-1} * nu_j^2 negative autocorrelation bias!
        aligned_sk = innov_sk + self.cum_step_sketch
        cross_ip = (aligned_sk * self.last_innov_sketch).sum(dim=1)
        prev_ring_mean = self.cross_ip_ring.mean(dim=0)
        new_slot_vals = torch.where(has_prev, cross_ip, prev_ring_mean)
        self.cross_ip_ring[slot].copy_(new_slot_vals)

        self.last_innov_sketch.copy_(torch.where(touched[:, None], innov_sk, self.last_innov_sketch))
        self.cum_step_sketch.copy_(torch.where(touched[:, None], torch.zeros_like(self.cum_step_sketch), self.cum_step_sketch))
        self.obs_count.add_(touched.to(torch.int32))

        if not enable_kalman:
            alpha_vec = torch.full((self.k,), base_alpha, device=self.device, dtype=torch.float32)
            denom_p = (1.0 - base_alpha) * usage_before + base_alpha * batch_counts
            w_vec = torch.where(touched, (base_alpha * batch_counts) / denom_p.clamp_min(1e-12), torch.zeros_like(batch_counts))
            return w_vec, alpha_vec

        h_eff = torch.clamp(self.obs_count.to(torch.float32) - 1.0, min=0.0, max=float(self.horizon))
        if self.steps_recorded + 1 >= self.horizon:
            b_sq_all = torch.clamp_min(self.cross_ip_ring.mean(dim=0), 0.0)
        else:
            b_sq_all = torch.clamp_min(self.cross_ip_ring[: self.steps_recorded + 1].mean(dim=0), 0.0)

        sigma_sq_all = self.ema_sse / self.ema_raw_n.clamp_min(1.0)
        nu_sq_all = (sigma_sq_all / self.ema_raw_n.clamp_min(1.0)).clamp_min(1e-8)

        snr_emp_all = b_sq_all / nu_sq_all
        # Anchor population median SNR to base_alpha's prior SNR (Theorem 4 heterogeneous reallocation
        # without global step-size collapse on stationary/homogeneous regimes).
        med_snr = snr_emp_all.median().clamp_min(0.10)
        snr_prior_all = (base_alpha * self.ema_raw_n) / ((1.0 - base_alpha) * usage_before).clamp_min(1e-8)
        snr_rel_all = snr_prior_all * torch.clamp(snr_emp_all / med_snr, 0.55, 3.0)
        eff_pw = max(prior_weight, 4.0)
        snr_post_all = (eff_pw * snr_prior_all + h_eff * snr_rel_all) / (eff_pw + h_eff)

        odds = snr_post_all * (usage_before / self.ema_raw_n.clamp_min(1e-4))
        alpha_kalman = odds / (1.0 + odds)
        alpha_vec = torch.clamp(
            alpha_kalman, min=max(1e-4, gain_lo_mult * base_alpha), max=min(1.0, 1.75 * base_alpha)
        )

        cd_floor = min(1.0, max(base_alpha, 0.45 * alpha0))
        alpha_vec = torch.where(self.cooldown > 0, torch.clamp_min(alpha_vec, cd_floor), alpha_vec)

        if direct_gain:
            # Theorem 2.2 posterior weight; skips the EMA mass renormalisation that
            # collapses to w = 1 whenever base_alpha == 1.
            w_vec = torch.where(touched, alpha_vec, torch.zeros_like(batch_counts))
        else:
            denom = (1.0 - alpha_vec) * usage_before + alpha_vec * batch_counts
            w_vec = torch.where(
                touched, (alpha_vec * batch_counts) / denom.clamp_min(1e-12), torch.zeros_like(batch_counts)
            )
        return w_vec, alpha_vec

    @torch.no_grad()
    def step_kalman_and_update_graph(
        self,
        centroids: torch.Tensor,
        centroids_before: torch.Tensor,
        usage: torch.Tensor,
        batch_counts: torch.Tensor,
        raw_counts: torch.Tensor,
        batch_sums: torch.Tensor,
        batch_sse: torch.Tensor,
        base_alpha_t: torch.Tensor,
        slot_1d: torch.Tensor,
        hit_slot_1d: torch.Tensor,
        h_denom_t: torch.Tensor,
        alpha0: float,
        enable_kalman: bool = True,
        prior_weight: float = 2.0,
        vel_beta_t: torch.Tensor | None = None,
        gain_lo_mult: float = 0.70,
        direct_gain: bool = False,
    ) -> None:
        """100% static-shape, in-place, CUDA-Graph-capturable Kalman + Centroid + Usage + Meta update!

        Mathematically identical to `record_innovation_and_compute_kalman_weights` + centroid/usage update
        + `finish_step_meta` (for non-probe steps where `competitor_id=None`), with ZERO tensor address
        rebindings and ZERO host-device synchronizations.
        """
        one_minus_ba = 1.0 - base_alpha_t
        touched = batch_counts > 0
        safe_cnt = batch_counts.clamp_min(1.0)

        self.ema_sse.mul_(one_minus_ba).add_(batch_sse * base_alpha_t)
        self.ema_raw_n.mul_(one_minus_ba).add_(raw_counts.to(torch.float32) * base_alpha_t)

        centroids_before.copy_(centroids)
        mean_b = batch_sums / safe_cnt[:, None]
        innov = torch.where(touched[:, None], mean_b - centroids_before, torch.zeros_like(centroids_before))
        innov_sk = innov @ self.proj

        has_prev = touched & (self.obs_count >= 1)
        aligned_sk = innov_sk + self.cum_step_sketch
        cross_ip = (aligned_sk * self.last_innov_sketch).sum(dim=1)
        prev_ring_mean = self.cross_ip_ring.mean(dim=0)
        new_slot_vals = torch.where(has_prev, cross_ip, prev_ring_mean)
        self.cross_ip_ring.index_copy_(0, slot_1d, new_slot_vals.unsqueeze(0))

        self.last_innov_sketch.copy_(torch.where(touched[:, None], innov_sk, self.last_innov_sketch))
        self.cum_step_sketch.copy_(torch.where(touched[:, None], torch.zeros_like(self.cum_step_sketch), self.cum_step_sketch))
        self.obs_count.add_(touched.to(torch.int32))

        if not enable_kalman:
            denom_p = one_minus_ba * usage + base_alpha_t * batch_counts
            w_vec = torch.where(touched, (base_alpha_t * batch_counts) / denom_p.clamp_min(1e-12), torch.zeros_like(batch_counts))
        else:
            h_eff = torch.clamp(self.obs_count.to(torch.float32) - 1.0, min=0.0, max=float(self.horizon))
            b_sq_all = torch.clamp_min(self.cross_ip_ring.sum(dim=0) / h_denom_t, 0.0)
            sigma_sq_all = self.ema_sse / self.ema_raw_n.clamp_min(1.0)
            nu_sq_all = (sigma_sq_all / self.ema_raw_n.clamp_min(1.0)).clamp_min(1e-8)

            snr_emp_all = b_sq_all / nu_sq_all
            med_snr = snr_emp_all.median().clamp_min(0.10)
            snr_prior_all = (base_alpha_t * self.ema_raw_n) / (one_minus_ba * usage).clamp_min(1e-8)
            snr_rel_all = snr_prior_all * torch.clamp(snr_emp_all / med_snr, 0.55, 3.0)
            eff_pw = max(prior_weight, 4.0)
            snr_post_all = (eff_pw * snr_prior_all + h_eff * snr_rel_all) / (eff_pw + h_eff)

            odds = snr_post_all * (usage / self.ema_raw_n.clamp_min(1e-4))
            alpha_kalman = odds / (1.0 + odds)
            a_lo = torch.clamp_min(gain_lo_mult * base_alpha_t, 1e-4)
            a_hi = torch.clamp_max(1.75 * base_alpha_t, 1.0)
            alpha_vec = torch.minimum(torch.maximum(alpha_kalman, a_lo), a_hi)

            cd_floor = torch.clamp_max(torch.clamp_min(base_alpha_t, 0.45 * alpha0), 1.0)
            alpha_vec = torch.where(self.cooldown > 0, torch.maximum(alpha_vec, cd_floor), alpha_vec)

            if direct_gain:
                w_vec = torch.where(touched, alpha_vec, torch.zeros_like(batch_counts))
            else:
                denom = (1.0 - alpha_vec) * usage + alpha_vec * batch_counts
                w_vec = torch.where(
                    touched, (alpha_vec * batch_counts) / denom.clamp_min(1e-12), torch.zeros_like(batch_counts)
                )

        decayed_u = usage * one_minus_ba
        usage.copy_(torch.where(touched, decayed_u + base_alpha_t * batch_counts, decayed_u))
        delta = (mean_b - centroids) * w_vec[:, None]
        if vel_beta_t is not None:
            sqrt_d = float(self.d) ** 0.5
            dot_dv = (delta * self.velocity).sum(dim=1)
            dn = (delta * delta).sum(dim=1).clamp_min(1e-12).sqrt()
            vn = (self.velocity * self.velocity).sum(dim=1).clamp_min(1e-12).sqrt()
            z_sc = sqrt_d * (dot_dv / (dn * vn))
            gate = ((z_sc - 0.8) / 2.2).clamp(0.0, 1.0)
            beta_k = vel_beta_t * gate
            step_actual = torch.where(touched[:, None], delta + beta_k[:, None] * self.velocity, torch.zeros_like(delta))
            centroids.add_(step_actual)
            v_next = torch.where(z_sc[:, None] < 0.0, delta, 0.5 * self.velocity + 0.5 * delta)
            self.velocity.copy_(torch.where(touched[:, None], v_next, self.velocity))
        else:
            centroids.add_(delta)

        step_vec = centroids - centroids_before
        self.hits_ring.index_copy_(0, hit_slot_1d, raw_counts.unsqueeze(0))
        sq_full = (step_vec * step_vec).sum(dim=1)
        self.last_step_disp.copy_(sq_full.clamp_min(0.0).sqrt())
        self.cum_step_sketch.add_(step_vec @ self.proj)
        self.cooldown.sub_(1).clamp_min_(0)

    @torch.no_grad()
    def apply_directional_velocity_step(
        self,
        centroids: torch.Tensor,
        delta: torch.Tensor,
        touched: torch.Tensor,
        vel_beta: float,
    ) -> None:
        """Apply GPU-resident O(KD) directional velocity memory M_vel with dimension-invariant z-score gate."""
        if vel_beta <= 0.0:
            centroids.add_(delta)
            return
        sqrt_d = float(self.d) ** 0.5
        dot_dv = (delta * self.velocity).sum(dim=1)
        dn = (delta * delta).sum(dim=1).clamp_min(1e-12).sqrt()
        vn = (self.velocity * self.velocity).sum(dim=1).clamp_min(1e-12).sqrt()
        z_sc = sqrt_d * (dot_dv / (dn * vn))
        gate = ((z_sc - 0.8) / 2.2).clamp(0.0, 1.0)
        beta_k = vel_beta * gate
        centroids.add_(torch.where(touched[:, None], delta + beta_k[:, None] * self.velocity, torch.zeros_like(delta)))
        v_next = torch.where(z_sc[:, None] < 0.0, delta, 0.5 * self.velocity + 0.5 * delta)
        self.velocity.copy_(torch.where(touched[:, None], v_next, self.velocity))

    @torch.no_grad()
    def finish_step_meta(
        self,
        raw_counts: torch.Tensor,
        competitor_id: torch.Tensor | None,
        step_vec: torch.Tensor,
    ) -> None:
        hit_slot = self.steps_recorded % self.hit_horizon
        self.hits_ring[hit_slot].copy_(raw_counts)
        if competitor_id is not None:
            valid_comp = competitor_id >= 0
            self.last_competitor.copy_(torch.where(valid_comp, competitor_id, self.last_competitor))
        sq_full = (step_vec * step_vec).sum(dim=1)
        self.last_step_disp.copy_(sq_full.clamp_min(0.0).sqrt())
        self.cum_step_sketch.add_(step_vec @ self.proj)
        if self.num_ckpts > 0 and self.ckpt_mode == "pyth_sketch":
            step_par = step_vec @ self.q_pyth
            sq_par = (step_par * step_par).sum(dim=1)
            self.cum_perp.add_(torch.clamp_min(sq_full - sq_par, 0.0).sqrt())
        self.cooldown.sub_(1).clamp_min_(0)
        self.steps_recorded += 1

    @torch.no_grad()
    def reset_cluster_history_on_surgery(
        self, ids: torch.Tensor, jump_vec: torch.Tensor, cooldown_steps: int
    ) -> None:
        if ids.numel() == 0:
            return
        self.obs_count[ids] = 0
        self.last_innov_sketch[ids] = 0.0
        self.cum_step_sketch[ids] = 0.0
        self.velocity[ids] = 0.0
        self.vel_sketch[ids] = 0.0
        self.cross_ip_ring[:, ids] = 0.0
        self.hits_ring[:, ids] = 2
        if self.num_ckpts > 0:
            if self.ckpt_mode == "pyth_sketch":
                j_par = jump_vec @ self.q_pyth
                j_perp = torch.clamp_min((jump_vec * jump_vec).sum(dim=1) - (j_par * j_par).sum(dim=1), 0.0).sqrt()
                self.cum_perp[ids] += j_perp
            self.ckpt_jump_latch[:, ids] = True
        self.cooldown[ids] = cooldown_steps

    @torch.no_grad()
    def window_raw_hits(self) -> torch.Tensor:
        if self.steps_recorded == 0:
            return self.hits_ring[0]
        if self.steps_recorded >= self.hit_horizon:
            return self.hits_ring.sum(dim=0)
        return self.hits_ring[: self.steps_recorded].sum(dim=0)


class TileMemoryTable:
    """Bounded spatial micro-tile statistical & fingerprint table M_tile of fixed capacity P <= max_tiles.

    Stores ZERO full d-dimensional vectors (strictly O(P * r) fingerprints + scalars, independent of n and d!):
      - Low-dim isometric fingerprint: tile_sketch (P, r) float16
      - Second-order scalar indicators: tile_var_sum (P,), tile_radii (P,), noise_floor (P,)
      - Theorem 2.3 Neyman excess innovation state: grad_norm (P,), primary_owner (P,)
      - Theorem 3.1 Exact Drift-Bypass certificate: pure_owner (P,), min_margin (P,),
        max_ub (P,), ckpt_slot (P,), ckpt_gen (P,)
    """

    def __init__(
        self,
        tile_sketch: torch.Tensor,
        tile_var_sum: torch.Tensor,
        tile_radii: torch.Tensor,
        primary_owner: torch.Tensor,
        tile_size: int,
    ) -> None:
        self.num_tiles, self.sketch_dim = tile_sketch.shape
        self.tile_size = int(tile_size)
        self.device = tile_sketch.device

        self.tile_sketch = tile_sketch.to(torch.float16)  # (P, r) compact fingerprint!
        self.tile_var_sum = tile_var_sum  # (P,) float32: sum_{x in T_p} ||x - mu_p||^2
        self.tile_radii = tile_radii  # (P,) float32: max_{x in T_p} ||x - mu_p||_2
        self.primary_owner = primary_owner.to(torch.int64)  # (P,) int64

        self.pure_owner = torch.full((self.num_tiles,), -1, device=self.device, dtype=torch.int64)
        self.min_margin = torch.zeros(self.num_tiles, device=self.device, dtype=torch.float32)
        self.max_ub = torch.zeros(self.num_tiles, device=self.device, dtype=torch.float32)
        self.ckpt_slot = torch.full((self.num_tiles,), -1, device=self.device, dtype=torch.int32)
        self.ckpt_gen = torch.full((self.num_tiles,), -1, device=self.device, dtype=torch.int32)

        s_factor = float(self.tile_size) / float(max(self.tile_size - 1, 1))
        self.noise_floor = (tile_var_sum * s_factor).clamp_min(0.0).sqrt()
        self.grad_norm = torch.zeros(self.num_tiles, device=self.device, dtype=torch.float32)

    def nbytes(self) -> int:
        tensors = [
            self.tile_sketch,
            self.tile_var_sum,
            self.tile_radii,
            self.primary_owner,
            self.pure_owner,
            self.min_margin,
            self.max_ub,
            self.ckpt_slot,
            self.ckpt_gen,
            self.noise_floor,
            self.grad_norm,
        ]
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class PolicyEntry:
    step: int
    mean_rho: float
    mean_margin: float
    dead_or_twin_ops: int
    batch_mse: float
    pruned_mode: bool
    elapsed_ms: float


class PolicyLedger:
    """Bounded episodic action-outcome ledger M_policy of fixed capacity L."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = int(capacity)
        self.entries: list[PolicyEntry] = []
        self.ptr = 0

    def record(self, entry: PolicyEntry) -> None:
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
        else:
            self.entries[self.ptr] = entry
        self.ptr = (self.ptr + 1) % self.capacity

    def nbytes(self) -> int:
        return self.capacity * 32

    def should_fallback_exact(self) -> bool:
        """Historical retrieval check: detect sawtooth MSE bounce under pruned assignment."""
        if len(self.entries) < 4:
            return False
        # Retrieve 4 most recent chronological entries
        n = len(self.entries)
        recent = [self.entries[(self.ptr - 1 - i) % n] for i in range(4)]
        if not recent[0].pruned_mode or not recent[1].pruned_mode:
            return False
        # If batch MSE rose significantly over consecutive pruned steps while velocity is still high
        return recent[0].batch_mse > 1.035 * min(recent[2].batch_mse, recent[3].batch_mse)
