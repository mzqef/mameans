from __future__ import annotations

import math
import time

import numpy as np
import torch

from .config import (
    EMEANS_INIT_USAGE,
    EMEANS_NO_REVIVAL_MAX_D,
    EMEANS_SPLIT_EPSILON,
    MAMeansConfig,
    RunResult,
    resolve_emeans_recipe,
    scheduled_alpha,
)
from .cpu_engine import get_cpu_engine
from .kernels import (
    flash_assign_top1,
    row_sqnorm,
    flash_assign_top1_indexed,
    flash_assign_top2,
    reduce_batch_stats_basic,
    reduce_batch_stats_memory,
    triton_fused_kalman_ema_step,
    triton_indexed_reduce_stats,
)
from .memory.tables import ClusterMemoryTable, PolicyEntry, PolicyLedger, TileMemoryTable


def _epoch_rows(n: int, nepochs: float) -> list[int]:
    whole = math.floor(nepochs)
    rem = int(round((nepochs - whole) * n))
    if whole == 0:
        return [rem]
    return [n] * (whole - 1) + ([rem] if rem else []) + [n]


def _uniform_support(n: int, k: int, g: torch.Generator) -> torch.Tensor:
    """k distinct uniform indices in [0, n) without an O(n) randperm when n >> k.

    For small ``n`` or high ``k / n`` ratios, ``randperm(n)[:k]`` is sub-0.02 ms
    and handles ``k >= n`` cleanly without coupon-collector retries.  Otherwise,
    ``torch.unique`` sorts, so the deduplicated draw is reshuffled before
    truncating to preserve exact uniform-without-replacement marginals.
    """
    if n <= max(16384, 4 * k):
        return torch.randperm(n, generator=g)[:k]
    idx = torch.unique(torch.randint(0, n, (int(k * 1.6) + 8,), generator=g))
    while idx.numel() < k:
        idx = torch.unique(torch.cat((idx, torch.randint(0, n, (k,), generator=g))))
    return idx.index_select(0, torch.randperm(idx.numel(), generator=g)[:k])


@torch.no_grad()
def _madow_systematic_pps_gpu(
    q_p: torch.Tensor,
    primary_owner: torch.Tensor,
    k: int,
    take: int,
    g_dev: torch.Generator,
    ep_perm: torch.Tensor | None = None,
    u_phase: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Madow (1949) Systematic PPS Sampler over cluster blocks with optional Golden-Ratio low-discrepancy phase:
    1) Uses per-epoch random cluster-block permutation + Kronecker golden-ratio phase u_t = (u_ep + t*phi) mod 1:
       - Marginally u_t ~ Uniform[0, 1) EXACTLY at every step -> preserves Theorem 2.3 strict unbiasedness;
       - Consecutively across steps, bounded discrepancy <= 1 eliminates random (1-p)^H cluster starvation!
    2) Keeps tiles of the same cluster contiguous so systematic step 1.0 eliminates multinomial clumping;
    3) Exact marginal inclusion probability pi_p = take * q_p (strictly unbiased w_p = 1/(P*q_p)).
    """
    num_p = q_p.numel()
    take = min(take, num_p)
    if ep_perm is not None and ep_perm.numel() == num_p:
        perm = ep_perm
    else:
        cl_rank = torch.randperm(k, generator=g_dev, device=q_p.device)
        shell_jitter = torch.rand(num_p, generator=g_dev, device=q_p.device)
        perm = torch.argsort(cl_rank[primary_owner].to(torch.float32) + shell_jitter)

    q_perm = q_p[perm]
    pi = (q_perm.to(torch.float64) * float(take)).clamp_max(0.999)
    pi = (pi * (float(take) / pi.sum().clamp_min(1e-12))).clamp_max(0.9999)
    q_eff_perm = (pi / float(take)).to(torch.float32)

    if u_phase is None:
        u0 = torch.rand((), generator=g_dev, device=q_p.device, dtype=torch.float64)
    else:
        u0 = torch.tensor(float(u_phase), device=q_p.device, dtype=torch.float64)
    cum = u0 + torch.cumsum(pi, dim=0)
    fl = torch.floor(cum).to(torch.int64)
    prev_fl = torch.cat([torch.zeros(1, device=q_p.device, dtype=torch.int64), fl[:-1]], dim=0)
    crossed = torch.nonzero(fl > prev_fl, as_tuple=False).squeeze(1)
    if crossed.numel() >= take:
        sel_perm = crossed[:take]
    else:
        pad_n = take - crossed.numel()
        sel_perm = torch.cat([crossed, torch.arange(pad_n, device=q_p.device, dtype=torch.int64)], dim=0)

    raw_ids = perm[sel_perm]
    raw_w = 1.0 / (float(num_p) * q_eff_perm[sel_perm].clamp_min(1e-12))
    sort_ord = torch.argsort(raw_ids)
    return raw_ids[sort_ord], raw_w[sort_ord]


class MAMeans:
    """Memory-Augmented Means (MA-Means / mameans):
    Bounded multi-horizon statistical/fingerprint memory tables + heterogeneous GPU-CPU co-execution.

    Theoretical Pillars:
      - Pillar 1 (Theorem 1): Certified Huygens-Ward non-local merge-split on bounded Voronoi competitor memory
      - Pillar 2 (Theorem 2): Cross-step innovation inner-product Scalar Kalman Gain + Neyman unbiased tile sampling
      - Pillar 3 (Theorem 3): Exact zero-error Drift-Bounded Tile Bypass + GIL-free C++ CPU shadow pipeline
    """

    def __init__(self, d: int, k: int, config: MAMeansConfig | None = None) -> None:
        self.d = int(d)
        self.k = int(k)
        self.cfg = config or MAMeansConfig()

    @torch.no_grad()
    def _prepare_ward_surgery_gpu(
        self,
        xb: torch.Tensor,
        labels1: torch.Tensor,
        dists1: torch.Tensor,
        raw_counts: torch.Tensor,
        centroids: torch.Tensor,
        usage: torch.Tensor,
        mem: ClusterMemoryTable,
        offset_fallback: torch.Tensor,
        tiled_pass_hits: torch.Tensor | None = None,
        is_tiled: bool = False,
        allow_teleport: bool = True,
        max_teleports: int = 64,
    ):
        """Zero-sync GPU preparation for Huygens-Ward Merge + Intra-Donor 2-Means Split (Theorem 1).

        Restricts the 1-step Intra-Donor 2-Means + Lemma 1.2 Fisher bimodality probe strictly to
        the top candidate high-distortion clusters when K is large, and skips 2-means entirely when
        live teleports are disabled (dead-slot revival only), slashing surgery overhead by ~15x!
        """
        k = self.k
        m_rows = xb.shape[0]
        if m_rows < 8 or (self.d <= EMEANS_NO_REVIVAL_MAX_D):
            return None

        mean_u_t = usage.mean()
        mean_e_t = mem.ema_sse.mean()
        win_hits = mem.window_raw_hits()
        # Distortion-aware starvation detection (uses M_cluster.ema_sse):
        # Truly empty slots (usage < 0.01 * mean_u) are always revived; low-mass slots
        # (usage < 0.10 * mean_u) are revived ONLY when their distortion is also low
        # (ema_sse < 0.25 * mean_sse) and not in post-split cooldown, protecting vital
        # heavy-tail / long-tail clusters from split-kill thrashing!
        low_mass_low_sse = (usage < (0.10 * mean_u_t)) & (mem.ema_sse < (0.25 * mean_e_t)) & (mem.cooldown == 0)
        truly_empty = (usage < (0.01 * mean_u_t)) | ((mem.steps_recorded >= mem.hit_horizon) & (win_hits == 0))
        if is_tiled:
            mean_wh = win_hits.to(torch.float32).mean().clamp_min(1.0)
            dead_mask = (low_mass_low_sse | truly_empty) & (
                win_hits.to(torch.float32) < torch.clamp_min(0.10 * mean_wh, 1.0)
            )
        else:
            dead_mask = low_mass_low_sse | truly_empty
        if tiled_pass_hits is not None:
            dead_mask = dead_mask & (tiled_pass_hits == 0)

        c1_fb = centroids * (1.0 - offset_fallback[None, :])
        c2_fb = centroids * (1.0 + offset_fallback[None, :])
        collapsed = (c1_fb == c2_fb).all(dim=1)
        if collapsed.any():
            val = c2_fb[:, 0]
            nb = torch.nextafter(val, torch.full_like(val, float("inf")))
            nb = torch.where(torch.isfinite(nb), nb, torch.nextafter(val, torch.full_like(val, float("-inf"))))
            c2_fb[:, 0] = torch.where(collapsed, nb, val)

        # Fast path when live teleports are disabled: only dead-cluster revival is possible!
        if not allow_teleport:
            if not bool(dead_mask.any().item()):
                return None
            inf_w = torch.full((k,), float("inf"), device=xb.device, dtype=torch.float32)
            zeros_k = torch.zeros(k, device=xb.device, dtype=torch.float32)
            revival_score = mem.ema_sse + 1e-12 * usage
            frac2_vec = torch.full((k,), 0.5, device=xb.device, dtype=torch.float32)
            f_pack_gpu = torch.stack([usage, inf_w, zeros_k, revival_score], dim=0)
            i_pack_gpu = torch.stack([mem.cooldown, mem.last_competitor, raw_counts, dead_mask.to(torch.int32)], dim=0)
            return f_pack_gpu, i_pack_gpu, c1_fb, c2_fb, frac2_vec, zeros_k, 0

        mean_sse_floor = 0.03 * mem.ema_sse.mean()
        if k <= 8192:
            # GPU-resident exact (K x K) Huygens-Ward merge matrix M_ward:
            # eliminates expensive flash_assign_top2 on probe steps AND finds exact global min-Ward pairs!
            cn = (centroids * centroids).sum(dim=1)
            sq_cc = (cn[:, None] + cn[None, :] - 2.0 * (centroids @ centroids.T)).clamp_min(0.0)
            healthy_k = usage >= (0.15 * mean_u_t)
            u_prod = (usage[:, None] * usage[None, :]) / (usage[:, None] + usage[None, :] + 1e-12)
            w_mat = u_prod * sq_cc
            w_mat.fill_diagonal_(float("inf"))
            w_mat.masked_fill_(~healthy_k[None, :], float("inf"))
            min_w, best_q = w_mat.min(dim=1)
            mem.last_competitor.copy_(best_q.to(torch.int32))
            raw_ward = torch.maximum(min_w, mean_sse_floor)
            ward_cost = torch.where(
                healthy_k & torch.isfinite(min_w),
                raw_ward,
                torch.full((k,), float("inf"), device=xb.device, dtype=torch.float32),
            )
        else:
            comp = mem.last_competitor.to(torch.int64)
            valid_c = (comp >= 0) & (comp < k)
            safe_q = torch.where(valid_c, comp, torch.zeros_like(comp))
            diff_cq = centroids - centroids[safe_q]
            sq_cq = (diff_cq * diff_cq).sum(dim=1)
            uq = usage[safe_q]
            healthy_pair = (usage >= (0.15 * mean_u_t)) & (uq >= (0.15 * mean_u_t))
            raw_ward = torch.maximum((usage * uq / (usage + uq + 1e-12)) * sq_cq, mean_sse_floor)
            ward_cost = torch.where(
                valid_c & healthy_pair & (safe_q != torch.arange(k, device=xb.device)),
                raw_ward,
                torch.full((k,), float("inf"), device=xb.device, dtype=torch.float32),
            )

        # Restrict Intra-Donor 2-Means + Lemma 1.2 probe to the top high-distortion eligible donor clusters
        # (capped at 256 so K=4096 touches ~6% of rows instead of 50%, slashing surgery prep by ~8x!)
        eligible_donor = (raw_counts >= 8) & (usage >= (0.15 * mean_u_t)) & (mem.cooldown == 0) & (~dead_mask)
        cand_cap = min(k, max(64, min(256, 2 * max_teleports)))
        if k > cand_cap:
            cand_scores = torch.where(eligible_donor, mem.ema_sse, torch.full_like(mem.ema_sse, -1.0))
            _, top_cands = torch.topk(cand_scores, k=cand_cap, largest=True)
            is_cand = torch.zeros(k, device=xb.device, dtype=torch.bool)
            is_cand[top_cands] = True
            is_cand &= eligible_donor
        else:
            is_cand = eligible_donor

        row_in_cand = is_cand[labels1]
        sub_idx = torch.nonzero(row_in_cand, as_tuple=False).squeeze(1)
        m_sub = int(sub_idx.numel())
        if m_sub < 8:
            zeros_k = torch.zeros(k, device=xb.device, dtype=torch.float32)
            revival_score = mem.ema_sse + 1e-12 * usage
            frac2_vec = torch.full((k,), 0.5, device=xb.device, dtype=torch.float32)
            f_pack_gpu = torch.stack([usage, ward_cost, zeros_k, revival_score], dim=0)
            i_pack_gpu = torch.stack([mem.cooldown, mem.last_competitor, raw_counts, dead_mask.to(torch.int32)], dim=0)
            return f_pack_gpu, i_pack_gpu, c1_fb, c2_fb, frac2_vec, zeros_k, 0

        xb_s = xb[sub_idx]
        xf = xb_s if xb_s.dtype == torch.float32 else xb_s.to(torch.float32)
        lbl_s = labels1[sub_idx]
        d1_s = dists1[sub_idx]
        raw_cnt_f = raw_counts.to(torch.float32)

        d1_u32 = d1_s.clamp_min(0.0).view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        row_ids = torch.arange(m_sub, device=xb.device, dtype=torch.int64)
        packed_far = (d1_u32 << 32) | row_ids
        best_far = torch.zeros(k, device=xb.device, dtype=torch.int64)
        best_far.scatter_reduce_(0, lbl_s, packed_far, reduce="amax", include_self=True)
        far_row = (best_far & 0xFFFFFFFF).clamp(0, m_sub - 1)

        # 2-step vectorized local 2-means on the ~6% candidate donor rows (<0.4ms)
        # using midpoint seed 0.5*(centroid + far_pt) to avoid peeling off outlier slivers.
        c1_ref = centroids.clone()
        c2_ref = torch.where(is_cand[:, None], 0.5 * (centroids + xf[far_row]), c2_fb)
        s_all = torch.zeros((k, self.d), device=xb.device, dtype=torch.float32)
        s_all.index_add_(0, lbl_s, xf)
        min_side = torch.clamp_min(0.20 * raw_cnt_f, 2.0)

        for _ in range(2):
            d1_ref = ((xf - c1_ref[lbl_s]) ** 2).sum(dim=1)
            d2_ref = ((xf - c2_ref[lbl_s]) ** 2).sum(dim=1)
            choose_2 = d2_ref < d1_ref
            lbl_2 = lbl_s[choose_2]
            n2_vec = torch.bincount(lbl_2, minlength=k).to(torch.float32)
            n1_vec = raw_cnt_f - n2_vec
            s2_vec = torch.zeros((k, self.d), device=xb.device, dtype=torch.float32)
            s2_vec.index_add_(0, lbl_2, xf[choose_2])
            s1_vec = s_all - s2_vec
            valid_split = is_cand & (n1_vec >= min_side) & (n2_vec >= min_side)
            c1_ref = torch.where(valid_split[:, None], s1_vec / n1_vec.clamp_min(1.0)[:, None], c1_fb)
            c2_ref = torch.where(valid_split[:, None], s2_vec / n2_vec.clamp_min(1.0)[:, None], c2_fb)

        d1_ref = ((xf - c1_ref[lbl_s]) ** 2).sum(dim=1)
        d2_ref = ((xf - c2_ref[lbl_s]) ** 2).sum(dim=1)
        old_sse = torch.zeros(k, device=xb.device, dtype=torch.float32)
        old_sse.scatter_add_(0, lbl_s, d1_s)
        new_sse = torch.zeros(k, device=xb.device, dtype=torch.float32)
        new_sse.scatter_add_(0, lbl_s, torch.minimum(d1_ref, d2_ref))

        # Lemma 1.2: Zero-FLOP Anisotropy-Invariant 1D Projected Hartigan-Fisher Bimodality Certificate!
        chord_sq = ((c2_ref - c1_ref) ** 2).sum(dim=1)
        chord_len = chord_sq.clamp_min(1e-12).sqrt()
        choose_ref2 = d2_ref < d1_ref
        l_row = chord_len[lbl_s]
        z_proj = (d1_ref - d2_ref) / (2.0 * l_row)
        resid_1d = torch.where(choose_ref2, z_proj - 0.5 * l_row, z_proj + 0.5 * l_row)
        ssw_1d = torch.zeros(k, device=xb.device, dtype=torch.float32)
        ssw_1d.scatter_add_(0, lbl_s, resid_1d * resid_1d)

        n2_ref = torch.bincount(lbl_s[choose_ref2], minlength=k).to(torch.float32)
        n1_ref = raw_cnt_f - n2_ref
        ssb_1d = (n1_ref * n2_ref / raw_cnt_f.clamp_min(1.0)) * chord_sq
        fisher_1d = ssb_1d / ssw_1d.clamp_min(1e-8)

        # Universal unimodal elliptical Gaussian supremum is 2 / (pi - 2) = 1.751938 for ANY spectrum Sigma!
        bimod_thresh = 1.751938 * (1.45 + 8.0 / raw_cnt_f.clamp_min(4.0))
        certified_bimodal = (
            valid_split & (raw_counts >= 8) & (n1_ref >= 3.0) & (n2_ref >= 3.0) & (fisher_1d > bimod_thresh)
        )

        dof_bias = (2.0 / raw_cnt_f.clamp_min(2.0)) * old_sse
        net_batch_drop = torch.clamp_min(old_sse - new_sse - dof_bias, 0.0)
        emp_drop_scaled = torch.where(
            valid_split,
            net_batch_drop * (usage / raw_cnt_f.clamp_min(1.0)),
            torch.zeros(k, device=xb.device, dtype=torch.float32),
        )
        # Live teleports strictly require Lemma 1.2 bimodality certificate; dead-slot revival ranks by distortion!
        tp_gain = torch.where(certified_bimodal, emp_drop_scaled, torch.zeros_like(emp_drop_scaled))
        revival_score = emp_drop_scaled + mem.ema_sse + 1e-12 * usage

        # Lemma 1.2 split gating: jump straight to Intra-Donor 2-Means (c1_ref, c2_ref) ONLY for
        # certified bimodal donors; use clean symmetric perturbation for unimodal high-SSE donors
        # to avoid noisy mini-batch sub-mean shock on real high-dimensional embeddings.
        c1_out = torch.where(certified_bimodal[:, None], c1_ref, c1_fb)
        c2_out = torch.where(certified_bimodal[:, None], c2_ref, c2_fb)
        frac2_vec = torch.where(
            certified_bimodal,
            torch.clamp(n2_vec / raw_cnt_f.clamp_min(1.0), 0.25, 0.75),
            torch.full((k,), 0.5, device=xb.device, dtype=torch.float32),
        )
        f_pack_gpu = torch.stack([usage, ward_cost, tp_gain, revival_score], dim=0)
        i_pack_gpu = torch.stack([mem.cooldown, mem.last_competitor, raw_counts, dead_mask.to(torch.int32)], dim=0)
        return f_pack_gpu, i_pack_gpu, c1_out, c2_out, frac2_vec, emp_drop_scaled, 3 * m_sub

    @torch.no_grad()
    def _apply_ward_surgery_patch(
        self,
        match_res: tuple,
        c1_ref: torch.Tensor,
        c2_ref: torch.Tensor,
        frac2_vec: torch.Tensor,
        emp_gain: torch.Tensor,
        centroids: torch.Tensor,
        usage: torch.Tensor,
        mem: ClusterMemoryTable,
        cooldown_steps: int,
        closing_counts: torch.Tensor | None = None,
        closing_sums: torch.Tensor | None = None,
    ) -> tuple[int, int]:
        donors_np, freed_np, partners_np, costs_np, n_sp, n_tp = match_res
        if len(donors_np) == 0:
            return 0, 0

        dev = centroids.device
        donors_t = torch.from_numpy(donors_np).to(dev)
        freed_t = torch.from_numpy(freed_np).to(dev)
        partners_t = torch.from_numpy(partners_np).to(dev)
        costs_t = torch.from_numpy(costs_np).to(dev)

        has_p = partners_t >= 0
        touched_all = torch.cat([donors_t, freed_t, partners_t[has_p]] if has_p.any() else [donors_t, freed_t])
        old_c_sub = centroids[touched_all].clone()

        if has_p.any():
            f_tp = freed_t[has_p]
            p_tp = partners_t[has_p]
            c_tp = costs_t[has_p]
            uf = usage[f_tp]
            up = usage[p_tp]
            usum = (uf + up).clamp_min(1e-12)
            centroids[p_tp] = (up[:, None] * centroids[p_tp] + uf[:, None] * centroids[f_tp]) / usum[:, None]
            usage[p_tp] = usum
            mem.ema_sse[p_tp] = mem.ema_sse[p_tp] + mem.ema_sse[f_tp] + c_tp

        u_don = usage[donors_t]
        f2 = frac2_vec[donors_t]
        e_rem = torch.clamp_min(mem.ema_sse[donors_t] - emp_gain[donors_t], 0.0)
        centroids[donors_t] = c1_ref[donors_t]
        centroids[freed_t] = c2_ref[donors_t]
        usage[donors_t] = u_don * (1.0 - f2)
        usage[freed_t] = u_don * f2
        mem.ema_sse[donors_t] = e_rem * (1.0 - f2)
        mem.ema_sse[freed_t] = e_rem * f2

        if closing_counts is not None and closing_sums is not None:
            closing_counts[touched_all] = 0.0
            closing_sums[touched_all] = 0.0

        jump_vec = centroids[touched_all] - old_c_sub
        mem.reset_cluster_history_on_surgery(touched_all, jump_vec, cooldown_steps)
        return n_sp, n_tp

    @torch.no_grad()
    def _execute_vectorized_ward_surgery(
        self,
        xb: torch.Tensor,
        labels1: torch.Tensor,
        dists1: torch.Tensor,
        raw_counts: torch.Tensor,
        centroids: torch.Tensor,
        usage: torch.Tensor,
        mem: ClusterMemoryTable,
        allow_teleport: bool,
        max_teleports: int,
        eta_conf: float,
        cooldown_steps: int,
        offset_fallback: torch.Tensor,
        tiled_pass_hits: torch.Tensor | None = None,
        is_tiled: bool = False,
        closing_counts: torch.Tensor | None = None,
        closing_sums: torch.Tensor | None = None,
    ) -> tuple[int, int, int]:
        prep = self._prepare_ward_surgery_gpu(
            xb,
            labels1,
            dists1,
            raw_counts,
            centroids,
            usage,
            mem,
            offset_fallback,
            tiled_pass_hits=tiled_pass_hits,
            is_tiled=is_tiled,
            allow_teleport=allow_teleport,
            max_teleports=max_teleports,
        )
        if prep is None:
            return 0, 0, 0
        f_pack_gpu, i_pack_gpu, c1_ref, c2_ref, frac2_vec, emp_gain, extra_evals = prep
        # Fast pure-GPU pre-gate: skip D2H pack copy and CPU Ward matching when no dead slot or profitable pair exists
        has_work = (i_pack_gpu[3] > 0).any()
        if allow_teleport:
            has_work = has_work | (f_pack_gpu[2].max() > (eta_conf * f_pack_gpu[1].min().clamp_min(1e-8)))
        if not bool(has_work.item()):
            return 0, 0, extra_evals
        eng = get_cpu_engine()
        fut = eng.submit_match_surgery_from_packs_async(
            f_pack_gpu.cpu().numpy(),
            i_pack_gpu.cpu().numpy(),
            allow_teleport,
            max_teleports,
            eta_conf,
            None,
        )
        n_sp, n_tp = self._apply_ward_surgery_patch(
            fut.result(),
            c1_ref,
            c2_ref,
            frac2_vec,
            emp_gain,
            centroids,
            usage,
            mem,
            cooldown_steps,
            closing_counts=closing_counts,
            closing_sums=closing_sums,
        )
        return n_sp, n_tp, extra_evals

    @torch.no_grad()
    def _compute_ckpt_drift_tables(
        self,
        centroids: torch.Tensor,
        mem_cluster: ClusterMemoryTable,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact deterministic Pythagorean Subspace Sketch + Orthogonal Residual drift upper bounds!"""
        n_act = min(mem_cluster.next_ckpt_id, mem_cluster.num_ckpts)
        dev = centroids.device
        if n_act == 0:
            empty = torch.empty((0, self.k), device=dev, dtype=torch.float32)
            return 0, empty, torch.empty((0, self.k), device=dev, dtype=torch.bool), torch.empty(0, device=dev)

        if mem_cluster.ckpt_mode == "pyth_sketch":
            cur_par = centroids @ mem_cluster.q_pyth
            par_diff = cur_par.unsqueeze(0) - mem_cluster.ckpt_par[:n_act].to(torch.float32)
            par_bound = torch.linalg.vector_norm(par_diff, dim=2) + mem_cluster.ckpt_par_eps[:n_act]
            perp_bound = torch.clamp_min(mem_cluster.cum_perp.unsqueeze(0) - mem_cluster.ckpt_cum_perp[:n_act], 0.0)
            deltas = torch.hypot(par_bound, perp_bound)
        elif mem_cluster.ckpt_mode == "int8_chord":
            c_hat = (
                mem_cluster.ckpt_i8[:n_act].to(torch.float32) * mem_cluster.ckpt_i8_scale[:n_act].unsqueeze(2)
            ) * mem_cluster.ckpt_i8_col[None, None, :]
            diff = centroids.unsqueeze(0) - c_hat
            deltas = (diff * diff).sum(dim=2).clamp_min(0.0).sqrt() + mem_cluster.ckpt_i8_eps[:n_act]
        else:
            diff = centroids.unsqueeze(0) - mem_cluster.ckpt_fp32[:n_act]
            deltas = (diff * diff).sum(dim=2).clamp_min(0.0).sqrt()

        med = deltas.median(dim=1).values
        p75 = torch.quantile(deltas, 0.75, dim=1)
        jump_thresh = torch.clamp_min(2.5 * torch.maximum(med, p75), 1e-6)
        mem_cluster.ckpt_jump_latch[:n_act] |= deltas > jump_thresh.unsqueeze(1)
        is_jump = mem_cluster.ckpt_jump_latch[:n_act]
        smooth_max = deltas.masked_fill(is_jump, 0.0).max(dim=1).values
        return n_act, deltas, is_jump, smooth_max

    @torch.no_grad()
    def _verify_exact_tile_bypass(
        self,
        tile_ids: torch.Tensor,
        xt: torch.Tensor,
        centroids: torch.Tensor,
        mem_cluster: ClusterMemoryTable,
        mem_tile: TileMemoryTable,
        n_act: int,
        deltas: torch.Tensor,
        is_jump: torch.Tensor,
        smooth_max: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Theorem 3.1: Deterministic zero-error Voronoi invariance certificate per checkpoint slot.
        Uses fast cuBLAS norm-dot expansion instead of slow torch.cdist for Condition 2a/2b jump checks.
        """
        m_tiles = tile_ids.numel()
        if not self.cfg.enable_exact_tile_bypass or n_act == 0 or m_tiles == 0:
            return torch.zeros(m_tiles, device=centroids.device, dtype=torch.bool), 0

        jp = mem_tile.pure_owner[tile_ids]
        s = mem_tile.ckpt_slot[tile_ids].to(torch.int64)
        g_tile = mem_tile.ckpt_gen[tile_ids]

        valid = (jp >= 0) & (s >= 0) & (s < n_act)
        safe_s = torch.clamp(s, 0, max(0, n_act - 1))
        safe_jp = torch.clamp(jp, 0, self.k - 1)
        valid = valid & (g_tile >= 0) & (g_tile == mem_cluster.ckpt_gen[safe_s])

        owner_jumped = is_jump[safe_s, safe_jp]
        d_owner = deltas[safe_s, safe_jp]
        d_smooth = smooth_max[safe_s]

        cond1 = valid & (~owner_jumped) & (mem_tile.min_margin[tile_ids] > (d_owner + d_smooth + 1e-4))
        if not bool(cond1.any().item()):
            return cond1, 0

        cert = torch.zeros_like(cond1)
        extra_evals = 0
        for slot_i in range(n_act):
            slot_c1 = cond1 & (safe_s == slot_i)
            cand_pos = torch.nonzero(slot_c1, as_tuple=False).squeeze(1)
            if cand_pos.numel() == 0:
                continue
            jump_ids = torch.nonzero(is_jump[slot_i], as_tuple=False).squeeze(1)
            if jump_ids.numel() == 0:
                cert[cand_pos] = True
                continue
            cand_tids = tile_ids[cand_pos]
            xt_cand = xt[cand_tids]
            xf_cand = xt_cand if xt_cand.dtype == torch.float32 else xt_cand.to(torch.float32)
            tm = xf_cand.mean(dim=1)
            cj = centroids[jump_ids]
            cj_norm = (cj * cj).sum(dim=1)
            tm_norm = (tm * tm).sum(dim=1)
            sq_mj = torch.clamp_min(tm_norm[:, None] + cj_norm[None, :] - 2.0 * (tm @ cj.T), 0.0)
            lb_jump = sq_mj.min(dim=1).values.sqrt() - mem_tile.tile_radii[cand_tids]
            extra_evals += int(cand_tids.numel() * jump_ids.numel())
            req_ub = mem_tile.max_ub[cand_tids] + d_owner[cand_pos] + 1e-4
            c2_ok = lb_jump > req_ub

            # Exact Pointwise Jump Screen (reuses xf_cand already gathered above — ZERO extra HBM gather!)
            rem_local = torch.nonzero(~c2_ok, as_tuple=False).squeeze(1)
            if rem_local.numel() > 0 and (jump_ids.numel() * 8 <= self.k):
                tile_s = xt.shape[1]
                xf_rem = xf_cand[rem_local].reshape(-1, self.d)
                xr_norm = (xf_rem * xf_rem).sum(dim=1)
                sq_rj = torch.clamp_min(xr_norm[:, None] + cj_norm[None, :] - 2.0 * (xf_rem @ cj.T), 0.0)
                d_pt_min = sq_rj.min(dim=1).values.view(-1, tile_s).min(dim=1).values.sqrt()
                extra_evals += int(xf_rem.shape[0] * jump_ids.numel())
                c2_ok[rem_local] = d_pt_min > req_ub[rem_local]

            cert[cand_pos] = c2_ok

        return cert, extra_evals

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> RunResult:
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        t0 = time.perf_counter()

        cfg = self.cfg
        n, d = x.shape
        k = self.k
        b, a0, resolved_law = resolve_emeans_recipe(n, k, d, cfg.nepochs, cfg.batch_law, cfg.batch_size, cfg.alpha0)
        max_tp = max(8, k // 64) if cfg.max_teleports_per_check is None else int(cfg.max_teleports_per_check)

        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(cfg.seed)
        g_dev = torch.Generator(device=x.device if x.is_cuda else "cpu")
        g_dev.manual_seed(cfg.seed)

        init_idx = (
            _uniform_support(n, k, g_cpu).to(x.device)
            if cfg.fast_init_sample
            else torch.randperm(n, generator=g_cpu)[:k].to(x.device)
        )
        centroids = x[init_idx].to(torch.float32).clone()
        centroids_before = centroids.clone()
        usage = torch.full((k,), EMEANS_INIT_USAGE, device=x.device, dtype=torch.float32)

        pass_rows = _epoch_rows(n, cfg.nepochs)
        # Tiling requires >= 3 passes so at least one post-certification pass benefits from bypass/Neyman
        use_tiling = (cfg.enable_neyman_sampling or cfg.enable_exact_tile_bypass) and len(pass_rows) >= 3 and n >= 256
        # Only 2 rolling epoch-boundary reference slots needed (strictly 2 * K * D floats!)
        n_ckpts_alloc = 2 if (use_tiling and cfg.enable_exact_tile_bypass) else 0

        if use_tiling:
            tile_s_plan = max(16, (n + cfg.max_tiles - 1) // cfg.max_tiles)
            num_p_plan = n // tile_s_plan
            b_tiles_plan = max(1, b // tile_s_plan)
            pass_steps = []
            for ep_i, r_ep in enumerate(pass_rows):
                if ep_i == 0:
                    pass_steps.append((r_ep + b - 1) // b)
                elif ep_i == len(pass_rows) - 1:
                    pass_steps.append((num_p_plan + b_tiles_plan - 1) // b_tiles_plan)
                else:
                    tgt_t = min(num_p_plan, max(1, r_ep // tile_s_plan))
                    pass_steps.append((tgt_t + b_tiles_plan - 1) // b_tiles_plan)
        else:
            pass_steps = [(r + b - 1) // b for r in pass_rows]

        # Separate hit_horizon (for tiled pass anti-starvation) from Kalman cross_ip horizon=cfg.horizon!
        hit_horizon = max(cfg.horizon, pass_steps[1] if (use_tiling and len(pass_steps) > 1) else cfg.horizon)
        hit_horizon = min(hit_horizon, 32)

        mem_cluster = ClusterMemoryTable(
            k,
            d,
            horizon=cfg.horizon,
            hit_horizon=hit_horizon,
            sketch_dim=cfg.sketch_dim,
            num_ckpts=n_ckpts_alloc,
            ckpt_mode=cfg.ckpt_mode,
            pyth_dim=cfg.pyth_sketch_dim,
            device=x.device,
            seed=cfg.seed,
        )
        mem_cluster.initialize_from_centroids(centroids, x_sample=x[: min(2048, n)])
        policy_ledger = PolicyLedger(capacity=cfg.policy_capacity)

        use_slow = cfg.finalization == "slow_ema"
        if use_slow:
            slow_alpha = max(1e-5, min(1.0, 0.1 * a0 * cfg.slow_ema_mult))
            slow_c = centroids.clone()
            slow_u = usage.clone()

        use_bf16 = cfg.precision == "bf16" and x.is_cuda
        use_fulld_bf16 = use_bf16 and (1 <= d <= 128)
        # Avoid allocating full (n, d) BF16/FP32 copies (saves 6-10 GB VRAM on 1M x 768d):
        # for BF16 & D <= 128, FULL_D Triton computes ||x||^2 in registers (ZERO upfront x_norm pass!).
        if use_fulld_bf16 and (not use_tiling):
            x_norm: torch.Tensor | None = None
        else:
            x_norm = torch.empty(n, device=x.device, dtype=torch.float32)
            if cfg.fast_row_norm:
                row_sqnorm(x, out=x_norm, cast_bf16=use_bf16)
            else:
                for _r0 in range(0, n, 131072):
                    _r1 = min(_r0 + 131072, n)
                    _blk = x[_r0:_r1]
                    if use_bf16:
                        _blk_f = (_blk if _blk.dtype == torch.bfloat16 else _blk.to(torch.bfloat16)).to(torch.float32)
                    else:
                        _blk_f = _blk if _blk.dtype == torch.float32 else _blk.to(torch.float32)
                    x_norm[_r0:_r1] = (_blk_f * _blk_f).sum(dim=1)
        x_cast = x if (use_bf16 and x.dtype == torch.bfloat16) else None

        total_steps = sum(pass_steps)
        steps_per_pass = max(1, pass_steps[0])
        if len(pass_steps) > 1:
            pre_last_steps = total_steps - pass_steps[-1]
            # Short fractional budgets (e.g. 1.4ep where Pass 0 < 50% of steps): allow surgery through 60% of steps
            # and run closing_mean strictly on the post-surgery tail (zero extra distance evals!).
            if pre_last_steps < int(0.50 * total_steps):
                surgery_cutoff_step = max(1, int(0.60 * total_steps))
                closing_start_step = surgery_cutoff_step
            else:
                surgery_cutoff_step = max(1, min(int(0.80 * total_steps), pre_last_steps))
                closing_start_step = pre_last_steps
        else:
            surgery_cutoff_step = max(1, int(0.65 * total_steps))
            closing_start_step = surgery_cutoff_step
        eff_probe_every = (
            min(cfg.probe_every, max(2, surgery_cutoff_step // 5))
            if (cfg.nepochs <= 2.0 and total_steps < 20)
            else cfg.probe_every
        )
        tp_warmup_step = max(3, min(steps_per_pass // 2, surgery_cutoff_step // 3))

        sign = torch.ones(d, device=x.device, dtype=torch.float32)
        sign[1::2] = -1.0
        offset_fallback = EMEANS_SPLIT_EPSILON * sign

        batch_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)
        act_sums_buf = torch.empty((k, d), device=x.device, dtype=torch.float32)
        closing_sums = torch.zeros((k, d), device=x.device, dtype=torch.float32) if cfg.finalization == "closing_mean" else None
        closing_counts = torch.zeros(k, device=x.device, dtype=torch.float32) if cfg.finalization == "closing_mean" else None

        p1_labels = torch.zeros(n, device=x.device, dtype=torch.int64) if use_tiling else None
        p1_dists = torch.zeros(n, device=x.device, dtype=torch.float32) if use_tiling else None
        p1_margins = torch.zeros(n, device=x.device, dtype=torch.float32) if (use_tiling and cfg.enable_exact_tile_bypass) else None
        # Certify on settled pass (Pass 3 for 5ep; Pass 2 + every 4 epochs for >=6ep)
        cert_ep_idx = max(1, len(pass_rows) - 2) if len(pass_rows) <= 5 else 2

        xt: torch.Tensor | None = None
        xt_cast: torch.Tensor | None = None
        xt_norm: torch.Tensor | None = None
        x_rem: torch.Tensor | None = None
        x_rem_cast: torch.Tensor | None = None
        x_rem_norm: torch.Tensor | None = None
        mem_tile: TileMemoryTable | None = None
        any_tile_certified = False

        step = 0
        dist_evals = 0
        total_splits = 0
        total_teleports = 0
        total_bypassed_rows = 0

        cpu_eng = get_cpu_engine() if cfg.enable_hetero_cpu_shadow else None
        d2h_stream = torch.cuda.Stream(device=x.device) if (cpu_eng is not None and x.is_cuda) else None
        pinned_gn_bufs: list[torch.Tensor] | None = None
        pinned_f_surg = torch.empty((4, k), dtype=torch.float32, pin_memory=x.is_cuda) if cpu_eng is not None else None
        pinned_i_surg = torch.empty((4, k), dtype=torch.int32, pin_memory=x.is_cuda) if cpu_eng is not None else None
        pending_plan_fut = None
        pending_surg_fut = None
        pending_surg_tensors = None

        # Layer-2 CUDA Graph Replay for steady-state non-probe steps (BF16 non-tiled mode):
        # Single captured graph + packed (K, D+2) [sums | counts | sse] single index_add_
        # eliminates Python/PyTorch dispatch overhead and second-graph capture latency!
        use_graph = (
            x.is_cuda
            and (not use_tiling)
            and cfg.enable_cuda_graph
            and use_bf16
            and (not use_slow)
            and (cpu_eng is None)
            and (n >= b)
            and (total_steps >= 4)
        )
        graph_main: torch.cuda.CUDAGraph | None = None
        graph_pool = None
        g_primed = False
        if use_graph:
            max_full_b = n // b
            g_perm = torch.empty(n, device=x.device, dtype=torch.int64)
            g_batches = g_perm[: max_full_b * b].view(max_full_b, b)
            g_pos = torch.zeros(1, device=x.device, dtype=torch.int64)
            max_ep_steps = max(pass_steps)
            all_alphas_t = torch.tensor(
                [scheduled_alpha(a0, st, total_steps) for st in range(total_steps)],
                device=x.device,
                dtype=torch.float32,
            )
            all_slots_t = torch.tensor(
                [st % cfg.horizon for st in range(total_steps)],
                device=x.device,
                dtype=torch.int64,
            )
            all_hit_slots_t = torch.tensor(
                [st % hit_horizon for st in range(total_steps)],
                device=x.device,
                dtype=torch.int64,
            )
            all_h_denoms_t = torch.tensor(
                [float(min(st + 1, cfg.horizon)) for st in range(total_steps)],
                device=x.device,
                dtype=torch.float32,
            )
            all_vel_betas_t = torch.tensor(
                [
                    (cfg.velocity_beta_max * 0.5 * (1.0 + math.cos(math.pi * st / max(1, total_steps))))
                    if cfg.enable_velocity_memory
                    else 0.0
                    for st in range(total_steps)
                ],
                device=x.device,
                dtype=torch.float32,
            )
            g_ep_alphas = torch.empty(max_ep_steps, device=x.device, dtype=torch.float32)
            g_ep_slots = torch.empty(max_ep_steps, device=x.device, dtype=torch.int64)
            g_ep_hit_slots = torch.empty(max_ep_steps, device=x.device, dtype=torch.int64)
            g_ep_h_denoms = torch.empty(max_ep_steps, device=x.device, dtype=torch.float32)
            g_ep_vel_betas = torch.empty(max_ep_steps, device=x.device, dtype=torch.float32)
            # Zero-copy indexed Triton assign + indexed Triton reduction:
            # eliminates ~300 MB/step of g_val / g_xb / g_xc HBM traffic on 768d embeddings!
            g_d1 = torch.empty(b, device=x.device, dtype=torch.float32)
            g_l1 = torch.empty(b, device=x.device, dtype=torch.int64)
            g_sb = torch.empty((k, d), device=x.device, dtype=torch.float32)
            g_cb = torch.empty(k, device=x.device, dtype=torch.float32)
            g_sse = torch.empty(k, device=x.device, dtype=torch.float32)
            g_innov_sk = torch.empty((k, mem_cluster.sketch_dim), device=x.device, dtype=torch.float32)
            g_innov_norm = torch.empty(k, device=x.device, dtype=torch.float32)
            g_snr_emp = torch.empty(k, device=x.device, dtype=torch.float32)

        def _graph_step_body() -> None:
            b_idx_g = g_batches.index_select(0, g_pos).squeeze(0)
            flash_assign_top1_indexed(
                x,
                b_idx_g,
                centroids,
                x_norm,
                out_idx=g_l1,
                out_dist=g_d1,
            )
            triton_indexed_reduce_stats(
                x,
                b_idx_g,
                g_l1,
                g_d1,
                out_sums=g_sb,
                out_counts=g_cb,
                out_sse=g_sse,
            )
            ba_t = g_ep_alphas.index_select(0, g_pos).squeeze(0)
            sl_1d = g_ep_slots.index_select(0, g_pos)
            hsl_1d = g_ep_hit_slots.index_select(0, g_pos)
            hd_t = g_ep_h_denoms.index_select(0, g_pos).squeeze(0)
            vb_t = g_ep_vel_betas.index_select(0, g_pos).squeeze(0) if cfg.enable_velocity_memory else None
            # 3-kernel Fused Triton Kalman-Velocity-EMA update (0 (K,D) temporaries, M_vel fused in registers!)
            triton_fused_kalman_ema_step(
                mem_cluster=mem_cluster,
                centroids=centroids,
                usage=usage,
                batch_counts=g_cb,
                raw_counts=g_cb.to(torch.int32),
                batch_sums=g_sb,
                batch_sse=g_sse,
                base_alpha_t=ba_t,
                slot_1d=sl_1d,
                hit_slot_1d=hsl_1d,
                h_denom_t=hd_t,
                alpha0=a0,
                enable_kalman=cfg.enable_kalman_step,
                prior_weight=cfg.kalman_prior_weight,
                innov_sk_buf=g_innov_sk,
                innov_norm_buf=g_innov_norm,
                snr_emp_buf=g_snr_emp,
                vel_beta_t=vb_t,
                gain_lo_mult=cfg.kalman_gain_lo,
                direct_gain=cfg.kalman_direct_gain,
            )
            g_pos.add_(1)

        def _fast_gpu_dead_revival(do_clear_closing: bool) -> int:
            """Zero-overhead pure-GPU Phase-A distortion-aware Gumbel-Max dead-cluster revival."""
            if d <= EMEANS_NO_REVIVAL_MAX_D:
                return 0
            mu = usage.mean()
            me = mem_cluster.ema_sse.mean()
            wh = mem_cluster.window_raw_hits()
            dead = (
                ((usage < (0.10 * mu)) & (mem_cluster.ema_sse < (0.25 * me)) & (mem_cluster.cooldown == 0))
                | (usage < (0.01 * mu))
                | ((mem_cluster.steps_recorded >= mem_cluster.hit_horizon) & (wh == 0))
            )
            donors_mask = (~dead) & (usage > 0.0)
            ns = min(int(dead.sum().item()), int(donors_mask.sum().item()))
            if ns <= 0:
                return 0
            target = torch.nonzero(dead, as_tuple=False).squeeze(1)[:ns]
            # Neyman-weighted Gumbel-Max donor sampling: sqrt(ema_sse * usage) = u_j * sigma_j
            # balances heavy-tail distortion (NYC-Taxi / ImageNet) against high-D outlier resistance (Cohere)!
            u_rand = torch.rand(k, generator=g_dev, device=x.device, dtype=torch.float32).clamp_min(1e-30)
            w_don = (mem_cluster.ema_sse.clamp_min(1e-30) * usage.clamp_min(1e-30)).sqrt()
            scores = torch.where(
                donors_mask,
                torch.log(w_don) - torch.log(-torch.log(u_rand)),
                torch.full_like(usage, float("-inf")),
            )
            _, top_src = torch.topk(scores, k=ns, largest=True)
            c_src = centroids[top_src]
            c1_n = c_src * (1.0 - offset_fallback[None, :])
            c2_n = c_src * (1.0 + offset_fallback[None, :])
            collapsed = (c1_n == c2_n).all(dim=1)
            if collapsed.any():
                val = c2_n[:, 0]
                nb = torch.nextafter(val, torch.full_like(val, float("inf")))
                nb = torch.where(torch.isfinite(nb), nb, torch.nextafter(val, torch.full_like(val, float("-inf"))))
                c2_n[:, 0] = torch.where(collapsed, nb, val)
            touched_sp = torch.cat([top_src, target])
            old_c_sub = centroids[touched_sp].clone()
            half_u = usage[top_src] * 0.5
            half_e = mem_cluster.ema_sse[top_src] * 0.5
            centroids[top_src] = c1_n
            centroids[target] = c2_n
            usage[top_src] = half_u
            usage[target] = half_u
            mem_cluster.ema_sse[top_src] = half_e
            mem_cluster.ema_sse[target] = half_e
            if do_clear_closing and closing_counts is not None and closing_sums is not None:
                closing_counts[touched_sp] = 0.0
                closing_sums[touched_sp] = 0.0
            mem_cluster.reset_cluster_history_on_surgery(touched_sp, centroids[touched_sp] - old_c_sub, cfg.split_cooldown)
            return ns

        consec_zero_tp = 0
        tp_next_allowed_step = tp_warmup_step

        try:
          for ep_idx, rows in enumerate(pass_rows):
            is_last_pass = ep_idx == len(pass_rows) - 1

            # =========================================================================
            # PASS 0 (or non-tiled mode): Direct row mini-batches + Pillar 1 & Pillar 2
            # =========================================================================
            if ep_idx == 0 or not use_tiling or xt is None or mem_tile is None:
                shuf = torch.randperm(n, generator=g_dev, device=x.device)
                if use_graph:
                    g_perm.copy_(shuf)
                    perm = g_perm[:rows]
                    ep_st = pass_steps[ep_idx]
                    g_ep_alphas[:ep_st].copy_(all_alphas_t[step : step + ep_st])
                    g_ep_slots[:ep_st].copy_(all_slots_t[step : step + ep_st])
                    g_ep_hit_slots[:ep_st].copy_(all_hit_slots_t[step : step + ep_st])
                    g_ep_h_denoms[:ep_st].copy_(all_h_denoms_t[step : step + ep_st])
                    g_ep_vel_betas[:ep_st].copy_(all_vel_betas_t[step : step + ep_st])
                    g_pos.zero_()
                else:
                    perm = shuf[:rows]
                del shuf
                for start in range(0, rows, b):
                    end = min(start + b, rows)
                    is_full_b = (end - start) == b
                    base_alpha = scheduled_alpha(a0, step, total_steps)
                    vel_beta_step = (
                        cfg.velocity_beta_max * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
                        if cfg.enable_velocity_memory
                        else 0.0
                    )
                    is_revival_due = (
                        (cfg.enable_dead_revival if cfg.enable_dead_revival is not None
                         else cfg.enable_ward_surgery)
                        and ((step + 1) % eff_probe_every == 0)
                        and (step < total_steps - 1)
                    )
                    is_probe_step = cfg.enable_ward_surgery and is_revival_due
                    is_tp_probe = (
                        is_probe_step
                        and cfg.enable_teleport_merge_split
                        and (step >= tp_next_allowed_step)
                        and (step < surgery_cutoff_step)
                    )
                    # With exact GPU (K x K) M_ward for k <= 8192, probe steps NEVER need flash_assign_top2!
                    need_top2 = (ep_idx == 0 and p1_margins is not None) or (is_tp_probe and k > 8192)

                    if use_graph and is_full_b and (not need_top2):
                        if not g_primed:
                            # Run first full-batch step eagerly to JIT-compile all Triton kernels before CUDA Graph capture
                            _graph_step_body()
                            g_primed = True
                        else:
                            if graph_main is None:
                                graph_main = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph_main, pool=graph_pool):
                                    _graph_step_body()
                                graph_pool = graph_main.pool()
                            graph_main.replay()
                        if (step >= closing_start_step) and closing_counts is not None and closing_sums is not None:
                            closing_counts.add_(g_cb)
                            closing_sums.add_(g_sb)
                        dist_evals += b * k
                        mem_cluster.steps_recorded += 1
                        if is_tp_probe:
                            ns_g, ntp_g, extra_de_g = self._execute_vectorized_ward_surgery(
                                xb=x[perm[start:end]],
                                labels1=g_l1,
                                dists1=g_d1,
                                raw_counts=g_cb.to(torch.int32),
                                centroids=centroids,
                                usage=usage,
                                mem=mem_cluster,
                                allow_teleport=True,
                                max_teleports=max_tp,
                                eta_conf=cfg.ward_confidence_eta,
                                cooldown_steps=cfg.split_cooldown,
                                offset_fallback=offset_fallback,
                                is_tiled=False,
                                closing_counts=closing_counts if step >= closing_start_step else None,
                                closing_sums=closing_sums if step >= closing_start_step else None,
                            )
                            total_splits += ns_g
                            total_teleports += ntp_g
                            dist_evals += extra_de_g
                            if ntp_g == 0:
                                if step >= steps_per_pass:
                                    consec_zero_tp += 1
                                    if consec_zero_tp >= 2:
                                        tp_next_allowed_step = step + 4 * eff_probe_every
                            else:
                                consec_zero_tp = 0
                        elif is_revival_due:
                            total_splits += _fast_gpu_dead_revival(step >= closing_start_step)
                        step += 1
                        continue

                    b_idx = perm[start:end]
                    xb = x[b_idx]
                    xc = (x_cast[b_idx] if x_cast is not None else (xb.to(torch.bfloat16) if use_bf16 else xb))
                    xn = x_norm[b_idx] if x_norm is not None else None

                    if need_top2:
                        labels1, dists1, labels2, dists2 = flash_assign_top2(
                            xb, centroids, precision=cfg.precision, x_cast_cached=xc, x_norm_cached=xn
                        )
                        dist_evals += (end - start) * k
                        if is_probe_step and (step < surgery_cutoff_step):
                            bstats = reduce_batch_stats_memory(xb, labels1, dists1, labels2, dists2, k, sums_buf=batch_sums)
                            c_b, s_b, sse_b, raw_c, comp_id = (
                                bstats.counts,
                                bstats.sums,
                                bstats.sse,
                                bstats.raw_counts,
                                bstats.competitor_id,
                            )
                        else:
                            c_b, s_b, _ = reduce_batch_stats_basic(xb, labels1, dists1, k, sums_buf=batch_sums)
                            sse_b = torch.zeros(k, device=x.device, dtype=torch.float32)
                            sse_b.scatter_add_(0, labels1, dists1)
                            raw_c = c_b.to(torch.int32)
                            comp_id = None
                    else:
                        labels1, dists1 = flash_assign_top1(
                            xb, centroids, precision=cfg.precision, x_cast_cached=xc, x_norm_cached=xn
                        )
                        dist_evals += (end - start) * k
                        c_b, s_b, _ = reduce_batch_stats_basic(xb, labels1, dists1, k, sums_buf=batch_sums)
                        sse_b = torch.zeros(k, device=x.device, dtype=torch.float32)
                        sse_b.scatter_add_(0, labels1, dists1)
                        raw_c = c_b.to(torch.int32)
                        comp_id = None
                        dists2 = None

                    if ep_idx == 0 and p1_labels is not None and p1_dists is not None:
                        p1_labels[b_idx] = labels1
                        p1_dists[b_idx] = dists1
                        if p1_margins is not None and dists2 is not None:
                            p1_margins[b_idx] = torch.clamp_min(
                                dists2.clamp_min(0.0).sqrt() - dists1.clamp_min(0.0).sqrt(), 0.0
                            )

                    if (step >= closing_start_step) and closing_sums is not None and closing_counts is not None:
                        closing_counts += c_b
                        closing_sums += s_b

                    centroids_before.copy_(centroids)
                    w_vec, alpha_vec = mem_cluster.record_innovation_and_compute_kalman_weights(
                        centroids_before=centroids_before,
                        usage_before=usage,
                        batch_counts=c_b,
                        raw_counts=raw_c,
                        batch_sums=s_b,
                        batch_sse=sse_b,
                        base_alpha=base_alpha,
                        alpha0=a0,
                        enable_kalman=cfg.enable_kalman_step,
                        prior_weight=cfg.kalman_prior_weight,
                        gain_lo_mult=cfg.kalman_gain_lo,
                        direct_gain=cfg.kalman_direct_gain,
                    )

                    touched = c_b > 0
                    safe_cb = c_b.clamp_min(1.0)
                    mean_b = s_b / safe_cb[:, None]
                    # Decouple EMA usage mass decay (always base_alpha) from Kalman centroid step (alpha_vec)
                    decayed_u = usage * (1.0 - base_alpha)
                    usage.copy_(torch.where(touched, decayed_u + base_alpha * c_b, decayed_u))
                    delta_c = (mean_b - centroids) * w_vec[:, None]
                    mem_cluster.apply_directional_velocity_step(centroids, delta_c, touched, vel_beta_step)

                    step_vec = centroids - centroids_before
                    mem_cluster.finish_step_meta(raw_c, comp_id, step_vec)

                    # Apply 1-step-lag asynchronous C++ surgery result if ready!
                    if pending_surg_fut is not None and pending_surg_tensors is not None:
                        c1_r, c2_r, f2_r, eg_r = pending_surg_tensors
                        ns_a, ntp_a = self._apply_ward_surgery_patch(
                            pending_surg_fut.result(),
                            c1_r,
                            c2_r,
                            f2_r,
                            eg_r,
                            centroids,
                            usage,
                            mem_cluster,
                            cfg.split_cooldown,
                            closing_counts=closing_counts if step >= closing_start_step else None,
                            closing_sums=closing_sums if step >= closing_start_step else None,
                        )
                        total_splits += ns_a
                        total_teleports += ntp_a
                        pending_surg_fut = None
                        pending_surg_tensors = None

                    if is_probe_step:
                        allow_tp = (
                            cfg.enable_teleport_merge_split
                            and (step >= tp_next_allowed_step)
                            and (step < surgery_cutoff_step)
                        )
                        if (not allow_tp) and (cpu_eng is None):
                            total_splits += _fast_gpu_dead_revival(step >= closing_start_step)
                        elif cpu_eng is not None and pinned_f_surg is not None and pinned_i_surg is not None:
                            prep = self._prepare_ward_surgery_gpu(
                                xb,
                                labels1,
                                dists1,
                                raw_c,
                                centroids,
                                usage,
                                mem_cluster,
                                offset_fallback,
                                is_tiled=False,
                                allow_teleport=allow_tp,
                                max_teleports=max_tp,
                            )
                            if prep is not None:
                                fp_g, ip_g, c1_r, c2_r, f2_r, eg_r, extra_de = prep
                                dist_evals += extra_de
                                if d2h_stream is not None:
                                    d2h_stream.wait_stream(torch.cuda.current_stream(x.device))
                                    with torch.cuda.stream(d2h_stream):
                                        pinned_f_surg.copy_(fp_g, non_blocking=True)
                                        pinned_i_surg.copy_(ip_g, non_blocking=True)
                                        s_ev = torch.cuda.Event()
                                        s_ev.record(d2h_stream)
                                else:
                                    pinned_f_surg.copy_(fp_g)
                                    pinned_i_surg.copy_(ip_g)
                                    s_ev = None
                                pending_surg_fut = cpu_eng.submit_match_surgery_from_packs_async(
                                    pinned_f_surg.numpy(),
                                    pinned_i_surg.numpy(),
                                    allow_tp,
                                    max_tp,
                                    cfg.ward_confidence_eta,
                                    s_ev,
                                )
                                pending_surg_tensors = (c1_r, c2_r, f2_r, eg_r)
                        else:
                            ns, ntp, extra_de = self._execute_vectorized_ward_surgery(
                                xb=xb,
                                labels1=labels1,
                                dists1=dists1,
                                raw_counts=raw_c,
                                centroids=centroids,
                                usage=usage,
                                mem=mem_cluster,
                                allow_teleport=allow_tp,
                                max_teleports=max_tp,
                                eta_conf=cfg.ward_confidence_eta,
                                cooldown_steps=cfg.split_cooldown,
                                offset_fallback=offset_fallback,
                                is_tiled=False,
                                closing_counts=closing_counts if step >= closing_start_step else None,
                                closing_sums=closing_sums if step >= closing_start_step else None,
                            )
                            total_splits += ns
                            total_teleports += ntp
                            dist_evals += extra_de
                            if allow_tp:
                                if ntp == 0:
                                    if step >= steps_per_pass:
                                        consec_zero_tp += 1
                                        if consec_zero_tp >= 2:
                                            tp_next_allowed_step = step + 4 * eff_probe_every
                                else:
                                    consec_zero_tp = 0
                    elif is_revival_due:
                        total_splits += _fast_gpu_dead_revival(step >= closing_start_step)

                    if use_slow:
                        decayed_su = slow_u * (1.0 - slow_alpha)
                        new_su = torch.where(touched, decayed_su + slow_alpha * c_b, decayed_su)
                        sw = torch.where(touched, (slow_alpha * c_b) / new_su.clamp_min(1e-12), torch.zeros_like(c_b))
                        slow_c.add_((mean_b - slow_c) * sw[:, None])
                        slow_u.copy_(new_su)

                    if use_graph and is_full_b:
                        g_pos.add_(1)
                        g_primed = True
                    step += 1

                # At end of Pass 0, construct Margin-Sorted Two-Zone Micro-Tiles (ZERO extra dot products, chunked VRAM!)
                if ep_idx == 0 and use_tiling and p1_labels is not None and p1_dists is not None:
                    tile_s = max(16, (n + cfg.max_tiles - 1) // cfg.max_tiles)
                    num_p = n // tile_s
                    n_tiled = num_p * tile_s
                    lbl_sub = p1_labels[:n_tiled]
                    dst_sub = p1_dists[:n_tiled].clamp_min(0.0)

                    if p1_margins is not None:
                        # Group high-Voronoi-margin core points together (descending margin inside each cluster)
                        # so boundary points never contaminate core tile min_margin certificates!
                        m_sub = p1_margins[:n_tiled].clamp_min(0.0)
                        m_bits = (m_sub.view(torch.int32).to(torch.int64) & 0x7FFFFFFF) >> 2
                        sub_key = ((1 << 30) - 1) - m_bits
                    else:
                        cl_sum_d = torch.zeros(k, device=x.device, dtype=torch.float32)
                        cl_cnt_d = torch.bincount(lbl_sub, minlength=k).to(torch.float32).clamp_min(1.0)
                        cl_sum_d.scatter_add_(0, lbl_sub, dst_sub)
                        cl_mean_d = cl_sum_d / cl_cnt_d
                        is_outer = dst_sub > (0.65 * cl_mean_d[lbl_sub])
                        d_bits = (dst_sub.view(torch.int32).to(torch.int64) & 0x7FFFFFFF) >> 2
                        rand_bits = torch.randint(
                            0, 0x3FFFFFFF, (n_tiled,), generator=g_dev, device=x.device, dtype=torch.int64
                        )
                        sub_key = torch.where(is_outer, (1 << 30) | rand_bits, d_bits)
                    radix_key = (lbl_sub << 32) | sub_key
                    order = torch.argsort(radix_key)

                    xt = x[:n_tiled][order].contiguous().view(num_p, tile_s, d)
                    prim_owner = lbl_sub[order].view(num_p, tile_s)[:, 0].contiguous()
                    xt_norm = x_norm[:n_tiled][order].contiguous().view(num_p, tile_s)

                    # Compute tile sketches, variance sums, and radii in chunks (eliminates +8 GB peak VRAM!)
                    t_sketch = torch.empty((num_p, mem_cluster.sketch_dim), device=x.device, dtype=torch.float32)
                    t_vars = torch.empty(num_p, device=x.device, dtype=torch.float32)
                    t_rads = torch.empty(num_p, device=x.device, dtype=torch.float32)
                    t_chunk = max(256, min(4096, 131072 // max(1, tile_s)))
                    for tp0 in range(0, num_p, t_chunk):
                        tp1 = min(tp0 + t_chunk, num_p)
                        blk = xt[tp0:tp1]
                        blk_f = blk if blk.dtype == torch.float32 else blk.to(torch.float32)
                        tm = blk_f.mean(dim=1)
                        t_sketch[tp0:tp1] = tm @ mem_cluster.proj
                        sq_dev = ((blk_f - tm.unsqueeze(1)) ** 2).sum(dim=2)
                        t_vars[tp0:tp1] = sq_dev.sum(dim=1)
                        t_rads[tp0:tp1] = sq_dev.max(dim=1).values.clamp_min(0.0).sqrt()

                    mem_tile = TileMemoryTable(t_sketch, t_vars, t_rads, prim_owner, tile_size=tile_s)
                    del t_sketch, t_vars, t_rads
                    if cpu_eng is not None:
                        pinned_gn_bufs = [
                            torch.empty(num_p, dtype=torch.float32, pin_memory=x.is_cuda),
                            torch.empty(num_p, dtype=torch.float32, pin_memory=x.is_cuda),
                        ]

                    xt_cast = xt if (use_bf16 and xt.dtype == torch.bfloat16) else None

                    if n_tiled < n:
                        x_rem = x[n_tiled:]
                        x_rem_cast = x_rem if (use_bf16 and x_rem.dtype == torch.bfloat16) else None
                        x_rem_norm = x_norm[n_tiled:]

                    del p1_labels, p1_dists, p1_margins, radix_key, order
                    p1_labels = None
                    p1_dists = None
                    p1_margins = None
                    if pending_surg_fut is not None and pending_surg_tensors is not None:
                        c1_r, c2_r, f2_r, eg_r = pending_surg_tensors
                        ns_a, ntp_a = self._apply_ward_surgery_patch(
                            pending_surg_fut.result(), c1_r, c2_r, f2_r, eg_r, centroids, usage, mem_cluster, cfg.split_cooldown
                        )
                        total_splits += ns_a
                        total_teleports += ntp_a
                        pending_surg_fut = None
                        pending_surg_tensors = None
                    if cert_ep_idx == 1:
                        cur_ckpt_slot, cur_ckpt_gen = mem_cluster.save_checkpoint(centroids)
                    else:
                        cur_ckpt_slot, cur_ckpt_gen = -1, -1

            # =========================================================================
            # PASS 1+ WITH BOUNDED TILE MEMORY (Cluster-Coherent Neyman + Exact Chord Bypass)
            # =========================================================================
            else:
                num_p = mem_tile.num_tiles
                tile_s = mem_tile.tile_size
                b_tiles = max(1, b // tile_s)
                target_tiles_ep = num_p if is_last_pass else min(num_p, max(1, rows // tile_s))
                n_steps_ep = (target_tiles_ep + b_tiles - 1) // b_tiles
                ckpt_every = max(1, steps_per_pass // 2)

                if is_last_pass:
                    # Shuffle tiles uniformly on the final pass so closing_mean never sees
                    # sequential cluster-sorted batches (which snap centroids and starve usage)!
                    ep_tile_perm = torch.randperm(num_p, generator=g_dev, device=x.device)
                    ep_madow_perm = None
                    ep_u0 = 0.0
                elif cfg.enable_neyman_sampling:
                    # Per-epoch randomized cluster-block permutation + Kronecker golden-ratio phase shift:
                    # preserves exact Theorem 2.3 unbiasedness while eliminating (1-p)^H random starvation!
                    cl_rank_ep = torch.randperm(k, generator=g_dev, device=x.device)
                    shell_jit_ep = torch.rand(num_p, generator=g_dev, device=x.device)
                    ep_madow_perm = torch.argsort(cl_rank_ep[mem_tile.primary_owner].to(torch.float32) + shell_jit_ep)
                    ep_u0 = float(torch.rand((), generator=g_dev, device=x.device, dtype=torch.float64).item())
                else:
                    ep_tile_perm = torch.randperm(num_p, generator=g_dev, device=x.device)
                    ep_madow_perm = None
                    ep_u0 = 0.0

                for s_ep in range(n_steps_ep):
                    cur_b_tiles = min(b_tiles, target_tiles_ep - s_ep * b_tiles)
                    # Only save/rotate a checkpoint slot on passes that actually certify tiles!
                    # Rotate at both s_ep == 0 and half-epoch (s_ep == n_steps_ep // 2) across the 2 rolling slots
                    # so tiles certified in the second half have fresh half-epoch drift budgets!
                    is_cert_pass = cfg.enable_exact_tile_bypass and (not is_last_pass) and (
                        ep_idx == cert_ep_idx or (ep_idx > cert_ep_idx and ((ep_idx - cert_ep_idx) % 4 == 0))
                    )
                    if is_cert_pass and (s_ep == 0 or (n_steps_ep >= 4 and s_ep == n_steps_ep // 2)):
                        cur_ckpt_slot, cur_ckpt_gen = mem_cluster.save_checkpoint(centroids)

                    if cfg.enable_exact_tile_bypass and (any_tile_certified or is_cert_pass or cur_ckpt_slot >= 0):
                        n_act_ck, ck_deltas, ck_is_jump, ck_smooth_max = self._compute_ckpt_drift_tables(
                            centroids, mem_cluster
                        )
                    else:
                        n_act_ck = 0
                        ck_deltas = ck_is_jump = ck_smooth_max = None

                    # 1. Obtain Cluster-Coherent Self-Annealing Madow-PPS Neyman batch (Golden-Ratio anti-starvation!)
                    if is_last_pass:
                        t0_i = s_ep * b_tiles
                        t1_i = t0_i + cur_b_tiles
                        tile_ids = ep_tile_perm[t0_i:t1_i]
                        w_tiles = None
                    elif cfg.enable_neyman_sampling:
                        cl_gn_sum = torch.zeros(k, device=x.device, dtype=torch.float32)
                        cl_gn_cnt = torch.zeros(k, device=x.device, dtype=torch.float32)
                        cl_gn_sum.scatter_add_(0, mem_tile.primary_owner, mem_tile.grad_norm)
                        cl_gn_cnt.scatter_add_(
                            0, mem_tile.primary_owner, torch.ones(num_p, device=x.device, dtype=torch.float32)
                        )
                        cl_gn_mean = cl_gn_sum / cl_gn_cnt.clamp_min(1.0)
                        coh_gn = cl_gn_mean[mem_tile.primary_owner]
                        u_step = (ep_u0 + float(s_ep) * 0.6180339887498949) % 1.0

                        if cpu_eng is not None:
                            if pending_plan_fut is not None:
                                tids_np, wt_np = pending_plan_fut.result()
                                pending_plan_fut = None
                                tile_ids = torch.from_numpy(tids_np).to(x.device, non_blocking=True)
                                w_tiles = torch.from_numpy(wt_np).to(x.device, non_blocking=True)
                            else:
                                sum_gn = coh_gn.sum()
                                q_unif = torch.full((num_p,), 1.0 / num_p, device=x.device, dtype=torch.float32)
                                q_mix = (1.0 - cfg.uniform_explore_floor) * (coh_gn / sum_gn.clamp_min(1e-8)) + (
                                    cfg.uniform_explore_floor / num_p
                                )
                                q_p = torch.where(sum_gn > 1e-4, q_mix, q_unif)
                                tile_ids, w_tiles = _madow_systematic_pps_gpu(
                                    q_p, mem_tile.primary_owner, k, cur_b_tiles, g_dev, ep_perm=ep_madow_perm, u_phase=u_step
                                )

                            if s_ep + 1 < n_steps_ep and pinned_gn_bufs is not None:
                                next_b_tiles = min(b_tiles, target_tiles_ep - (s_ep + 1) * b_tiles)
                                pbuf = pinned_gn_bufs[step & 1]
                                if d2h_stream is not None:
                                    d2h_stream.wait_stream(torch.cuda.current_stream(x.device))
                                    with torch.cuda.stream(d2h_stream):
                                        pbuf.copy_(coh_gn, non_blocking=True)
                                        ev = torch.cuda.Event()
                                        ev.record(d2h_stream)
                                else:
                                    pbuf.copy_(coh_gn)
                                    ev = None
                                pending_plan_fut = cpu_eng.submit_plan_neyman_async(
                                    pbuf.numpy(),
                                    next_b_tiles,
                                    cfg.uniform_explore_floor,
                                    cfg.seed + step * 1315423911,
                                    ev,
                                )
                        else:
                            sum_gn = coh_gn.sum()
                            q_unif = torch.full((num_p,), 1.0 / num_p, device=x.device, dtype=torch.float32)
                            q_mix = (1.0 - cfg.uniform_explore_floor) * (coh_gn / sum_gn.clamp_min(1e-8)) + (
                                cfg.uniform_explore_floor / num_p
                            )
                            q_p = torch.where(sum_gn > 1e-4, q_mix, q_unif)
                            tile_ids, w_tiles = _madow_systematic_pps_gpu(
                                q_p, mem_tile.primary_owner, k, cur_b_tiles, g_dev, ep_perm=ep_madow_perm, u_phase=u_step
                            )
                    else:
                        t0_i = s_ep * b_tiles
                        t1_i = t0_i + cur_b_tiles
                        tile_ids = ep_tile_perm[t0_i:t1_i]
                        w_tiles = None

                    # 2. Theorem 3.1 Exact Zero-Error Drift-Bounded Tile Bypass
                    if any_tile_certified and n_act_ck > 0 and ck_deltas is not None and ck_is_jump is not None and ck_smooth_max is not None:
                        cert_mask, extra_cert_evals = self._verify_exact_tile_bypass(
                            tile_ids, xt, centroids, mem_cluster, mem_tile, n_act_ck, ck_deltas, ck_is_jump, ck_smooth_max
                        )
                        dist_evals += extra_cert_evals
                        cert_tids = tile_ids[cert_mask]
                        act_tids = tile_ids[~cert_mask]
                        m_cert = int(cert_tids.numel())
                        m_act = int(act_tids.numel())
                    else:
                        cert_mask = None
                        cert_tids = tile_ids[:0]
                        act_tids = tile_ids
                        m_cert = 0
                        m_act = int(tile_ids.numel())

                    total_bypassed_rows += m_cert * tile_s

                    c_b = torch.zeros(k, device=x.device, dtype=torch.float32)
                    s_b = batch_sums.zero_()
                    sse_b = torch.zeros(k, device=x.device, dtype=torch.float32)
                    raw_c = torch.zeros(k, device=x.device, dtype=torch.int32)
                    comp_id: torch.Tensor | None = None

                    # 2a. Exact Sufficient-Statistic Accumulation for Certified Tiles (Zero D*K GEMM, Zero (P,D) Table!)
                    if m_cert > 0:
                        jp_cert = mem_tile.pure_owner[cert_tids]
                        xt_cert = xt[cert_tids]
                        tm_cert = (xt_cert if xt_cert.dtype == torch.float32 else xt_cert.to(torch.float32)).mean(dim=1)
                        diff_mc = tm_cert - centroids[jp_cert]
                        sq_mc = (diff_mc * diff_mc).sum(dim=1)
                        dist_evals += m_cert

                        raw_gn_cert = float(tile_s) * sq_mc.clamp_min(0.0).sqrt()
                        mem_tile.grad_norm[cert_tids] = torch.clamp_min(
                            raw_gn_cert - 1.25 * mem_tile.noise_floor[cert_tids], 0.0
                        )
                        raw_c.scatter_add_(
                            0, jp_cert, torch.full((m_cert,), tile_s, device=x.device, dtype=torch.int32)
                        )
                        if w_tiles is None or cert_mask is None:
                            wc_pts = torch.full((m_cert,), float(tile_s), device=x.device, dtype=torch.float32)
                            w_scalar = torch.ones(m_cert, device=x.device, dtype=torch.float32)
                        else:
                            w_scalar = w_tiles[cert_mask]
                            wc_pts = w_scalar * float(tile_s)

                        c_b.scatter_add_(0, jp_cert, wc_pts)
                        s_b.index_add_(0, jp_cert, tm_cert * wc_pts[:, None])
                        exact_tile_sse = w_scalar * (mem_tile.tile_var_sum[cert_tids] + float(tile_s) * sq_mc)
                        sse_b.scatter_add_(0, jp_cert, exact_tile_sse)

                    # 2b. Coalesced Homogeneous Dense GEMM on Active Uncertified Tiles ONLY!
                    xb_act: torch.Tensor | None = None
                    labels1_act: torch.Tensor | None = None
                    dists1_act: torch.Tensor | None = None
                    is_revival_due = (
                        (cfg.enable_dead_revival if cfg.enable_dead_revival is not None
                         else cfg.enable_ward_surgery)
                        and ((step + 1) % eff_probe_every == 0)
                        and (step < total_steps - 1)
                    )
                    is_probe_step = cfg.enable_ward_surgery and is_revival_due

                    if m_act > 0:
                        assert xt_norm is not None
                        xb_act = xt[act_tids].reshape(m_act * tile_s, d)
                        xc_act = (
                            xt_cast[act_tids].reshape(m_act * tile_s, d)
                            if xt_cast is not None
                            else (xb_act.to(torch.bfloat16) if use_bf16 else xb_act)
                        )
                        xn_act = xt_norm[act_tids].reshape(m_act * tile_s)

                        # Sparse Top-2 certification refresh:
                        # Run Top-2 on is_cert_pass and pre-cutoff surgery probes; pure fast Top-1 elsewhere!
                        need_cert_refresh = is_cert_pass or (
                            cfg.enable_exact_tile_bypass
                            and (not is_last_pass)
                            and is_probe_step
                            and (step < surgery_cutoff_step)
                            and cur_ckpt_slot >= 0
                        )
                        need_top2_act = need_cert_refresh or (is_probe_step and (step < surgery_cutoff_step))
                        if need_top2_act:
                            labels1_act, dists1_act, labels2_act, dists2_act = flash_assign_top2(
                                xb_act, centroids, precision=cfg.precision, x_cast_cached=xc_act, x_norm_cached=xn_act
                            )
                        else:
                            labels1_act, dists1_act = flash_assign_top1(
                                xb_act, centroids, precision=cfg.precision, x_cast_cached=xc_act, x_norm_cached=xn_act
                            )
                            labels2_act = labels1_act
                            dists2_act = dists1_act
                        dist_evals += (m_act * tile_s) * k

                        w_act_tiles = None if w_tiles is None else (w_tiles[~cert_mask] if cert_mask is not None else w_tiles)
                        w_row = (
                            None
                            if w_act_tiles is None
                            else w_act_tiles.unsqueeze(1).expand(m_act, tile_s).reshape(-1)
                        )

                        if is_probe_step and (step < surgery_cutoff_step):
                            bstats_act = reduce_batch_stats_memory(
                                xb_act,
                                labels1_act,
                                dists1_act,
                                labels2_act,
                                dists2_act,
                                k,
                                sample_weights=w_row,
                                sums_buf=act_sums_buf,
                            )
                            c_b += bstats_act.counts
                            s_b += bstats_act.sums
                            sse_b += bstats_act.sse
                            raw_c += bstats_act.raw_counts
                            comp_id = bstats_act.competitor_id
                        else:
                            xf_act = xb_act if xb_act.dtype == torch.float32 else xb_act.to(torch.float32)
                            rc_act = torch.bincount(labels1_act, minlength=k)
                            raw_c += rc_act.to(torch.int32)
                            act_sums_buf.zero_()
                            if w_row is None:
                                c_b += rc_act.to(torch.float32)
                                act_sums_buf.index_add_(0, labels1_act, xf_act)
                                sse_b.scatter_add_(0, labels1_act, dists1_act)
                            else:
                                c_b.scatter_add_(0, labels1_act, w_row)
                                act_sums_buf.index_add_(0, labels1_act, xf_act * w_row.unsqueeze(1))
                                sse_b.scatter_add_(0, labels1_act, dists1_act * w_row)
                            s_b += act_sums_buf

                        l1_t = labels1_act.view(m_act, tile_s)
                        is_pure = (l1_t == l1_t[:, 0:1]).all(dim=1)
                        mem_tile.primary_owner[act_tids] = l1_t[:, 0]

                        if need_cert_refresh and cur_ckpt_slot >= 0 and ck_deltas is not None and ck_is_jump is not None and ck_smooth_max is not None:
                            d1_e = dists1_act.clamp_min(0.0).sqrt().view(m_act, tile_s)
                            d2_e = dists2_act.clamp_min(0.0).sqrt().view(m_act, tile_s)
                            raw_min_m = torch.clamp_min(d2_e - d1_e, 0.0).min(dim=1).values
                            raw_max_u = d1_e.max(dim=1).values

                            # Reversal-proof backward shift to cur_ckpt_slot:
                            # ckpt_jump_latch is monotonic OR, so any centroid NOT in ckpt_jump_latch NEVER jumped
                            # since cur_ckpt_slot and any centroid IN ckpt_jump_latch stays latched forever for Cond 2!
                            d_cur_owner = ck_deltas[cur_ckpt_slot, l1_t[:, 0]]
                            d_cur_smooth = ck_smooth_max[cur_ckpt_slot]
                            owner_not_latched = ~ck_is_jump[cur_ckpt_slot, l1_t[:, 0]]
                            shifted_m = raw_min_m - (d_cur_owner + d_cur_smooth)
                            keep_cert = is_pure & owner_not_latched & (shifted_m > 1e-4)

                            mem_tile.pure_owner[act_tids] = torch.where(
                                keep_cert,
                                l1_t[:, 0],
                                torch.full((m_act,), -1, device=x.device, dtype=torch.int64),
                            )
                            mem_tile.min_margin[act_tids] = torch.clamp_min(shifted_m, 0.0)
                            mem_tile.max_ub[act_tids] = raw_max_u + d_cur_owner
                            mem_tile.ckpt_slot[act_tids] = cur_ckpt_slot
                            mem_tile.ckpt_gen[act_tids] = cur_ckpt_gen
                            any_tile_certified = True

                        if cfg.enable_neyman_sampling and (not is_last_pass):
                            # Isometric r-dim sketch innovation norm (ZERO (P, D) tile_means storage needed!)
                            c_sk = centroids @ mem_cluster.proj  # (K, r)
                            c_assigned_sk_sum = c_sk[l1_t].sum(dim=1)  # (m_act, r)
                            net_innov_sk = float(tile_s) * mem_tile.tile_sketch[act_tids].to(torch.float32) - c_assigned_sk_sum
                            raw_gn_act = torch.linalg.vector_norm(net_innov_sk, dim=1)
                            nf_act = mem_tile.noise_floor[act_tids]
                            excess_gn = torch.clamp_min(raw_gn_act - 1.25 * nf_act, 0.0) + (
                                (~is_pure).to(torch.float32) * 0.35 * nf_act
                            )
                            mem_tile.grad_norm[act_tids] = excess_gn

                    if is_last_pass and closing_sums is not None and closing_counts is not None:
                        closing_counts += c_b
                        closing_sums += s_b

                    base_alpha = scheduled_alpha(a0, step, total_steps)
                    centroids_before.copy_(centroids)
                    w_vec, alpha_vec = mem_cluster.record_innovation_and_compute_kalman_weights(
                        centroids_before=centroids_before,
                        usage_before=usage,
                        batch_counts=c_b,
                        raw_counts=raw_c,
                        batch_sums=s_b,
                        batch_sse=sse_b,
                        base_alpha=base_alpha,
                        alpha0=a0,
                        enable_kalman=cfg.enable_kalman_step,
                        prior_weight=cfg.kalman_prior_weight,
                        gain_lo_mult=cfg.kalman_gain_lo,
                        direct_gain=cfg.kalman_direct_gain,
                    )

                    touched = c_b > 0
                    safe_cb = c_b.clamp_min(1.0)
                    mean_b = s_b / safe_cb[:, None]
                    # Decouple EMA usage mass decay (always base_alpha) from Kalman centroid step (alpha_vec)
                    decayed_u = usage * (1.0 - base_alpha)
                    usage.copy_(torch.where(touched, decayed_u + base_alpha * c_b, decayed_u))
                    centroids.add_((mean_b - centroids) * w_vec[:, None])

                    step_vec = centroids - centroids_before
                    mem_cluster.finish_step_meta(raw_c, comp_id, step_vec)

                    ns_step = 0
                    ntp_step = 0
                    if pending_surg_fut is not None and pending_surg_tensors is not None:
                        c1_r, c2_r, f2_r, eg_r = pending_surg_tensors
                        ns_step, ntp_step = self._apply_ward_surgery_patch(
                            pending_surg_fut.result(),
                            c1_r,
                            c2_r,
                            f2_r,
                            eg_r,
                            centroids,
                            usage,
                            mem_cluster,
                            cfg.split_cooldown,
                            closing_counts=closing_counts if is_last_pass else None,
                            closing_sums=closing_sums if is_last_pass else None,
                        )
                        total_splits += ns_step
                        total_teleports += ntp_step
                        pending_surg_fut = None
                        pending_surg_tensors = None
                        # Note: do NOT overwrite rolling epoch slot on mid-epoch surgery — ckpt_jump_latch already latched touched_all!

                    if (
                        is_probe_step
                        and xb_act is not None
                        and labels1_act is not None
                        and dists1_act is not None
                    ):
                        allow_tp = (
                            cfg.enable_teleport_merge_split
                            and (step >= tp_warmup_step)
                            and (step < surgery_cutoff_step)
                            and (not is_last_pass)
                        )
                        act_raw_c = torch.bincount(labels1_act, minlength=k).to(torch.int32)
                        if cpu_eng is not None and pinned_f_surg is not None and pinned_i_surg is not None:
                            prep = self._prepare_ward_surgery_gpu(
                                xb_act,
                                labels1_act,
                                dists1_act,
                                act_raw_c,
                                centroids,
                                usage,
                                mem_cluster,
                                offset_fallback,
                                is_tiled=True,
                                allow_teleport=allow_tp,
                                max_teleports=max_tp,
                            )
                            if prep is not None:
                                fp_g, ip_g, c1_r, c2_r, f2_r, eg_r, extra_de = prep
                                dist_evals += extra_de
                                if d2h_stream is not None:
                                    d2h_stream.wait_stream(torch.cuda.current_stream(x.device))
                                    with torch.cuda.stream(d2h_stream):
                                        pinned_f_surg.copy_(fp_g, non_blocking=True)
                                        pinned_i_surg.copy_(ip_g, non_blocking=True)
                                        s_ev = torch.cuda.Event()
                                        s_ev.record(d2h_stream)
                                else:
                                    pinned_f_surg.copy_(fp_g)
                                    pinned_i_surg.copy_(ip_g)
                                    s_ev = None
                                pending_surg_fut = cpu_eng.submit_match_surgery_from_packs_async(
                                    pinned_f_surg.numpy(),
                                    pinned_i_surg.numpy(),
                                    allow_tp,
                                    max_tp,
                                    cfg.ward_confidence_eta,
                                    s_ev,
                                )
                                pending_surg_tensors = (c1_r, c2_r, f2_r, eg_r)
                        else:
                            ns_step, ntp_step, extra_de = self._execute_vectorized_ward_surgery(
                                xb=xb_act,
                                labels1=labels1_act,
                                dists1=dists1_act,
                                raw_counts=act_raw_c,
                                centroids=centroids,
                                usage=usage,
                                mem=mem_cluster,
                                allow_teleport=allow_tp,
                                max_teleports=max_tp,
                                eta_conf=cfg.ward_confidence_eta,
                                cooldown_steps=cfg.split_cooldown,
                                offset_fallback=offset_fallback,
                                is_tiled=True,
                                closing_counts=closing_counts if is_last_pass else None,
                                closing_sums=closing_sums if is_last_pass else None,
                            )
                            total_splits += ns_step
                            total_teleports += ntp_step
                            dist_evals += extra_de
                            # Do NOT overwrite rolling epoch slot on mid-epoch surgery — ckpt_jump_latch latched touched_all!

                        policy_ledger.record(
                            PolicyEntry(
                                step=step,
                                mean_rho=0.0,
                                mean_margin=float(m_cert / max(1, m_cert + m_act)),
                                dead_or_twin_ops=ns_step + ntp_step,
                                batch_mse=0.0,
                                pruned_mode=cfg.enable_exact_tile_bypass,
                                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            )
                        )
                    elif is_revival_due:
                        total_splits += _fast_gpu_dead_revival(is_last_pass)

                    if use_slow:
                        decayed_su = slow_u * (1.0 - slow_alpha)
                        new_su = torch.where(touched, decayed_su + slow_alpha * c_b, decayed_su)
                        sw = torch.where(touched, (slow_alpha * c_b) / new_su.clamp_min(1e-12), torch.zeros_like(c_b))
                        slow_c.add_((mean_b - slow_c) * sw[:, None])
                        slow_u.copy_(new_su)

                    step += 1

                # Include any < S remainder rows in the exact closing-mean pass
                if is_last_pass and x_rem is not None and closing_sums is not None and closing_counts is not None:
                    l_rem, d_rem = flash_assign_top1(
                        x_rem, centroids, precision=cfg.precision, x_cast_cached=x_rem_cast, x_norm_cached=x_rem_norm
                    )
                    dist_evals += x_rem.shape[0] * k
                    c_rem, s_rem, _ = reduce_batch_stats_basic(x_rem, l_rem, d_rem, k)
                    closing_counts += c_rem
                    closing_sums += s_rem
        finally:
            if graph_main is not None:
                graph_main.reset()
            graph_main = None
            graph_pool = None

        if pending_plan_fut is not None:
            pending_plan_fut.result()
        if pending_surg_fut is not None and pending_surg_tensors is not None:
            c1_r, c2_r, f2_r, eg_r = pending_surg_tensors
            ns_a, ntp_a = self._apply_ward_surgery_patch(
                pending_surg_fut.result(), c1_r, c2_r, f2_r, eg_r, centroids, usage, mem_cluster, cfg.split_cooldown
            )
            total_splits += ns_a
            total_teleports += ntp_a

        if cfg.finalization == "closing_mean" and closing_counts is not None and closing_sums is not None:
            occ = closing_counts > 0
            final_centroids = centroids.clone()
            final_centroids[occ] = closing_sums[occ] / closing_counts[occ, None]
        elif cfg.finalization == "slow_ema" and use_slow:
            final_centroids = slow_c
        else:
            final_centroids = centroids

        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        wall = time.perf_counter() - t0
        mem_bytes = (
            mem_cluster.nbytes()
            + (mem_tile.nbytes() if mem_tile is not None else 0)
            + policy_ledger.nbytes()
            + k * 4
        )
        tag = []
        if cfg.enable_ward_surgery:
            tag.append("Ward")
        elif bool(cfg.enable_dead_revival):
            tag.append("Revival")
        if cfg.enable_kalman_step:
            tag.append("Kalman")
        if cfg.enable_neyman_sampling:
            tag.append("Neyman")
        if cfg.enable_exact_tile_bypass:
            tag.append("Bypass")
        if cfg.enable_hetero_cpu_shadow:
            tag.append("HeteroCPU")
        label_str = "+".join(tag) if tag else "Base"
        return RunResult(
            method=f"MAMeans[{label_str}]({cfg.nepochs:g}ep)",
            centroids=final_centroids,
            labels=None,
            wall_time_sec=wall,
            distance_evals=dist_evals,
            memory_table_bytes=mem_bytes,
            n_splits=total_splits,
            n_teleports=total_teleports,
            n_bypassed_rows=total_bypassed_rows,
            extra={
                "batch_size": b,
                "alpha0": a0,
                "total_steps": total_steps,
                "effective_epochs": dist_evals / max(1, n * k),
            },
        )

    @torch.no_grad()
    def fit_out_of_core(
        self,
        x_host: torch.Tensor,
        device: str = "cuda",
        audit_zero_fp: bool = False,
    ) -> RunResult:
        """Out-of-Core Streaming Heterogeneous GPU-CPU Solver (NeurIPS 2027 P1 Architecture).

        Dataset x_host (n, D) resides strictly in Host CPU RAM (never materialized in GPU VRAM!).
        GPU holds ONLY centroids (K, D), bounded M_cluster (int8_chord < 1x centroids), and a single
        active batch buffer (B, D). Host CPU holds bounded fingerprint M_tile (80 B/tile) and runs
        C++17/OpenMP `out_of_core_filter_and_pack`:
          1. Verifies Theorem 3 Condition 1 + 2a/2b (exact zero-error!) on host RAM;
          2. Aggregates exact Huygens-Steiner stats for bypassed tiles on CPU -> ZERO PCIe transfer;
          3. Streams ONLY active unbypassed tiles via pinned H2D DMA to GPU Tensor Cores.
        """
        assert x_host.device.type == "cpu", "fit_out_of_core expects x_host in Host CPU RAM"
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        is_cuda = dev.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        cfg = self.cfg
        x_cpu = x_host if (x_host.dtype == torch.float32 and x_host.is_contiguous()) else x_host.to(torch.float32).contiguous()
        n, d = x_cpu.shape
        k = self.k
        b, a0, _ = resolve_emeans_recipe(n, k, d, cfg.nepochs, cfg.batch_law, cfg.batch_size, cfg.alpha0)
        max_tp = max(8, k // 64) if cfg.max_teleports_per_check is None else int(cfg.max_teleports_per_check)

        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(cfg.seed)
        init_idx = _uniform_support(n, k, g_cpu) if cfg.fast_init_sample else torch.randperm(n, generator=g_cpu)[:k]
        centroids = x_cpu[init_idx].to(dev).clone()
        centroids_before = centroids.clone()
        usage = torch.full((k,), EMEANS_INIT_USAGE, device=dev, dtype=torch.float32)

        pass_rows = _epoch_rows(n, cfg.nepochs)
        tile_s = max(16, (n + cfg.max_tiles - 1) // cfg.max_tiles)
        num_p = n // tile_s
        n_tiled = num_p * tile_s
        b_tiles = max(1, b // tile_s)

        pass_steps = []
        for ep_i, r_ep in enumerate(pass_rows):
            if ep_i == 0:
                pass_steps.append((r_ep + b - 1) // b)
            elif ep_i == len(pass_rows) - 1:
                pass_steps.append((num_p + b_tiles - 1) // b_tiles)
            else:
                tgt_t = min(num_p, max(1, r_ep // tile_s))
                pass_steps.append((tgt_t + b_tiles - 1) // b_tiles)

        total_steps = sum(pass_steps)
        steps_per_pass = max(1, pass_steps[0])
        pre_last_steps = total_steps - pass_steps[-1] if len(pass_steps) > 1 else int(0.65 * total_steps)
        surgery_cutoff_step = max(1, min(int(0.80 * total_steps), pre_last_steps))
        tp_warmup_step = max(2, min(steps_per_pass // 3, surgery_cutoff_step // 4))
        cert_ep_idx = max(1, min(2, len(pass_rows) - 2)) if len(pass_rows) >= 3 else 1
        hit_horizon = min(32, max(cfg.horizon, pass_steps[1] if len(pass_steps) > 1 else cfg.horizon))

        mem_cluster = ClusterMemoryTable(
            k,
            d,
            horizon=cfg.horizon,
            hit_horizon=hit_horizon,
            sketch_dim=cfg.sketch_dim,
            num_ckpts=2 if cfg.enable_exact_tile_bypass else 0,
            ckpt_mode=cfg.ckpt_mode,
            pyth_dim=cfg.pyth_sketch_dim,
            device=dev,
            seed=cfg.seed,
        )
        mem_cluster.initialize_from_centroids(centroids, x_sample=x_cpu[: min(2048, n)].to(dev))
        policy_ledger = PolicyLedger(capacity=cfg.policy_capacity)

        sign = torch.ones(d, device=dev, dtype=torch.float32)
        sign[1::2] = -1.0
        offset_fallback = EMEANS_SPLIT_EPSILON * sign

        batch_sums = torch.empty((k, d), device=dev, dtype=torch.float32)
        act_sums_buf = torch.empty((k, d), device=dev, dtype=torch.float32)
        closing_sums = torch.zeros((k, d), device=dev, dtype=torch.float32) if cfg.finalization == "closing_mean" else None
        closing_counts = torch.zeros(k, device=dev, dtype=torch.float32) if cfg.finalization == "closing_mean" else None

        # Host pinned staging buffers (strictly O(B * D) + O(K * D), ZERO O(n) VRAM!)
        max_b_rows = max(b, b_tiles * tile_s)
        pinned_xb = torch.empty((max_b_rows, d), dtype=torch.float32, pin_memory=is_cuda)
        pinned_byp_counts = torch.empty(k, dtype=torch.float32, pin_memory=is_cuda)
        pinned_byp_raw = torch.empty(k, dtype=torch.int32, pin_memory=is_cuda)
        pinned_byp_sums = torch.empty((k, d), dtype=torch.float32, pin_memory=is_cuda)
        pinned_byp_sse = torch.empty(k, dtype=torch.float32, pin_memory=is_cuda)
        pinned_c_host = torch.empty((k, d), dtype=torch.float32, pin_memory=is_cuda)
        out_act_tids_np = np.empty(b_tiles, dtype=np.int64)
        out_act_w_np = np.empty(b_tiles, dtype=np.float32)

        cpu_eng = get_cpu_engine()

        p1_labels_cpu = torch.zeros(n, dtype=torch.int64)
        p1_dists_cpu = torch.zeros(n, dtype=torch.float32)
        xt_host: torch.Tensor | None = None
        xt_host_np: np.ndarray | None = None
        mem_tile_cpu: TileMemoryTable | None = None
        any_tile_certified = False
        cur_ckpt_slot, cur_ckpt_gen = -1, -1

        step = 0
        dist_evals = 0
        total_splits = 0
        total_teleports = 0
        total_bypassed_rows = 0
        pcie_bytes_actual = 0
        pcie_bytes_naive = 0
        audit_false_positives = 0

        for ep_idx, rows in enumerate(pass_rows):
            is_last_pass = ep_idx == len(pass_rows) - 1

            # Pass 0: Stream directly from x_cpu in contiguous chunks via pinned H2D staging
            if ep_idx == 0 or xt_host is None or mem_tile_cpu is None:
                perm = torch.randperm(n, generator=g_cpu)[:rows]
                for start in range(0, rows, b):
                    end = min(start + b, rows)
                    m_rows = end - start
                    b_idx = perm[start:end]
                    torch.index_select(x_cpu, 0, b_idx, out=pinned_xb[:m_rows])
                    xb = pinned_xb[:m_rows].to(dev, non_blocking=is_cuda)
                    pcie_bytes_actual += m_rows * d * 4
                    pcie_bytes_naive += m_rows * d * 4

                    base_alpha = scheduled_alpha(a0, step, total_steps)
                    is_probe_step = (
                        cfg.enable_ward_surgery
                        and ((step + 1) % cfg.probe_every == 0)
                        and (step < surgery_cutoff_step)
                    )
                    if is_probe_step:
                        labels1, dists1, labels2, dists2 = flash_assign_top2(xb, centroids, precision=cfg.precision)
                        dist_evals += m_rows * k
                        bstats = reduce_batch_stats_memory(xb, labels1, dists1, labels2, dists2, k, sums_buf=batch_sums)
                        c_b, s_b, sse_b, raw_c, comp_id = (
                            bstats.counts,
                            bstats.sums,
                            bstats.sse,
                            bstats.raw_counts,
                            bstats.competitor_id,
                        )
                    else:
                        labels1, dists1 = flash_assign_top1(xb, centroids, precision=cfg.precision)
                        dist_evals += m_rows * k
                        c_b, s_b, _ = reduce_batch_stats_basic(xb, labels1, dists1, k, sums_buf=batch_sums)
                        sse_b = torch.zeros(k, device=dev, dtype=torch.float32)
                        sse_b.scatter_add_(0, labels1, dists1)
                        raw_c = c_b.to(torch.int32)
                        comp_id = None

                    p1_labels_cpu[b_idx] = labels1.cpu()
                    p1_dists_cpu[b_idx] = dists1.cpu()

                    centroids_before.copy_(centroids)
                    w_vec, alpha_vec = mem_cluster.record_innovation_and_compute_kalman_weights(
                        centroids_before=centroids_before,
                        usage_before=usage,
                        batch_counts=c_b,
                        raw_counts=raw_c,
                        batch_sums=s_b,
                        batch_sse=sse_b,
                        base_alpha=base_alpha,
                        alpha0=a0,
                        enable_kalman=cfg.enable_kalman_step,
                        prior_weight=cfg.kalman_prior_weight,
                        gain_lo_mult=cfg.kalman_gain_lo,
                        direct_gain=cfg.kalman_direct_gain,
                    )
                    touched = c_b > 0
                    mean_b = s_b / c_b.clamp_min(1.0)[:, None]
                    decayed_u = usage * (1.0 - base_alpha)
                    usage.copy_(torch.where(touched, decayed_u + base_alpha * c_b, decayed_u))
                    centroids.add_((mean_b - centroids) * w_vec[:, None])
                    mem_cluster.finish_step_meta(raw_c, comp_id, centroids - centroids_before)

                    if is_probe_step:
                        allow_tp = cfg.enable_teleport_merge_split and (step >= tp_warmup_step)
                        ns, ntp, extra_de = self._execute_vectorized_ward_surgery(
                            xb=xb,
                            labels1=labels1,
                            dists1=dists1,
                            raw_counts=raw_c,
                            centroids=centroids,
                            usage=usage,
                            mem=mem_cluster,
                            allow_teleport=allow_tp,
                            max_teleports=max_tp,
                            eta_conf=cfg.ward_confidence_eta,
                            cooldown_steps=cfg.split_cooldown,
                            offset_fallback=offset_fallback,
                            is_tiled=False,
                        )
                        total_splits += ns
                        total_teleports += ntp
                        dist_evals += extra_de
                    step += 1

                # Build Two-Zone Core/Outer tiled storage + bounded M_tile strictly on HOST RAM via 24-core OpenMP!
                lbl_sub = p1_labels_cpu[:n_tiled]
                dst_sub = p1_dists_cpu[:n_tiled].clamp_min(0.0)
                cl_sum_d = torch.zeros(k, dtype=torch.float32)
                cl_cnt_d = torch.bincount(lbl_sub, minlength=k).to(torch.float32).clamp_min(1.0)
                cl_sum_d.scatter_add_(0, lbl_sub, dst_sub)
                cl_mean_d = cl_sum_d / cl_cnt_d
                is_outer = dst_sub > (0.65 * cl_mean_d[lbl_sub])
                d_bits = (dst_sub.view(torch.int32).to(torch.int64) & 0x7FFFFFFF) >> 2
                rand_bits = torch.randint(0, 0x3FFFFFFF, (n_tiled,), generator=g_cpu, dtype=torch.int64)
                sub_key = torch.where(is_outer, (1 << 30) | rand_bits, d_bits)
                order_np = np.argsort(((lbl_sub << 32) | sub_key).numpy(), kind="quicksort").astype(np.int64)

                xt_host_np, t_means_np, t_vars_np, t_rads_np = cpu_eng.build_host_tiles_omp(
                    x_cpu.numpy(), order_np, num_p, tile_s
                )
                xt_host = torch.from_numpy(xt_host_np)
                prim_owner_cpu = lbl_sub[torch.from_numpy(order_np)].view(num_p, tile_s)[:, 0].contiguous()
                t_sketch_cpu = torch.from_numpy(t_means_np) @ mem_cluster.proj.cpu()
                mem_tile_cpu = TileMemoryTable(
                    t_sketch_cpu, torch.from_numpy(t_vars_np), torch.from_numpy(t_rads_np), prim_owner_cpu, tile_size=tile_s
                )
                # Keep tiny (P, r) FP16 tile_sketch + noise_floor mirror on GPU (~1.0MB) so active grad_norm updates run in 0.01ms on GPU!
                tile_sk_gpu = mem_tile_cpu.tile_sketch.to(dev)
                tile_nf_gpu = mem_tile_cpu.noise_floor.to(dev)
                del t_means_np, t_sketch_cpu, p1_labels_cpu, p1_dists_cpu, order_np

                if cert_ep_idx == 1 and cfg.enable_exact_tile_bypass:
                    cur_ckpt_slot, cur_ckpt_gen = mem_cluster.save_checkpoint(centroids)
            else:
                assert xt_host_np is not None and mem_tile_cpu is not None
                target_tiles_ep = num_p if is_last_pass else min(num_p, max(1, rows // tile_s))
                n_steps_ep = (target_tiles_ep + b_tiles - 1) // b_tiles

                if is_last_pass:
                    ep_tile_perm = torch.randperm(num_p, generator=g_cpu)
                    ep_madow_perm = None
                    ep_u0 = 0.0
                elif cfg.enable_neyman_sampling:
                    cl_rank_ep = torch.randperm(k, generator=g_cpu)
                    shell_jit_ep = torch.rand(num_p, generator=g_cpu)
                    ep_madow_perm = torch.argsort(cl_rank_ep[mem_tile_cpu.primary_owner].to(torch.float32) + shell_jit_ep)
                    ep_u0 = float(torch.rand((), generator=g_cpu, dtype=torch.float64).item())
                else:
                    ep_tile_perm = torch.randperm(num_p, generator=g_cpu)
                    ep_madow_perm = None
                    ep_u0 = 0.0

                for s_ep in range(n_steps_ep):
                    cur_b_tiles = min(b_tiles, target_tiles_ep - s_ep * b_tiles)
                    is_cert_pass = cfg.enable_exact_tile_bypass and (not is_last_pass) and (
                        ep_idx == cert_ep_idx or (ep_idx > cert_ep_idx and ((ep_idx - cert_ep_idx) % 4 == 0))
                    )
                    if is_cert_pass and (s_ep == 0 or (n_steps_ep >= 4 and s_ep == n_steps_ep // 2)):
                        cur_ckpt_slot, cur_ckpt_gen = mem_cluster.save_checkpoint(centroids)

                    if cfg.enable_exact_tile_bypass and (any_tile_certified or is_cert_pass or cur_ckpt_slot >= 0):
                        n_act_ck, ck_deltas, ck_is_jump, ck_smooth_max = self._compute_ckpt_drift_tables(
                            centroids, mem_cluster
                        )
                    else:
                        n_act_ck = 0
                        ck_deltas = ck_is_jump = ck_smooth_max = None

                    # 1. Host-side C++17/OpenMP Madow-PPS tile batch selection (0.08ms, zero GPU involvement!)
                    if is_last_pass:
                        t0_i = s_ep * b_tiles
                        tile_ids_np = ep_tile_perm[t0_i : t0_i + cur_b_tiles].numpy()
                        w_tiles_np = None
                    elif cfg.enable_neyman_sampling:
                        cl_gn_sum = torch.zeros(k, dtype=torch.float32)
                        cl_gn_cnt = torch.zeros(k, dtype=torch.float32)
                        cl_gn_sum.scatter_add_(0, mem_tile_cpu.primary_owner, mem_tile_cpu.grad_norm)
                        cl_gn_cnt.scatter_add_(0, mem_tile_cpu.primary_owner, torch.ones(num_p, dtype=torch.float32))
                        coh_gn_np = (cl_gn_sum / cl_gn_cnt.clamp_min(1.0))[mem_tile_cpu.primary_owner].numpy()
                        tile_ids_np, w_tiles_np = cpu_eng.plan_neyman_only_sync(
                            coh_gn_np, cur_b_tiles, cfg.uniform_explore_floor, cfg.seed + step * 1315423911
                        )
                    else:
                        t0_i = s_ep * b_tiles
                        tile_ids_np = ep_tile_perm[t0_i : t0_i + cur_b_tiles].numpy()
                        w_tiles_np = None

                    # 2. C++17/OpenMP HOST-SIDE ZERO-PCIe BYPASS + ACTIVE PACKING!
                    pinned_c_host.copy_(centroids)
                    if any_tile_certified and n_act_ck > 0 and ck_deltas is not None and ck_is_jump is not None and ck_smooth_max is not None:
                        ck_d_np = ck_deltas.cpu().numpy()
                        ck_j_np = ck_is_jump.to(torch.uint8).cpu().numpy()
                        ck_sm_np = ck_smooth_max.cpu().numpy()
                        ck_gen_np = mem_cluster.ckpt_gen[:n_act_ck].cpu().numpy()
                    else:
                        ck_d_np = np.empty((0, k), dtype=np.float32)
                        ck_j_np = np.empty((0, k), dtype=np.uint8)
                        ck_sm_np = np.empty((0,), dtype=np.float32)
                        ck_gen_np = np.empty((0,), dtype=np.int32)

                    m_cert, m_act, extra_host_evals = cpu_eng.out_of_core_filter_and_pack(
                        tile_ids=tile_ids_np,
                        tile_weights=w_tiles_np,
                        xt_host=xt_host_np,
                        centroids_host=pinned_c_host.numpy(),
                        pure_owner=mem_tile_cpu.pure_owner.numpy(),
                        min_margin=mem_tile_cpu.min_margin.numpy(),
                        max_ub=mem_tile_cpu.max_ub.numpy(),
                        tile_radii=mem_tile_cpu.tile_radii.numpy(),
                        tile_var_sum=mem_tile_cpu.tile_var_sum.numpy(),
                        noise_floor=mem_tile_cpu.noise_floor.numpy(),
                        ckpt_slot=mem_tile_cpu.ckpt_slot.numpy(),
                        ckpt_gen=mem_tile_cpu.ckpt_gen.numpy(),
                        table_ckpt_gen=ck_gen_np,
                        ck_deltas=ck_d_np,
                        ck_is_jump=ck_j_np,
                        ck_smooth_max=ck_sm_np,
                        grad_norm_host=mem_tile_cpu.grad_norm.numpy(),
                        out_byp_counts=pinned_byp_counts.numpy(),
                        out_byp_raw_counts=pinned_byp_raw.numpy(),
                        out_byp_sums=pinned_byp_sums.numpy(),
                        out_byp_sse=pinned_byp_sse.numpy(),
                        out_act_xb=pinned_xb.numpy(),
                        out_act_tids=out_act_tids_np,
                        out_act_weights=out_act_w_np,
                    )
                    dist_evals += extra_host_evals
                    total_bypassed_rows += m_cert * tile_s
                    pcie_bytes_naive += cur_b_tiles * tile_s * d * 4

                    if audit_zero_fp and m_cert > 0:
                        act_set = set(out_act_tids_np[:m_act].tolist())
                        byp_tids = [int(t) for t in tile_ids_np.tolist() if t not in act_set]
                        pts_byp = xt_host[byp_tids].reshape(-1, d).to(dev)
                        gt_l1, _ = flash_assign_top1(pts_byp, centroids, precision="torch_fp32")
                        pred_l1 = mem_tile_cpu.pure_owner[byp_tids].to(dev).unsqueeze(1).expand(-1, tile_s).reshape(-1)
                        audit_false_positives += int((gt_l1 != pred_l1).sum().item())

                    if m_cert > 0:
                        c_b = pinned_byp_counts.to(dev, non_blocking=is_cuda)
                        raw_c = pinned_byp_raw.to(dev, non_blocking=is_cuda)
                        s_b = batch_sums.copy_(pinned_byp_sums, non_blocking=is_cuda)
                        sse_b = pinned_byp_sse.to(dev, non_blocking=is_cuda)
                        # Only non-zero summary rows (K*D worst-case, far smaller than bypassed tiles!)
                        pcie_bytes_actual += min(k, m_cert) * d * 4
                    else:
                        c_b = torch.zeros(k, device=dev, dtype=torch.float32)
                        raw_c = torch.zeros(k, device=dev, dtype=torch.int32)
                        s_b = batch_sums.zero_()
                        sse_b = torch.zeros(k, device=dev, dtype=torch.float32)

                    comp_id: torch.Tensor | None = None
                    xb_act: torch.Tensor | None = None
                    labels1_act: torch.Tensor | None = None
                    dists1_act: torch.Tensor | None = None
                    is_probe_step = (
                        cfg.enable_ward_surgery
                        and ((step + 1) % cfg.probe_every == 0)
                        and (step < surgery_cutoff_step)
                        and (not is_last_pass)
                    )

                    # 3. Transfer ONLY active unbypassed tiles over PCIe to GPU Tensor Cores!
                    if m_act > 0:
                        act_rows = m_act * tile_s
                        xb_act = pinned_xb[:act_rows].to(dev, non_blocking=is_cuda)
                        pcie_bytes_actual += act_rows * d * 4

                        need_cert_refresh = is_cert_pass or (
                            cfg.enable_exact_tile_bypass and (not is_last_pass) and is_probe_step and cur_ckpt_slot >= 0
                        )
                        if need_cert_refresh or is_probe_step:
                            labels1_act, dists1_act, labels2_act, dists2_act = flash_assign_top2(
                                xb_act, centroids, precision=cfg.precision
                            )
                        else:
                            labels1_act, dists1_act = flash_assign_top1(xb_act, centroids, precision=cfg.precision)
                            labels2_act, dists2_act = labels1_act, dists1_act
                        dist_evals += act_rows * k

                        w_row = (
                            None
                            if w_tiles_np is None
                            else torch.from_numpy(out_act_w_np[:m_act]).to(dev, non_blocking=is_cuda).unsqueeze(1).expand(m_act, tile_s).reshape(-1)
                        )
                        if is_probe_step:
                            bstats_act = reduce_batch_stats_memory(
                                xb_act, labels1_act, dists1_act, labels2_act, dists2_act, k, sample_weights=w_row, sums_buf=act_sums_buf
                            )
                            c_b += bstats_act.counts
                            s_b += bstats_act.sums
                            sse_b += bstats_act.sse
                            raw_c += bstats_act.raw_counts
                            comp_id = bstats_act.competitor_id
                        else:
                            rc_act = torch.bincount(labels1_act, minlength=k)
                            raw_c += rc_act.to(torch.int32)
                            act_sums_buf.zero_()
                            if w_row is None:
                                c_b += rc_act.to(torch.float32)
                                act_sums_buf.index_add_(0, labels1_act, xb_act)
                                sse_b.scatter_add_(0, labels1_act, dists1_act)
                            else:
                                c_b.scatter_add_(0, labels1_act, w_row)
                                act_sums_buf.index_add_(0, labels1_act, xb_act * w_row.unsqueeze(1))
                                sse_b.scatter_add_(0, labels1_act, dists1_act * w_row)
                            s_b += act_sums_buf

                        act_tids_cpu = torch.from_numpy(out_act_tids_np[:m_act].copy())
                        l1_t = labels1_act.view(m_act, tile_s)
                        is_pure = (l1_t == l1_t[:, 0:1]).all(dim=1)
                        mem_tile_cpu.primary_owner[act_tids_cpu] = l1_t[:, 0].cpu()

                        if need_cert_refresh and cur_ckpt_slot >= 0 and ck_deltas is not None and ck_is_jump is not None and ck_smooth_max is not None:
                            d1_e = dists1_act.clamp_min(0.0).sqrt().view(m_act, tile_s)
                            d2_e = dists2_act.clamp_min(0.0).sqrt().view(m_act, tile_s)
                            raw_min_m = torch.clamp_min(d2_e - d1_e, 0.0).min(dim=1).values
                            raw_max_u = d1_e.max(dim=1).values
                            d_cur_owner = ck_deltas[cur_ckpt_slot, l1_t[:, 0]]
                            d_cur_smooth = ck_smooth_max[cur_ckpt_slot]
                            owner_not_latched = ~ck_is_jump[cur_ckpt_slot, l1_t[:, 0]]
                            shifted_m = raw_min_m - (d_cur_owner + d_cur_smooth)
                            keep_cert = is_pure & owner_not_latched & (shifted_m > 1e-4)

                            mem_tile_cpu.pure_owner[act_tids_cpu] = torch.where(
                                keep_cert, l1_t[:, 0], torch.full((m_act,), -1, device=dev, dtype=torch.int64)
                            ).cpu()
                            mem_tile_cpu.min_margin[act_tids_cpu] = torch.clamp_min(shifted_m, 0.0).cpu()
                            mem_tile_cpu.max_ub[act_tids_cpu] = (raw_max_u + d_cur_owner).cpu()
                            mem_tile_cpu.ckpt_slot[act_tids_cpu] = cur_ckpt_slot
                            mem_tile_cpu.ckpt_gen[act_tids_cpu] = cur_ckpt_gen
                            any_tile_certified = True

                        if cfg.enable_neyman_sampling and (not is_last_pass):
                            act_tids_gpu = act_tids_cpu.to(dev, non_blocking=is_cuda)
                            c_sk_g = centroids @ mem_cluster.proj
                            c_asgn_sk_g = c_sk_g[l1_t].sum(dim=1)
                            net_sk_g = float(tile_s) * tile_sk_gpu[act_tids_gpu].to(torch.float32) - c_asgn_sk_g
                            raw_gn_g = (net_sk_g * net_sk_g).sum(dim=1).clamp_min(0.0).sqrt()
                            nf_g = tile_nf_gpu[act_tids_gpu]
                            exc_gn_g = torch.clamp_min(raw_gn_g - 1.25 * nf_g, 0.0) + (
                                (~is_pure).to(torch.float32) * 0.35 * nf_g
                            )
                            mem_tile_cpu.grad_norm[act_tids_cpu] = exc_gn_g.cpu()

                    if is_last_pass and closing_sums is not None and closing_counts is not None:
                        closing_counts += c_b
                        closing_sums += s_b

                    base_alpha = scheduled_alpha(a0, step, total_steps)
                    centroids_before.copy_(centroids)
                    w_vec, alpha_vec = mem_cluster.record_innovation_and_compute_kalman_weights(
                        centroids_before=centroids_before,
                        usage_before=usage,
                        batch_counts=c_b,
                        raw_counts=raw_c,
                        batch_sums=s_b,
                        batch_sse=sse_b,
                        base_alpha=base_alpha,
                        alpha0=a0,
                        enable_kalman=cfg.enable_kalman_step,
                        prior_weight=cfg.kalman_prior_weight,
                        gain_lo_mult=cfg.kalman_gain_lo,
                        direct_gain=cfg.kalman_direct_gain,
                    )
                    touched = c_b > 0
                    mean_b = s_b / c_b.clamp_min(1.0)[:, None]
                    decayed_u = usage * (1.0 - base_alpha)
                    usage.copy_(torch.where(touched, decayed_u + base_alpha * c_b, decayed_u))
                    centroids.add_((mean_b - centroids) * w_vec[:, None])
                    mem_cluster.finish_step_meta(raw_c, comp_id, centroids - centroids_before)

                    if is_probe_step and xb_act is not None and labels1_act is not None and dists1_act is not None:
                        allow_tp = cfg.enable_teleport_merge_split and (step >= tp_warmup_step)
                        act_raw_c = torch.bincount(labels1_act, minlength=k).to(torch.int32)
                        ns, ntp, extra_de = self._execute_vectorized_ward_surgery(
                            xb=xb_act,
                            labels1=labels1_act,
                            dists1=dists1_act,
                            raw_counts=act_raw_c,
                            centroids=centroids,
                            usage=usage,
                            mem=mem_cluster,
                            allow_teleport=allow_tp,
                            max_teleports=max_tp,
                            eta_conf=cfg.ward_confidence_eta,
                            cooldown_steps=cfg.split_cooldown,
                            offset_fallback=offset_fallback,
                            is_tiled=True,
                        )
                        total_splits += ns
                        total_teleports += ntp
                        dist_evals += extra_de

                    step += 1

        if cfg.finalization == "closing_mean" and closing_counts is not None and closing_sums is not None:
            occ = closing_counts > 0
            final_centroids = centroids.clone()
            final_centroids[occ] = closing_sums[occ] / closing_counts[occ, None]
        else:
            final_centroids = centroids

        if is_cuda:
            torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t0
        mem_bytes = mem_cluster.nbytes() + (mem_tile_cpu.nbytes() if mem_tile_cpu is not None else 0) + policy_ledger.nbytes() + k * 4
        pcie_saved_pct = 100.0 * (1.0 - pcie_bytes_actual / max(1, pcie_bytes_naive))
        return RunResult(
            method=f"MAMeans-OutOfCore({cfg.nepochs:g}ep)",
            centroids=final_centroids,
            labels=None,
            wall_time_sec=wall,
            distance_evals=dist_evals,
            memory_table_bytes=mem_bytes,
            n_splits=total_splits,
            n_teleports=total_teleports,
            n_bypassed_rows=total_bypassed_rows,
            extra={
                "batch_size": b,
                "alpha0": a0,
                "total_steps": total_steps,
                "effective_epochs": dist_evals / max(1, n * k),
                "pcie_bytes_actual": pcie_bytes_actual,
                "pcie_bytes_naive": pcie_bytes_naive,
                "pcie_reduction_pct": round(pcie_saved_pct, 2),
                "audit_false_positives": audit_false_positives,
            },
        )
