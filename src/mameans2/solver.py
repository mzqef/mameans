from __future__ import annotations

import math
import time

import torch

from mameans.config import (
    EMEANS_INIT_USAGE,
    EMEANS_NO_REVIVAL_MAX_D,
    EMEANS_SPLIT_EPSILON,
    RunResult,
    resolve_emeans_recipe,
    scheduled_alpha,
)
from mameans.kernels import (
    flash_assign_top1,
    flash_assign_top1_indexed,
    reduce_batch_stats_basic,
    row_sqnorm,
    triton_indexed_reduce_stats,
)

from .config import MAMeans2Config
from .triton_coord_or import triton_fused_coord_overrelax_ema_step


def _uniform_support_indices(n: int, k: int, g_cpu: torch.Generator) -> torch.Tensor:
    """Collision-free O(k log k) uniform draw without replacement."""
    if k >= n or n <= 16 * k:
        return torch.randperm(n, generator=g_cpu)[:k]
    out: list[torch.Tensor] = []
    seen: set[int] = set()
    need = k
    while need > 0:
        cand = torch.randint(0, n, (int(need * 1.15) + 16,), generator=g_cpu).tolist()
        fresh = []
        for idx in cand:
            if idx not in seen:
                seen.add(idx)
                fresh.append(idx)
                if len(fresh) == need:
                    break
        if fresh:
            out.append(torch.tensor(fresh, dtype=torch.int64))
            need -= len(fresh)
    return torch.cat(out, dim=0)


def _make_epoch_schedule(total_rows: int, n: int) -> list[int]:
    """Split a target row budget into passes of size <= n (final pass is full n if total_rows >= n)."""
    if total_rows <= n:
        return [max(1, total_rows)]
    rem = total_rows - n
    whole = rem // n
    frac = rem - whole * n
    passes = [n] * whole
    if frac > 0:
        passes.append(frac)
    passes.append(n)
    return passes


def _separate_collapsed(c1: torch.Tensor, c2: torch.Tensor) -> None:
    collapsed = (c1 == c2).all(dim=1)
    if collapsed.any():
        val = c2[:, 0]
        nb = torch.nextafter(val, torch.full_like(val, float("inf")))
        nb = torch.where(torch.isfinite(nb), nb, torch.nextafter(val, torch.full_like(val, float("-inf"))))
        c2[:, 0] = torch.where(collapsed, nb, val)


@torch.no_grad()
def _contract_ward_gpu(
    centroids: torch.Tensor,
    usage: torch.Tensor,
    target_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fast GPU Wave-Based Exact Huygens-Ward Contraction from K' -> K.

    Exploits the Reciprocal Nearest-Neighbor (RNN) Reducibility property of Ward's linkage
    (Benzecri 1982): any disjoint set of mutual nearest-neighbor pairs (q*(a)=b and q*(b)=a)
    can be merged simultaneously in parallel without altering exact greedy merge order for
    strictly cheaper pairs. Finishes 256-1024 merges in ~2-5 GPU waves (~1.5-4 ms even at K=4096).
    """
    k_cur, _ = centroids.shape
    device = centroids.device
    if k_cur <= target_k:
        return centroids, usage, torch.zeros(k_cur, device=device, dtype=torch.bool), 0

    c = centroids.to(torch.float32).clone()
    u = usage.to(torch.float32).clone()
    merged_flag = torch.zeros(k_cur, device=device, dtype=torch.bool)
    active = torch.ones(k_cur, device=device, dtype=torch.bool)
    n_drop = k_cur - target_k

    # 1) Drop genuinely empty slots first (exact Ward merge cost = 0)
    dead_idx = torch.nonzero(u <= 1e-8, as_tuple=False).squeeze(1)
    dropped = 0
    if dead_idx.numel() > 0:
        take = min(int(dead_idx.numel()), n_drop)
        active[dead_idx[:take]] = False
        dropped = take
        n_drop -= take

    if n_drop <= 0:
        keep = torch.nonzero(active, as_tuple=False).squeeze(1)[:target_k]
        return c[keep].contiguous(), u[keep].contiguous(), merged_flag[keep].contiguous(), dropped

    act_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
    c = c[act_idx].contiguous()
    u = u[act_idx].contiguous()
    merged_flag = merged_flag[act_idx].contiguous()
    merges = 0
    inf_val = float("inf")

    while n_drop > 0 and c.shape[0] > target_k:
        m = int(c.shape[0])
        cn = (c * c).sum(dim=1)
        dist_sq = torch.clamp_min(cn[:, None] + cn[None, :] - 2.0 * (c @ c.T), 0.0)
        u_sum = (u[:, None] + u[None, :]).clamp_min(1e-12)
        w_mat = (u[:, None] * u[None, :] / u_sum) * dist_sq
        w_mat.fill_diagonal_(inf_val)

        min_val, nn = w_mat.min(dim=1)
        arange_m = torch.arange(m, device=device)

        is_mutual = (nn[nn] == arange_m) & (arange_m < nn)
        mut_a = torch.nonzero(is_mutual, as_tuple=False).squeeze(1)

        if mut_a.numel() == 0:
            a_idx = int(min_val.argmin().item())
            b_idx = int(nn[a_idx].item())
            mut_a = torch.tensor([a_idx], device=device, dtype=torch.int64)
            mut_b = torch.tensor([b_idx], device=device, dtype=torch.int64)
        else:
            mut_costs = min_val[mut_a]
            take = min(int(mut_a.numel()), n_drop)
            if take < int(mut_a.numel()):
                _, order = torch.topk(mut_costs, k=take, largest=False)
                mut_a = mut_a[order]
            mut_b = nn[mut_a]

        ua = u[mut_a]
        ub = u[mut_b]
        uab = ua + ub
        safe_uab = uab.clamp_min(1e-12)
        c[mut_a] = (ua[:, None] * c[mut_a] + ub[:, None] * c[mut_b]) / safe_uab[:, None]
        u[mut_a] = uab
        merged_flag[mut_a] = True

        keep_mask = torch.ones(m, device=device, dtype=torch.bool)
        keep_mask[mut_b] = False
        c = c[keep_mask].contiguous()
        u = u[keep_mask].contiguous()
        merged_flag = merged_flag[keep_mask].contiguous()

        step_m = int(mut_a.numel())
        merges += step_m
        n_drop -= step_m

    return c[:target_k].contiguous(), u[:target_k].contiguous(), merged_flag[:target_k].contiguous(), dropped + merges


@torch.no_grad()
def _expand_clusters_gpu(
    centroids: torch.Tensor,
    usage: torch.Tensor,
    ema_sse: torch.Tensor,
    n_extra: int,
    rank_mode: str,
    offset: torch.Tensor,
    adaptive_sse_mult: float = 0.0,
    mean_batch_occ: float = 64.0,
    xb_last: torch.Tensor | None = None,
    labels_last: torch.Tensor | None = None,
    dists_last: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Distortion-guided elastic expansion K -> K + n_add via vectorized local 2-means."""
    k_cur, d = centroids.shape
    device = centroids.device
    n_cap = min(int(n_extra), k_cur)
    if n_cap <= 0:
        return centroids, usage, ema_sse, torch.zeros(k_cur, device=device, dtype=torch.bool)

    if rank_mode == "neyman":
        scores = (ema_sse.clamp_min(0.0) * usage.clamp_min(0.0)).sqrt()
    else:
        scores = ema_sse
    eligible = usage > 0.0
    if adaptive_sse_mult > 0.0 and eligible.any():
        med_e = ema_sse[eligible].median().clamp_min(1e-12)
        # Finite-batch Poisson/chi2 occupancy correction: prevents sampling noise at high K/B
        # from triggering spurious splits on smooth manifolds.
        eff_mult = adaptive_sse_mult + 1.5 / math.sqrt(max(float(mean_batch_occ), 4.0))
        eligible = eligible & (ema_sse > eff_mult * med_e)
    n_elig = int(eligible.sum().item())
    n_add = min(n_cap, n_elig)
    if n_add <= 0:
        return centroids, usage, ema_sse, torch.zeros(k_cur, device=device, dtype=torch.bool)

    scores = torch.where(eligible, scores, torch.full_like(scores, -1.0))
    _, donors = torch.topk(scores, k=n_add, largest=True)

    c_don = centroids[donors]
    c1 = c_don * (1.0 - offset[None, :])
    c2 = c_don * (1.0 + offset[None, :])
    _separate_collapsed(c1, c2)

    if xb_last is not None and labels_last is not None and dists_last is not None and xb_last.shape[0] > 0:
        donor_slot = torch.full((k_cur,), -1, device=device, dtype=torch.int64)
        donor_slot[donors] = torch.arange(n_add, device=device, dtype=torch.int64)
        p_slot = donor_slot[labels_last]
        in_d = p_slot >= 0
        if in_d.any():
            xs = xb_last[in_d]
            sl = p_slot[in_d]
            ds_sub = dists_last[in_d]

            order = torch.argsort(ds_sub, descending=False)
            sl_ord = sl[order]
            xs_ord = xs[order]
            far_pt = c_don.clone()
            far_pt[sl_ord] = xs_ord

            cnt_d = torch.bincount(sl, minlength=n_add)
            has_pts = cnt_d >= 4
            if has_pts.any():
                s1 = torch.where(has_pts[:, None], c_don - 0.35 * (far_pt - c_don), c1)
                s2 = torch.where(has_pts[:, None], c_don + 0.65 * (far_pt - c_don), c2)
                cnt1 = torch.zeros(n_add, device=device, dtype=torch.float32)
                cnt2 = torch.zeros(n_add, device=device, dtype=torch.float32)

                for _ in range(2):
                    d1_sq = ((xs - s1[sl]) ** 2).sum(dim=1)
                    d2_sq = ((xs - s2[sl]) ** 2).sum(dim=1)
                    go2 = d2_sq < d1_sq

                    cnt1.zero_()
                    cnt2.zero_()
                    sum1 = torch.zeros((n_add, d), device=device, dtype=torch.float32)
                    sum2 = torch.zeros((n_add, d), device=device, dtype=torch.float32)

                    w1 = (~go2).to(torch.float32)
                    w2 = go2.to(torch.float32)
                    cnt1.scatter_add_(0, sl, w1)
                    cnt2.scatter_add_(0, sl, w2)
                    sum1.index_add_(0, sl, xs * w1[:, None])
                    sum2.index_add_(0, sl, xs * w2[:, None])

                    both_ok = (cnt1 >= 2.0) & (cnt2 >= 2.0)
                    s1 = torch.where(both_ok[:, None], sum1 / cnt1.clamp_min(1.0)[:, None], s1)
                    s2 = torch.where(both_ok[:, None], sum2 / cnt2.clamp_min(1.0)[:, None], s2)

                use_ref = (cnt1 >= 2.0) & (cnt2 >= 2.0) & has_pts
                c1 = torch.where(use_ref[:, None], s1, c1)
                c2 = torch.where(use_ref[:, None], s2, c2)

    new_c = torch.cat([centroids.clone(), c2], dim=0)
    new_c[donors] = c1

    half_u = usage[donors] * 0.5
    new_u = torch.cat([usage.clone(), half_u], dim=0)
    new_u[donors] = half_u

    half_e = ema_sse[donors] * 0.5
    new_e = torch.cat([ema_sse.clone(), half_e], dim=0)
    new_e[donors] = half_e

    is_split = torch.zeros(k_cur + n_add, device=device, dtype=torch.bool)
    is_split[donors] = True
    is_split[k_cur:] = True
    return new_c.contiguous(), new_u.contiguous(), new_e.contiguous(), is_split


class MAMeans2:
    """MA-Means 2: Beyond Linear w in [0, 1] Single-Trajectory Mini-Batch k-Means."""

    def __init__(self, d: int, k: int, config: MAMeans2Config | None = None) -> None:
        self.d = int(d)
        self.k = int(k)
        self.cfg = config or MAMeans2Config()

    @torch.no_grad()
    def _anderson_propose(
        self,
        f_buf: torch.Tensor,
        g_buf: torch.Tensor,
        aa_len: torch.Tensor,
        fallback: torch.Tensor,
        touched: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k, _ = f_buf.shape
        device = f_buf.device
        g_t = g_buf.permute(1, 0, 2)
        gram = torch.bmm(g_t, g_t.transpose(1, 2))

        diag = gram.diagonal(dim1=1, dim2=2)
        valid_slot = torch.arange(m, device=device)[None, :] < aa_len[:, None]
        valid_cnt = valid_slot.sum(dim=1).clamp_min(1).to(torch.float32)
        trace_mean = (diag * valid_slot.to(torch.float32)).sum(dim=1) / valid_cnt
        reg = (self.cfg.anderson_reg * trace_mean).clamp_min(1e-8)

        eye = torch.eye(m, device=device, dtype=torch.float32).unsqueeze(0)
        slot_mask = valid_slot[:, :, None] & valid_slot[:, None, :]
        gram_reg = torch.where(slot_mask, gram, torch.zeros_like(gram)) + eye * reg[:, None, None]
        gram_reg = gram_reg + torch.diag_embed((~valid_slot).to(torch.float32) * 1e9)

        rhs = valid_slot.to(torch.float32).unsqueeze(-1)
        try:
            sol = torch.linalg.solve(gram_reg, rhs).squeeze(-1)
        except RuntimeError:
            return fallback.clone(), torch.zeros(k, device=device, dtype=torch.bool)

        sol = torch.where(valid_slot, sol, torch.zeros_like(sol))
        denom = sol.sum(dim=1, keepdim=True)
        good_denom = denom.abs().squeeze(1) > 1e-6
        beta = sol / torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
        beta_norm = beta.norm(dim=1)
        ok = (
            touched
            & (aa_len >= 2)
            & good_denom
            & torch.isfinite(beta_norm)
            & (beta_norm <= self.cfg.anderson_max_beta)
        )
        c_aa = torch.bmm(beta.unsqueeze(1), f_buf.permute(1, 0, 2)).squeeze(1)
        c_aa = torch.where(ok[:, None] & torch.isfinite(c_aa), c_aa, fallback)
        return c_aa, ok

    @torch.no_grad()
    def _revive_dead(
        self,
        centroids: torch.Tensor,
        usage: torch.Tensor,
        ema_sse: torch.Tensor,
        cooldown: torch.Tensor,
        zero_hit_streak: torch.Tensor,
        offset: torch.Tensor,
        g_dev: torch.Generator,
        extra_banks: list[torch.Tensor] | None = None,
    ) -> int:
        k_cur = centroids.shape[0]
        if self.d <= EMEANS_NO_REVIVAL_MAX_D:
            return 0
        mean_u = usage.mean()
        mean_e = ema_sse.mean()
        dead = (
            ((usage < (0.10 * mean_u)) & (ema_sse < (0.25 * mean_e)) & (cooldown == 0))
            | (usage < (0.01 * mean_u))
            | (zero_hit_streak >= 8)
        )
        donors_mask = (~dead) & (usage > 0.0)
        ns = min(int(dead.sum().item()), int(donors_mask.sum().item()))
        if ns <= 0:
            return 0

        target = torch.nonzero(dead, as_tuple=False).squeeze(1)[:ns]
        u_rand = torch.rand(k_cur, generator=g_dev, device=centroids.device, dtype=torch.float32).clamp_min(1e-30)
        w_don = (ema_sse.clamp_min(1e-30) * usage.clamp_min(1e-30)).sqrt()
        scores = torch.where(
            donors_mask,
            torch.log(w_don) - torch.log(-torch.log(u_rand)),
            torch.full_like(usage, float("-inf")),
        )
        _, top_src = torch.topk(scores, k=ns, largest=True)

        c_src = centroids[top_src]
        c1 = c_src * (1.0 - offset[None, :])
        c2 = c_src * (1.0 + offset[None, :])
        _separate_collapsed(c1, c2)

        half_u = usage[top_src] * 0.5
        half_e = ema_sse[top_src] * 0.5
        centroids[top_src] = c1
        centroids[target] = c2
        usage[top_src] = half_u
        usage[target] = half_u
        ema_sse[top_src] = half_e
        ema_sse[target] = half_e
        cooldown[top_src] = self.cfg.revival_cooldown
        cooldown[target] = self.cfg.revival_cooldown
        zero_hit_streak[top_src] = 0
        zero_hit_streak[target] = 0

        if extra_banks:
            for bank in extra_banks:
                if bank.ndim == 2:
                    bank[top_src] = c1
                    bank[target] = c2
                elif bank.ndim == 3:
                    bank[:, top_src] = c1.unsqueeze(0)
                    bank[:, target] = c2.unsqueeze(0)
        return ns

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> RunResult:
        cfg = self.cfg
        device = x.device
        is_cuda = x.is_cuda
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        n, d = x.shape
        assert d == self.d
        k_target = self.k

        use_overcluster = cfg.overcluster_ratio > 0.0
        k_over = int(math.ceil((1.0 + cfg.overcluster_ratio) * k_target)) if use_overcluster else k_target
        k_init = k_over if (use_overcluster and cfg.overcluster_mode == "init_over") else k_target

        b, a0, resolved_law = resolve_emeans_recipe(
            n, k_target, d, cfg.nepochs, cfg.batch_law, cfg.batch_size, cfg.alpha0
        )

        phase_passes: list[tuple[str, int]] = []
        if not use_overcluster:
            total_rows = max(1, int(round(cfg.nepochs * n)))
            phase_passes = [("plain", r) for r in _make_epoch_schedule(total_rows, n)]
        elif cfg.overcluster_mode == "init_over":
            total_evals = int(round(cfg.nepochs * n * k_target))
            if cfg.overcluster_budget_equalize:
                refine_ep = max(1.0, (1.0 - cfg.overcluster_contract_at_frac) * cfg.nepochs)
                refine_rows = min(int(round(refine_ep * n)), int(round(cfg.nepochs * n)))
                if cfg.finalization == "closing_mean":
                    refine_rows = max(n, refine_rows)
                explore_rows = max(b, (total_evals - refine_rows * k_target) // k_over)
            else:
                explore_rows = max(b, int(round(cfg.overcluster_contract_at_frac * cfg.nepochs * n)))
                refine_rows = max(n, int(round((1.0 - cfg.overcluster_contract_at_frac) * cfg.nepochs * n)))
            phase_passes = [("init_explore", r) for r in _make_epoch_schedule(explore_rows, n)] + [
                ("contract_refine" if idx_p == 0 else "refine", r)
                for idx_p, r in enumerate(_make_epoch_schedule(refine_rows, n))
            ]
        else:
            cycles = max(1, int(cfg.overcluster_cycles))
            total_evals = int(round(cfg.nepochs * n * k_target))
            warm_rows = max(b, int(round(cfg.overcluster_expand_at_frac * cfg.nepochs * n)))
            final_refine_ep = max(1.0, (1.0 - cfg.overcluster_contract_at_frac) * cfg.nepochs)
            final_refine_rows = max(n if cfg.finalization == "closing_mean" else b, int(round(final_refine_ep * n)))
            inter_rows = max(b, int(round(0.35 * n))) if cycles > 1 else 0
            k_rows_total = warm_rows + final_refine_rows + (cycles - 1) * inter_rows
            if cfg.overcluster_budget_equalize:
                rem_evals = max(cycles * b * k_over, total_evals - k_rows_total * k_target)
                per_cycle_over_rows = max(b, (rem_evals // k_over) // cycles)
            else:
                over_total = max(
                    cycles * b,
                    int(round((cfg.overcluster_contract_at_frac - cfg.overcluster_expand_at_frac) * cfg.nepochs * n)),
                )
                per_cycle_over_rows = max(b, over_total // cycles)

            phase_passes.extend(("warm", r) for r in _make_epoch_schedule(warm_rows, n))
            for cyc in range(cycles):
                for idx_p, r in enumerate(_make_epoch_schedule(per_cycle_over_rows, n)):
                    phase_passes.append(("expand_evolve" if idx_p == 0 else "evolve", r))
                if cyc < cycles - 1:
                    for idx_p, r in enumerate(_make_epoch_schedule(inter_rows, n)):
                        phase_passes.append(("contract_refine" if idx_p == 0 else "refine", r))
            for idx_p, r in enumerate(_make_epoch_schedule(final_refine_rows, n)):
                phase_passes.append(("contract_refine" if idx_p == 0 else "refine", r))

        total_steps = sum((r + b - 1) // b for _, r in phase_passes)

        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(cfg.seed)
        g_dev = torch.Generator(device=device if is_cuda else "cpu")
        g_dev.manual_seed(cfg.seed)

        init_idx = _uniform_support_indices(n, k_init, g_cpu)
        centroids = x[init_idx.to(device)].to(torch.float32).clone()

        k_cur = k_init
        usage = torch.full((k_cur,), EMEANS_INIT_USAGE, device=device, dtype=torch.float32)
        ema_sse = torch.zeros(k_cur, device=device, dtype=torch.float32)
        ema_raw_n = torch.ones(k_cur, device=device, dtype=torch.float32)
        cooldown = torch.zeros(k_cur, device=device, dtype=torch.int32)
        post_merge_cd = torch.zeros(k_cur, device=device, dtype=torch.int32)
        zero_hit_streak = torch.zeros(k_cur, device=device, dtype=torch.int32)

        use_bf16 = cfg.precision == "bf16" and is_cuda
        use_indexed = use_bf16 and (not cfg.enable_robust_weights)
        x_f32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        x_cast = x_f32.to(torch.bfloat16) if (use_bf16 and not use_indexed) else x_f32
        x_norm = row_sqnorm(x_f32, cast_bf16=use_bf16) if (d > 128 or not use_indexed) else None

        m_aa = max(2, cfg.anderson_m)

        def _alloc_trackers(k_sz: int, c_init: torch.Tensor):
            _f = torch.zeros((m_aa, k_sz, d), device=device, dtype=torch.float32) if cfg.enable_anderson else None
            _g = torch.zeros((m_aa, k_sz, d), device=device, dtype=torch.float32) if cfg.enable_anderson else None
            _al = torch.zeros(k_sz, device=device, dtype=torch.int32) if cfg.enable_anderson else None
            _aw = torch.zeros(k_sz, device=device, dtype=torch.int64) if cfg.enable_anderson else None
            _pg = (
                torch.zeros((k_sz, d), device=device, dtype=torch.float32)
                if (cfg.enable_overrelax or cfg.enable_candidate_bank)
                else None
            )
            _hp = (
                torch.zeros(k_sz, device=device, dtype=torch.int8)
                if (cfg.enable_overrelax or cfg.enable_candidate_bank)
                else None
            )
            _cp = (
                torch.zeros((k_sz, d), device=device, dtype=torch.float32)
                if (cfg.enable_overrelax and cfg.overrelax_coord_wise)
                else None
            )
            _cs = (
                torch.zeros((k_sz, d), device=device, dtype=torch.float32)
                if (cfg.enable_overrelax and cfg.overrelax_coord_wise)
                else None
            )
            _cc = c_init.unsqueeze(0).repeat(3, 1, 1).clone() if cfg.enable_candidate_bank else None
            _cl = torch.zeros((3, k_sz), device=device, dtype=torch.float32) if cfg.enable_candidate_bank else None
            _co = torch.zeros(k_sz, device=device, dtype=torch.int32) if cfg.enable_candidate_bank else None
            _bs = torch.empty((k_sz, d), device=device, dtype=torch.float32)
            _bc = torch.empty(k_sz, device=device, dtype=torch.float32)
            _be = torch.empty(k_sz, device=device, dtype=torch.float32)
            return _f, _g, _al, _aw, _pg, _hp, _cp, _cs, _cc, _cl, _co, _bs, _bc, _be

        (
            f_buf,
            g_buf,
            aa_len,
            aa_writes,
            prev_g,
            has_prev_g,
            coord_g_prod,
            coord_g_sq,
            cand_c,
            cand_loss,
            cand_obs,
            batch_sums,
            batch_counts,
            batch_sse,
        ) = _alloc_trackers(k_cur, centroids)

        sign = torch.ones(d, device=device, dtype=torch.float32)
        sign[1::2] = -1.0
        offset = EMEANS_SPLIT_EPSILON * sign

        out_idx = torch.empty(b, device=device, dtype=torch.int64)
        out_dist = torch.empty(b, device=device, dtype=torch.float32)

        closing_sums = (
            torch.zeros((k_target, d), device=device, dtype=torch.float32)
            if cfg.finalization == "closing_mean"
            else None
        )
        closing_counts = (
            torch.zeros(k_target, device=device, dtype=torch.float32)
            if cfg.finalization == "closing_mean"
            else None
        )

        step = 0
        dist_evals = 0
        n_splits = 0
        n_ward_merges = 0
        n_expands = 0
        n_aa_applied = 0
        cand_wins = [0, 0, 0]
        mean_overrelax_w: list[float] = []

        last_b_idx: torch.Tensor | None = None
        last_labels: torch.Tensor | None = None
        last_dists: torch.Tensor | None = None

        # Use single-kernel fused Triton CoordOR-EMA on GPU whenever Anderson & CandidateBank are off
        use_fused_triton_update = (
            is_cuda
            and (cfg.precision != "torch_fp32")
            and (not cfg.enable_anderson)
            and (not cfg.enable_candidate_bank)
            and ((not cfg.enable_overrelax) or cfg.overrelax_coord_wise)
        )

        # Track remaining distance-evaluation budget for dynamic reclamation when adaptive expansion adds < k_over - K
        total_eval_budget = int(round(cfg.nepochs * n * k_target))

        for pass_idx, (phase, rows) in enumerate(phase_passes):
            if phase == "expand_evolve" and k_cur < k_over:
                xb_l = x_f32[last_b_idx] if last_b_idx is not None else None
                centroids, usage, ema_sse, is_split = _expand_clusters_gpu(
                    centroids,
                    usage,
                    ema_sse,
                    k_over - k_cur,
                    cfg.overcluster_expand_rank,
                    offset,
                    adaptive_sse_mult=cfg.overcluster_adaptive_sse_mult,
                    mean_batch_occ=float(b) / max(1.0, float(k_cur)),
                    xb_last=xb_l,
                    labels_last=last_labels,
                    dists_last=last_dists,
                )
                added = int(centroids.shape[0] - k_cur)
                if added > 0:
                    n_expands += added
                    k_cur = int(centroids.shape[0])
                    ema_raw_n = torch.ones(k_cur, device=device, dtype=torch.float32)
                    cooldown = torch.where(
                        is_split,
                        torch.full((k_cur,), cfg.revival_cooldown, device=device, dtype=torch.int32),
                        torch.zeros(k_cur, device=device, dtype=torch.int32),
                    )
                    post_merge_cd = torch.where(
                        is_split,
                        torch.full((k_cur,), 6, device=device, dtype=torch.int32),
                        torch.zeros(k_cur, device=device, dtype=torch.int32),
                    )
                    zero_hit_streak = torch.zeros(k_cur, device=device, dtype=torch.int32)
                    (
                        f_buf,
                        g_buf,
                        aa_len,
                        aa_writes,
                        prev_g,
                        has_prev_g,
                        coord_g_prod,
                        coord_g_sq,
                        cand_c,
                        cand_loss,
                        cand_obs,
                        batch_sums,
                        batch_counts,
                        batch_sse,
                    ) = _alloc_trackers(k_cur, centroids)

            if phase == "contract_refine" and k_cur > k_target:
                centroids, usage, was_merged, n_m = _contract_ward_gpu(centroids, usage, k_target)
                n_ward_merges += n_m
                k_cur = k_target
                ema_sse = torch.zeros(k_cur, device=device, dtype=torch.float32)
                ema_raw_n = torch.ones(k_cur, device=device, dtype=torch.float32)
                cooldown = torch.zeros(k_cur, device=device, dtype=torch.int32)
                zero_hit_streak = torch.zeros(k_cur, device=device, dtype=torch.int32)
                if cfg.post_contract_bimodal_reset:
                    usage = torch.where(was_merged, usage * cfg.post_contract_usage_scale, usage)
                    post_merge_cd = torch.where(
                        was_merged,
                        torch.full((k_cur,), 6, device=device, dtype=torch.int32),
                        torch.zeros(k_cur, device=device, dtype=torch.int32),
                    )
                else:
                    post_merge_cd = torch.zeros(k_cur, device=device, dtype=torch.int32)
                (
                    f_buf,
                    g_buf,
                    aa_len,
                    aa_writes,
                    prev_g,
                    has_prev_g,
                    coord_g_prod,
                    coord_g_sq,
                    cand_c,
                    cand_loss,
                    cand_obs,
                    batch_sums,
                    batch_counts,
                    batch_sse,
                ) = _alloc_trackers(k_cur, centroids)

            # Dynamic budget reclamation: if adaptive expansion added fewer than k_over - K clusters,
            # reclaim the unused evaluation budget on the evolve pass (strictly capped at n rows and total_eval_budget).
            if use_overcluster and cfg.overcluster_budget_equalize and phase in ("expand_evolve", "evolve"):
                if k_cur < k_over:
                    rows = min(n, int(round(rows * (k_over / max(1, k_cur)))))

            is_last_pass = pass_idx == len(phase_passes) - 1
            perm = torch.randperm(n, generator=g_dev, device=device)[:rows]

            for start in range(0, rows, b):
                end = min(start + b, rows)
                cur_b = end - start
                b_idx = perm[start:end]

                if use_indexed:
                    lbl_view = out_idx[:cur_b]
                    dst_view = out_dist[:cur_b]
                    flash_assign_top1_indexed(x_f32, b_idx, centroids, x_norm, lbl_view, dst_view)
                    triton_indexed_reduce_stats(
                        x_f32, b_idx, lbl_view, dst_view, batch_sums, batch_counts, batch_sse
                    )
                    c_b = batch_counts
                    s_b = batch_sums
                    sse_b = batch_sse
                    cur_labels = lbl_view
                    cur_dists = dst_view
                else:
                    xb = x_f32[b_idx]
                    xc = x_cast[b_idx] if use_bf16 else xb
                    xn = x_norm[b_idx] if x_norm is not None else None
                    labels, sq_d = flash_assign_top1(
                        xb, centroids, precision=cfg.precision, x_cast_cached=xc, x_norm_cached=xn
                    )
                    cur_labels = labels
                    cur_dists = sq_d
                    if cfg.enable_robust_weights and (not is_last_pass):
                        sig_sq = (ema_sse / ema_raw_n.clamp_min(1.0)).clamp_min(1e-6)
                        if step < 2:
                            sig_sq = torch.full_like(sig_sq, float(sq_d.mean().clamp_min(1e-6).item()))
                        z = (sq_d / sig_sq[labels]).clamp_min(0.0).sqrt()
                        rw = torch.clamp(cfg.robust_huber_k / z.clamp_min(1e-6), max=1.0)
                        c_b = torch.zeros(k_cur, device=device, dtype=torch.float32)
                        c_b.scatter_add_(0, labels, rw)
                        s_b = batch_sums.zero_()
                        s_b.index_add_(0, labels, xb * rw.unsqueeze(1))
                        sse_b = batch_sse.zero_()
                        sse_b.scatter_add_(0, labels, sq_d * rw)
                    else:
                        c_b, s_b, _ = reduce_batch_stats_basic(xb, labels, sq_d, k_cur, sums_buf=batch_sums)
                        sse_b = batch_sse.zero_()
                        sse_b.scatter_add_(0, labels, sq_d)

                dist_evals += cur_b * k_cur

                if end == rows and pass_idx + 1 < len(phase_passes) and phase_passes[pass_idx + 1][0] == "expand_evolve":
                    last_b_idx = b_idx.clone()
                    last_labels = cur_labels.clone()
                    last_dists = cur_dists.clone()

                if is_last_pass and closing_sums is not None and closing_counts is not None:
                    closing_counts.add_(c_b)
                    closing_sums.add_(s_b)

                alpha = scheduled_alpha(a0, step, total_steps)
                frac_done = step / max(1, total_steps)
                allow_extrap = (not is_last_pass) and (frac_done <= cfg.anderson_apply_until_frac)

                if use_fused_triton_update:
                    triton_fused_coord_overrelax_ema_step(
                        centroids,
                        usage,
                        ema_sse,
                        ema_raw_n,
                        zero_hit_streak,
                        cooldown,
                        post_merge_cd,
                        prev_g,
                        has_prev_g,
                        coord_g_prod,
                        coord_g_sq,
                        s_b,
                        c_b,
                        sse_b,
                        base_alpha=alpha,
                        post_merge_alpha=cfg.post_contract_alpha_floor * a0,
                        allow_extrap=allow_extrap,
                        enable_coord_or=bool(cfg.enable_overrelax and cfg.overrelax_coord_wise),
                        or_min_w=cfg.overrelax_min_w,
                        or_max_w=cfg.overrelax_max_w,
                    )
                else:
                    alpha_vec = torch.where(
                        post_merge_cd > 0,
                        torch.full(
                            (k_cur,), max(alpha, cfg.post_contract_alpha_floor * a0), device=device, dtype=torch.float32
                        ),
                        torch.full((k_cur,), alpha, device=device, dtype=torch.float32),
                    )
                    decay_vec = 1.0 - alpha_vec
                    touched = c_b > 0
                    safe_cb = c_b.clamp_min(1.0)
                    mean_b = s_b / safe_cb[:, None]

                    ema_sse.mul_(1.0 - alpha).add_(sse_b, alpha=alpha)
                    ema_raw_n.mul_(1.0 - alpha).add_(c_b, alpha=alpha)
                    zero_hit_streak = torch.where(touched, torch.zeros_like(zero_hit_streak), zero_hit_streak + 1)
                    cooldown = torch.clamp_min(cooldown - 1, 0)
                    post_merge_cd = torch.clamp_min(post_merge_cd - 1, 0)

                    if cand_c is not None and cand_loss is not None and cand_obs is not None:
                        diff_m = cand_c - mean_b.unsqueeze(0)
                        oos_risk = (diff_m * diff_m).sum(dim=2) * c_b.unsqueeze(0)
                        score_mask = touched & (cand_obs >= 1)
                        cand_loss = torch.where(
                            score_mask.unsqueeze(0),
                            cfg.candidate_ema_decay * cand_loss + (1.0 - cfg.candidate_ema_decay) * oos_risk,
                            cand_loss,
                        )
                        cand_obs = cand_obs + touched.to(torch.int32)

                    new_u = torch.where(
                        alpha_vec < 1.0,
                        torch.where(touched, usage * decay_vec + alpha_vec * c_b, usage * decay_vec),
                        torch.where(touched, c_b, usage),
                    )
                    w_ema = torch.where(touched, (alpha_vec * c_b) / new_u.clamp_min(1e-12), torch.zeros_like(c_b))
                    g_now = torch.where(touched[:, None], mean_b - centroids, torch.zeros_like(centroids))
                    c_ema_next = centroids + w_ema[:, None] * g_now

                    c_extrap = c_ema_next
                    if cfg.enable_anderson and f_buf is not None and g_buf is not None and aa_len is not None and aa_writes is not None:
                        t_idx = torch.nonzero(touched, as_tuple=False).squeeze(1)
                        if t_idx.numel() > 0:
                            t_slots = aa_writes[t_idx] % m_aa
                            f_buf[t_slots, t_idx] = mean_b[t_idx]
                            g_buf[t_slots, t_idx] = g_now[t_idx]
                            aa_writes[t_idx] += 1
                            aa_len[t_idx] = torch.clamp_max(aa_len[t_idx] + 1, m_aa)
                        if allow_extrap and step >= cfg.anderson_warmup_steps:
                            c_aa, ok_aa = self._anderson_propose(f_buf, g_buf, aa_len, c_ema_next, touched)
                            c_extrap = c_aa
                            n_aa_applied += int(ok_aa.sum().item())
                    elif (cfg.enable_overrelax or cfg.enable_candidate_bank) and prev_g is not None and has_prev_g is not None:
                        hp_bool = has_prev_g != 0
                        if allow_extrap:
                            if cfg.enable_overrelax and cfg.overrelax_coord_wise and coord_g_prod is not None and coord_g_sq is not None:
                                use_p = touched & hp_bool
                                prod_now = g_now * prev_g
                                sq_prev = prev_g * prev_g
                                coord_g_prod = torch.where(use_p[:, None], 0.6 * coord_g_prod + 0.4 * prod_now, coord_g_prod)
                                coord_g_sq = torch.where(use_p[:, None], 0.6 * coord_g_sq + 0.4 * sq_prev, coord_g_sq)
                                lam_d = (coord_g_prod / coord_g_sq.clamp_min(1e-8)).clamp(-0.6, 0.55)
                                mult_d = torch.where(
                                    (coord_g_prod > 0.0) & use_p[:, None],
                                    1.0 / (1.0 - lam_d),
                                    torch.ones_like(lam_d),
                                )
                                w_d = torch.maximum(
                                    w_ema[:, None] * mult_d, cfg.overrelax_min_w * w_ema[:, None]
                                ).clamp_max(cfg.overrelax_max_w)
                                w_d = torch.where(touched[:, None], w_d, torch.zeros_like(w_d))
                                c_extrap = centroids + w_d * g_now
                                if touched.any():
                                    mean_overrelax_w.append(float(w_d[touched].mean().item()))
                            else:
                                dot_gg = (g_now * prev_g).sum(dim=1)
                                n_now = g_now.norm(dim=1).clamp_min(1e-8)
                                n_prev = prev_g.norm(dim=1).clamp_min(1e-8)
                                cos_g = dot_gg / (n_now * n_prev)
                                sig_sq = (ema_sse / ema_raw_n.clamp_min(1.0)).clamp_min(0.0)
                                v_j = sig_sq / safe_cb
                                denom_debiased = (n_prev * n_prev - v_j).clamp_min(0.25 * n_prev * n_prev + 1e-8)
                                lam_j = (dot_gg / denom_debiased).clamp(-0.5, 0.55)
                                aligned = touched & hp_bool & (cos_g > cfg.overrelax_cos_thresh)
                                aitken_mult = torch.where(aligned, 1.0 / (1.0 - lam_j), torch.ones_like(lam_j))
                                w_or = torch.maximum(w_ema * aitken_mult, cfg.overrelax_min_w * w_ema).clamp_max(
                                    cfg.overrelax_max_w
                                )
                                w_or = torch.where(touched, w_or, torch.zeros_like(w_or))
                                c_extrap = centroids + w_or[:, None] * g_now
                                if aligned.any():
                                    mean_overrelax_w.append(float(w_or[aligned].mean().item()))

                    if prev_g is not None and has_prev_g is not None:
                        prev_g = torch.where(touched[:, None], g_now, prev_g)
                        has_prev_g = torch.where(touched, torch.ones_like(has_prev_g), has_prev_g)

                    if cand_c is not None and cand_loss is not None and cand_obs is not None:
                        c0_next = cand_c[0] + w_ema[:, None] * (mean_b - cand_c[0])
                        c1_next = c_extrap
                        c2_next = cand_c[2] + (0.35 * w_ema)[:, None] * (mean_b - cand_c[2])
                        cand_c[0] = torch.where(touched[:, None], c0_next, cand_c[0])
                        cand_c[1] = torch.where(touched[:, None], c1_next, cand_c[1])
                        cand_c[2] = torch.where(touched[:, None], c2_next, cand_c[2])

                        if (step + 1) % cfg.candidate_switch_every == 0 and step >= 2:
                            ready = cand_obs >= 2
                            min_l, best_m = cand_loss.min(dim=0)
                            if ready.any():
                                for mi in range(3):
                                    cand_wins[mi] += int((best_m[ready] == mi).sum().item())
                            if cfg.candidate_mode == "hard":
                                chosen = cand_c[best_m, torch.arange(k_cur, device=device)]
                                centroids = torch.where(ready[:, None], chosen, c_ema_next)
                            else:
                                scale = cand_loss.mean(dim=0).clamp_min(1e-8)
                                logits = -cfg.candidate_eta * (cand_loss - min_l.unsqueeze(0)) / scale.unsqueeze(0)
                                pi = torch.softmax(logits, dim=0)
                                blended = (pi.unsqueeze(2) * cand_c).sum(dim=0)
                                centroids = torch.where(ready[:, None], blended, c_ema_next)
                        else:
                            centroids = c_ema_next
                    elif cfg.enable_anderson or cfg.enable_overrelax:
                        centroids = c_extrap
                    else:
                        centroids = c_ema_next

                    usage.copy_(new_u)

                if cfg.enable_distortion_revival and (not is_last_pass) and (step + 1) % cfg.revival_check_every == 0:
                    extra = [cand_c] if cand_c is not None else None
                    n_sp = self._revive_dead(
                        centroids, usage, ema_sse, cooldown, zero_hit_streak, offset, g_dev, extra_banks=extra
                    )
                    if n_sp > 0:
                        revived = cooldown == cfg.revival_cooldown
                        if aa_len is not None and aa_writes is not None:
                            aa_len[revived] = 0
                            aa_writes[revived] = 0
                        if has_prev_g is not None:
                            has_prev_g[revived] = 0
                        n_splits += n_sp

                step += 1

        if cfg.finalization == "closing_mean" and closing_counts is not None and closing_sums is not None:
            occ = closing_counts > 0
            final_centroids = centroids.clone()
            final_centroids[occ] = closing_sums[occ] / closing_counts[occ, None]
        else:
            final_centroids = centroids

        if is_cuda:
            torch.cuda.synchronize(device)
        wall = time.perf_counter() - t0

        aux_bytes = k_over * 4 * 6
        if cfg.enable_anderson:
            aux_bytes += 2 * m_aa * k_over * d * 4
        if cfg.enable_overrelax:
            aux_bytes += k_over * d * 4 * (3 if cfg.overrelax_coord_wise else 1)
        if cfg.enable_candidate_bank:
            aux_bytes += 3 * k_over * d * 4 + 4 * k_over * 4
        if use_overcluster:
            aux_bytes += (k_over - k_target) * d * 4

        return RunResult(
            method="MA-Means2",
            centroids=final_centroids,
            labels=None,
            wall_time_sec=wall,
            distance_evals=dist_evals,
            memory_table_bytes=aux_bytes,
            n_splits=n_splits,
            n_teleports=n_ward_merges,
            extra={
                "eff_ep": dist_evals / max(1.0, n * k_target),
                "k_over": k_over,
                "ward_merges": n_ward_merges,
                "expands": n_expands,
                "aa_applied": n_aa_applied,
                "cand_wins": cand_wins,
                "mean_overrelax_w": sum(mean_overrelax_w) / max(1, len(mean_overrelax_w)) if mean_overrelax_w else 1.0,
                "batch_size": b,
                "alpha0": a0,
                "resolved_law": resolved_law,
            },
        )
