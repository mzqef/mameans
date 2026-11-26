from __future__ import annotations

import math
import time
from typing import Literal

import torch

from ..config import (
    EMEANS_CHECK_UNUSED_EVERY,
    EMEANS_INIT_USAGE,
    EMEANS_NO_REVIVAL_MAX_D,
    EMEANS_SPLIT_EPSILON,
    EMEANS_UNUSED_THRESHOLD,
    RunResult,
    resolve_emeans_recipe,
    scheduled_alpha,
)
from ..kernels import flash_assign_top1, reduce_batch_stats_basic


def _epoch_rows(n: int, nepochs: float) -> list[int]:
    whole = math.floor(nepochs)
    rem = int(round((nepochs - whole) * n))
    if whole == 0:
        return [rem]
    return [n] * (whole - 1) + ([rem] if rem else []) + [n]


def _separate_collapsed_splits(donor: torch.Tensor, child: torch.Tensor) -> None:
    collapsed = (donor == child).all(dim=1)
    if collapsed.any():
        val = child[:, 0]
        inf_t = torch.full_like(val, float("inf"))
        ninf_t = torch.full_like(val, float("-inf"))
        nb = torch.nextafter(val, inf_t)
        nb = torch.where(torch.isfinite(nb), nb, torch.nextafter(val, ninf_t))
        child[:, 0] = torch.where(collapsed, nb, val)


@torch.no_grad()
def fit_meta_emeans(
    x: torch.Tensor,
    k: int,
    nepochs: float = 3.0,
    batch_law: Literal["auto", "throughput", "quality"] = "auto",
    batch_size: int | None = None,
    alpha0: float | None = None,
    precision: Literal["torch_fp32", "bf16", "fp32"] = "bf16",
    finalization: Literal["closing_mean", "slow_ema", "none"] = "closing_mean",
    slow_ema_mult: float = 0.25,
    unused_threshold: float | None = None,
    seed: int = 42,
) -> RunResult:
    """Faithful implementation of Meta FAIR e-means (Bessa et al., 2026, arXiv:2611.09501 & faiss/contrib/e_means)."""
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()

    n, d = x.shape
    b, a0, resolved_law = resolve_emeans_recipe(n, k, d, nepochs, batch_law, batch_size, alpha0)
    tau = (0.0 if d <= EMEANS_NO_REVIVAL_MAX_D else EMEANS_UNUSED_THRESHOLD) if unused_threshold is None else float(unused_threshold)

    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)
    g_dev = torch.Generator(device=x.device if x.is_cuda else "cpu")
    g_dev.manual_seed(seed)

    init_idx = torch.randperm(n, generator=g_cpu)[:k].to(x.device)
    centroids = x[init_idx].to(torch.float32).clone()
    usage = torch.full((k,), EMEANS_INIT_USAGE, device=x.device, dtype=torch.float32)

    # Optional slow-EMA shadow state (Appendix I)
    use_slow = finalization == "slow_ema"
    if use_slow:
        slow_alpha = max(1e-5, min(1.0, 0.1 * a0 * slow_ema_mult))
        slow_c = centroids.clone()
        slow_u = usage.clone()

    use_bf16 = precision == "bf16" and x.is_cuda
    x_cast = x.to(torch.bfloat16) if use_bf16 else x.to(torch.float32)
    xf_norm = x_cast.to(torch.float32)
    x_norm = (xf_norm * xf_norm).sum(dim=1)

    pass_rows = _epoch_rows(n, nepochs)
    total_steps = sum((r + b - 1) // b for r in pass_rows)

    sign = torch.ones(d, device=x.device, dtype=torch.float32)
    sign[1::2] = -1.0
    offset = EMEANS_SPLIT_EPSILON * sign

    batch_sums = torch.empty((k, d), device=x.device, dtype=torch.float32)
    closing_sums = torch.zeros((k, d), device=x.device, dtype=torch.float32) if finalization == "closing_mean" else None
    closing_counts = torch.zeros(k, device=x.device, dtype=torch.float32) if finalization == "closing_mean" else None
    last_labels = torch.full((n,), -1, device=x.device, dtype=torch.int64)

    step = 0
    dist_evals = 0
    n_splits = 0

    for ep_idx, rows in enumerate(pass_rows):
        is_last_pass = ep_idx == len(pass_rows) - 1
        perm = torch.randperm(n, generator=g_dev, device=x.device)[:rows]

        for start in range(0, rows, b):
            end = min(start + b, rows)
            b_idx = perm[start:end]
            xb = x[b_idx]
            xc = x_cast[b_idx]
            xn = x_norm[b_idx]

            labels, sq_d = flash_assign_top1(xb, centroids, precision=precision, x_cast_cached=xc, x_norm_cached=xn)
            dist_evals += (end - start) * k
            c_b, s_b, _ = reduce_batch_stats_basic(xb, labels, sq_d, k, sums_buf=batch_sums)

            if is_last_pass:
                last_labels[b_idx] = labels
                if closing_sums is not None and closing_counts is not None:
                    closing_counts += c_b
                    closing_sums += s_b

            alpha = scheduled_alpha(a0, step, total_steps)
            decay = 1.0 - alpha

            touched = c_b > 0
            safe_cb = c_b.clamp_min(1.0)
            mean_b = s_b / safe_cb[:, None]
            if alpha < 1.0:
                decayed_u = usage * decay
                new_u = torch.where(touched, decayed_u + alpha * c_b, decayed_u)
            else:
                new_u = torch.where(touched, c_b, usage)
            w = torch.where(touched, (alpha * c_b) / new_u.clamp_min(1e-12), torch.zeros_like(c_b))
            centroids.add_((mean_b - centroids) * w[:, None])
            usage.copy_(new_u)

            if use_slow:
                decayed_su = slow_u * (1.0 - slow_alpha)
                new_su = torch.where(touched, decayed_su + slow_alpha * c_b, decayed_su)
                sw = torch.where(touched, (slow_alpha * c_b) / new_su.clamp_min(1e-12), torch.zeros_like(c_b))
                slow_c.add_((mean_b - slow_c) * sw[:, None])
                slow_u.copy_(new_su)

            # Proportional donor-split dead-cluster revival every 5 steps (Gumbel-Max sampling without replacement)
            if tau > 0.0 and (step + 1) % EMEANS_CHECK_UNUSED_EVERY == 0:
                thresh = tau * float(usage.mean().item())
                unused = usage < thresh
                donors_mask = (~unused) & (usage > 0.0)
                nsplit = min(int(unused.sum().item()), int(donors_mask.sum().item()))
                if nsplit > 0:
                    u_rand = torch.rand(k, generator=g_dev, device=x.device, dtype=torch.float32).clamp_min(1e-30)
                    keys = torch.full((k,), float("-inf"), device=x.device, dtype=torch.float32)
                    keys[donors_mask] = torch.log(usage[donors_mask]) - torch.log(-torch.log(u_rand[donors_mask]))
                    _, top_src = torch.topk(keys, k=nsplit, largest=True)
                    target = torch.nonzero(unused, as_tuple=False).squeeze(1)[:nsplit]

                    c_src = centroids[top_src]
                    donor_c = c_src * (1.0 - offset)
                    child_c = c_src * (1.0 + offset)
                    _separate_collapsed_splits(donor_c, child_c)
                    half_u = usage[top_src] * 0.5

                    centroids[top_src] = donor_c
                    centroids[target] = child_c
                    usage[top_src] = half_u
                    usage[target] = half_u

                    if use_slow:
                        s_src = slow_c[top_src]
                        sd_c = s_src * (1.0 - offset)
                        sc_c = s_src * (1.0 + offset)
                        _separate_collapsed_splits(sd_c, sc_c)
                        sh_u = slow_u[top_src] * 0.5
                        slow_c[top_src] = sd_c
                        slow_c[target] = sc_c
                        slow_u[top_src] = sh_u
                        slow_u[target] = sh_u

                    n_splits += nsplit

            step += 1

    if finalization == "closing_mean" and closing_counts is not None and closing_sums is not None:
        occ = closing_counts > 0
        final_centroids = centroids.clone()
        final_centroids[occ] = closing_sums[occ] / closing_counts[occ, None]
    elif finalization == "slow_ema" and use_slow:
        final_centroids = slow_c
    else:
        final_centroids = centroids

    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0
    return RunResult(
        method=f"Meta-EMeans({nepochs:g}ep,{resolved_law})",
        centroids=final_centroids,
        labels=last_labels,
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=k * 4 * (2 if use_slow else 1),  # only N_j scalar vector
        n_splits=n_splits,
        extra={"batch_size": b, "alpha0": a0, "total_steps": total_steps},
    )


@torch.no_grad()
def fit_meta_emeans_out_of_core(
    x_host: torch.Tensor,
    k: int,
    nepochs: float = 10.0,
    batch_law: Literal["auto", "throughput", "quality"] = "auto",
    batch_size: int | None = None,
    alpha0: float | None = None,
    precision: Literal["torch_fp32", "bf16", "fp32"] = "bf16",
    seed: int = 42,
    device: str = "cuda",
) -> RunResult:
    """Apples-to-apples Out-of-Core Streaming Meta e-means (Host RAM -> Pinned H2D -> GPU)."""
    assert x_host.device.type == "cpu"
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    x_cpu = x_host if (x_host.dtype == torch.float32 and x_host.is_contiguous()) else x_host.to(torch.float32).contiguous()
    n, d = x_cpu.shape
    b, a0, resolved_law = resolve_emeans_recipe(n, k, d, nepochs, batch_law, batch_size, alpha0)
    tau = 0.0 if d <= EMEANS_NO_REVIVAL_MAX_D else EMEANS_UNUSED_THRESHOLD

    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)
    g_dev = torch.Generator(device=dev)
    g_dev.manual_seed(seed)

    init_idx = torch.randperm(n, generator=g_cpu)[:k]
    centroids = x_cpu[init_idx].to(dev).clone()
    usage = torch.full((k,), EMEANS_INIT_USAGE, device=dev, dtype=torch.float32)

    pass_rows = _epoch_rows(n, nepochs)
    total_steps = sum((r + b - 1) // b for r in pass_rows)

    sign = torch.ones(d, device=dev, dtype=torch.float32)
    sign[1::2] = -1.0
    offset = EMEANS_SPLIT_EPSILON * sign

    pinned_xb = torch.empty((b, d), dtype=torch.float32, pin_memory=is_cuda)
    batch_sums = torch.empty((k, d), device=dev, dtype=torch.float32)
    closing_sums = torch.zeros((k, d), device=dev, dtype=torch.float32)
    closing_counts = torch.zeros(k, device=dev, dtype=torch.float32)

    step = 0
    dist_evals = 0
    n_splits = 0
    pcie_bytes = 0

    for ep_idx, rows in enumerate(pass_rows):
        is_last_pass = ep_idx == len(pass_rows) - 1
        perm = torch.randperm(n, generator=g_cpu)[:rows]
        for start in range(0, rows, b):
            end = min(start + b, rows)
            m_rows = end - start
            b_idx = perm[start:end]
            torch.index_select(x_cpu, 0, b_idx, out=pinned_xb[:m_rows])
            xb = pinned_xb[:m_rows].to(dev, non_blocking=is_cuda)
            pcie_bytes += m_rows * d * 4

            labels, sq_d = flash_assign_top1(xb, centroids, precision=precision)
            dist_evals += m_rows * k
            c_b, s_b, _ = reduce_batch_stats_basic(xb, labels, sq_d, k, sums_buf=batch_sums)

            if is_last_pass:
                closing_counts += c_b
                closing_sums += s_b

            alpha = scheduled_alpha(a0, step, total_steps)
            touched = c_b > 0
            decayed_u = usage * (1.0 - alpha)
            new_u = torch.where(touched, decayed_u + alpha * c_b, decayed_u)
            w = torch.where(touched, (alpha * c_b) / new_u.clamp_min(1e-12), torch.zeros_like(c_b))
            mean_b = s_b / c_b.clamp_min(1.0)[:, None]
            centroids.add_((mean_b - centroids) * w[:, None])
            usage.copy_(new_u)

            if tau > 0.0 and (step + 1) % EMEANS_CHECK_UNUSED_EVERY == 0:
                unused = usage < tau
                n_unused = int(unused.sum().item())
                if n_unused > 0:
                    weights = torch.where(unused, torch.zeros_like(usage), usage)
                    n_avail = int((weights > 0).sum().item())
                    nsplit = min(n_unused, n_avail)
                    if nsplit > 0:
                        u_rand = torch.rand(k, generator=g_dev, device=dev, dtype=torch.float32).clamp_min(1e-30)
                        gumbel = -torch.log(-torch.log(u_rand))
                        keys = torch.where(weights > 0, torch.log(weights.clamp_min(1e-30)) + gumbel, torch.full_like(weights, -1e30))
                        _, top_src = torch.topk(keys, k=nsplit, largest=True)
                        target = torch.nonzero(unused, as_tuple=False).squeeze(1)[:nsplit]
                        c_src = centroids[top_src]
                        donor_c = c_src * (1.0 - offset)
                        child_c = c_src * (1.0 + offset)
                        _separate_collapsed_splits(donor_c, child_c)
                        half_u = usage[top_src] * 0.5
                        centroids[top_src] = donor_c
                        centroids[target] = child_c
                        usage[top_src] = half_u
                        usage[target] = half_u
                        n_splits += nsplit
            step += 1

    occ = closing_counts > 0
    final_centroids = centroids.clone()
    final_centroids[occ] = closing_sums[occ] / closing_counts[occ, None]
    if is_cuda:
        torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    return RunResult(
        method=f"Meta-EMeans-OutOfCore({nepochs:g}ep)",
        centroids=final_centroids,
        labels=None,
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=k * 4,
        n_splits=n_splits,
        extra={"batch_size": b, "alpha0": a0, "total_steps": total_steps, "pcie_bytes_actual": pcie_bytes, "pcie_bytes_naive": pcie_bytes},
    )
