from __future__ import annotations

import time

import torch

from ..config import RunResult
from .lloyd import greedy_kmeans_plusplus_init

# ---------------------------------------------------------------------------
# Exact geometric-pruning k-means baselines: Elkan (2003), Hamerly (2010) and
# Ball k-means (Xia et al., IEEE TPAMI 2020).
#
# All three return the same Lloyd fixed point as full assignment while counting
# only the point-centroid distances that the bounds actually require.  Empty
# clusters keep their previous centroid (no revival) so that the pruning
# invariants stay exact; compare against fit_lloyd(revive_empty=False).
# ---------------------------------------------------------------------------


@torch.no_grad()
def _sqdist(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    xn = (x * x).sum(dim=1)
    cn = (c * c).sum(dim=1)
    return torch.clamp_min(xn[:, None] + cn[None, :] - 2.0 * (x @ c.T), 0.0)


@torch.no_grad()
def _top2(
    x: torch.Tensor, c: torch.Tensor, chunk: int = 32_768
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    i1 = torch.empty(n, device=x.device, dtype=torch.int64)
    d1 = torch.empty(n, device=x.device, dtype=torch.float32)
    i2 = torch.empty(n, device=x.device, dtype=torch.int64)
    d2 = torch.empty(n, device=x.device, dtype=torch.float32)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        scores = _sqdist(x[r0:r1], c)
        s1, j1 = scores.min(dim=1)
        scores.scatter_(1, j1.unsqueeze(1), float("inf"))
        s2, j2 = scores.min(dim=1)
        i1[r0:r1] = j1
        d1[r0:r1] = s1
        i2[r0:r1] = j2
        d2[r0:r1] = s2
    return i1, d1, i2, d2


@torch.no_grad()
def _update_centroids(
    x: torch.Tensor, assign: torch.Tensor, centroids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    k, d = centroids.shape
    counts = torch.bincount(assign, minlength=k).to(torch.float32)
    sums = torch.zeros((k, d), device=x.device, dtype=torch.float32)
    sums.index_add_(0, assign, x)
    new = centroids.clone()
    occupied = counts > 0
    new[occupied] = sums[occupied] / counts[occupied, None]
    return new, counts


@torch.no_grad()
def _init_centroids(x: torch.Tensor, k: int, seed: int, init: str) -> tuple[torch.Tensor, int]:
    if init == "kmeans++":
        cents, evals = greedy_kmeans_plusplus_init(x, k, seed=seed)
        return cents, int(evals)
    if init != "random":
        raise ValueError(f"unknown init {init!r}")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(x.shape[0], generator=g)[:k].to(x.device)
    return x[perm].to(torch.float32).clone(), 0


@torch.no_grad()
def _distance_to_assigned(
    x: torch.Tensor, centroids: torch.Tensor, assign: torch.Tensor, chunk: int
) -> torch.Tensor:
    """||x_i - c_{assign_i}|| computed in chunks (avoids materialising an (n, d) copy)."""
    n = x.shape[0]
    out = torch.empty(n, device=x.device, dtype=torch.float32)
    for s0 in range(0, n, chunk):
        s1 = min(s0 + chunk, n)
        own = centroids[assign[s0:s1]]
        out[s0:s1] = torch.sqrt(torch.clamp_min(((x[s0:s1] - own) ** 2).sum(dim=1), 0.0))
    return out


@torch.no_grad()
def _max_delta_excluding_own(
    delta: torch.Tensor, assign: torch.Tensor, k: int
) -> torch.Tensor:
    """Per-point max_j delta_j over j != assign(x)."""
    if k <= 1:
        return torch.zeros_like(assign, dtype=torch.float32)
    dmax, imax = delta.max(dim=0)
    masked = delta.clone()
    masked[imax] = float("-inf")
    d2max = masked.max()
    return torch.where(assign == imax, d2max.expand_as(assign), dmax.expand_as(assign)).to(torch.float32)


@torch.no_grad()
def fit_geometric_kmeans(
    x: torch.Tensor,
    k: int,
    nepochs: int = 25,
    variant: str = "hamerly",
    seed: int = 42,
    init: str = "kmeans++",
    init_centroids: torch.Tensor | None = None,
    max_bound_elements: int = 1 << 31,
    chunk: int = 16_384,
) -> RunResult:
    """Exact full-batch k-means with Elkan / Hamerly / Ball geometric pruning.

    ``nepochs`` counts full assignment passes (init pass + ``nepochs - 1``
    refinement passes), matching ``fit_lloyd``'s budget.  Elkan's ``O(n k)``
    lower-bound matrix is only allocated when it fits in ``max_bound_elements``
    float32 entries; otherwise a ``MemoryError`` is raised so the caller can
    record the configuration as skipped.
    """
    if variant not in {"elkan", "hamerly", "ball"}:
        raise ValueError(f"unknown variant {variant!r}")
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    t0 = time.perf_counter()

    x = x.to(torch.float32, copy=False)
    n, d = x.shape
    if init_centroids is not None:
        centroids = init_centroids.to(device=x.device, dtype=torch.float32).clone()
        if centroids.shape != (k, d):
            raise ValueError(f"init_centroids must be ({k}, {d}), got {tuple(centroids.shape)}")
        dist_evals = 0
    else:
        centroids, dist_evals = _init_centroids(x, k, seed, init)
    extra: dict = {}
    total_active = 0
    rows = torch.arange(n, device=x.device)

    if variant == "elkan":
        if n * k > max_bound_elements:
            raise MemoryError(
                f"Elkan needs an (n={n}, k={k}) float32 l-matrix "
                f"({n * k * 4 / 1e9:.1f} GB) above the {max_bound_elements * 4 / 1e9:.1f} GB budget"
            )
        lmat = torch.empty((n, k), device=x.device, dtype=torch.float32)
        i1 = torch.empty(n, device=x.device, dtype=torch.int64)
        d1 = torch.empty(n, device=x.device, dtype=torch.float32)
        for r0 in range(0, n, chunk):
            r1 = min(r0 + chunk, n)
            sq = _sqdist(x[r0:r1], centroids)
            s1, j1 = sq.min(dim=1)
            i1[r0:r1] = j1
            d1[r0:r1] = s1
            lmat[r0:r1] = sq.sqrt_()
        dist_evals += n * k
        assign = i1
        u = d1.sqrt()
        lmat[rows, assign] = float("inf")

        for it in range(max(0, nepochs)):
            new_c, _counts = _update_centroids(x, assign, centroids)
            delta = (new_c - centroids).norm(dim=1)
            centroids = new_c
            if it == nepochs - 1:
                break
            u = u + delta[assign]
            lmat -= _max_delta_excluding_own(delta, assign, k)[:, None]
            lmat.clamp_min_(0.0)
            lmat[rows, assign] = float("inf")
            # fp32 bound arithmetic: keep a tiny slack so rounding never prunes a true move.
            active = u > lmat.min(dim=1).values * (1.0 - 1e-6)
            n_active = int(active.sum())
            total_active += n_active
            if n_active == 0:
                continue
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            for a0 in range(0, n_active, chunk):
                a1 = min(a0 + chunk, n_active)
                ids = act_idx[a0:a1]
                sq = _sqdist(x[ids], centroids)
                dist_evals += ids.numel() * k
                s1, j1 = sq.min(dim=1)
                u[ids] = s1.sqrt()
                assign[ids] = j1
                lmat[ids] = sq.sqrt_()
                lmat[ids, j1] = float("inf")
        counts = torch.bincount(assign, minlength=k).to(torch.float32)
        extra = {"bound_matrix_gb": round(n * k * 4 / 1e9, 2)}

    elif variant == "hamerly":
        i1, d1s, _i2, d2s = _top2(x, centroids, chunk=chunk)
        dist_evals += n * k
        assign = i1
        u = d1s.sqrt()
        l = d2s.sqrt()

        for it in range(max(0, nepochs)):
            new_c, _counts = _update_centroids(x, assign, centroids)
            delta = (new_c - centroids).norm(dim=1)
            centroids = new_c
            if it == nepochs - 1:
                break
            u = u + delta[assign]
            l = torch.clamp_min(l - _max_delta_excluding_own(delta, assign, k), 0.0)

            # Hamerly cheap test: u < l/2 proves the current assignment is stable.
            active = u >= 0.5 * l * (1.0 - 1e-6)
            cand_idx = active.nonzero(as_tuple=False).squeeze(1)
            total_active += int(cand_idx.numel())
            if cand_idx.numel() == 0:
                continue
            d_own = torch.empty(cand_idx.numel(), device=x.device, dtype=torch.float32)
            for c0 in range(0, int(cand_idx.numel()), chunk):
                ids = cand_idx[c0:c0 + chunk]
                own = centroids[assign[ids]]
                d_own[c0:c0 + ids.numel()] = torch.sqrt(
                    torch.clamp_min(((x[ids] - own) ** 2).sum(dim=1), 0.0)
                )
            dist_evals += int(cand_idx.numel())
            u[cand_idx] = d_own
            need = cand_idx[d_own >= 0.5 * l[cand_idx] * (1.0 - 1e-6)]
            for n0 in range(0, int(need.numel()), chunk):
                ids = need[n0:n0 + chunk]
                if ids.numel() == 0:
                    continue
                sq = _sqdist(x[ids], centroids)
                dist_evals += int(ids.numel()) * k
                s1, j1 = sq.min(dim=1)
                sq.scatter_(1, j1.unsqueeze(1), float("inf"))
                s2, _ = sq.min(dim=1)
                u[ids] = s1.sqrt()
                l[ids] = s2.sqrt()
                assign[ids] = j1
        counts = torch.bincount(assign, minlength=k).to(torch.float32)

    else:  # ball
        i1, d1s, _i2, _d2s = _top2(x, centroids, chunk=chunk)
        dist_evals += n * k
        assign = i1
        centroids, counts = _update_centroids(x, assign, centroids)
        n_neighbor_pairs = 0
        total_stable = 0
        eye = torch.eye(k, device=x.device, dtype=torch.bool)

        for _ in range(max(0, nepochs - 1)):
            d_own = _distance_to_assigned(x, centroids, assign, chunk)
            dist_evals += n
            centers_dist = _sqdist(centroids, centroids).sqrt_()
            radii = torch.zeros(k, device=x.device, dtype=torch.float32)
            radii.scatter_reduce_(0, assign, d_own, reduce="amax", include_self=True)
            neighbor = radii[:, None] > 0.5 * centers_dist
            neighbor.fill_diagonal_(False)
            n_neighbor_pairs += int(neighbor.sum())
            inf = torch.full_like(centers_dist, float("inf"))
            d_min_nb = torch.where(neighbor, centers_dist, inf).min(dim=1).values
            stable_r = 0.5 * d_min_nb
            stable = d_own <= stable_r[assign]
            total_stable += int(stable.sum())

            snapshot = assign.clone()
            order = torch.argsort(snapshot)
            cluster_sizes = torch.bincount(snapshot, minlength=k)
            starts = torch.cumsum(cluster_sizes, dim=0) - cluster_sizes
            stable_sorted = stable[order]
            for j in range(k):
                s0 = int(starts[j])
                s1 = s0 + int(cluster_sizes[j])
                if s1 == s0:
                    continue
                members = order[s0:s1]
                ids = members[~stable_sorted[s0:s1]]
                if ids.numel() == 0:
                    continue
                cand = torch.nonzero(neighbor[j] | eye[j], as_tuple=False).squeeze(1)
                sq = _sqdist(x[ids], centroids[cand])
                dist_evals += int(ids.numel()) * int(cand.numel())
                best = sq.argmin(dim=1)
                assign[ids] = cand[best]
            centroids, counts = _update_centroids(x, assign, centroids)
        extra = {"neighbor_pairs": n_neighbor_pairs, "stable_points": total_stable}

    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    wall = time.perf_counter() - t0
    method = {"elkan": "Elkan k-means", "hamerly": "Hamerly k-means", "ball": "Ball k-means"}[variant]
    return RunResult(
        method=f"{method}({nepochs}ep)",
        centroids=centroids,
        labels=assign,
        wall_time_sec=wall,
        distance_evals=dist_evals,
        memory_table_bytes=int(counts.numel() * 4 + (n * k * 4 if variant == "elkan" else 2 * n * 4)),
        extra=extra,
    )
