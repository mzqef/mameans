from __future__ import annotations

from typing import Iterable, Sequence


def pareto_frontier(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Lower-left Pareto envelope of (cost, error) points.

    Sorts by cost, then keeps a point only when it strictly improves the best
    error seen so far.  The result is monotone: cost increasing, error
    non-increasing.
    """
    ordered = sorted((float(a), float(b)) for a, b in points)
    out: list[tuple[float, float]] = []
    best = float("inf")
    for cost, err in ordered:
        if err < best - 1e-12:
            out.append((cost, err))
            best = err
    return out


def value_at(curve: Sequence[tuple[float, float]], cost: float) -> float:
    """MSE at a given cost budget for a Pareto curve.

    Linear interpolation between neighbouring frontier points (on the raw
    cost axis), flat extrapolation after the last point, and ``nan`` before
    the first measured budget.
    """
    if not curve:
        return float("nan")
    if cost < curve[0][0]:
        return float("nan")
    if cost >= curve[-1][0]:
        return curve[-1][1]
    lo, hi = 0, len(curve) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if curve[mid][0] <= cost:
            lo = mid
        else:
            hi = mid
    (x0, y0), (x1, y1) = curve[lo], curve[hi]
    if x1 <= x0:
        return min(y0, y1)
    frac = (cost - x0) / (x1 - x0)
    return y0 + frac * (y1 - y0)


def equal_budget_table(
    curves: dict[str, Sequence[tuple[float, float]]],
    budgets: Sequence[float],
    reference: str | None = None,
) -> dict:
    """MSE of every method at shared cost budgets.

    When ``reference`` is given, the returned ``ratios`` section is
    ``mse[method] / mse[reference]`` at each budget (``< 1`` beats the
    reference).
    """
    matched = {
        name: {float(b): value_at(curve, float(b)) for b in budgets}
        for name, curve in curves.items()
    }
    out: dict = {"budgets": [float(b) for b in budgets], "mse": matched}
    if reference is not None and reference in matched:
        ref = matched[reference]
        ratios = {}
        for name, vals in matched.items():
            ratios[name] = {
                b: (vals[b] / ref[b] if ref[b] and ref[b] == ref[b] and vals[b] == vals[b] else float("nan"))
                for b in vals
            }
        out["reference"] = reference
        out["ratios"] = ratios
    return out


def cost_at_value(curve: Sequence[tuple[float, float]], target: float) -> float:
    """Smallest interpolated cost at which a Pareto curve reaches ``target`` error.

    Returns ``nan`` if the curve never reaches the target and ``0.0`` when the
    first measured point already beats it.
    """
    if not curve:
        return float("nan")
    if curve[0][1] <= target:
        return 0.0
    for i in range(1, len(curve)):
        (x0, y0), (x1, y1) = curve[i - 1], curve[i]
        if y1 <= target:
            if y1 == y0:
                return x1
            frac = (y0 - target) / (y0 - y1)
            return x0 + frac * (x1 - x0)
    return float("nan")
