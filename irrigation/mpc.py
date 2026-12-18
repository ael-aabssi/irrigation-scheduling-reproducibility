"""Seasonal MPC. All policy inputs are supplied in memory by the episode driver."""

import math

import numpy as np

EPS = 1e-10
CAP = 16.0


def intervals(
    remaining, compulsory_after, operating_after, optional=False, closed=False, pulse=1.0, cap=CAP
):
    """Today's intervals whose residual budget can be delivered after today."""
    if not 0 <= compulsory_after <= operating_after or not 0 < pulse <= cap:
        raise ValueError("Invalid operating calendar")
    future = [(compulsory_after * pulse, operating_after * cap)]
    if compulsory_after == 0:
        future = [(0.0, 0.0)] + ([(pulse, operating_after * cap)] if operating_after else [])
    today = ([(0.0, 0.0)] if optional or closed else []) + ([] if closed else [(pulse, cap)])
    result = []
    for low, high in today:
        for least, most in future:
            lo, hi = max(low, remaining - most), min(high, remaining - least)
            if lo <= hi + EPS:
                result.append((lo, max(lo, hi)))
    return sorted(result)


def project(request, bounds):
    if not bounds or not math.isfinite(request):
        raise ValueError("Infeasible quota or non-finite proposal")
    choices = [min(max(request, lo), hi) for lo, hi in bounds]
    return min(choices, key=lambda dose: (abs(dose - request), dose))


def grid(bounds):
    choices = set()
    for lo, hi in bounds:
        choices.update([lo, hi])
        choices.update(range(math.ceil(lo), math.floor(hi) + 1))
    return sorted(choices)


def cumulative_reference(weights, closures, quota, warm):
    weights = np.where(closures, 0.0, weights)
    if np.any(weights < 0) or sum(weights) <= 0 or warm > quota:
        raise ValueError("Invalid post-warm-up allocation")
    return warm + (quota - warm) * np.cumsum(weights) / np.sum(weights)


def choose(
    bucket,
    weather,
    kb,
    remaining,
    spent,
    target,
    closures,
    recent_rain,
    threshold,
    tracking,
    pulse=1.0,
    proposal=None,
    cap=CAP,
    limits=None,
):
    """Exact three-day grid search. At the last lead the objective is piecewise linear."""
    horizon = len(kb)
    if not 1 <= horizon <= 3 or len(closures) < horizon or len(recent_rain) != 3:
        raise ValueError("Invalid horizon or history")
    wet = list(recent_rain)
    optional = []
    for _ in range(min(len(closures), 3)):
        optional.append(max(wet) >= threshold)
        wet = wet[1:] + [0.0]
    optional.extend([False] * (len(closures) - len(optional)))
    operating = np.cumsum((~np.asarray(closures, bool))[::-1])[::-1]
    compulsory = np.cumsum((~np.asarray(closures, bool) & ~np.asarray(optional))[::-1])[::-1]
    operating = [*operating, 0]
    compulsory = [*compulsory, 0]
    start = sum(bucket.s)
    best_value, best_water, best_first = -math.inf, math.inf, math.inf
    et0, wind, rh = weather

    def visit(b, lead, water, transp, first):
        nonlocal best_value, best_water, best_first
        bounds = intervals(
            remaining - water,
            compulsory[lead + 1],
            operating[lead + 1],
            optional[lead],
            closures[lead],
            pulse,
            cap,
        )
        if limits is not None and bounds:
            limit = limits[lead]
            clipped = [(a, max(a, min(b, limit))) for a, b in bounds if a <= limit + EPS]
            low = min(a for a, _ in bounds)
            bounds = clipped or [(low, low)]
        if lead + 1 < horizon:
            for dose in grid(bounds):
                child = b.copy()
                row = child.step(et0, 0.0, dose, wind, rh, kb[lead])
                visit(
                    child,
                    lead + 1,
                    water + dose,
                    transp + row["t_mm"],
                    dose if lead == 0 else first,
                )
            return
        for lo, hi in bounds:
            child = b.copy()
            row = child.step(et0, 0.0, lo, wind, rh, kb[lead])
            # Within a positive interval, E and T precede infiltration. Added
            # water fills remaining capacity one-for-one, then drains.
            knots = [target - spent - water, lo + start - row["storage_mm"]]
            if proposal is not None and lead == 0:
                knots.append(proposal)
            actions = {lo, hi}
            for knot in knots:
                for d in [math.floor(knot), math.ceil(knot)]:
                    if lo <= d <= hi:
                        actions.add(d)
            for d in actions:
                total = water + d
                a = d if lead == 0 else first
                storage = min(sum(child.fc_mm), row["storage_mm"] + d - lo)
                value = (
                    transp
                    + row["t_mm"]
                    - max(0.0, start - storage)
                    - tracking * abs(spent + total - target)
                )
                if proposal is not None:
                    value -= abs(a - proposal)
                if value > best_value + EPS or (
                    abs(value - best_value) <= EPS and (total, a) < (best_water, best_first)
                ):
                    best_value, best_water, best_first = value, total, a

    visit(bucket, 0, 0.0, 0.0, 0.0)
    if not math.isfinite(best_first):
        raise ValueError("No executable plan")
    return best_first
