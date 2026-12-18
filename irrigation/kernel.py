"""Compiled calibration target kernel for the three-layer B3 restart experiment.
Final predictions and objective parity checks use the archived implementation.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def trajectory(x, weather, stages, starts, reset, thick, upper, wr, cover, p, rew, ze, height):
    nstage = len(x) - 3
    wp, fw0, fi = x[nstage:]
    fc_mm = upper * thick * 1000
    wp_mm = wp * thick * 1000
    cap = fc_mm - wp_mm
    taw = sum(cap)
    tew = 1000 * (upper[0] - 0.5 * wp) * ze
    state = np.zeros(3)
    avail = np.zeros(3)
    uptake = np.zeros(3)
    de, fw = 0.0, fw0
    output = np.empty((len(weather), 4))
    for i in range(len(weather)):
        if reset[i]:
            state = np.minimum(starts[i] * thick * 1000, fc_mm)
            de, fw = 0.0, fw0
        et0, rain, irr, wind, rh = weather[i]
        irr *= fi
        kb = x[stages[i]]
        if irr > 0:
            fw = fw0
        elif rain >= 3:
            fw = 1.0
        few = min(max(min(1 - cover, (1 - 2 * cover / 3) * fw), 0.01), 1.0)
        kmax = max(
            1.2
            + (0.04 * (min(max(wind, 1.0), 6.0) - 2) - 0.004 * (min(max(rh, 20.0), 80.0) - 45))
            * (height / 3) ** 0.3,
            kb + 0.05,
        )
        kr = min(max((tew - de) / (tew - rew), 0.0), 1.0)
        ke = min(kr * (kmax - kb), few * kmax)
        dr = sum(fc_mm) - sum(state)
        raw = min(max(p + 0.04 * (5 - (kb + ke) * et0), 0.1), 0.8) * taw
        ks = min(max((taw - dr) / (taw - raw), 0.0), 1.0)
        e = min(ke * et0, max(state[0] - 0.5 * wp_mm[0], 0.0))
        state[0] -= e
        for k in range(3):
            avail[k] = max(state[k] - wp_mm[k], 0.0)
            uptake[k] = wr[k] * avail[k] / cap[k]
        total = sum(uptake)
        demand = ks * kb * et0
        if total > 0 and demand > 0:
            for k in range(3):
                uptake[k] = min(demand * uptake[k] / total, avail[k])
            rest = demand - sum(uptake)
            left = sum(avail - uptake)
            if rest > 1e-12 and left > 0:
                uptake += min(rest, left) * (avail - uptake) / left
        else:
            uptake[:] = 0
        state -= uptake
        w = rain + irr
        for k in range(3):
            state[k] += w
            w = max(state[k] - fc_mm[k], 0.0)
            state[k] -= w
        dpe = max(rain + irr / fw - de, 0.0)
        de = min(max(de - rain - irr / fw + e / few + dpe, 0.0), tew)
        output[i, 0] = e + sum(uptake)
        output[i, 1:] = state / (1000 * thick)
    return output
