"""Exploratory fixed-dose surface, single-store and wetting variants."""

from numba import njit
import numpy as np

jit = njit(cache=True, nogil=True)


@jit
def step(s, p, et, rain, dose, wind, rh, kb, model):
    # 0 = original. 1 = lumped root store. 2 = refill surface depletion before Kr.
    x, y, z, de, fw = s
    fw = p[12] if dose > 0 else (1.0 if rain >= 3 else fw)
    few = min(max(min(p[14], p[13] * fw), 0.01), 1.0)
    km = max(
        1.2
        + (0.04 * (min(max(wind, 1.0), 6.0) - 2.0) - 0.004 * (min(max(rh, 20.0), 80.0) - 45.0))
        * p[15],
        kb + 0.05,
    )
    start_de = max(0.0, de - rain - dose / fw) if model == 2 else de
    kr = min(max((p[10] - start_de) / (p[10] - p[11]), 0.0), 1.0)
    ke = min(kr * (km - kb), few * km)
    dr = p[0] + p[1] + p[2] - (x + y + z)
    raw = min(max(p[9] + 0.04 * (5.0 - (kb + ke) * et), 0.1), 0.8) * p[19]
    ks = min(max((p[19] - dr) / (p[19] - raw), 0.0), 1.0)
    tdem = ks * kb * et
    if model == 1:
        water = x + y + z
        wilt = p[3] + p[4] + p[5]
        ev = min(ke * et, max(water - wilt + 0.5 * p[3], 0.0))
        t = min(tdem, max(water - wilt - ev, 0.0))
        water += rain + dose - ev - t
        d = max(0.0, water - (p[0] + p[1] + p[2]))
        # Only the total is carried between days in this sensitivity.
        x = water - d
        y = 0.0
        z = 0.0
    else:
        ev = min(ke * et, max(x - 0.5 * p[3], 0.0))
        x -= ev
        a = max(0.0, x - p[3])
        b = max(0.0, y - p[4])
        c = max(0.0, z - p[5])
        u = p[6] * a / (p[0] - p[3])
        v = p[7] * b / (p[1] - p[4])
        w = p[8] * c / (p[2] - p[5])
        total = u + v + w
        if total > 0 and tdem > 0:
            u = min(tdem * u / total, a)
            v = min(tdem * v / total, b)
            w = min(tdem * w / total, c)
            rest = tdem - (u + v + w)
            rem = a - u + (b - v) + (c - w)
            if rest > 1e-12 and rem > 0:
                take = min(rest, rem)
                u += take * (a - u) / rem
                v += take * (b - v) / rem
                w += take * (c - w) / rem
        else:
            u = 0.0
            v = 0.0
            w = 0.0
        t = u + v + w
        x -= u
        y -= v
        z -= w
        x += rain + dose
        d = max(0.0, x - p[0])
        x -= d
        y += d
        d = max(0.0, y - p[1])
        y -= d
        z += d
        d = max(0.0, z - p[2])
        z -= d
    dpe = max(rain + dose / fw - de, 0.0)
    de = min(max(de - rain - dose / fw + ev / few + dpe, 0.0), p[10])
    return (x, y, z, de, fw), t, ev, d, ks


@jit
def replay(p, s, weather, coef, stage, irr, model):
    n = len(irr)
    out = np.zeros(11)
    out[0] = s[0] + s[1] + s[2]
    for i in range(7, n):
        et, w, rh, rain = weather[i]
        s, t, e, d, ks = step(s, p, et, rain, irr[i], w, rh, coef[i], model)
        out[1] += irr[i]
        out[2] += t
        out[3] += e
        out[4] += d
        out[5] += int(ks < 1.0)
        out[6 + stage[i]] += t
    out[10] = s[0] + s[1] + s[2]
    assert abs(out[0] + weather[7:, 3].sum() + out[1] - out[2] - out[3] - out[4] - out[10]) < 1e-7
    return out


from .soil import make_bucket
from .score import STAGES


def variants(c):
    """Initialize every replay from the original post-warm-up state."""
    b = make_bucket(c["cfg"], c["fc"], c["wp"], c["fw"], 0.0)
    b.s = np.minimum(1000 * np.asarray(b.thick) * c["theta"], b.fc_mm).tolist()
    p = np.array(
        [
            *b.fc_mm,
            *b.wp_mm,
            *b.wr,
            b.prm.p,
            b.tew,
            b.prm.rew_mm,
            b.prm.fw,
            b.k_few,
            1.0 - b.prm.fc,
            (b.prm.height_m / 3.0) ** 0.3,
            *b.thick,
            b.taw,
        ],
        float,
    )
    coefs = c["kb"][c["stages"]]
    base = (*b.s, 0.0, p[12])
    for i in range(7):
        et, wind, rh, rain = c["weather"][i]
        base, *_ = step(base, p, et, rain, c["farm"][i], wind, rh, coefs[i], 0)
    out = {"fixed_original": (p, 0), "fixed_single": (p, 1), "fixed_same_day": (p, 2)}
    for key, j in [("fw", 12), ("tew", 10), ("rew", 11)]:
        for pct in [-20, 20]:
            q = p.copy()
            q[j] *= 1 + pct / 100
            out[f"fixed_{key}{pct:+d}"] = (q, 0)
    return base, coefs, out


def sensitivity(c, initial, frame, result):
    base, coefs, changes = initial
    stages = np.array([0, 1, 1, 1, 2, 3])[c["stages"]]
    irrigation = np.r_[c["farm"][:7], frame.executed_mm.to_numpy()]
    for label, (p, method) in changes.items():
        s, irr, t, e, d, ks, *rest = replay(
            p, base, c["weather"], coefs, stages, irrigation, method
        )
        end = rest[-1]
        if label == "fixed_original":
            assert (
                max(
                    abs(result[k] - v)
                    for k, v in zip(["T_mm", "E_mm", "D_mm", "end_mm"], [t, e, d, end])
                )
                < 1e-6
            )
        start = result["initial_storage_mm"]
        vals = dict(zip(STAGES, rest[:-1]))
        vals.update(
            T_mm=t,
            E_mm=e,
            D_mm=d,
            applied_mm=result["applied_mm"],
            end_mm=end,
            scoring_start_storage_mm=s,
            stress_days=ks,
            season_start_change_mm=end - start,
            return_mm=t + c["warm_T"] - max(0.0, start - end),
        )
        yield label, vals
