"""Post-warm-up closed-loop evaluation with the same state updates in every arm."""

from collections import deque
import numpy as np
import pandas as pd
import torch
from .soil import make_bucket
from . import mpc
from .score import STAGES
from .data import PROBES, NAMES, WEATHER

GROUPS = dict(zip(NAMES, [0, 1, 1, 1, 2, 3]))


def eligibility(past, days):
    wet = list(past) + [0.0, 0.0]
    return [max(wet[j : j + 3]) >= 2.0 for j in range(min(3, days + 1))]


def rain_flags(past, threshold):
    # 2 is the station runner's existing binary wet flag. Keep raw rain for physical and policy inputs.
    return np.where(past >= threshold, 2.0, 0.0)


@torch.inference_mode()
def simulate(c, policy, net=None, pulse=1.0, raw=False, *, tracking=0.25, cap=16.0, instant=False):
    if policy not in ("Kc", "monthly", "mpc", "limited", "hybrid", "rounded", "ppo"):
        raise ValueError(policy)
    if (net is not None) != (policy in ("hybrid", "rounded", "ppo")):
        raise ValueError("A learned action requires a checkpoint")
    increments = np.diff(np.r_[c["warm_mm"], c["ref"]])
    above = nearest = revised = excess_volume = water_on_large = large_days = 0
    init = c["theta"]
    pred = make_bucket(c["cfg"], [0.315] * 3, 0.185, 0.375, 0.85)
    truth = make_bucket(c["cfg"], c["fc"], c["wp"], c["fw"], 0.0)
    truth.s = np.minimum(1000 * np.asarray(truth.thick) * init, truth.fc_mm).tolist()
    begin = sum(truth.s)
    spent = 0.0
    history = deque(maxlen=3)
    doses = deque(maxlen=3)
    last = init.copy()
    age = np.zeros(3, int)
    n = len(c["stages"])
    warm = c["warm"]
    ref = c["ref"]
    rows = []
    for i in range(n):
        stage = c["stages"][i]
        kb = c["base"][stage]
        requested = projected = multiplier = None
        singleton = 0
        if i < warm:
            dose = c["farm"][i]
        else:
            obs = last.copy() if raw else np.mean(history, axis=0)
            pred.s = np.clip(1000 * np.asarray(pred.thick) * obs, pred.wp_mm, pred.fc_mm).tolist()
            j = i - warm
            prior = c["warm_mm"] if j == 0 else ref[j - 1]
            daily_ref = ref[j] - prior
            b = c["weather"][i - 1, :3]
            past = c["weather"][i - 3 : i, 3]
            days = n - i - 1
            wet_flags = rain_flags(past, c["threshold"][i - 3 : i])
            allowed = eligibility(wet_flags, days)
            bounds = mpc.intervals(
                c["quota"] - spent, days - sum(allowed[1:]), days, allowed[0], pulse=pulse, cap=cap
            )
            if not bounds:
                raise ValueError("incompatible remaining quota")
            singleton = int(max(hi for _, hi in bounds) - min(lo for lo, _ in bounds) <= 1e-8)
            stop = min(i + 3, n)
            lead = c["base"][c["stages"][i:stop]]
            target = ref[stop - warm - 1]
            if net is not None:
                predicted = pred.copy()
                forecast = []
                for k, coef in enumerate(lead):
                    idx = j + k
                    before = ref[idx - 1] if idx else c["warm_mm"]
                    step = predicted.step(b[0], 0.0, ref[idx] - before, b[1], b[2], coef)
                    forecast.extend(step[f"theta_L{v}"] for v in (1, 2, 3))
                while len(forecast) < 9:
                    forecast.extend(forecast[-3:])
                x = np.asarray(
                    [
                        *np.eye(6)[stage],
                        (days + 1) / 366,
                        (c["quota"] - spent) / 1100,
                        target / 1100,
                        (target - spent) / 16,
                        *np.asarray(doses) / 16,
                        *obs,
                        *b / [10, 5, 100],
                        *past / 30,
                        *forecast,
                    ],
                    np.float32,
                )
                multiplier = 2 * net.distribution(torch.from_numpy(x)).mean.item()
                requested = multiplier * daily_ref
            elif policy == "Kc":
                requested = max(0.0, c["kc"][stage] * b[0] - past[-1]) * (1 - c["cut"] / 100)
            elif policy == "monthly":
                requested = c["weights"][i] * (1 - c["cut"] / 100)
            if requested is not None:
                projected = mpc.project(requested, bounds)
            dose = (
                mpc.choose(
                    pred,
                    b,
                    lead,
                    c["quota"] - spent,
                    spent,
                    target,
                    c["closed"][i:],
                    wet_flags,
                    2.0,
                    tracking,
                    pulse=pulse,
                    proposal=projected,
                    cap=cap,
                    limits=2 * increments[j : j + len(lead)] if policy == "limited" else None,
                )
                if policy in ("mpc", "hybrid", "limited")
                else projected
            )
            if policy in ("rounded", "hybrid"):
                close = min(mpc.grid(bounds), key=lambda v: (abs(v - projected), v))
                if policy == "rounded":
                    dose = close
                if abs(dose - projected) > 1e-8:
                    revised += 1
                    nearest += int(abs(dose - close) < 1e-7)
            if dose > 2 * daily_ref + 1e-7:
                excess_volume += dose - 2 * daily_ref
                water_on_large += dose
                large_days += 1
            above += int(dose > c["observed_max"])
            assert any(lo - 1e-8 <= dose <= hi + 1e-8 for lo, hi in bounds)
        et, wind, rh, rain = c["weather"][i]
        s0 = sum(truth.s)
        if i == warm:
            common_start = s0
        pred.step(et, rain, dose, wind, rh, kb)
        flux = truth.step(et, rain, dose, wind, rh, c["kb"][stage], instant=instant and i >= warm)
        assert (
            abs(s0 + rain + dose - flux["t_mm"] - flux["e_mm"] - flux["dp_mm"] - sum(truth.s))
            < 1e-7
        )
        spent += dose
        doses.append(dose)
        if i < warm:
            reading = c["theta_daily"][i]
        else:
            actual = np.array([flux[f"theta_L{v}"] for v in (1, 2, 3)])
            reading = np.where(c["mask"][i], np.nan, actual + c["noise"][i])
        valid = np.isfinite(reading)
        last = np.where(valid, reading, last)
        age = np.where(valid, 0, age + 1)
        history.append(last.copy())
        if i >= warm:
            rows.append(
                dict(
                    day=i + 1,
                    stage=c["groups"][stage],
                    days_left=n - i,
                    reference_mm=daily_ref,
                    multiplier=multiplier,
                    requested_mm=requested,
                    projected_mm=projected,
                    executed_mm=dose,
                    single=singleton,
                    transpiration_mm=flux["t_mm"],
                    evaporation_mm=flux["e_mm"],
                    drainage_mm=flux["dp_mm"],
                    storage_mm=sum(truth.s),
                    ks=flux["ks"],
                    max_observation_age_days=int(age.max()),
                )
            )
    assert abs(spent - c["quota"]) < 1e-7
    frame = pd.DataFrame(rows)
    end = sum(truth.s)
    out = dict(
        applied_mm=spent,
        initial_storage_mm=begin,
        scoring_start_storage_mm=common_start,
        end_mm=end,
        end_minus_start_mm=end - common_start,
        season_start_change_mm=end - begin,
        scored_days=len(frame),
        T_mm=frame.transpiration_mm.sum(),
        E_mm=frame.evaporation_mm.sum(),
        D_mm=frame.drainage_mm.sum(),
        warmup_days=warm,
        last30_mm=frame.executed_mm.tail(30).sum(),
        above_observed_max_days=above,
        over_reference_days=large_days,
        excess_volume_mm=excess_volume,
        volume_on_large_days_mm=water_on_large,
        changed_count=revised,
        nearest_changed_count=nearest,
        stress_days=int((frame.ks < 1).sum()),
        single_days=int(frame.single.sum()),
        realised_cut_pct=100 * (1 - spent / sum(c["farm"])),
    )
    # Registered full-season return. Stage differences cover the post-warm-up window only.
    out["return_mm"] = out["T_mm"] + c["warm_T"] - max(0.0, begin - end)
    for group in STAGES:
        out[group] = frame.loc[frame.stage == group, "transpiration_mm"].sum()
    out["last30_share_pct"] = 100 * out["last30_mm"] / spent
    out["farm_mm"] = sum(c["farm"])
    envelope_min, envelope_max = c.get("storage_envelope_mm", (-np.inf, np.inf))
    out["below_farm_probe_storage_days"] = int((frame.storage_mm < envelope_min).sum())
    out["above_farm_probe_storage_days"] = int((frame.storage_mm > envelope_max).sum())
    for group, g in frame.groupby("stage"):
        ref_total = g.reference_mm.sum()
        out[group + "_executed_mm"] = g.executed_mm.sum()
        out[group + "_single_pct"] = 100 * g.single.mean()
        for attr in ("requested", "projected", "executed"):
            values = g[attr + "_mm"]
            out[group + "_" + attr + "_volume_ratio"] = (
                values.sum() / ref_total if ref_total and values.notna().any() else None
            )
    if net is not None:
        adj = frame.executed_mm - frame.projected_mm
        proj = frame.projected_mm - frame.requested_mm
        for label, v in (("projection", proj), ("MPC_adjustment", adj)):
            out[label + "_share_pct"] = 100 * (v.abs() > 1e-8).mean()
            out[label + "_mean_mm"] = v.mean()
            out[label + "_mean_abs_mm"] = v.abs().mean()
            out[label + "_p95_abs_mm"] = v.abs().quantile(0.95)
    return out, frame


def context(d, params, daily, inputs, cut, grid=None):
    year = daily.index[0].year
    field = d.loc[daily.index]
    weather = field.rename(columns={"et0_station_mm": "et0_mm"})[WEATHER].to_numpy(float)
    probes = daily[PROBES]
    dates = daily.index
    seventh = probes.dropna().index[6]
    warm = dates.get_loc(seventh) + 1
    theta = probes.dropna().iloc[:7].mean().to_numpy()
    earlier = d.loc[d.index.year < year]
    profiles = []
    for y, df in earlier.groupby(earlier.index.year):
        if len(df) == pd.Timestamp(y, 12, 31).dayofyear:
            profiles.append(df.irrigation_mm.fillna(0).groupby(df.index.month).mean())
    if not profiles:
        raise ValueError("No complete earlier calendar year")
    weights = dates.month.map(pd.concat(profiles, axis=1).mean(axis=1)).to_numpy(float)
    quota = weights.sum() * (1 - cut / 100)
    farm = daily.irr_eff_mm.to_numpy(float)
    names = inputs.names
    stages = np.array([names.index(s) for s in field.stage])
    fc = np.array(params["theta_fc"])
    wp = float(np.asarray(params["theta_wp"]).flat[0])
    fw = float(params["fw"])
    kb = np.array([params["kcb"][k] for k in names])
    threshold = np.full(len(dates), 2.0)
    if grid is not None:
        weather = weather.copy()
        weather[warm:] = grid.loc[dates, WEATHER].to_numpy(float)[warm:]
        threshold[warm:] = 4.7
    truth = make_bucket(inputs.cfg, fc, wp, fw, 0.0)
    truth.s = np.minimum(1000 * np.asarray(truth.thick) * theta, truth.fc_mm).tolist()
    warm_t = 0.0
    for i in range(warm):
        et, w, rh, rain = weather[i]
        warm_t += truth.step(et, rain, farm[i], w, rh, kb[stages[i]])["t_mm"]
    close = np.zeros(len(dates), bool)
    return dict(
        threshold=threshold,
        observed_max=d.irrigation_mm.max(),
        theta=theta,
        theta_daily=probes.to_numpy(),
        mask=probes.isna().to_numpy(),
        noise=inputs.noise,
        stages=stages,
        base=np.array(list(inputs.centres.values())),
        kb=kb,
        fc=fc,
        wp=wp,
        fw=fw,
        groups=[STAGES[GROUPS[k]] for k in names],
        weather=weather,
        weights=weights,
        quota=quota,
        warm=warm,
        warm_mm=sum(farm[:warm]),
        warm_T=warm_t,
        closed=close,
        farm=farm,
        cut=cut,
        ref=mpc.cumulative_reference(weights[warm:], close[warm:], quota, sum(farm[:warm])),
        storage_envelope_mm=(daily.probe_storage_mm.min(), daily.probe_storage_mm.max()),
        cfg=inputs.cfg,
        kc=np.array([inputs.cfg["kc_table"][k] for k in names]),
    )
