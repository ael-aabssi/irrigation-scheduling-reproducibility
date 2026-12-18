"""Scenario-specific, leave-one-period-out B3 fits with daily flux correction."""

from dataclasses import replace
from itertools import product
import pandas as pd
import numpy as np
from scipy.optimize import brentq, minimize
from .data import CENTRES, PROBES, YEARS
from .soil import FORCING, make_params, simulate, closure_residual
from .kernel import trajectory


def versions():
    for shape, flux, prior in product(("linear", "ET_demand", "autumn"), ("ET", "I"), (0.01, 1.0)):
        if shape == "autumn" and flux == "ET":
            continue
        yield shape, flux, prior


def replay(forcing, stages, prm, theta0, de0, kcb, segments):
    kb = np.array([kcb[s] for s in stages])
    parts = []
    for year in pd.unique(segments):
        mask = segments == year
        parts.append(simulate(forcing[mask], kb[mask], prm, theta0[year], de0))
    return pd.concat(parts)


def seasonal_fraction(d, data, train, shape):
    fraction = (d.index.dayofyear - 1) / np.where(d.index.is_leap_year, 365.0, 364.0)
    if shape == "autumn":
        # Fraction is zero through 31 August and reaches one on 31 December.
        since_august = (d.index - pd.to_datetime(d.index.year.astype(str) + "-08-31")).days
        fraction = np.maximum(0, since_august) / 122.0
    elif shape == "ET_demand":
        proxy = d.et0_station_mm * d.stage.map(data["kc_table"])
        assert proxy.notna().all()
        climatology = proxy[train].groupby(proxy[train].index.strftime("%m-%d")).mean()
        fraction = pd.Series(index=d.index, dtype=float)
        for y, driver in proxy.groupby(proxy.index.year):
            cumulative = driver.cumsum() - driver.iloc[0]
            missing = pd.date_range(driver.index[-1] + pd.Timedelta(days=1), f"{y}-12-31")
            tail = climatology.loc[missing.strftime("%m-%d")].sum()
            fraction.loc[driver.index] = cumulative / (cumulative.iloc[-1] + tail)
        fraction = fraction.to_numpy()
    elif shape != "linear":
        raise ValueError(shape)
    assert np.all((fraction >= -1e-10) & (fraction <= 1 + 1e-10))
    return np.asarray(fraction)


def pair_inputs(d, forcing, train, flux, timing, fraction):
    # Annual equivalent correction determined on complete training flux days only.
    valid = train & d[["etc_lys_mm", "rain_mm", "irrigation_mm", "perc_lys_mm"]].notna().all(axis=1)
    gap = (d.etc_lys_mm + d.perc_lys_mm - d.rain_mm - d.irrigation_mm)[valid].sum()
    assert gap > 0
    increase = fraction.groupby(d.index.year).diff().fillna(0.0)
    assert increase.min() >= 0
    raw = d.etc_lys_mm if flux == "ET" else forcing.irrigation_mm
    if timing == "uniform":
        correction = raw * (gap / raw[valid].sum())
    elif flux == "ET":
        # Bounded daily subtraction. Redistribute only over days with active shape.
        def amount(scale):
            return np.minimum(raw, scale * increase)

        scale = brentq(lambda x: amount(x)[valid].sum() - gap, 0, 1e5)
        correction = amount(scale)
    else:
        # A meter correction cannot add water to a zero dose.
        eligible = increase.where(raw > 0, 0.0)
        correction = gap * eligible / eligible[valid].sum()
    assert np.isclose(correction[valid].sum(), gap)
    if timing == "matched":
        assert correction[increase.eq(0)].fillna(0).eq(0).all()
    return correction


def fast_calibrate(
    forcing, stages, base, theta0, de0, kcb0, obs, scale, train_mask, free, prior, segments
):
    assert de0 == 0 and base.drip_under_canopy and train_mask.all()
    keys = list(kcb0)
    names = list(free)
    assert names == ["kcb:" + k for k in keys] + ["theta_wp", "fw", "f_i"]
    assert list(obs) == ["eta_mm", "theta_L1", "theta_L2", "theta_L3"]
    mu = np.array([prior["mean"][key] for key in keys])
    x0 = np.r_[mu, min(base.theta_wp), base.fw, base.f_i]
    lo, hi = np.array(list(free.values())).T
    start = np.clip(x0, lo, hi)
    targets = np.column_stack(list(obs.values()))
    scales = np.array(list(scale.values()))
    thick = np.asarray(base.thickness_m)
    args = (
        np.ascontiguousarray(forcing[FORCING].to_numpy(float)),
        np.array([keys.index(k) for k in stages]),
        np.array([theta0[int(y)] for y in segments]),
        np.r_[True, segments[1:] != segments[:-1]],
        thick,
        np.asarray(base.theta_fc),
        np.asarray(base.root_weights),
        base.fc,
        base.p,
        base.rew_mm,
        base.ze_m,
        base.height_m,
    )

    def loss(x):
        sim = trajectory(x, *args)
        return np.nanmean(((sim - targets) / scales) ** 2, axis=0).mean() + prior[
            "weight"
        ] * np.mean(((x[:-3] - mu) / prior["sd"]) ** 2)

    active = lo < hi

    def expand(values):
        full = start.copy()
        full[active] = values
        return full

    result = minimize(
        lambda values: loss(expand(values)),
        start[active],
        method="Powell",
        bounds=list(zip(lo[active], hi[active])),
        options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 4000},
    )
    x = expand(result.x)
    kcb = dict(zip(keys, x[:-3].tolist()))
    prm = replace(base, theta_wp=x[-3], fw=x[-2], f_i=x[-1])
    reference = replay(forcing, stages, prm, theta0, de0, kcb, segments)[list(obs)]
    parity = np.max(np.abs(reference.to_numpy() - trajectory(x, *args)))
    assert parity < 1e-8, parity
    return dict(
        kcb=kcb,
        fw=x[-2],
        f_i=x[-1],
        theta_wp=[x[-3]],
        loss=result.fun,
        n_eval=int(result.nfev),
        optimizer_success=bool(result.success),
        training_parity_max=float(parity),
    )


def fit(source, cfg, year, shape, flux, weight):
    if year not in YEARS or (shape, flux, weight) not in versions():
        raise ValueError("Unknown fold or scenario")
    d = source.copy()
    data = cfg
    theta = PROBES
    forcing = d.rename(columns={"et0_station_mm": "et0_mm"})[FORCING].copy()
    forcing["irrigation_mm"] = forcing.irrigation_mm.fillna(0.0)
    timing = "matched"
    train = d.index.year != year
    steps = (
        d[theta]
        .diff()
        .loc[(d.index.dayofyear == 1) & train & (d.index.year - 1 != year)]
        .dropna()
        .median()
    )
    fraction = pd.Series(seasonal_fraction(d, data, train, shape), index=d.index)
    raw_et = d.etc_lys_mm.copy()
    meter = forcing.irrigation_mm.copy()
    correction = pair_inputs(d, forcing, train, flux, timing, fraction)
    if flux == "ET":
        d["etc_lys_mm"] -= correction
        assert d.etc_lys_mm.dropna().min() >= 0
    else:
        forcing["irrigation_mm"] += correction
    d[theta] += np.outer(fraction, steps)
    season = d.index.year.to_numpy()
    stages = d.stage.to_numpy()
    fc = d.loc[train, theta].quantile(0.95).to_numpy()
    wp = d.loc[train, theta].quantile(0.01).to_numpy()
    if not np.isfinite(steps).all() or min(wp) <= 0.05:
        raise ValueError("Unsupported probe limits")
    base = make_params(cfg, fc, wp, cfg["initial_fw"])
    theta0 = {
        int(y): x[theta].dropna().iloc[:7].mean().to_numpy() for y, x in d.groupby(d.index.year)
    }
    obs = {
        "eta_mm": d.etc_lys_mm.to_numpy()[train],
        **{f"theta_L{i + 1}": d[k].to_numpy()[train] for i, k in enumerate(theta)},
    }
    scale = {k: float(np.nanstd(v)) for k, v in obs.items()}
    if not all(np.isfinite(t) and t > 0 for t in scale.values()):
        raise ValueError("Invalid target scale")
    free = {"kcb:" + k: (0.15, 1.0) for k in CENTRES}
    free.update(theta_wp=(0.05, min(wp)), fw=(0.2, 0.6), f_i=(1.0, 1.0))
    prior = dict(mean=CENTRES, sd=0.10, weight=weight)
    result = fast_calibrate(
        forcing[train],
        stages[train],
        base,
        theta0,
        0.0,
        CENTRES,
        obs,
        scale,
        np.ones(train.sum(), bool),
        free,
        prior,
        season[train],
    )
    prm = replace(base, theta_wp=result["theta_wp"][0], fw=result["fw"])
    daily = replay(forcing, stages, prm, theta0, 0.0, result["kcb"], season)
    err = float(abs(closure_residual(daily, forcing.rain_mm)).max())
    assert err < 1e-7
    result.update(theta_fc=fc.tolist(), closure_max=err)
    daily = daily.loc[~train].copy()
    index = daily.index
    daily["ETc_original"] = raw_et.loc[index]
    daily["ETc_target"] = d.loc[index, "etc_lys_mm"]
    daily["scenario_correction_mm"] = correction.loc[index]
    daily["meter_mm"] = meter.loc[index]
    for col, layer in zip(theta, ["theta_L1", "theta_L2", "theta_L3"]):
        daily[col] = d.loc[index, col]
    daily["probe_storage_mm"] = daily[theta].dot(np.array([450.0, 450.0, 600.0]))
    return result, daily
