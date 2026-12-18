"""Input schema, calendar alignment and independent artificial example."""

import json
import itertools
from io import StringIO
import pandas as pd
import numpy as np

NAMES = (
    "repos_induction",
    "floraison",
    "nouaison",
    "division_cellulaire",
    "grossissement",
    "maturation",
)
CENTRES = dict(zip(NAMES, (0.65, 0.65, 0.60, 0.60, 0.60, 0.65)))
PROBES = ["theta_30", "theta_60", "theta_120"]
WEATHER = ["et0_mm", "u2_m_s", "rhmin_pct", "rain_mm"]
CUTS = (0, 20, 30, 40, 50)
SITES = ("Souss-Massa", "Haouz", "Tadla", "Triffa", "Triffa_adjusted")
YEARS = range(2022, 2026)
END = "2025-12-01"


def read_daily(path, start, end, fields, missing=()):
    f = pd.read_csv(path, parse_dates=["date"], index_col="date", float_precision="round_trip")
    if not f.index.equals(pd.date_range(start, end)):
        raise ValueError(f"{path.name} needs a continuous, ordered, unique daily index")
    f = f.loc[:, fields].copy()
    for col in fields:
        a = f[col].to_numpy(float)
        if np.isinf(a).any() or (col not in missing and np.isnan(a).any()):
            raise ValueError(f"Invalid or missing {col} in {path.name}")
        if (
            np.any(a < 0)
            or (col in PROBES and np.any(a > 1))
            or (col == "rhmin_pct" and np.any(a > 100))
        ):
            raise ValueError(f"Out of range {col} in {path.name}")
    return f


def station(path):
    d = read_daily(
        path / "station.csv",
        "2021-01-01",
        END,
        WEATHER + PROBES + ["irrigation_mm", "etc_lys_mm", "perc_lys_mm", "interpolated", "absent"],
        PROBES + ["irrigation_mm", "etc_lys_mm", "perc_lys_mm"],
    )
    if not d.absent.isin([0, 1]).all() or not d.interpolated.isin([0, 1]).all():
        raise ValueError("Invalid quality flag")
    if not d.irrigation_mm.isna().equals(d.absent.astype(bool)):
        raise ValueError("Missing irrigation requires an explicit absence flag")
    if d.groupby(d.index.year).head(7)[PROBES + ["irrigation_mm"]].isna().any().any():
        raise ValueError("Incomplete common warm-up")
    from .soil import stage_of

    d["stage"] = stage_of(d.index)
    d = d.rename(columns={"et0_mm": "et0_station_mm"})
    cfg = json.loads((path / "model.json").read_text(encoding="utf8"))
    if not (
        0 < cfg["cover"] < 1
        and cfg["height_m"] > 0
        and 0.2 <= cfg["initial_fw"] <= 0.6
        and len(cfg["kc"]) == 6
        and all(0 < x < 3 for x in cfg["kc"])
    ):
        raise ValueError("Invalid model settings")
    cfg["kc_table"] = dict(zip(NAMES, cfg["kc"]))
    return d, cfg


def panel():
    # Preserve draw order and decimal conversion used in development.
    center = CENTRES
    rng = np.random.default_rng(909)

    draws = []
    for draw in range(1, 21):
        fc = rng.uniform(0.27, 0.36, 3)
        wp = rng.uniform(0.15, 0.22)
        fw = rng.uniform(0.25, 0.50)
        low = bool(rng.integers(2))
        kcb = {
            k: (0.30 if low and k in ("grossissement", "maturation") else v)
            + rng.uniform(-0.05, 0.05)
            for k, v in center.items()
        }
        draws.append(
            dict(
                draw=draw,
                theta_fc_30=fc[0],
                theta_fc_60=fc[1],
                theta_fc_120=fc[2],
                theta_wp=wp,
                fw=fw,
                low_demand=low,
                initial_available_fraction=rng.uniform(0.7, 1),
                **{"kcb_" + k: v for k, v in kcb.items()},
            )
        )
    cases = pd.DataFrame(
        [
            dict(weather_year=year, cut_pct=cut, **draw)
            for year, cut, draw in itertools.product(range(2016, 2021), [0, 20, 30, 40, 50], draws)
        ]
    )
    assert len(cases) == 500 and not cases.duplicated(["weather_year", "cut_pct", "draw"]).any()
    return pd.read_csv(StringIO(cases.to_csv(index=False)))


def development(path, d, cfg):
    from .episodes import Inputs

    grid = read_daily(path / "training_grid.csv", "1991-01-01", "2021-12-31", ["et0_mm", "rain_mm"])
    y = d.loc["2021"]
    ok = y.index[y.interpolated.eq(0)]
    a = y.loc[ok, "et0_station_mm"].groupby(ok.month).sum()
    b = grid.loc[ok, "et0_mm"].groupby(ok.month).sum()
    if len(a) != 12 or min(b) <= 0:
        raise ValueError("Incomplete monthly adjustment")
    factor = (a / b).round(12)
    w = grid.loc[:"2020"].rename(columns={"rain_mm": "precipitation_sum"}).copy()
    w.et0_mm *= w.index.month.map(factor)
    for col in ["u2_m_s", "rhmin_pct"]:
        w[col] = w.index.month.map(y[col].groupby(y.index.month).mean())
    w.index.name = "date"

    def roundtrip(frame):
        return pd.read_csv(StringIO(frame.to_csv()), index_col="date", parse_dates=["date"])

    inputs = Inputs(roundtrip(w), panel(), roundtrip(y[["irrigation_mm", *PROBES]]), cfg)
    inputs.weather = roundtrip(w)
    inputs.farm = roundtrip(y[["irrigation_mm", *PROBES]])
    return inputs


def climate(path, site):
    if site not in SITES:
        raise ValueError("Unknown forcing")
    base = site.split("_")[0]
    f = read_daily(path / (base + ".csv"), "2022-01-01", END, WEATHER)
    if site == "Triffa_adjusted":
        z = pd.read_csv(path / "paired_et0.csv", parse_dates=["date"], index_col="date")
        if not z.index.is_unique or not z.index.year.to_series().between(2012, 2021).all():
            raise ValueError("Invalid correction dates")
        z = z[["station_mm", "grid_mm"]].dropna()
        z = z.loc[z.grid_mm.gt(0) & z.station_mm.ge(0)]
        m = z.groupby(z.index.month)
        if len(m) != 12 or min(m.size()) < 25:
            raise ValueError("Insufficient paired dates")
        ratio = m.station_mm.sum() / m.grid_mm.sum()
        if not np.isfinite(ratio).all() or min(ratio) <= 0:
            raise ValueError("ET adjustment")
        f.et0_mm *= f.index.month.map(ratio)
    return f


def synthetic(path):
    """Generate mathematical test signals only. No file is based on field values."""
    path.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(418)

    def weather(start, end):
        i = pd.date_range(start, end, name="date")
        a = 2 * np.pi * (i.dayofyear.to_numpy() - 95) / 365.25
        n = len(i)
        return pd.DataFrame(
            dict(
                et0_mm=4.6 + 1.9 * np.sin(a) + rng.uniform(-0.4, 0.4, n),
                u2_m_s=rng.uniform(0.8, 3.2, n),
                rhmin_pct=rng.uniform(18, 58, n),
                rain_mm=np.where(rng.random(n) < 0.045, rng.uniform(0.1, 12, n), 0.0),
            ),
            index=i,
        )

    d = weather("2021-01-01", END)
    t = (d.index.dayofyear.to_numpy() - 1) / 365.0
    d["irrigation_mm"] = 1.65 + 0.25 * d.et0_mm
    d["etc_lys_mm"] = 2.55 + 0.2 * d.et0_mm
    d["perc_lys_mm"] = 0.0
    for k, col in enumerate(PROBES):
        d[col] = (
            0.35
            - 0.01 * k
            - (0.082 - 0.012 * k) * t
            + 0.013 * np.sin(t * 6 * np.pi)
            + rng.normal(0, 0.003, len(t))
        )
    d["interpolated"] = 0
    d["absent"] = 0
    d.loc[d.index[d.index.dayofyear > 7][50::137], PROBES] = np.nan
    d.loc[d.index[80::170], "etc_lys_mm"] = np.nan
    d.to_csv(path / "station.csv")
    weather("1991-01-01", "2021-12-31")[["et0_mm", "rain_mm"]].to_csv(path / "training_grid.csv")
    for name in SITES[:-1]:
        weather("2022-01-01", END).to_csv(path / (name + ".csv"))
    f = weather("2019-01-01", "2020-12-31")
    pd.DataFrame({"grid_mm": f.et0_mm, "station_mm": 0.93 * f.et0_mm}).to_csv(
        path / "paired_et0.csv"
    )
    (path / "model.json").write_text(
        json.dumps(
            dict(
                cover=0.63, height_m=2.7, initial_fw=0.38, kc=[0.42, 0.48, 0.55, 0.61, 0.69, 0.49]
            ),
            indent=2,
        ),
        encoding="utf8",
    )
