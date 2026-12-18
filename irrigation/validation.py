"""Farm replay skill on available dates following the common warm-up."""

import pandas as pd
import numpy as np


def validate(raw, fits, T):
    raw = raw.copy()
    raw.index = raw.index.strftime("%Y-%m-%d")
    rows = []
    these = []
    storms = []
    theta = ["theta_30", "theta_60", "theta_120"]
    sim = ["theta_L1", "theta_L2", "theta_L3"]
    thick = np.array([450.0, 450.0, 600.0])
    for ii, (spec, prm, z) in enumerate(fits):
        z = z.copy()
        z.index = z.index.strftime("%Y-%m-%d")
        fc = np.array(prm["theta_fc"]) @ thick

        assert z[theta].dropna().index[6] == z.index[6]
        d = z.iloc[7:].copy()
        o = raw.loc[d.index].copy()
        assert np.allclose(d.ETc_original, o.etc_lys_mm, equal_nan=True)
        assert np.allclose(d[theta].values @ thick, d.probe_storage_mm, equal_nan=True)
        assert np.allclose(d[sim].values @ thick, d.storage_mm)
        d["raw_st"] = o[theta].values @ thick
        rec = dict(
            idx=ii,
            year=spec.evaluation_year,
            structure=spec.structure,
            demand=spec.demand,
            days=len(d),
        )

        assert d.ETc_original.isna().equals(d.ETc_target.isna())
        for pred, target, key in (
            [
                ("eta_mm", "ETc_original", "et"),
                ("eta_mm", "ETc_target", "target"),
                ("storage_mm", "probe_storage_mm", "store"),
            ]
            + list(zip(sim, theta, ["top", "mid", "deep"]))
            + [(s, "raw_" + a, "raw" + str(i)) for i, (s, a) in enumerate(zip(sim, theta))]
        ):
            if target.startswith("raw_"):
                d[target] = o[target[4:]]
            err = (d[pred] - d[target]).dropna()
            rec.update(
                {
                    key + "_n": len(err),
                    key + "_bias": err.mean(),
                    key + "_mae": err.abs().mean(),
                    key + "_rmse": np.sqrt((err**2).mean()),
                }
            )
        st = d[["storage_mm", "probe_storage_mm", "raw_st"]]
        start = st.iloc[:7].dropna()
        finish = st.iloc[-7:].dropna()
        assert len(start) and len(finish)
        for key, v in (finish.mean() - start.mean()).items():
            rec["change_" + key] = v
        rec.update(
            first_n=len(start),
            last_n=len(finish),
            stress=int((d.ks < 1.0).sum()),
            stress_pct=100 * (d.ks < 1.0).mean(),
            ks_sum=(1 - d.ks).sum(),
            drain_model=d.dp_mm[o.perc_lys_mm.notna()].sum(),
            drain_obs=o.perc_lys_mm.sum(min_count=1),
            drain_n=o.perc_lys_mm.count(),
        )
        rows.append(rec)
        v = d[
            ["eta_mm", "ETc_original", "ETc_target", *theta, *sim, *["raw_" + a for a in theta]]
        ].copy()
        v["idx"] = ii
        these.append(v.reset_index())
        # A qualifying event must have two disjoint complete three-day means.
        last = -10
        for i in np.where(o.rain_mm.to_numpy() >= 10)[0]:
            if i < 3 or i + 3 > len(d) or i - last < 6:
                continue
            ot = o.iloc[i - 3 : i + 3]
            sub = st.iloc[i - 3 : i + 3]
            if (
                sub.isna().any().any()
                or ot[["perc_lys_mm", "rain_mm", "irrigation_mm"]].isna().any().any()
            ):
                continue
            if ot.perc_lys_mm.sum() > 1e-8:
                continue
            a = sub.iloc[:3].mean()
            b = sub.iloc[3:].mean()
            storms.append(
                dict(
                    idx=ii,
                    date=d.index[i],
                    rain_day=o.iloc[i].rain_mm,
                    rain3=ot.rain_mm.iloc[3:].sum(),
                    irrigation3=ot.irrigation_mm.iloc[3:].sum(),
                    near_fc=a.probe_storage_mm >= fc,
                    **(b - a).to_dict(),
                )
            )
            last = i
    x = pd.DataFrame(rows)
    x.to_csv(T / "farm_validation.csv", index=False)
    x["change_error"] = x.change_storage_mm - x.change_probe_storage_mm
    y = x.groupby(["year", "demand"]).median(numeric_only=True)
    y["fits"] = x.groupby(["year", "demand"]).size()
    y.to_csv(T / "validation_groups.csv")

    ev = pd.DataFrame(storms)
    ev.to_csv(T / "rain_windows.csv", index=False)

    daily = pd.concat(these)
    daily["period"] = daily.date.str[:7]
    cols = [c for c in daily if c not in ["idx", "period", "date"]]
    # Match measured dates within each response before monthly aggregation.
    for a, b in zip(["eta_mm"] + sim, ["ETc_original"] + theta):
        daily.loc[daily[b].isna(), a] = np.nan
    m = daily.groupby(["idx", "period"])[cols].mean()
    m.to_csv(T / "monthly_profiles.csv")
    o = raw.loc["2021-01-01":"2024-12-31", ["rain_mm", "et0_station_mm"]].copy()
    o.groupby(o.index.str[:7]).sum().groupby(lambda s: int(s[5:7])).mean().to_csv(
        T / "orchard_climate.csv", index_label="month"
    )
