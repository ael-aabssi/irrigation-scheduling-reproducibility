"""Pair counts, empirical ranges and numerical inputs for the manuscript displays."""

import json
import pandas as pd
from .workflow import verify
from .score import STAGES


def aggregate(df, keys, margins=(2,)):
    rows = []
    for key, g in df.groupby(keys):
        base = dict(zip(keys, key if isinstance(key, tuple) else [key]))
        for m in margins:
            r = dict(base, margin=m, n=len(g))
            w = g[f"dominance_{m}mm"]
            for label, k in [
                ("candidate", "A"),
                ("control", "B"),
                ("tie", "ties"),
                ("trade-off", "tradeoffs"),
            ]:
                r[k] = int((w == label).sum())
            assert r["n"] == sum(r[k] for k in ["A", "B", "ties", "tradeoffs"])
            for k, who in [("A", "candidate"), ("B", "control")]:
                r[k + "_net"] = (g[f"exploratory_net_positive_{m}mm"] == who).sum()
                r[k + "_fragile"] = ((w == who) & g[f"fragile_stage_gain_{m}mm"].eq(True)).sum()
                r[k + "_start_ok"] = (g[who + "_end_minus_start_mm"] >= -m).sum()
                r[k + "_storage_fail"] = (
                    (1 if k == "A" else -1) * g.end_storage_vs_control_mm < -m
                ).sum()
            for k in [
                "delta_T_mm",
                "storage_drawdown_contribution_mm",
                "avoided_B3_evaporation_conditional_mm",
                "avoided_drainage_mm",
                "end_storage_vs_control_mm",
                "delta_return_mm",
            ]:
                r[k] = g[k].mean()
            for n, stage in zip(["winter", "spring", "enlarge", "mature"], STAGES):
                r["delta_" + n] = g[stage + "_delta_T_mm"].mean()
            r.update(
                delta_T=r["delta_T_mm"],
                mpc_win=r["B"] if base.get("comparator") == "mpc" else None,
                delta_E=-r["avoided_B3_evaporation_conditional_mm"],
                delta_D=-r["avoided_drainage_mm"],
            )
            rows.append(r)
    return pd.DataFrame(rows)


def primary(d):
    return d[(d.pulse == 1) & (d.reading == "filtered")]


def report(work):
    demo = json.loads((work / "run.json").read_text())["demo"]
    tables = work / "tables"
    tables.mkdir(exist_ok=True)
    for mode in ("station", "explore", "transfer"):
        directory = work / mode
        verify(directory, json.loads((directory / "finished.json").read_text()))

    def load(mode, file):
        return pd.read_csv(work / mode / (file + ".csv.gz"), float_precision="round_trip")

    def save(df, name):
        df.to_csv(tables / (name + ".csv"), index=False)

    s = load("station", "paired")
    a = load("station", "runs")
    e = load("explore", "paired")
    t = load("transfer", "paired")
    q = primary(s)
    f = primary(a)
    fields = ["run", "comparator"]
    key = ["site"] + fields
    save(aggregate(q, key), "T1_station")
    contrasts = pd.concat([q, e], ignore_index=True)
    main = contrasts.loc[
        (contrasts.run == "hybrid") & contrasts.comparator.isin(["mpc", "limited", "rounded"])
    ]
    keys = ["test"] + fields
    comp = aggregate(main, keys)
    save(comp, "T2_decisions")
    g = pd.read_csv(work / "validation_groups.csv")
    save(g, "T3_S3_validation")
    base = f[f.arm == "mpc"].copy()
    base["correction"] = base.structure.str.rsplit("_", n=2).str[-2]
    save(
        base.groupby(["cut", "correction"])
        .agg(
            n=("realised_cut_pct", "size"),
            quota=("applied_mm", "mean"),
            mean=("realised_cut_pct", "mean"),
            low=("realised_cut_pct", "min"),
            high=("realised_cut_pct", "max"),
        )
        .reset_index(),
        "T4_quotas",
    )
    save(f.groupby("arm").mean(numeric_only=True).reset_index(), "T5_operation")
    save(aggregate(s, ["reading", "pulse"] + fields, (1, 2, 5)), "T6_filter_pulse")
    cap = pd.concat([f, load("explore", "runs").query("scenario in ['cap12','observed_cap']")])
    save(
        cap.groupby(["scenario", "arm"])
        .agg(T=("T_mm", "mean"), upper=("observed_max", "max"))
        .reset_index(),
        "T7_caps",
    )
    z = pd.concat([q, primary(t)])
    climate = aggregate(z, key)
    k = ["year", "structure", "cut", "seed"]
    y = z[(z.run == "hybrid") & (z.comparator == "mpc")]

    def reversals(site):
        control = {"Souss-Massa": "Station", "Triffa_adjusted": "Triffa"}.get(site, "Souss-Massa")
        paired = y[y.site == site].merge(y[y.site == control], on=k, validate="one_to_one")
        assert len(paired) == len(y[y.site == site])
        return int((paired.delta_T_mm_x * paired.delta_T_mm_y < 0).sum())

    w = pd.concat([f, primary(load("transfer", "runs"))])
    forcing = w[w.arm == "mpc"].groupby("site")[["rain_mm", "et0_mm", "skip_days"]].mean()
    forcing["reversals"] = [reversals(site) if site != "Station" else 0 for site in forcing.index]
    save(climate.merge(forcing, on="site"), "T8_weather")
    save(climate, "contrasts")
    station = q[(q.run == "hybrid") & (q.comparator == "mpc")]
    save(aggregate(station, ["year", "cut"] + fields), "S1_period_budget")
    wins = station.dominance_2mm.eq("control")
    consistency = [
        dict(unit="/".join(keys), groups=len(group), all_mpc=int(group.all().sum()))
        for keys in (["year", "cut", "seed"], ["year", "cut"])
        for group in [wins.groupby([station[k] for k in keys])]
    ]
    save(pd.DataFrame(consistency), "consistency")
    for col, name in [
        ("cut", "S2_by_cut"),
        ("demand", "S5_by_demand"),
        ("seed", "S6_by_seed"),
        ("structure", "S6_by_version"),
    ]:
        save(aggregate(main, keys + [col]), name)
    save(aggregate(main, keys, (1, 2, 5)), "S6_margins")
    f = f.copy()
    mapping = {
        "T": "T_mm",
        "E": "E_mm",
        "D": "D_mm",
        "end": "end_mm",
        "stress": "stress_days",
        "total": "applied_mm",
    }
    for name, col in mapping.items():
        f[name] = f[col]
        f["vf_" + name] = f[col] - f["farm_" + col]
    means = f.groupby(["cut", "arm"]).mean(numeric_only=True).reset_index()
    save(means, "S4_farm")
    save(means, "farm_comparison")
    save(
        pd.DataFrame([dict(metric=n, mean=base["farm_" + k].mean()) for n, k in mapping.items()]),
        "farm_mean",
    )
    stage = main[(main.comparator == "mpc") & main.test.isin(["original", "observed_cap"])]
    save(aggregate(stage, keys + ["cut"]).rename(columns={"test": "scenario"}), "contrast_by_cut")
    fixed = main[main.test.str.startswith("fixed_")].copy()
    fixed["scenario"] = fixed.test.str.removeprefix("fixed_")
    save(aggregate(fixed, ["scenario"] + fields), "contrast_sensitivity")
    save(aggregate(fixed, ["scenario", "structure"] + fields), "contrast_by_fit")
    for file in ("monthly_profiles", "orchard_climate", "rain_windows"):
        (tables / (file + ".csv")).write_bytes((work / (file + ".csv")).read_bytes())
    save(
        pd.read_csv(work / "learning.csv").rename(
            columns={"mean_return_mm": "score", "transitions": "steps"}
        ),
        "learning",
    )
    if not demo:
        assert len(station) == 2000 and len(primary(t)) == 70000
        assert len(load("station", "runs")) + len(load("station", "exclusions")) == 18400
        assert len(load("transfer", "runs")) + len(load("transfer", "exclusions")) == 92000
    print("Synthetic software test only." if demo else "Independent local analysis.")
    print("Wrote", len(list(tables.glob("*.csv"))), "numerical summaries.")
    print(
        comp[["test", "comparator", "n", "delta_T_mm", "A", "B", "ties", "tradeoffs"]]
        .round(4)
        .to_string(index=False)
    )
    from .plots import plot

    plot(work, demo)
