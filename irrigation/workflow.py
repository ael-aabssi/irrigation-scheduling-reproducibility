"""Portable study workflow. All generated records stay in a separate work directory."""

from dataclasses import dataclass
from itertools import product
import hashlib, json
import pandas as pd

from . import data, train
from .episodes import Inputs
from .fit import fit, versions
from .score import compare
from .evaluate import context, simulate
from .sensitivity import variants, sensitivity
from .validation import validate


@dataclass(frozen=True)
class Fold:
    evaluation_year: int
    structure: str
    demand: str


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def pin(folder, paths):
    return {str(p.relative_to(folder).as_posix()): digest(p) for p in paths}


def verify(folder, record):
    for key, val in record.items():
        f = (folder / key).resolve()
        if not f.is_relative_to(folder.resolve()) or digest(f) != val:
            raise ValueError("Local run inputs have changed")


def fit_panel(work, d, cfg, demo):
    directory = work / "fits"
    directory.mkdir(exist_ok=True)
    rows = []
    jobs = [(2024, ("linear", "ET", 0.01))] if demo else product(data.YEARS, versions())
    for year, (shape, flux, w) in jobs:
        name = f"{shape}_{flux}_{w}"
        folder = directory / f"{year}_{name}"
        folder.mkdir(exist_ok=True)
        if not (folder / "complete.json").exists():
            print("Calibrating", year, name, flush=True)
            params, replay = fit(d, cfg, year, shape, flux, w)
            write(folder / "fit.json", params)
            replay.to_csv(folder / "replay.csv", index_label="date")
            write(
                folder / "complete.json", pin(folder, [folder / "fit.json", folder / "replay.csv"])
            )
        verify(folder, json.loads((folder / "complete.json").read_text()))
        params = json.loads((folder / "fit.json").read_text())
        replay = pd.read_csv(folder / "replay.csv", parse_dates=["date"], index_col="date")
        group = "low" if params["kcb"]["grossissement"] < 0.4 else "high"
        rows.append((Fold(year, name, group), params, replay))
    validate(d, rows, work)
    write(directory / "index.json", pin(directory, sorted(directory.glob("*/complete.json"))))
    return rows


def models(work, demo):
    out = work / "models"
    verified = json.loads((out / "weights.json").read_text())
    verify(out, verified)
    expected = [
        (arm, seed) for arm in ("ppo", "hybrid") for seed in ([101] if demo else range(101, 111))
    ]
    if set(verified) != {f"{arm}_{seed}/final.pt" for arm, seed in expected}:
        raise ValueError("Incorrect weight manifest")
    return {k: train.load_policy(out / f"{k[0]}_{k[1]}/final.pt") for k in expected}


def training(work, inputs, demo, selection):
    out = work / "models"
    out.mkdir(exist_ok=True)
    if (out / "weights.json").exists():
        models(work, demo)
        return
    expected = []
    for arm in ("ppo", "hybrid"):
        for seed in [101] if demo else range(101, 111):
            name = f"{arm}_{seed}"
            p = out / name
            if not (p / "complete.json").exists():
                print("Training", name, flush=True)
                # Never overwrite a partial or complete run.
                train.train(inputs, arm, *selection[arm], seed, p, quick=demo)
                write(p / "complete.json", pin(p, [p / "final.pt", p / "history.csv"]))
            verify(p, json.loads((p / "complete.json").read_text()))
            expected.append(p / "final.pt")
    write(out / "weights.json", pin(out, expected))
    pd.concat([pd.read_csv(p.parent / "history.csv") for p in expected]).to_csv(
        work / "learning.csv", index=False
    )


def farm_row(c, replay):
    d = replay.iloc[7:]
    return dict(
        T_mm=d.t_mm.sum(),
        E_mm=d.e_mm.sum(),
        D_mm=d.dp_mm.sum(),
        end_mm=d.storage_mm.iloc[-1],
        stress_days=int((d.ks < 1).sum()),
        applied_mm=c["farm"].sum(),
    )


def cell(c, nets, tag, pulse, raw, save_daily=False):
    runs = []
    pairs = []
    excluded = []
    daily = []
    keep = {}
    fixed = {}

    def pair(run, seed, comp, s, store, label):
        if (run, seed) in store and (comp, s) in store:
            pairs.append(
                dict(
                    test=label,
                    run=run,
                    seed=seed,
                    comparator=comp,
                    **compare(store[run, seed], store[comp, s]),
                )
            )

    if tag == "access":
        arms = [("mpc", 0), ("limited", 0)] + [x for x in nets if x[0] == "hybrid"]
        arms += [("rounded", s) for k, s in nets if k == "hybrid"]
    elif tag.startswith("noise"):
        arms = [("mpc", 0), *nets]
    else:
        arms = [("Kc", 0), ("monthly", 0), ("mpc", 0), *nets]
    if tag == "fixed":
        settings = variants(c)
    cap = {"observed_cap": c["observed_max"], "cap12": 12.0}.get(tag, 16.0)
    for arm, seed in arms:
        net = nets.get(("hybrid" if arm == "rounded" else arm, seed))
        try:
            v, df = simulate(c, arm, net, pulse, raw, cap=cap, instant=tag == "wetting")
        except ValueError as exc:
            if str(exc) not in (
                "incompatible remaining quota",
                "No executable plan",
                "Infeasible quota or non-finite proposal",
            ):
                raise
            excluded.append(dict(arm=arm, seed=seed, reason=str(exc)))
            continue
        runs.append(dict(arm=arm, seed=seed, **v))
        keep[arm, seed] = v
        if save_daily:
            daily.append(df.assign(arm=arm, seed=seed))
        if tag == "fixed":
            for label, item in sensitivity(c, settings, df, v):
                fixed.setdefault(label, {})[arm, seed] = item
    for arm, seed in nets:
        if tag == "access":
            if arm == "hybrid":
                pair(arm, seed, "limited", 0, keep, tag)
                pair(arm, seed, "rounded", seed, keep, tag)
            continue
        for other in ["monthly", "Kc", "mpc"] + (["ppo"] if arm == "hybrid" else []):
            pair(arm, seed, other, seed if other == "ppo" else 0, keep, tag)
        if arm == "hybrid":
            for label, results in fixed.items():
                pair(arm, seed, "mpc", 0, results, label)
    if tag == "access":
        pair("limited", 0, "mpc", 0, keep, tag)
    return runs, pairs, excluded, daily


def evaluate(work, src, d, inputs, folds, mode, demo=False, save_daily=False):
    nets = models(work, demo)
    site_names = data.SITES if mode == "transfer" else ["Station"]
    if mode == "transfer":
        orig = work / "station"
        verify(orig, json.loads((orig / "finished.json").read_text()))
    scenarios = ["original"]
    if mode == "explore":
        scenarios = [
            "access",
            "wetting",
            "noise712",
            "noise713",
            "noise714",
            "observed_cap",
            "cap12",
            "fixed",
        ]
    settings = (
        [(False, 1.0)]
        if demo or mode == "explore"
        else [(False, 1.0), (True, 1.0), (False, 0.5), (False, 1.5)]
    )
    root = work / mode
    root.mkdir(exist_ok=True)
    paths = []
    for site in site_names:
        grid = None if site == "Station" else data.climate(src, site)
        for idx, (spec, params, replay) in enumerate(folds):
            for cut, (raw, pulse), tag in product([20] if demo else data.CUTS, settings, scenarios):
                key = dict(
                    site=site,
                    structure=spec.structure,
                    year=spec.evaluation_year,
                    demand=spec.demand,
                    cut=cut,
                    pulse=pulse,
                    reading="raw" if raw else "filtered",
                    scenario=tag,
                )
                ident = f"{site}_{idx}_{cut}_{pulse}_{int(raw)}_{tag}"
                folder = root / "cells" / ident
                record = folder / "complete.json"
                paths.append(record)
                if record.exists():
                    verify(folder, json.loads(record.read_text()))
                    continue
                local = inputs
                if tag.startswith("noise"):
                    local = Inputs(
                        inputs.weather, inputs.panel, inputs.farm, inputs.cfg, int(tag[-3:])
                    )
                c = context(d, params, replay, local, cut, grid)
                folder.mkdir(exist_ok=True, parents=True)
                runs, pairs, errors, daily = cell(c, nets, tag, pulse, raw, save_daily)
                if errors and pulse == 1.0 and tag == "original":
                    raise ValueError("Infeasible primary quota")
                out = []
                for name, records in [("runs", runs), ("paired", pairs), ("exclusions", errors)]:
                    if not records:
                        continue
                    dest = folder / (name + ".csv")
                    frame = pd.DataFrame(records).assign(**key)
                    if name == "runs":
                        frame = frame.assign(
                            **{"farm_" + k: v for k, v in farm_row(c, replay).items()}
                        )
                        frame = frame.assign(
                            observed_max=c["observed_max"],
                            rain_mm=c["weather"][7:, 3].sum(),
                            et0_mm=c["weather"][7:, 0].sum(),
                            skip_days=sum(
                                any(c["weather"][i - 3 : i, 3] >= c["threshold"][i - 3 : i])
                                for i in range(7, len(c["weather"]))
                            ),
                        )
                    frame.to_csv(dest, index=False)
                    out.append(dest)
                if daily:
                    file = folder / "daily.csv.gz"
                    pd.concat(daily).to_csv(file, index=False)
                    out.append(file)
                write(record, pin(folder, out))
                if len(paths) % 5 == 0:
                    print(mode, len(paths), "cells", flush=True)
    # Collect only files listed by the completed cells of this analysis.
    for name in ("runs", "paired", "exclusions"):
        parts = [
            pd.read_csv(p.parent / (name + ".csv"), float_precision="round_trip")
            for p in paths
            if name + ".csv" in json.loads(p.read_text())
        ]
        z = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["reason"])
        z.to_csv(root / (name + ".csv.gz"), index=False)
    write(root / "finished.json", pin(root, paths + sorted(root.glob("*.csv.gz"))))
