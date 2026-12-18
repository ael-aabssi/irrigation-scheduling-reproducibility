"""Convert local ERA5 archive responses to daily fields. No network access."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def convert(record, hourly=False):
    unit = record["daily_units"]
    if (
        record["utc_offset_seconds"] != 0
        or unit["precipitation_sum"] != "mm"
        or unit["et0_fao_evapotranspiration"] != "mm"
    ):
        raise ValueError("Expected UTC and daily depths in mm")
    d = pd.DataFrame(record["daily"]).set_index("time")
    d.index = pd.to_datetime(d.index)
    if d.empty or not d.index.equals(pd.date_range(d.index[0], d.index[-1])):
        raise ValueError("Invalid daily grid")
    d = d[["precipitation_sum", "et0_fao_evapotranspiration"]].astype(float)
    d.columns = ["rain_mm", "et0_mm"]
    d.index.name = "date"
    if not np.isfinite(d).all().all() or (d < 0).any().any():
        raise ValueError("Missing or negative water depth")
    if hourly:
        u = record["hourly_units"]
        if u["wind_speed_10m"] != "m/s" or u["relative_humidity_2m"] != "%":
            raise ValueError("Expected wind in m/s and humidity in percent")
        h = (
            pd.DataFrame(record["hourly"])
            .set_index("time")[["wind_speed_10m", "relative_humidity_2m"]]
            .astype(float)
        )
        h.index = pd.to_datetime(h.index)
        if (
            not h.index.equals(pd.date_range(d.index[0], periods=24 * len(d), freq="h"))
            or not np.isfinite(h).all().all()
            or h.wind_speed_10m.min() < 0
            or not h.relative_humidity_2m.between(0, 100).all()
        ):
            raise ValueError("Each UTC day needs 24 valid hours")
        d["u2_m_s"] = h.wind_speed_10m.resample("D").mean() * 4.87 / np.log(67.8 * 10 - 5.42)
        d["rhmin_pct"] = h.relative_humidity_2m.resample("D").min()
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--hourly", action="store_true", help="Include wind and relative humidity for transfer"
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if any(x.resolve().is_relative_to(root) for x in [*args.sources, args.out]):
        p.error("Use a separate directory outside the code checkout")
    blocks = []
    grids = set()
    for source in args.sources:
        obj = json.loads(source.read_text(encoding="utf-8"))
        grids.add(tuple(obj[k] for k in ("latitude", "longitude", "elevation")))
        blocks.append(convert(obj, args.hourly))
    frame = pd.concat(blocks).sort_index()
    if len(grids) != 1 or not frame.index.equals(pd.date_range(frame.index[0], frame.index[-1])):
        p.error("Use consecutive daily blocks from a single grid point")
    frame.to_csv(args.out, mode="x")


if __name__ == "__main__":
    main()
