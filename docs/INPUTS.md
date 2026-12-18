# Preparing the daily series

Run `python -m irrigation inputs --out ../example-inputs` from the checkout to see a complete set of generated files. Use a new directory. The examples demonstrate column order, units and missing values. Their values come from mathematical functions and a seeded random generator.

## Directory layout

All CSV files use UTF-8, comma separators, a header and decimal points. Use ISO calendar dates (`YYYY-MM-DD`). Include one row per calendar day in chronological order, including 29 February. All intervals below include both endpoints. Leave missing numeric values empty. Convert all instrument units before export. Remove site names, equipment identifiers and locations from the working files wherever possible.

| File | Dates | Required values besides `date` |
| --- | --- | --- |
| `station.csv` | 2021-01-01 to 2025-12-01 | Station weather, probes, water fluxes and two flags |
| `model.json` | One configuration | Canopy cover, height, wetted fraction and crop coefficients |
| `training_grid.csv` | 1991-01-01 to 2021-12-31 | `et0_mm,rain_mm` |
| `Souss-Massa.csv`, `Haouz.csv`, `Tadla.csv`, `Triffa.csv` | 2022-01-01 to 2025-12-01 | Four weather fields for each grid point |
| `paired_et0.csv` | Valid pairs from 2012–2021 | `station_mm,grid_mm` on unique matched dates |

The first three files support calibration, training and station runs. The final five files enter at climate transfer. The study stops on 1 December 2025. A partial period must stay partial.

## Station and orchard fields

| Field | Meaning and checks |
| --- | --- |
| `et0_mm` | Daily FAO reference evapotranspiration in mm/day |
| `u2_m_s` | Mean wind speed at 2 m in m/s |
| `rhmin_pct` | Daily minimum relative humidity at 2 m in percent, from 0 to 100 |
| `rain_mm` | Daily rainfall in mm/day |
| `theta_30,theta_60,theta_120` | Volumetric water content at 30, 60 and 120 cm, as fractions in m³/m³ |
| `irrigation_mm` | Recorded irrigation in mm/day, including explicit zeros |
| `etc_lys_mm,perc_lys_mm` | Lysimeter evapotranspiration and percolation in mm/day |
| `interpolated` | 1 for interpolated station weather, 0 otherwise |
| `absent` | 1 exactly when the irrigation value is missing, 0 otherwise |

Start from quality-controlled station weather, aligned to the orchard calendar and complete on every date. Document upstream gap filling in the private working record. The code requires non-negative depths. Retain missing probe readings, lysimeter readings and irrigation as blanks. A missing irrigation value contributes zero to the model input and is excluded from the matched flux calculation. A measured zero remains a measurement. The first seven days of each period must contain all three probe values and irrigation. Provide the original measurements before any scenario corrections.

The configuration contains four keys. Use `cover` for the fraction covered by the canopy, `height_m` for plant height in metres, `initial_fw` for the starting wetted fraction in [0.2, 0.6], and `kc` for an array of six dimensionless crop coefficients. The order is winter induction, flowering, fruit set, cell division, fruit enlargement and maturation. Use the authorised orchard settings to reproduce the study.

## Gridded weather

The weather inputs come from ERA5 through [Open-Meteo’s historical weather service](https://open-meteo.com/en/docs/historical-weather-api). Keep the coordinates and original responses in the private workspace. For each location, use the ERA5 model, nearest grid cell, UTC days, no elevation adjustment, daily precipitation sum and daily FAO reference ET. For transfer, include hourly 10 m wind speed in m/s and 2 m relative humidity in percent. Archive the original provider response and retrieval date privately. An updated reanalysis download can differ from an earlier extraction.

The optional converter reads local JSON responses. It accepts consecutive blocks from the same point. It checks dates and units and writes only the daily fields. For example, run the following commands from the repository with your own paths.

```sh
python -m irrigation.weather ../private/grid.json --out ../authorised-inputs/training_grid.csv
python -m irrigation.weather ../private/point-a.json ../private/point-b.json --hourly --out ../authorised-inputs/Haouz.csv
```

The converter takes the daily minimum of 24 humidity values. It converts mean 10 m wind to 2 m wind by multiplying by `4.87 / ln(67.8 × 10 − 5.42)`. It rejects missing hours or duplicate dates. Keep the unadjusted ET values in the CSV files. The code applies the ratios during the run.

## Pre-evaluation weather adjustments

**Training and development.** For each calendar month the code divides summed 2021 station ET by gridded ET over the same non-interpolated days. It applies those ratios to 1991–2020. Mean monthly station wind and humidity from 2021 supply the other atmospheric inputs. One overlap year limits the precision of these adjustments.

**Triffa sensitivity.** Use daily station and grid reference ET in mm/day. In the study, the station had to fall within 40 km and 200 m elevation difference of the selected point. Screen upstream for valid station ET and direct, quality-controlled observations of temperature and humidity extremes, radiation and wind. Exclude gap-filled inputs. For each calendar month the code uses at least 25 paired dates with non-negative station ET and positive grid ET. It multiplies Triffa ET by the ratio of the station sum to the grid sum. It leaves rain, wind and humidity unchanged. This produces a fifth weather series. No other transfer point uses this adjustment.

Coordinates, the original provider files and local instrument exports are excluded. A researcher using a different point or another station can repeat the workflow, but the resulting experiment will differ from the study.
