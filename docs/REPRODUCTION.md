# Reproducing the simulations

This distribution implements the final controller comparison, its sensitivity analyses and the climate experiment. It starts with standard daily tables and a model configuration. It does not include the original records, embargoed site information, fitted parameters, training logs, timestamp receipts or manuscript production files. It does not create a new registration.

## Software check without access to the observations

Use the [installation instructions](../README.md) first. Python 3.14 on Windows with CPU PyTorch was used for the local check. [requirements-tested.txt](../requirements-tested.txt) records the versions of the numerical packages. Install the CPU build of PyTorch first and use this file in place of `requirements.txt` if matching wheels are available. Record the Python version, package versions, CPU and operating system with any new analysis. Floating-point ties, optimiser convergence and stochastic training may vary by platform.

```sh
python -m unittest discover -s tests -v
python -m irrigation demo --out ../example-run --daily
python -m irrigation report --out ../example-run
```

The demo creates a new isolated directory. It runs one 2024 calibration with a linear probe correction and ET adjustment, one 20% budget, two short 448-transition training runs with seed 101, one development case and the full set of policy types. It bypasses model selection and runs the sensitivity checks and five weather series on generated inputs. The final command checks the consolidated files and rebuilds the report. It can be repeated. The example produces one synthetic figure. The complete analysis produces the station and supplementary figures.

The tests cover the budget projection, end-of-year quota, skip rule, leap year, bounded policy action, hourly conversion, calibrated water balance, paired comparison, panel construction, file changes and the three-day search against enumeration. A complete generated development season also checks that the annual quota is met.

### Scope of the local checks

Before packaging, the portable calculations were compared locally with the study archive. The 500 development cases and the sampled sensor error sequence matched. Recalibration reproduced the comparable daily numerical fields in all 40 simulation folds within an absolute tolerance of 0.0000001 in each field’s units.

Two further checks used the saved study policies. One used station weather and one used the adjusted Triffa series. In each case the three deterministic schedules and 20 learned schedules reproduced applied water, transpiration, evaporation, drainage, final storage and the four stage totals within 0.0000001 mm. These checks covered the replay calculations. They did not repeat the full training campaign. The private inputs and weights used for this comparison remain outside the package.

## Independent run with authorised data

Only proceed with the [required daily files](INPUTS.md). Use an access-controlled working directory. Keep the checkout, inputs and run directory separate. The names below are examples. Run from the project root without Python optimisation flags, so numerical checks stay active.

```sh
python -m irrigation fit      --inputs ../authorised-inputs --out ../study-run
python -m irrigation tune     --inputs ../authorised-inputs --out ../study-run
python -m irrigation train    --inputs ../authorised-inputs --out ../study-run
python -m irrigation station  --inputs ../authorised-inputs --out ../study-run
python -m irrigation explore  --inputs ../authorised-inputs --out ../study-run
python -m irrigation transfer --inputs ../authorised-inputs --out ../study-run
python -m irrigation report   --out ../study-run
```

This is a long CPU workload. Allow several days or more depending on the machine. Run one stage at a time. To retain every daily policy decision add `--daily` consistently to the first six commands. The files can be large and contain sensitive derivatives. Reporting uses the aggregated run files and does not require daily exports.

| Command | Main operation | Private files to inspect |
| --- | --- | --- |
| `fit` | Four omitted periods × ten calibrations, farm replay and validation | `fits/index.json`, `farm_validation.csv`, `rain_windows.csv` |
| `tune` | Three tracking strengths, then 24 policy runs scored on the same 500 cases | `development/tracking.csv`, `tuning.csv` and `selection.json` in that directory |
| `train` | Ten final seeds of each policy with learning curves | `models/weights.json` and `learning.csv` |
| `station` | Four operating settings × 40 fits × five budgets | `station/runs.csv.gz`, `paired.csv.gz` and `exclusions.csv.gz` in that directory |
| `explore` | Control access, wetting, noise, upper bounds and fixed-dose tests | `explore/paired.csv.gz` and the corresponding runs and exclusions |
| `transfer` | Repeat station settings with five weather series | `transfer/paired.csv.gz`, `weather.json` |
| `report` | Assemble numerical summaries and figures | `tables/` and `figures/` |

### Counts and integrity checks

The primary setting uses filtered observations and a 1 mm minimum pulse. Other settings use raw observations at 1 mm or filtered observations at 0.5 and 1.5 mm. Each cell has three deterministic schedules and two learned arms with ten seeds each. There are 800 station cells and 4,000 transfer cells. The primary station comparison contains 200 cells, 4,600 schedules and 2,000 paired hybrid versus seasonal MPC results. The 2025 record is incomplete. Display it separately when comparing periods.

The code stores SHA-256 hashes of the inputs and source modules in `run.json`. It checks the fitted files, model weights and completed simulation cells before reuse. Climate transfer verifies the station outputs first. Hashes detect accidental changes. They cannot establish when the work was done. A rerun cannot recreate the historical timestamps.

If an input, setting or source module changes, start a new run directory. When a stage with completed cell records is interrupted, repeat that stage with the same arguments. Keep the earlier directory if tuning or a training seed was interrupted. The portable workflow does not restore partially trained networks. Start a fresh run for that situation. A different tracking or policy selection stops progression to the fixed study comparison. Check input preparation, software versions and numerical precision before interpreting the difference.

## Tracing a result

| Files under `tables/` | Use |
| --- | --- |
| `T1_station`, `T2_decisions` | Main pair counts, flux differences and the decision-access controls |
| `T3_S3_validation`, `monthly_profiles`, `rain_windows` | Replay skill against the probe and lysimeter and response to rain |
| `T4_quotas`, `T5_operation` | Applied water, realised cuts and operating diagnostics |
| `T6_filter_pulse`, `T7_caps` | Observation filter, minimum pulse and dose limits |
| `T8_weather`, `contrasts` | Weather sensitivity and changes in the sign of a contrast |
| `S1_period_budget`, `S2_by_cut`, `S4_farm` | Periods, budgets and the replay of recorded practice |
| `S5_by_demand`, `S6_by_seed`, `S6_by_version`, `S6_margins` | Fitted demand, seed, calibration and margin sensitivity |
| `contrast_by_cut`, `contrast_sensitivity`, `contrast_by_fit` | Stage differences and fixed-dose simulations |

Each name denotes a CSV file. In paired summaries, `A` counts wins for `run` and `B` counts wins for `comparator`. Read `ties`, `tradeoffs`, the four stage differences and end storage together. The columns ending in `_net` and `_fragile` are exploratory. A negative `delta_T_mm` means the candidate transpired less. The [methods](METHODS.md) give the signs and decision thresholds.

For a complete run, `plots.py` renders seven main and two supplementary figures in PNG, TIFF, PDF and EPS. Raster study figures use 600 dpi. The site schematic omits identifying location details. All generated figures from authorised data remain private until cleared for release.

## Code map

- `data.py`, `weather.py` and `episodes.py` prepare inputs, development cases and daily episodes.
- `soil.py` defines the balance. `kernel.py` accelerates calibration. `fit.py` checks the accelerated trajectories against the daily implementation and `validation.py` compares replays with observations.
- `mpc.py`, `train.py` and `evaluate.py` implement schedule feasibility, policy training and closed-loop simulations.
- `sensitivity.py` replays unchanged dose sequences under alternative physical assumptions.
- `score.py`, `report.py` and `plots.py` implement paired decisions, summaries and figures.
- `workflow.py` and `__main__.py` connect the stages and check the local file manifests.
