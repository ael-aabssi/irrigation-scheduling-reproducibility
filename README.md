# Irrigation timing under a fixed water budget in a simulated Moroccan clementine orchard

**Anass El-Aabssi and Abdelhadi Assir**

EMIT Laboratory, Hassan First University, Settat, Morocco

When two schedules apply the same amount of water, a gain in summer transpiration may come at the expense of spring growth or leave less soil water for the next season. This code compares schedules by growth stage and checks the water balance behind each difference.

The study compares a crop coefficient rule, a historical monthly profile, seasonal model predictive control (MPC), proximal policy optimisation (PPO) and PPO–MPC. All five use the same daily operating rules. The simulator represents a clementine orchard in the Taroudant area of Morocco.

## Run the public example

Use a fresh virtual environment with Python 3.12–3.14. Run the commands from this directory. On Windows, activate with `.venv\Scripts\Activate.ps1`. On Linux or macOS, use `source .venv/bin/activate`.

```sh
python -m venv .venv
```

After activation, install the CPU build of PyTorch and the other dependencies.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m irrigation demo --out ../synthetic-run
```

Choose a new output directory outside this checkout. The first run compiles the water balance calculations and can take several minutes. The example generates its own weather and observations locally. It needs no accounts, keys or external data downloads once the packages are installed.

Open `../synthetic-run/figures/synthetic.png` to see how the hybrid and seasonal MPC differ across four growth stages. Inspect `tables/T1_station.csv` in the same run for the flux breakdown. The example uses one calibration fold, one budget and two short training runs. **Its results are artificial and cannot be quoted as estimates for the orchard.**

## Reproduction guide

| Task | Where to start |
| --- | --- |
| Prepare daily inputs and convert local weather files | [Input specification](docs/INPUTS.md) |
| Check the scenarios, operating rules and dominance test | [Methods and decisions](docs/METHODS.md) |
| Repeat the study with authorised inputs and interpret the outputs | [Reproduction workflow](docs/REPRODUCTION.md) |
| Inspect regression tests | [Benchmark tests](tests/test_benchmark.py) |

## Data access

AgroTech Association owns the station records supplied under a confidential collaboration. The farm observations are also confidential. The authors cannot distribute either dataset. This release excludes observations, site coordinates, calibration outputs, policy weights and original run files. The software starts from harmonised daily inputs. Reproducing the manuscript numbers requires authorised access to the underlying records and model settings.

Keep all real inputs and all outputs derived from them in a separate, access-controlled location. Do not attach records, logs, fitted parameters or run folders to issues or pull requests.

## Interpretation and credit

The comparisons measure simulated transpiration and storage at fixed water budgets. They do not establish yield effects, safe reductions in irrigation or performance on other farms. The transfer experiment changes the weather while retaining the same orchard model.

Anass El-Aabssi designed the study, prepared the data, developed the software, ran the experiments, analysed and checked the results, and prepared the figures and manuscript. Abdelhadi Assir supervised the research. The study received no funding. The authors declare no competing interests.

Use [CITATION.cff](CITATION.cff) to cite the software. Software release 1.0.0 implements the study’s amended v1.1 controller and v2 weather experiment. These protocol numbers refer to the experimental design.
