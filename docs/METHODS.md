# How the comparison works

## Reconstructing the orchard

The measured flux balance and the soil probe disagree across years. The simulations assume that the January recalibration corrects an offset accumulated during the preceding season. Soil texture and the wet-profile reference motivated this choice. A step introduced by the reset itself remains possible. Paired soil samples and simultaneous probe readings across a reset would help distinguish the explanations.

The three-layer model (B3) uses the FAO-56 dual crop coefficient approach with daily water accounting. Probe depths of 30, 60 and 120 cm represent layers 0.45, 0.45 and 0.60 m thick. Storage in mm is the sum of layer thickness in mm times volumetric water content. Every replay checks the daily identity

```text
storage change = rain + effective irrigation − evaporation − transpiration − drainage
```

For each evaluation period, calibration omits that period. It estimates median year-boundary steps using only boundaries whose two years are in the fitting data. The correction to a depth is the estimated step times the fraction accumulated since January. Daily flux corrections follow the same timing. The deficit is estimated on training days when all four measured fluxes are available.

| Probe adjustment over the season | Flux adjustment | Prior weights |
| --- | --- | --- |
| Linear | Reduce lysimeter ET or increase positive irrigation | 0.01 and 1 |
| Cumulative reference ET × stage crop coefficient | Reduce lysimeter ET or increase positive irrigation | 0.01 and 1 |
| September through December | Increase positive irrigation | 0.01 and 1 |

The autumn ET variant produced implausible zero ET targets and is excluded. Irrigation efficiency is fixed at one after the scenario correction. B3 fits six basal crop coefficients, a wilting point and the wetted fraction. It sets field capacity from the corrected training series at each depth. The ten fits per period are alternatives within the same model family. The demand groups split at a fitted fruit-enlargement basal coefficient of 0.40. Some folds use later years to fit an earlier evaluation period. They assess sensitivity to a held-out period and cannot demonstrate real-time forecast performance.

## Who sees which information

The first seven days establish a common state and use the same irrigation. The comparison starts on day eight. The controller receives simulated readings with jointly sampled seven-day error blocks from centred residuals of the 2021 probes (seed 711). Feedback normally uses the latest three readings. A raw-reading run checks sensitivity to lag. The monthly rule depends on past schedules and the crop coefficient rule uses previous weather. MPC uses a fixed internal model with a common crop demand profile. The fitted orchard parameters stay inside the simulator.

The monthly reference for each evaluation year uses prior complete calendar years and accounts for leap days. Each nominal reduction of 0, 20, 30, 40 or 50% applies to the reference budget. A nominal reduction is distinct from the realised difference against a replay of the farm record. After deducting the common warm-up water, all controllers must spend the remaining allowance exactly.

Each day the action layer reserves enough water for compulsory future doses and limits the remaining allocation to future delivery capacity. The primary minimum is a provisional 1 mm and the cap is 16 mm/day. A zero dose is available when rain on at least one of the three preceding days met the threshold. The station threshold is 2 mm. Gridded weather uses 4.7 mm to align skip opportunities in the overlap year. Physical rainfall remains unadjusted. Light rain can still change simulated evaporation. A projected action goes to the nearest feasible dose, with the smaller dose winning a distance tie.

## Training and control

The training weather covers 1991–2015. Each episode randomises demand, initial storage and soil parameters. The development panel combines five years (2016–2020), five budgets and 20 parameter draws (seed 909). The selection score is full-period transpiration minus the positive part of starting storage minus final storage. A schedule can spend storage above its starting level without a terminal charge.

Seasonal MPC searches a three-day horizon using the last available atmospheric inputs and zero forecast rain. Its score rewards transpiration and penalises storage depletion and departure from the cumulative monthly reference. The tracking grid is 0.25, 1 and 4. At equal mean score within 0.0000001 mm the weaker tracking weight wins. The study selected 0.25.

In the original v1.0 design, a proposal on the full daily range spent much of the quota in winter during development. The v1.1 amendment changed the proposal before renewed tuning. Both learned policies sample a unit Beta variable and propose twice that value times the daily reference. Their deterministic evaluations use the distribution mean. The likelihood uses the sampled action. Executed irrigation determines the state transition and reward. The hybrid adds a penalty for deviation from the feasible proposal to the MPC objective and retains the monthly tracking term.

Each policy has two 64-unit hidden layers. Training uses 100 updates of 2,048 transitions, 10 optimisation passes per update, batches of 64, discount 1, advantage decay 0.95 and a clipping interval of 0.8–1.2. Tuning crosses learning rates 0.0001 and 0.0003 with entropy coefficients 0 and 0.01. Each arm uses tuning seeds 11–13. The largest mean development return wins. Exact ties favour the smaller learning rate, then lower entropy. The study selected 0.0003 and zero entropy for both arms. The final runs use seeds 101–110. Learning curves include initialisation and every 20,480 transitions.

## Reading a paired comparison

All differences use candidate minus comparator unless the column explicitly refers to an avoided loss. Four stage groups cover winter induction, spring (flowering, fruit set and cell division), fruit enlargement and maturation. For a margin of 2 mm the candidate must meet all three conditions.

1. Each group loses at most 2 mm of transpiration.
2. At least one group gains **more than** 2 mm.
3. Final storage is at most 2 mm lower than the comparator’s.

The code checks both directions on unrounded values. A tie requires every group and final storage to fall within the margin. Other cases represent trade-offs. Results at 1 and 5 mm test sensitivity. Counts across fits and seeds describe the simulated cases. They do not count independent orchards.

The exploratory net-positive test also requires the whole-period gain to exceed the margin. The fragile flag identifies a qualifying stage gain at most 1 mm above the margin. The separate starting-storage check uses each schedule’s own initial state. That check and the training reward answer different questions from the registered comparison with another schedule’s final storage.

At equal applied water, rain and initial storage, the accounting check is

```text
extra transpiration = extra storage drawdown + avoided evaporation + avoided drainage
```

Savings attributed to evaporation depend on the surface-layer model. The post-evaluation checks vary surface parameters, wetting order, soil representation, error paths, dose access and capacity. Holding schedules fixed isolates the simulator response. Re-running controllers allows decisions to change. These checks remain separate from the primary results.

## Limits on interpretation

In the weather experiment, the orchard, quotas and policies remain fixed while weather changes after warm-up. Each series represents one sampling point. Local soil conditions, cultivar differences, yield and farmer behaviour were not evaluated across regions. Field measurements of plant water status, transpiration and evaporation would be needed before translating the simulated trade-offs into irrigation advice.
