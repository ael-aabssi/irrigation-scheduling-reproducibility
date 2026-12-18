"""Development and training episodes for the registered PPO comparison."""

from collections import deque

import numpy as np

from . import mpc
from .data import CENTRES
from .soil import make_bucket, stage_of


class Inputs:
    def __init__(self, weather, panel, farm, config, error_seed=711):
        self.panel, self.cfg = panel, config
        self.centres = CENTRES
        self.names = list(self.centres)
        monthly = farm.irrigation_mm.groupby(farm.index.month).mean()
        self.warm = farm.irrigation_mm.iloc[:7].to_numpy()
        self.years = {}
        for year, frame in weather.groupby(weather.index.year):
            stage = stage_of(frame.index)
            self.years[int(year)] = (
                frame[["et0_mm", "u2_m_s", "rhmin_pct", "precipitation_sum"]].to_numpy(),
                np.array([self.names.index(s) for s in stage]),
                frame.index.month.map(monthly).to_numpy(float),
            )
        assert set(self.years) == set(range(1991, 2021))
        theta = farm[["theta_30", "theta_60", "theta_120"]]
        r = theta - theta.rolling(3).mean()
        r = (r - r.mean()).to_numpy()
        blocks = np.array(
            [r[i : i + 7] for i in range(len(r) - 6) if np.isfinite(r[i : i + 7]).all()]
        )
        self.noise = np.concatenate(
            blocks[np.random.default_rng(error_seed).choice(len(blocks), 53)]
        )

    def random_case(self, rng):
        year = int(rng.integers(1991, 2016))
        cut = int(rng.choice([0, 20, 30, 40, 50]))
        fc = rng.uniform(0.27, 0.36, 3)
        wp, fw = rng.uniform(0.15, 0.22), rng.uniform(0.25, 0.50)
        low = rng.integers(2)
        kb = [
            (0.30 if low and k in ("grossissement", "maturation") else v) + rng.uniform(-0.05, 0.05)
            for k, v in self.centres.items()
        ]
        return (year, cut, fc, wp, fw, rng.uniform(0.7, 1), kb)

    def panel_case(self, row):
        assert 2016 <= row.weather_year <= 2020
        return (
            row.weather_year,
            row.cut_pct,
            [row.theta_fc_30, row.theta_fc_60, row.theta_fc_120],
            row.theta_wp,
            row.fw,
            row.initial_available_fraction,
            [getattr(row, "kcb_" + k) for k in self.names],
        )


class Episode:
    def __init__(self, inputs, case, hybrid):
        self.inputs, self.hybrid = inputs, hybrid
        year, self.cut, fc, wp, fw, fraction, self.kb = case
        self.weather, self.stages, weights = inputs.years[year]
        self.n = len(weights)
        self.closed = np.zeros(self.n, bool)
        self.base = np.array(list(inputs.centres.values()))
        self.quota = sum(weights) * (1 - self.cut / 100)
        self.ref = mpc.cumulative_reference(
            weights[7:], self.closed[7:], self.quota, sum(inputs.warm)
        )
        self.truth = make_bucket(inputs.cfg, np.array(fc), wp, fw, fraction)
        self.internal = make_bucket(inputs.cfg, [0.315] * 3, 0.185, 0.375, 0.85)
        self.start = sum(self.truth.s)
        self.observations, self.doses = deque(maxlen=3), deque(maxlen=3)
        self.spent = self.total_t = self.last30 = 0.0

        self.i = 0
        for d in inputs.warm:
            self.advance(d)
        self.warm_t = self.total_t

    def advance(self, dose):
        i = self.i
        et, wind, rh, rain = self.weather[i]
        stage = self.stages[i]
        self.internal.step(et, rain, dose, wind, rh, self.base[stage])
        row = self.truth.step(et, rain, dose, wind, rh, self.kb[stage])
        self.observations.append(
            np.array([row["theta_L" + str(j)] for j in (1, 2, 3)]) + self.inputs.noise[i]
        )
        self.doses.append(dose)
        self.spent += dose
        self.total_t += row["t_mm"]

        if i >= self.n - 30:
            self.last30 += dose
        self.i += 1
        return row["t_mm"]

    def state(self):
        i = self.i
        filtered = np.mean(self.observations, axis=0)
        b = self.internal
        b.s = np.clip(1000 * np.asarray(b.thick) * filtered, b.wp_mm, b.fc_mm).tolist()
        h = min(i + 3, self.n)
        self.lead_kb = self.base[self.stages[i:h]]
        self.past = self.weather[i - 3 : i, 3]
        self.forcing = self.weather[i - 1, :3]
        self.target = self.ref[h - 8]
        days = self.n - i - 1
        extended = [*self.past, 0.0, 0.0]
        eligible = [max(extended[j : j + 3]) >= 4.7 for j in range(min(3, days + 1))]
        self.bounds = mpc.intervals(
            self.quota - self.spent, days - sum(eligible[1:]), days, eligible[0]
        )
        # A common predictor trajectory uses the reference allocation as future dose.
        prediction = b.copy()
        forecast = []
        for j, kb in enumerate(self.lead_kb):
            idx = i + j - 7
            before = self.ref[idx - 1] if idx else sum(self.inputs.warm)
            d = self.ref[idx] - before
            row = prediction.step(self.forcing[0], 0.0, d, *self.forcing[1:], kb)
            forecast.extend(row["theta_L" + str(k)] for k in (1, 2, 3))
        while len(forecast) < 9:
            forecast.extend(forecast[-3:])
        return np.asarray(
            [
                *np.eye(6)[self.stages[i]],
                (days + 1) / 366,
                (self.quota - self.spent) / 1100,
                self.target / 1100,
                (self.target - self.spent) / 16,
                *np.array(self.doses) / 16,
                *filtered,
                *self.forcing / [10, 5, 100],
                *self.past / 30,
                *forecast,
            ],
            np.float32,
        )

    def step(self, request):
        proj = mpc.project(request, self.bounds)
        i = self.i
        dose = proj
        if self.hybrid:
            dose = mpc.choose(
                self.internal,
                self.forcing,
                self.lead_kb,
                self.quota - self.spent,
                self.spent,
                self.target,
                self.closed[i:],
                self.past,
                4.7,
                0.25,
                proposal=proj,
            )
        assert dose <= 16 + 1e-9 and (dose >= 1 - 1e-9 or (dose == 0 and max(self.past) >= 4.7))
        reward = self.advance(dose) + (self.warm_t if i == 7 else 0.0)
        done = self.i == self.n
        if done:
            assert abs(self.quota - self.spent) < 1e-7
            reward -= max(0.0, self.start - sum(self.truth.s))
        return reward, done, (request, proj, dose)

    def result(self):
        end = sum(self.truth.s)
        deficit = max(0.0, self.start - end)
        return dict(
            transpiration_mm=self.total_t,
            initial_storage_mm=self.start,
            final_storage_mm=end,
            terminal_storage_deficit_mm=deficit,
            return_mm=self.total_t - deficit,
            scored_days=self.n - 7,
            applied_mm=self.spent,
            quota_mm=self.quota,
            last_30_days_mm=self.last30,
        )


def proposed_depth(u, reference):
    if not 0 <= u <= 1 or not np.isfinite(reference) or reference < 0:
        raise ValueError("Invalid Beta action or reference increment")
    return (2 * u) * reference


class ReferenceEpisode(Episode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.winter_water = 0.0
        self.single_days = self.projected_days = 0

    def reference_today(self):
        j = self.i - 7
        previous = self.ref[j - 1] if j else sum(self.inputs.warm)
        return self.ref[j] - previous

    def step_unit(self, u):
        day = self.i
        depth = proposed_depth(u, self.reference_today())
        reward, done, triplet = super().step(depth)
        raw, projected, executed = triplet
        self.single_days += int(
            max(b for _, b in self.bounds) - min(a for a, _ in self.bounds) <= 1e-8
        )
        self.projected_days += int(abs(projected - raw) > 1e-8)
        if self.inputs.names[self.stages[day]] == "repos_induction":
            self.winter_water += executed
        return reward, done, triplet

    def result(self):
        row = super().result()
        row.update(
            winter_applied_mm=self.winter_water,
            controlled_applied_mm=self.spent - sum(self.inputs.warm),
            single_feasible_days=self.single_days,
            projection_changed_days=self.projected_days,
        )
        return row
