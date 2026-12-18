"""Public regression checks using mathematical inputs only."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from irrigation import data, episodes, evaluate, fit, mpc, score, soil, train, weather, workflow


class Rules(unittest.TestCase):
    def test_projection_and_last_day(self):
        self.assertEqual(mpc.intervals(2, 1, 1), [(1, 1)])
        self.assertEqual(mpc.intervals(9.25, 0, 0), [(9.25, 9.25)])
        self.assertEqual(mpc.intervals(17, 0, 0), [])
        self.assertEqual(mpc.intervals(1.5, 0, 1, optional=True), [(0, 0), (1.5, 1.5)])
        self.assertEqual(mpc.project(0.5, mpc.intervals(4, 1, 1, optional=True)), 0)
        self.assertEqual(mpc.project(18, mpc.intervals(20, 1, 1)), 16)
        with self.assertRaises(ValueError):
            mpc.project(2, [])

    def test_only_past_rain_enables_skip(self):
        self.assertEqual(evaluate.eligibility([2.0, 0.0, 0.0], 8), [True, False, False])
        self.assertEqual(evaluate.eligibility([0.0, 0.0, 1.9], 8), [False] * 3)
        self.assertEqual(evaluate.eligibility([0.0, 0.0, 2.0], 8), [True] * 3)

    def test_calendar_and_action(self):
        w = np.ones(366)
        ref = mpc.cumulative_reference(w, np.zeros(len(w), bool), 900.0, 10.0)
        self.assertAlmostEqual(ref[-1], 900.0)
        self.assertEqual(episodes.proposed_depth(0.5, 2.5), 2.5)
        self.assertEqual(episodes.proposed_depth(1, 2.5), 5.0)
        with self.assertRaises(ValueError):
            episodes.proposed_depth(1.2, 2.0)

    def test_stage_rule_and_end_storage(self):
        self.assertEqual(score.classify([-2, 0, 0, 2], 2, 2), "tie")
        self.assertEqual(score.classify([3, 0, 0, -2], -2, 2), "candidate")
        self.assertEqual(score.classify([3, 0, 0, -2], -2.01, 2), "trade-off")
        self.assertEqual(score.classify([-3, 0, 0, 2], 2, 2), "control")

    def test_net_negative_borderline_case(self):
        def case(changes):
            t = 100 + sum(changes)
            return dict(
                zip(score.STAGES, np.array(changes) + 25),
                end_mm=200,
                T_mm=t,
                E_mm=150 - t,
                D_mm=0,
                scoring_start_storage_mm=200,
                applied_mm=150,
                return_mm=t,
                season_start_change_mm=0.0,
            )

        a = case([2.2, -1.4, -1.1, 0])
        b = case([0] * 4)
        for x, y, who in [(a, b, "candidate"), (b, a, "control")]:
            row = score.compare(x, y)
            self.assertEqual(row["dominance_2mm"], who)
            self.assertTrue(row["fragile_stage_gain_2mm"])
            self.assertEqual(row["exploratory_net_positive_2mm"], "neither")
        a["applied_mm"] += 1
        with self.assertRaises(AssertionError):
            score.compare(a, b)

    def test_manifest_detects_changed_files(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "entry"
            p.write_text("first")
            record = workflow.pin(folder, [p])
            workflow.verify(folder, record)
            p.write_text("second")
            with self.assertRaises(ValueError):
                workflow.verify(folder, record)

    def test_hourly_weather_check(self):
        times = (
            pd.date_range("2010-01-01", periods=24, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
        )
        obs = dict(
            utc_offset_seconds=0,
            daily_units=dict(precipitation_sum="mm", et0_fao_evapotranspiration="mm"),
            daily=dict(time=["2010-01-01"], precipitation_sum=[0], et0_fao_evapotranspiration=[4]),
            hourly_units=dict(wind_speed_10m="m/s", relative_humidity_2m="%"),
            hourly=dict(
                time=times, wind_speed_10m=[2] * 24, relative_humidity_2m=list(range(30, 54))
            ),
        )
        d = weather.convert(obs, True)
        self.assertEqual(d.rhmin_pct.iloc[0], 30.0)
        self.assertAlmostEqual(d.u2_m_s.iloc[0], 2 * 4.87 / np.log(672.58))
        obs["hourly"]["time"][4] = times[0]
        with self.assertRaises(ValueError):
            weather.convert(obs, True)


class GeneratedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.path = Path(temp.name) / "example"
        data.synthetic(cls.path)
        cls.station, cls.cfg = data.station(cls.path)
        cls.inputs = data.development(cls.path, cls.station, cls.cfg)

    def test_panel(self):
        p = self.inputs.panel
        self.assertEqual(len(p), 500)
        self.assertTrue(p.equals(data.panel()))
        self.assertFalse(p.duplicated(["weather_year", "cut_pct", "draw"]).any())
        self.assertEqual(len(list(fit.versions())), 10)

    def test_climate_adjustment(self):
        a = data.climate(self.path, "Triffa")
        b = data.climate(self.path, "Triffa_adjusted")
        np.testing.assert_allclose(b.et0_mm, 0.93 * a.et0_mm)
        self.assertTrue(a.rain_mm.equals(b.rain_mm))

    def test_fold_and_equal_water(self):
        params, replay = fit.fit(self.station, self.cfg, 2024, "linear", "ET", 0.01)
        self.assertLess(params["closure_max"], 1e-7)
        self.assertLess(params["training_parity_max"], 1e-8)
        self.assertEqual(len(replay), 366)
        c = evaluate.context(self.station, params, replay, self.inputs, 20)
        a, _ = evaluate.simulate(c, "monthly")
        b, _ = evaluate.simulate(c, "Kc")
        self.assertAlmostEqual(a["applied_mm"], c["quota"], places=6)
        self.assertAlmostEqual(b["applied_mm"], c["quota"], places=6)
        r = score.compare(a, b)
        self.assertAlmostEqual(r["delta_T_mm"], sum(r[k + "_delta_T_mm"] for k in score.STAGES))

    def test_three_day_search_against_enumeration(self):
        b = soil.make_bucket(self.cfg, [0.315] * 3, 0.185, 0.375, 0.85)
        rain = [0.0, 0.0, 0.0]
        for proposal in [None, 2.4]:
            for quota in [4.0, 7.35, 11.1]:
                best = None

                def visit(state, doses, total_t):
                    nonlocal best
                    i = len(doses)
                    if i == 3:
                        volume = sum(doses)
                        value = total_t - max(0, sum(b.s) - sum(state.s)) - 0.25 * abs(volume - 6.3)
                        if proposal is not None:
                            value -= abs(doses[0] - proposal)
                        if (
                            best is None
                            or value > best[0] + mpc.EPS
                            or (abs(value - best[0]) <= mpc.EPS and (volume, doses[0]) < best[1:])
                        ):
                            best = (value, volume, doses[0])
                        return
                    for dose in mpc.grid(mpc.intervals(quota - sum(doses), 3 - i, 3 - i, cap=4.0)):
                        copy = state.copy()
                        day = copy.step(5, 0, dose, 2, 40, 0.6)
                        visit(copy, doses + [dose], total_t + day["t_mm"])

                visit(b, [], 0.0)
                got = mpc.choose(
                    b,
                    [5, 2, 40],
                    [0.6] * 3,
                    quota,
                    0,
                    6.3,
                    [False] * 4,
                    rain,
                    2,
                    0.25,
                    proposal=proposal,
                    cap=4.0,
                )
                self.assertAlmostEqual(got, best[2])

    def test_development_season(self):
        s = self.inputs
        r = train.episode(s.panel.iloc[0], s.weather.loc["2016"], s.farm, s.cfg, 0.25)
        self.assertEqual(r["decisions"], 359)
        self.assertAlmostEqual(r["applied_mm"], r["quota_mm"], places=6)
        self.assertLessEqual(r["max_mm"], 16.0000001)
        self.assertGreaterEqual(r["min_positive_mm"], 0.9999999)


if __name__ == "__main__":
    unittest.main()
