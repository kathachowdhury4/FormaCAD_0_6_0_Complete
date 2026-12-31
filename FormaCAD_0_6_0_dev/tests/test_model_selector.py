"""Core by default; an upgrader only if it is measurably better."""

import copy, sys, unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from test_upgrade_pipeline import LearnedUpgrade
from workbench.core import InputError
from workbench.model_selector import select_model, select_plan
from workbench import operations as ops
from workbench.model_service import describe, run
from workbench.science import invoke

SHAFT = ops.example("cad", "ai.model_selector")


class Selector(unittest.TestCase):
    def test_core_is_the_default(self):
        with patch("workbench.upgrade._alternatives", side_effect=AssertionError("must not run")):
            r = select_model("science.stored_model", SHAFT["payload"], SHAFT["reference"])
        self.assertEqual((r["selected"], r["upgraders_run"], r["release_authorized"]), ("core", False, False))

    def test_better_upgrader_wins_with_a_measured_value(self):
        p = copy.deepcopy(SHAFT["payload"])
        first = select_model("science.stored_model", p, 0.0042, opt_in=True)
        both = {c["route"]: c["metrics"]["value"] for c in first["comparison"]}
        core, better = both["core"], both["designated_source_upgrade"]
        r = select_model("science.stored_model", p, better, opt_in=True)
        self.assertEqual(r["selected"], "designated_source_upgrade")
        self.assertIn("core_result", r)
        self.assertEqual(p, SHAFT["payload"])
        self.assertEqual(select_model("science.stored_model", p, core, opt_in=True)["selected"], "core")

    def test_mathematics_and_statistics_never_change(self):
        ode = {"kind": "ode", "states": ["T"], "initial": [90], "derivatives": ["-0.5*(T-20)"], "time": [0, 10]}
        ode.update(samples=21, rtol=1e-3, atol=1e-3, parameters={}, provenance="synthetic")
        for operation, p in (("science.ode", ode), ("science.ml_regression", LearnedUpgrade().fixture())):
            r = select_model(operation, p, opt_in=True)
            self.assertEqual((r["selected"], r["upgraders_run"], r["comparison"]), ("core", False, []))

    def test_locked_stored_models(self):
        for model in ("MATH-024-01", "STAT-038-01", "MATH-001-01"):
            r = run(model, try_upgrade=True, measured_value=1.0)
            self.assertEqual((r["selected"], r["upgraded"]), ("core", None))
            self.assertIn("exact", r["reason"])
            self.assertTrue(describe(model)["upgrade_locked"])

    def test_core_stays_when_not_better(self):
        q = ops.example("cad", "science.block_analysis")
        r = select_model(
            "science.block_analysis",
            {**q, "divisions": [1, 1, 1]},
            {"peak_displacement_m": 1e6 * 0.02 / 2e11},
            opt_in=True,
        )
        self.assertEqual(r["selected"], "core")
        self.assertTrue(r["upgraders_run"])
        self.assertTrue(all("why_not" in c for c in r["comparison"][1:]))
        r = select_model("science.block_analysis", q, opt_in=True)
        self.assertEqual((r["selected"], r["upgraders_run"]), ("core", False))
        self.assertIn("no reference", r["reason"])

    def test_plan_needs_stock_check_and_depth_limit(self):
        p = ops.example("cam", "cam.plan_selector")
        self.assertEqual(select_plan(p["payload"], p["limits"], opt_in=True)["selected"], "depth_pass_2")
        r = select_plan(p["payload"], {"max_stepdown_mm": 12}, opt_in=True)
        self.assertEqual(r["selected"], "core")
        with self.assertRaises(InputError):
            select_plan(p["payload"], opt_in=True)
        with self.assertRaises(InputError):
            select_model("cam.path_plan", p["payload"], opt_in=True)
        with self.assertRaises(InputError):
            select_model("cad.weld_size", {}, opt_in=True)


class NativeRoutes(unittest.TestCase):
    def test_arrays_and_period_numbers(self):
        r = invoke(
            "engineering.tolerance_stack",
            {"nominals": [50, 20, 29.5], "tols": [0.1, 0.05, 0.05], "signs": [1, -1, -1], "n_mc": 2000},
        )["result"]
        self.assertTrue(any(isinstance(v, (int, float)) and abs(v - 0.5) < 1e-9 for v in r.values()), r)
        r = invoke(
            "engineering.mrp",
            {
                "bom": {"u": {"m": 2}},
                "items": {"u": {"lead": 1, "on_hand": 0, "lot": "L4L"}, "m": {"lead": 1, "on_hand": 0, "lot": "L4L"}},
                "demand": {"u": {"5": 10}},
                "periods": 8,
            },
        )["result"]
        self.assertIn("20", str(r))

    def test_probe_radius(self):
        q = ops.example("cam", "cam.probing_result")
        with self.assertRaises(InputError):
            ops.execute("cam", "cam.probing_result", {**q, "ball_radius_mm": -1})


if __name__ == "__main__":
    unittest.main()
