"""AI methods: permission, correct numbers where they are known, and the rule that the core solver decides."""

import math
import unittest

import numpy as np

from workbench.ai_design_loop import DesignLoop, Limit, Variable, improve_design
from workbench.core import InputError
from workbench.operations import OPS, example, execute

AI = [o for o in OPS if o.function.__module__ == "workbench.ai_workflows"]


class Methods(unittest.TestCase):
    def test_every_method_runs_in_both_products(self):
        self.assertEqual(len(AI), 18)
        for o in AI:
            with self.subTest(o.id):
                self.assertEqual(o.products, ("cad", "cam"))
                r = execute("cam", o.id, example("cam", o.id))
                self.assertFalse(r["release_authorized"])

    def test_nothing_runs_without_permission(self):
        for o in AI:
            if o.id == "ai.methods":
                continue
            with self.subTest(o.id):
                request = {**example("cad", o.id), "consent": False}
                self.assertFalse(execute("cad", o.id, request)["research_executed"])

    def test_bayes_rule_by_hand(self):
        r = execute("cad", "ai.risk_network", example("cad", "ai.risk_network"))
        self.assertAlmostEqual(r["probability_true"], 0.1 * 0.8 / (0.1 * 0.8 + 0.9 * 0.05))

    def test_hidden_state_by_hand(self):
        r = execute("cad", "ai.hidden_state", example("cad", "ai.hidden_state"))
        good, worn = 0.95 * 0.85, 0.05 * 0.25
        self.assertAlmostEqual(r["filtered_state_probability"][0][1], worn / (good + worn))

    def test_physics_network_learns_the_beam(self):
        r = execute("cad", "ai.physics_network", {**example("cad", "ai.physics_network"), "epochs": 120})
        tip = 3000 * 1.2**3 / (3 * 210e9 * 8e-6)
        self.assertAlmostEqual(r["exact_displacement_m"][-1] / tip, 1)
        self.assertLess(abs(r["pinn_displacement_m"][-1] - tip) / tip, 0.02)


class Loop(unittest.TestCase):
    def test_finds_a_known_optimum_under_a_limit(self):
        """Smallest x+y with x*y at least 4 on [1, 6]: x = y = 2, sum 4."""
        loop = DesignLoop(
            lambda v: {"product": v["x"] * v["y"]},
            [Variable("x", "x", 1, 6), Variable("y", "y", 1, 6)],
            [{"variable": "x", "weight": 1}, {"variable": "y", "weight": 1}],
            [Limit("product", None, 4)],
            True,
            3,
        )
        for _ in range(6):
            loop.try_design(loop._rng.random(2), "start plan")
        for _ in range(20):
            point, guess = loop.propose()
            loop.try_design(point, "ai", guess)
        best = loop.best()
        self.assertGreaterEqual(best.values["x"] * best.values["y"], 4 * (1 - 1e-8))
        self.assertLess(best.goal, 4.15)

    def test_pipe_result_is_the_result_of_the_core_formula(self):
        request = example("cad", "ai.design_loop")
        r = execute("cad", "ai.design_loop", request)
        self.assertEqual(r["selected"], "ai design")
        v = r["best"]["values"]
        core = execute(
            "cad", "science.pipe_flow", {**request["payload"], "diameter_m": v["diameter"], "flow_m3_s": v["flow"]}
        )
        self.assertAlmostEqual(core["hydraulic_power_w"] + 600 * v["diameter"] - 8000 * v["flow"], r["best"]["goal"])
        self.assertLessEqual(core["pressure_drop_pa"], 30000)
        self.assertLessEqual(r["best"]["goal"], r["plain_search"]["best_goal"] * 1.05)

    def test_core_design_stays(self):
        request = example("cad", "ai.design_loop")
        self.assertEqual(execute("cad", "ai.design_loop", {**request, "consent": False})["selected"], "start")
        best = execute("cad", "ai.design_loop", request)["best"]["values"]
        again = {
            **request,
            "payload": {**request["payload"], "diameter_m": best["diameter"], "flow_m3_s": best["flow"]},
        }
        self.assertEqual(execute("cad", "ai.design_loop", again)["selected"], "start")

    def test_impossible_limit(self):
        request = {**example("cad", "ai.design_loop"), "limits": [{"result": "pressure_drop_pa", "most": 1e-6}]}
        r = execute("cad", "ai.design_loop", request)
        self.assertEqual((r["selected"], r["reason"]), ("start", "no design keeps every limit"))

    def test_wrong_requests(self):
        good = example("cad", "ai.design_loop")
        for change in (
            {"operation": "ai.train_and_test"},
            {"operation": "none"},
            {"variables": []},
            {"variables": [{"path": "nothing", "low": 0, "high": 1}]},
            {"variables": [{"path": "diameter_m", "low": 0.5, "high": 0.6}]},
            {"goal": [{"result": "nothing"}]},
            {"runs": 2},
        ):
            with self.subTest(change), self.assertRaises(InputError):
                improve_design(**{**good, **change})

    def test_same_request_same_result(self):
        request = example("cad", "ai.design_loop")
        a, b = (execute("cad", "ai.design_loop", request)["best"]["goal"] for _ in range(2))
        self.assertTrue(math.isclose(a, b, rel_tol=1e-9))
        self.assertTrue(np.isfinite(a))


if __name__ == "__main__":
    unittest.main()
