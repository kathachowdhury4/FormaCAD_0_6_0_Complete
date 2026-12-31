"""Every calculation passes the same seven steps, with the core as default."""

import copy
import unittest

from fastapi.testclient import TestClient
from kernels.repository import repository
from workbench.api import application
from workbench.core import InputError
from workbench.model_engine import has_upgrade, solve, upgrade_lock
from workbench.model_pipeline import SELECTABLE, STEPS, catalogue, run
from workbench.model_service import run as run_model
from workbench.operations import OPS, example, execute


class Pipeline(unittest.TestCase):
    def test_every_workflow_passes_every_step(self):
        for op in OPS:
            product = op.products[0]
            with self.subTest(op.id):
                p = example(product, op.id)
                before = copy.deepcopy(p)
                r = run(product, op.id, p)
                self.assertEqual(tuple(s["step"] for s in r["steps"]), STEPS)
                self.assertEqual((r["selected"], r["release_authorized"], p), ("core", False, before))
                self.assertTrue(r["reason"])

    def test_result_is_the_result_of_the_workflow(self):
        p = example("cad", "science.linear")
        self.assertEqual(run("cad", "science.linear", p)["result"], execute("cad", "science.linear", p))

    def test_catalogue(self):
        rows = {r["id"]: r for r in catalogue("cam")}
        self.assertEqual(rows["cam.plan_selector"]["upgrade"], "available")
        self.assertEqual(rows["or.design_space"]["upgrade"], "never")
        self.assertEqual({k for k, r in rows.items() if r["upgrade"] == "available"}, set(SELECTABLE))

    def test_upgrade_by_measurement(self):
        p = {"model_id": "UC10000", "discipline": "engineering", "inputs": {"L": 2.0}}
        self.assertEqual(run("cad", "models.run", p, True)["selected"], "core")
        better = solve("UC10000", "engineering", {"L": 2.0}, upgraded=True)["upgraded"]["value"]
        r = run("cad", "models.run", p, True, better)
        self.assertEqual(r["selected"], "upgraded")
        self.assertIsNone(r["core"]["upgraded"])
        self.assertEqual([s["state"] for s in r["steps"]], ["done"] * 6 + ["open"])

    def test_exact_model_is_locked(self):
        r = run("cad", "models.run", {"model_id": "MATH-024-01"}, True, 1.0)
        self.assertEqual((r["selected"], r["steps"][2]["state"]), ("core", "locked"))

    def test_plan(self):
        p = example("cam", "cam.plan_selector")
        self.assertEqual(run("cam", "cam.plan_selector", p, True)["selected"], "depth_pass_2")

    def test_service(self):
        c = TestClient(application("cad"))
        self.assertGreater(len(c.get("/api/pipeline").json()), 150)
        r = c.post("/api/pipeline/science.block_mesh", json={"params": example("cad", "science.block_mesh")})
        self.assertEqual(r.json()["selected"], "core")
        with self.assertRaises(InputError):
            run("cad", "nothing", {})


class FlowUpgrades(unittest.TestCase):
    def test_flow_solvers_have_physical_upgrades(self):
        free = [r for r in repository().iterate("field", "solver") if has_upgrade(r)]
        self.assertGreater(len(free), 400)
        for name in (
            "CFD-T1-01",
            "nanoscale.effective_diffusion.linear.line_1d",
            "whole_system.reacting_flow.constant.line_1d",
        ):
            r = run_model(name, try_upgrade=True)
            self.assertTrue(r["upgraded"]["verified"], name)
            self.assertEqual(r["selected"], "core")
            again = run_model(name, try_upgrade=True, measured_value=r["upgraded"]["value"])
            self.assertEqual(again["selected"], "upgraded")

    def test_quantum_and_particle_physics_stay_locked(self):
        rows = [r for r in repository().iterate("field", "solver") if upgrade_lock(r)]
        self.assertEqual({r.payload["domain"] for r in rows}, {"quantum", "solid_state", "particle"})

    def test_numerical_building_blocks_have_none(self):
        r = run_model("CFD-NL-01", try_upgrade=True)
        self.assertIn("no upgrade exists", r["reason"])


if __name__ == "__main__":
    unittest.main()
