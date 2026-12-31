import tempfile
import unittest
from pathlib import Path

import mpmath
from workbench.core import ConflictError, InputError
from workbench.solver_depth import DepthStore, FAMILIES


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "depth.sqlite3"
        self.store = DepthStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def run_family(self, family, problem=None, atol="1e-6"):
        j = self.store.create(family, problem or FAMILIES[family], atol=atol, rtol="0")
        return self.store.advance(j["id"], 0, stages=8, work_budget=200000)

    def test_high_precision_root(self):
        j = self.run_family("root", atol="1e-40")
        self.assertEqual(j["status"], "converged_estimate")
        ctx = mpmath.mp.clone()
        ctx.dps = 80
        self.assertLess(abs(ctx.mpf(j["latest"]["values"][0]) - ctx.sqrt(2)), ctx.mpf("1e-40"))
        self.assertFalse(j["qualified"])
        self.assertFalse(j["adopted"])

    def test_quadrature(self):
        j = self.run_family("quadrature", atol="1e-12")
        self.assertEqual(j["status"], "converged_estimate")
        self.assertAlmostEqual(float(j["latest"]["values"][0]), 1.718281828459045, places=12)

    def test_elliptic_manufactured_solution(self):
        problem = {
            "interval": [0, 1],
            "boundary": [0, 0],
            "diffusion": "1+x",
            "reaction": "0",
            "source": "1+4*x",
        }  # u=x*(1-x), -(k u')'=1+4*x
        j = self.run_family("elliptic_1d", problem)
        self.assertEqual(j["status"], "converged_estimate")
        for i, v in enumerate(j["latest"]["values"]):
            x = i / 16
            self.assertAlmostEqual(float(v), x * (1 - x), places=6)

    def test_ode(self):
        j = self.run_family("ode")
        self.assertEqual(j["status"], "converged_estimate")
        self.assertAlmostEqual(float(j["latest"]["values"][-1]), 0.36787944117, places=6)

    def test_budget_checkpoint_and_stale(self):
        j = self.store.create("root", FAMILIES["root"], atol="1e-30", rtol="0")
        j = self.store.advance(j["id"], 0, work_budget=1)
        self.assertEqual(j["status"], "resource_limit")
        self.assertEqual(j["next_level"], 0)
        s = DepthStore(self.path)
        j = s.advance(j["id"], j["version"], stages=2, work_budget=1000)
        self.assertEqual(j["next_level"], 2)
        self.assertEqual(len(s.history(j["id"])), 2)
        with self.assertRaises(ConflictError):
            s.advance(j["id"], 0)

    def test_formula_security(self):
        for expr in ("__import__('os')", "x.__class__", "[x for x in []]", "2**(2**10000)"):
            p = {"expression": expr, "interval": ["1", "2"]}
            with self.assertRaises(InputError):
                j = self.store.create("root", p)
                self.store.advance(j["id"], 0)

    def test_invalid_bracket(self):
        j = self.store.create("root", {"expression": "x*x+1", "interval": ["1", "2"]})
        with self.assertRaises(InputError):
            self.store.advance(j["id"], 0)

    def test_ode_precision_floor(self):
        j = self.run_family("ode", atol="1e-40")
        self.assertNotEqual(j["status"], "converged_estimate")

    def test_api_product_isolation(self):
        from fastapi.testclient import TestClient
        from workbench.api import application
        from unittest.mock import patch

        with patch.dict("os.environ", {"CADCAM_DATA_DIR": self.tmp.name}):
            a = TestClient(application("cad"))
            b = TestClient(application("cam"))
            self.assertEqual(len(a.get("/api/solver-depth/catalogue").json()), 4)
            created = a.post("/api/solver-depth/jobs", json={"family": "root", "problem": FAMILIES["root"]})
            self.assertEqual(created.status_code, 200)
            j = created.json()
            url = "/api/solver-depth/jobs/" + j["id"]
            self.assertEqual(b.get(url).status_code, 422)
            advanced = a.post(url + "/advance", json={"expected_version": 0, "stages": 3})
            self.assertEqual(advanced.status_code, 200)
            self.assertEqual(len(a.get(url + "/history").json()), 3)
            self.assertEqual(a.post(url + "/advance", json={"expected_version": 0}).status_code, 409)
