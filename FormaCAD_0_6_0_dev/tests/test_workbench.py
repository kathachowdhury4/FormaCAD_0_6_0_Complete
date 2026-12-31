import unittest, math, tempfile, os
from pathlib import Path
from workbench.cad import build, evaluate, exchange_export, exchange_import, assembly, solve_sketch
from workbench.cam import path_plan, stock_preview, inspection
from workbench.core import Store, InputError, ConflictError
from workbench.industry import example, profiles
from workbench.science import invoke, compare
from workbench.compliance import gate


class Geometry(unittest.TestCase):
    def test_box_bore(self):
        doc = {
            "features": [
                {"op": "base", "shape": {"type": "box", "width": 40, "depth": 30, "height": 8}},
                {"op": "cut", "shape": {"type": "cylinder", "radius": 3, "height": 8, "at": [10, 10, 0]}},
            ]
        }
        r = evaluate(doc)
        self.assertAlmostEqual(r["properties"]["volume_mm3"], 9600 - math.pi * 9 * 8, places=5)
        self.assertGreater(len(r["mesh"]["triangles"]), 10)
        back = exchange_import(exchange_export(doc, "STEP"), "STEP")
        self.assertAlmostEqual(back["properties"]["volume_mm3"], r["properties"]["volume_mm3"], places=5)

    def test_invalid_regeneration(self):
        with self.assertRaises(InputError):
            build([{"op": "base", "shape": {"type": "box", "width": -1, "depth": 5, "height": 3}}])

    def test_assembly_interference(self):
        f = [{"op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 10}}]
        a = assembly([{"features": f}, {"features": f, "translation": [5, 0, 0]}])
        self.assertFalse(a["clearance_pass"])
        self.assertAlmostEqual(a["interferences"][0]["volume_mm3"], 500)
        self.assertTrue(assembly([{"features": f}, {"features": f, "translation": [12, 0, 0]}])["clearance_pass"])

    def test_sketch(self):
        r = solve_sketch(
            [[0, 0], [4, 1]],
            [
                {"kind": "fixed", "i": 0, "at": [0, 0]},
                {"kind": "horizontal", "i": 0, "j": 1},
                {"kind": "distance", "i": 0, "j": 1, "value": 5},
            ],
        )
        self.assertEqual(r["status"], "solved")
        self.assertEqual(r["dof"], 0)
        self.assertAlmostEqual(r["points"][1][0], 5, places=6)

    def test_fillet_and_shell(self):
        base = {"op": "base", "shape": {"type": "box", "width": 30, "depth": 20, "height": 10}}
        s, _ = build([base, {"op": "fillet", "radius": 2}])
        self.assertLess(s.Volume(), 6000)
        s, _ = build([base, {"op": "shell", "thickness": 1}])
        self.assertLess(s.Volume(), 6000)


class CAM(unittest.TestCase):
    def test_pocket(self):
        j = example(3)["cam"]
        r = path_plan(j)
        self.assertTrue(r["geometric_screen_pass"])
        self.assertFalse(r["qualified_for_machine"])
        self.assertIn("G21 G90", r["nc_preview"])
        self.assertGreater(stock_preview(j, r, 2)["removed_mm3"], 0)

    def test_collision(self):
        j = example(11)["cam"]
        j["fixtures"] = [[[30, 15, 0], [40, 25, 35]]]
        r = path_plan(j)
        self.assertFalse(r["geometric_screen_pass"])
        self.assertIsNone(r["nc_preview"])

    def test_limit(self):
        j = example(11)["cam"]
        j["machine"] = [[0, 0, 0], [10, 10, 10]]
        with self.assertRaises(InputError):
            path_plan(j)

    def test_inspection(self):
        c = [{"id": "A", "lower_mm": 9.9, "upper_mm": 10.1}]
        self.assertTrue(inspection(c, {"A": {"value_mm": 10, "uncertainty_mm": 0.02}})["accepted"])
        self.assertFalse(inspection(c, {"A": {"value_mm": 10.09, "uncertainty_mm": 0.02}})["accepted"])
        self.assertFalse(inspection(c, {})["accepted"])


class Sources(unittest.TestCase):
    def test_four_source_execution(self):
        self.assertAlmostEqual(invoke("engineering.tool_life", {"V": 150, "n": 0.25, "C": 300})["result"], 16)
        self.assertLess(invoke("flow.conjugate_heat", {"h_ratio": 1.0})["result"]["energy_balance"], 0.01)
        r = invoke("models.solve", {"model_id": "MATH-001-01"})["result"]["core"]
        self.assertTrue(all(x["passed"] for x in r["checks"].values()))
        self.assertAlmostEqual(
            invoke(
                "structures.section_properties", {"shape": "rectangle", "id": "R1", "dimensions": {"b": 0.1, "h": 0.2}}
            )["result"]["section"]["A"],
            0.02,
        )

    def test_catalogue(self):
        from workbench.model_service import search

        for name, mincount in [("field", 1000), ("engineering", 23000), ("quantitative", 3700), ("biology", 23000)]:
            r = search(discipline=name, limit=1)
            self.assertGreaterEqual(r["matching"], mincount)
            self.assertEqual(len(r["models"]), 1)

    def test_model(self):
        r = invoke("models.solve", {"model_id": "UC3501"})["result"]
        self.assertLess(r["core"]["error"], 1e-3)

    def test_gate(self):
        self.assertFalse(gate("x", {})["all_pass"])
        self.assertEqual(len(gate("x", {})["results"]), 26)
        p = {"V": 150, "n": 0.25, "C": 300}
        self.assertEqual(compare("engineering.tool_life", p, p, 16, "value")["status"], "conventional_default")
        r = compare("engineering.tool_life", p, {**p, "V": 140}, 16, "value", True)
        self.assertFalse(r["promoted"])

    def test_disallow(self):
        with self.assertRaises(InputError):
            invoke("os.system", {})
        with self.assertRaises(InputError):
            invoke("models.solve", {"model_id": "MATH-001-01", "upgraded": True})


class Projects(unittest.TestCase):
    def test_revision(self):
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d) / "x.db")
            a = s.save("cad", {"x": 1})
            s.save("cad", {"x": 2}, a.id, 1)
            self.assertEqual(s.load("cad", a.id, 1).data, {"x": 1})
            self.assertEqual(s.load("cad", a.id).revision, 2)
            with self.assertRaises(ConflictError):
                s.save("cad", {"x": 3}, a.id, 1)

    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        with tempfile.TemporaryDirectory() as d:
            os.environ["CADCAM_DATA_DIR"] = d
            try:
                for product in ("cad", "cam"):
                    c = TestClient(application(product))
                    self.assertEqual(c.get("/api/product").json()["product"], product)
                    doc = c.get("/api/example/11").json()["project"]
                    self.assertEqual(c.post("/api/evaluate", json=doc).status_code, 200)
                    self.assertEqual(c.post("/api/projects", json={"data": doc}).status_code, 200)
                    self.assertEqual(len(c.get("/api/projects").json()), 1)
                    self.assertEqual(c.get("/").status_code, 200)
            finally:
                os.environ.pop("CADCAM_DATA_DIR", None)


class Industries(unittest.TestCase):
    def test_all_51(self):
        self.assertEqual(len(profiles()), 51)
        for i in range(1, 52):
            with self.subTest(industry=i):
                ex = example(i)
                a = evaluate(ex["cad"])
                self.assertGreater(a["properties"]["volume_mm3"], 0)
                b = path_plan(ex["cam"])
                self.assertTrue(b["geometric_screen_pass"], b["issues"])
                self.assertGreater(len(b["moves"]), 0)


if __name__ == "__main__":
    unittest.main()
