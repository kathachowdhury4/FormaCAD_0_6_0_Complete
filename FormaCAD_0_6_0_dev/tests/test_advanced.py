import unittest, math
from workbench.advanced import (
    section,
    surface_raster,
    turning,
    metrology,
    nest_rectangles,
    machine_assignment,
    recognize_features,
    surrogate_fit,
)

DOC = {"features": [{"op": "base", "shape": {"type": "box", "width": 10, "depth": 8, "height": 6}}]}


class Advanced(unittest.TestCase):
    def test_section(self):
        r = section(DOC, 2)
        self.assertAlmostEqual(r["lengths_mm"][0], 36)
        self.assertTrue(all(abs(p[2] - 2) < 1e-8 for e in r["edges"] for p in e))

    def test_surface(self):
        r = surface_raster(DOC, 3, 1)
        self.assertGreater(r["sample_count"], 0)
        self.assertFalse(r["qualified_for_machine"])
        self.assertTrue(all(abs(x["contact_mm"][2] - 6) < 1e-6 for p in r["passes"] for x in p))

    def test_turning(self):
        r = turning([[0, 3], [5, 4]], 6, 1, 20)
        self.assertEqual(len(r["roughing"]), 3)
        self.assertFalse(r["qualified_for_machine"])

    def test_nesting(self):
        r = nest_rectangles([{"id": "A", "width": 3, "height": 2, "count": 5}], 7, 6, 0.1)
        self.assertLessEqual(r["utilization"], 1)
        for i, a in enumerate(r["placements"]):
            for b in r["placements"][:i]:
                if a["sheet"] == b["sheet"]:
                    self.assertTrue(
                        a["x"] + a["width"] <= b["x"]
                        or b["x"] + b["width"] <= a["x"]
                        or a["y"] + a["height"] <= b["y"]
                        or b["y"] + b["height"] <= a["y"]
                    )

    def test_features(self):
        self.assertEqual(len(recognize_features(DOC)["faces"]), 6)

    def test_metrology(self):
        r = metrology([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0.1], [1, 0, 0.1], [0, 1, 0.1]], 0.05)
        self.assertAlmostEqual(r["max_mm"], 0.1)
        self.assertEqual(r["above_tolerance"], 3)

    def test_assignment(self):
        self.assertEqual(machine_assignment([[1, 9], [7, 2]])["total_cost"], 3)

    def test_ml(self):
        x = [[i] for i in range(20)]
        y = [2 * i for i in range(20)]
        r = surrogate_fit(x, y, [[5], [50]])
        self.assertFalse(r["outside_training_box"][0])
        self.assertTrue(r["outside_training_box"][1])
        self.assertTrue(math.isfinite(r["holdout_rmse"]))
