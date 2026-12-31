import copy
import math
import unittest
import numpy as np
from workbench.core import InputError
from workbench.cad import build
from workbench.assembly_depth import linked_assembly, orthogonal_pipe_route
from workbench.manufacturing_depth import surface_seam, island_pocket_raster, fixture_equilibrium
from workbench.operations import example, execute, _plane_patch
from workbench.sketch import solve
from workbench.cam import segment_distance_2d


class GeometryGroup(unittest.TestCase):
    def test_reference_pattern_exact(self):
        r = execute("cad", "cad.reference_pattern", example("cad", "cad.reference_pattern"))
        self.assertAlmostEqual(r["properties"]["volume_mm3"], 4000 - 3 * math.pi * 5, places=6)

    def test_reference_reject_forward_and_suppressed(self):
        p = example("cad", "cad.reference_pattern")["data"]
        p["features"][1]["suppressed"] = True
        with self.assertRaises(InputError):
            build(p["features"])

    def test_pattern_after_global_translation(self):
        p = example("cad", "cad.reference_pattern")["data"]
        p["features"].insert(2, {"op": "translate", "delta": [100, 0, 0]})
        r, _ = build(p["features"])
        self.assertAlmostEqual(r.Volume(), 4000 - 3 * math.pi * 5, places=6)

    def test_polygon_loft_frustum(self):
        r = execute("cad", "cad.polygon_loft", example("cad", "cad.polygon_loft"))
        self.assertAlmostEqual(r["properties"]["volume_mm3"], 10 * (100 + 64 + 80) / 3, places=5)

    def test_linked_parameters_and_no_mutation(self):
        p = example("cad", "cad.linked_assembly")
        old = copy.deepcopy(p)
        r = linked_assembly(**p)
        self.assertEqual(p, old)
        self.assertEqual(r["regeneration_order"], ["master", "slave"])
        self.assertEqual(r["parts"][1]["parameter_values"]["L"], 20)
        self.assertAlmostEqual(r["parts"][1]["properties"]["volume_mm3"], 200)
        p["links"].append(
            {"source_part": "slave", "source_parameter": "L", "target_part": "master", "target_parameter": "L"}
        )
        with self.assertRaises(InputError):
            linked_assembly(**p)

    def test_pipe_avoid_obstacle(self):
        r = execute("cad", "cad.auto_pipe_route", example("cad", "cad.auto_pipe_route"))
        self.assertTrue(r["feasible"])
        self.assertGreater(len(r["waypoints_mm"]), 2)
        self.assertFalse(r["release_authorized"])

    def test_pipe_budget(self):
        p = example("cad", "cad.auto_pipe_route")
        p["max_nodes"] = 1
        self.assertFalse(orthogonal_pipe_route(**p)["feasible"])

    def test_seam_exact_and_discontinuity(self):
        r = surface_seam(_plane_patch(0), _plane_patch(10))
        self.assertTrue(r["sampled_G2"])
        shifted = _plane_patch(10)
        shifted["control_points"][1][0][2] = 2
        shifted["control_points"][1][1][2] = 2
        r = surface_seam(_plane_patch(0), shifted)
        self.assertTrue(r["sampled_G0"])
        self.assertFalse(r["sampled_G1"])

    def test_island_path_clearance(self):
        p = example("cam", "cam.island_pocket")
        r = island_pocket_raster(**p)
        self.assertTrue(r["feasible"])
        self.assertGreater(len(r["paths"]), 19)
        for a, b in r["paths"]:
            for poly in [p["outer"], *p["holes"]]:
                for c, d in zip(poly, poly[1:] + poly[:1]):
                    self.assertGreaterEqual(segment_distance_2d(a, b, c, d), 1 - 1e-8)

    def test_pocket_invalid_island(self):
        with self.assertRaises(InputError):
            island_pocket_raster([[0, 0], [10, 0], [10, 10], [0, 10]], [[[9, 9], [12, 9], [12, 12], [9, 12]]], 1, 1)

    def test_fixture_equilibrium(self):
        p = example("cam", "cam.fixture_equilibrium")
        r = fixture_equilibrium(**p)
        self.assertTrue(r["feasible"])
        np.testing.assert_allclose(r["force_residual_n"], 0, atol=1e-7)
        p["force_n"] = [30, 0, -50]
        self.assertFalse(fixture_equilibrium(**p)["feasible"])

    def test_feed_caps(self):
        r = execute("cam", "cam.engagement_feed", example("cam", "cam.engagement_feed"))
        self.assertEqual(len(r["segments"]), 2)
        for s in r["segments"]:
            self.assertLessEqual(s["achievable_peak_feed_mm_min"], s["limiting_feed_mm_min"] + 1e-9)
            self.assertLessEqual(s["estimated_peak_power_kw"], 2 + 1e-9)

    def test_sketch_diameter_and_diagnostics(self):
        e = [{"id": "c", "kind": "circle", "center": [0, 0], "radius": 1}]
        c = [
            {"kind": "fix_point", "a": {"entity": "c", "point": "center"}, "value": [0, 0]},
            {"kind": "diameter", "entity": "c", "value": 8},
        ]
        r = solve(e, c)
        self.assertTrue(r["constraint_pass"])
        self.assertAlmostEqual(r["entities"][0]["radius"], 4)
        self.assertTrue(all(x["within_tolerance"] for x in r["constraint_diagnostics"]))

    def test_all_new_routes(self):
        routes = [
            "cad.linked_assembly",
            "cad.reference_pattern",
            "cad.polygon_loft",
            "cad.auto_pipe_route",
            "cad.surface_seam",
            "cam.fixture_equilibrium",
        ]
        for product in ("cad", "cam"):
            for route in routes:
                self.assertIsInstance(execute(product, route, example(product, route)), dict)
        for route in ("cam.island_pocket", "cam.engagement_feed"):
            self.assertIsInstance(execute("cam", route, example("cam", route)), dict)
