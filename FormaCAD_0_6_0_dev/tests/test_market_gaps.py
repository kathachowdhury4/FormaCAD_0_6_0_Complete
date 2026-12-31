"""Competitor gap closure regression checks with analytic and negative fixtures."""

import copy
import math
import unittest
import numpy as np
from workbench.core import InputError
from workbench.cad import evaluate
from workbench import operations, cad_engineering, cam_engineering, handoff, competitive_gaps


class CADGaps(unittest.TestCase):
    def test_pattern_parameters_and_suppression(self):
        doc = operations.example("cad", "cad.feature_patterns")["data"]
        result = evaluate(doc)
        self.assertAlmostEqual(result["properties"]["volume_mm3"], 2500 - 15 * math.pi, places=7)
        doc["features"][1]["suppressed"] = True
        self.assertAlmostEqual(evaluate(doc)["properties"]["volume_mm3"], 2500)
        doc["parameters"]["pitch"] = {"$expr": "L/5"}
        with self.assertRaises(InputError):
            evaluate(doc)

    def test_circular_pattern(self):
        doc = {
            "features": [
                {"op": "base", "shape": {"type": "box", "width": 20, "depth": 20, "height": 5}},
                {
                    "op": "feature_pattern",
                    "layout": "circular",
                    "origin": [10, 10, 0],
                    "count": 4,
                    "shape": {"type": "cylinder", "radius": 1, "height": 5, "at": [15, 10, 0]},
                },
            ]
        }
        self.assertAlmostEqual(evaluate(doc)["properties"]["volume_mm3"], 2000 - 20 * math.pi, places=7)
        out = handoff.create_handoff(doc)
        self.assertTrue(out["complete"])
        self.assertEqual(len(out["job"]["operations"][0]["holes"]), 4)

    def test_pipe_volume(self):
        out = cad_engineering.pipe_route([[0, 0, 0], [100, 0, 0], [100, 100, 0]], 10, 1, 20)
        L = 160 + math.pi * 10
        self.assertAlmostEqual(out["centerline_length_mm"], L, places=7)
        self.assertAlmostEqual(out["properties"]["volume_mm3"], math.pi * 9 * L, places=5)
        with self.assertRaises(InputError):
            cad_engineering.pipe_route([[0, 0, 0], [10, 0, 0], [10, 10, 0]], 10, 1, 20)

    def test_model_diff(self):
        out = cad_engineering.model_difference(operations._box(), operations._bored())
        self.assertAlmostEqual(out["removed_mm3"], 20 * math.pi)
        self.assertTrue(out["invalidates_cam"])
        self.assertFalse(cad_engineering.model_difference(operations._box(), operations._box())["changed"])

    def test_bom_and_cycle(self):
        p = operations.example("cad", "cad.assembly_bom")
        out = cad_engineering.assembly_bom(**p)
        self.assertAlmostEqual(out["total_mass_kg"], 3 * 0.00785)
        with self.assertRaises(InputError):
            cad_engineering.assembly_bom(
                [{"id": "a", "children": [{"id": "b"}]}, {"id": "b", "children": [{"id": "a"}]}]
            )

    def test_sphere_and_registration(self):
        a = cad_engineering.sphere_fit(**operations.example("cad", "cad.sphere_fit"))
        self.assertAlmostEqual(a["radius_mm"], 5)
        np.testing.assert_allclose(a["center_mm"], [1, 2, 3])
        b = cad_engineering.scan_registration(**operations.example("cad", "cad.scan_registration"))
        np.testing.assert_allclose(b["translation_mm"], [-1, -2, -3], atol=1e-8)
        self.assertLess(b["rms_all_mm"], 1e-7)

    def test_rule_failure(self):
        p = operations.example("cad", "cad.design_check")
        p["rules"][0]["max"] = 19.5
        self.assertFalse(cad_engineering.design_check(**p)["all_pass"])


class CAMGaps(unittest.TestCase):
    def test_power_limits(self):
        p = operations.example("cam", "cam.cutting_conditions")
        p["machine"]["cutting_power_kw"] = 0.001
        out = cam_engineering.cutting_conditions(**p)
        self.assertLessEqual(out["average_power_kw"], 0.001000001)
        self.assertLessEqual(out["average_torque_nm"], p["machine"]["torque_nm"])

    def test_motion_analytic(self):
        out = cam_engineering.trajectory_timing([[0, 0, 0], [10, 0, 0]], 600, [20, 20, 20], [100, 100, 100])
        self.assertAlmostEqual(out["cycle_time_s"], 1.1)
        out = cam_engineering.trajectory_timing([[0, 0, 0], [10, 0, 0], [10, 10, 0]], 600, [20] * 3, [100] * 3)
        self.assertEqual(out["segments"][0]["exit_mm_s"], 0)
        self.assertAlmostEqual(out["cycle_time_s"], 2.2)

    def test_swept_machine_collision(self):
        p = operations.example("cam", "cam.machine_envelope")
        self.assertTrue(cam_engineering.translation_machine_screen(**p)["screen_pass"])
        p["obstacles"] = [{"id": "x", "bounds": [[9, -1, 1], [11, 1, 3]]}]
        self.assertFalse(cam_engineering.translation_machine_screen(**p)["screen_pass"])

    def test_rest_obstacle_and_bounds(self):
        p = operations.example("cam", "cam.rest_raster")
        p["target_height"] = [[2] * 10 for _ in range(10)]
        for y in range(10):
            p["target_height"][y][5] = 5
        r = cam_engineering.rest_raster(**p)
        self.assertTrue(r["strokes"])
        for row in r["strokes"]:
            x = [v[0] for v in row["points_mm"]]
            self.assertTrue(max(x) <= 4 or min(x) >= 7)

    def test_scallop(self):
        out = cam_engineering.scallop_spacing(5, 0.01)
        self.assertAlmostEqual(5 - math.sqrt(25 - (out["stepover_mm"] / 2) ** 2), 0.01)

    def test_reconcile_and_pecks(self):
        before = operations._bored()
        job = handoff.create_handoff(before)["job"]
        after = copy.deepcopy(before)
        after["features"][1]["shape"]["at"] = [8, 5, 0]
        r = handoff.reconcile_handoff(before, after, job, True)
        self.assertFalse(r["existing_plan_usable"])
        self.assertFalse(r["promoted"])
        self.assertEqual(r["replacement"]["job"]["operations"][0]["holes"], [[8, 5]])
        out = cam_engineering.peck_drill([[5, 5]], 5, 0, 10, 2, 100, 1, 3000)
        self.assertEqual(out["pecks_per_hole"], 3)
        self.assertEqual([m["end"][2] for m in out["moves"] if m["kind"] == "feed"], [3, 1, 0])

    def test_gap_registry_and_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        for product in ("cad", "cam"):
            rows = competitive_gaps.catalogue(product)
            self.assertGreater(len(rows), 15)
            self.assertTrue(any(row["status"] == "external" for row in rows))
            self.assertEqual(TestClient(application(product)).get("/api/competitive-gaps").status_code, 200)
            for row in rows:
                if row["workflow"]:
                    for key in row["workflow"].split(";"):
                        self.assertIn(key, operations.BY_ID)


class AdditionalManufacturingGaps(unittest.TestCase):
    def test_multibend_lengths(self):
        out = cad_engineering.multi_bend_sheet(**operations.example("cad", "cad.multi_bend"))
        self.assertAlmostEqual(out["flat_length_mm"], 70 + math.pi * 5.66, places=7)
        self.assertEqual(len(out["bend_table"]), 2)

    def test_draft(self):
        out = cad_engineering.housing_draft_screen(operations._box())
        self.assertEqual(out["low_draft_faces"], 4)

    def test_rotary_envelope(self):
        p = operations.example("cam", "cam.rotary_envelope")
        self.assertTrue(cam_engineering.rotary_envelope(**p)["screen_pass"])
        p["poses"] = [[0, 0, 0, 0, 0], [0, 0, 0, 90, 0]]
        p["obstacles"] = [{"id": "x", "bounds": [[-1, -8, 3], [1, -6, 5]]}]
        self.assertFalse(cam_engineering.rotary_envelope(**p)["screen_pass"])

    def test_wire_taper(self):
        p = operations.example("cam", "cam.wire_taper")
        self.assertTrue(cam_engineering.tapered_wire_path(**p)["angle_screen_pass"])
        p["max_wire_angle_deg"] = 5
        self.assertFalse(cam_engineering.tapered_wire_path(**p)["angle_screen_pass"])


class HarnessAndTemplate(unittest.TestCase):
    def test_harness_capacity(self):
        p = operations.example("cad", "cad.harness")
        p["circuits"] *= 1
        p["circuits"].append({**p["circuits"][0], "id": "W2", "outer_diameter_mm": 4})
        out = cad_engineering.harness_route(**p)
        self.assertTrue(out["circuits"][0]["routed"])
        self.assertFalse(out["circuits"][1]["routed"])
        self.assertAlmostEqual(out["circuits"][0]["length_mm"], 200)

    def test_operation_template(self):
        p = operations.example("cam", "cam.operation_template")
        out = cam_engineering.operation_template(**p)
        self.assertTrue(out["plan"]["geometric_screen_pass"])
        self.assertEqual(out["job"]["operations"][0]["holes"], [[10.0, 10]])
        p["parameters"]["X"] = 100
        with self.assertRaises(InputError):
            cam_engineering.operation_template(**p)


if __name__ == "__main__":
    unittest.main()
