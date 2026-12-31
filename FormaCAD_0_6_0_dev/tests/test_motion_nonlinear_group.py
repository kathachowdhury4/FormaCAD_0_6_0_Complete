import math
import unittest
import numpy as np
from workbench.motion_depth import (
    tool_assembly_clearance,
    ac_machine_clearance,
    robot_path,
    blended_polyline,
    nc_trace_match,
    segment_box_distance,
)
from workbench.nonlinear_depth import nonlinear_truss_transient, radiating_slab, gyroscopic_modes
from workbench.operations import execute, example


class MotionNonlinearGroup(unittest.TestCase):
    def test_exact_segment_aabb(self):
        self.assertAlmostEqual(segment_box_distance([-2, 2, 0], [2, 2, 0], [-1, -1, -1], [1, 1, 1]), 1.0)
        self.assertEqual(segment_box_distance([-2, 0, 0], [2, 0, 0], [-1, -1, -1], [1, 1, 1]), 0)
        self.assertAlmostEqual(segment_box_distance([2, 2, 2], [2, 2, 2], [-1, -1, -1], [1, 1, 1]), math.sqrt(3))

    def test_tool_clear_and_midpath_collision(self):
        p = example("cam", "cam.tool_assembly_clearance")
        self.assertTrue(tool_assembly_clearance(**p)["screen_pass"])
        p["obstacles"] = [[[4, -1, 6], [6, 1, 8]]]
        r = tool_assembly_clearance(**p)
        self.assertFalse(r["screen_pass"])
        self.assertEqual(r["segments"][0]["status"], "envelope_intersection")

    def test_tool_near_contact_and_budget(self):
        p = example("cam", "cam.tool_assembly_clearance")
        p["obstacles"] = [[[4, 2, 6], [6, 4, 8]]]
        p["max_depth"] = 4
        self.assertFalse(tool_assembly_clearance(**p)["screen_pass"])
        p["query_budget"] = 1
        self.assertFalse(tool_assembly_clearance(**p)["screen_pass"])

    def test_ideal_ac_sweep_collision(self):
        p = {
            "poses": [[0, 0, 10, 0, 0], [0, 0, 10, 90, 0]],
            "tool_length_mm": 10,
            "components": [{"start_mm": 0, "end_mm": 0, "radius_mm": 0.5}],
            "obstacles": [[[-1, 6, 2], [1, 8, 4]]],
        }
        self.assertFalse(ac_machine_clearance(**p)["screen_pass"])
        p["obstacles"] = [[[20, 20, 20], [21, 21, 21]]]
        self.assertTrue(ac_machine_clearance(**p)["screen_pass"])

    def test_robot_detour(self):
        dh = [
            {"a_mm": 10, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-120, 120], "radius_mm": 0.3},
            {"a_mm": 10, "d_mm": 0, "alpha_deg": 0, "limits_deg": [-170, 170], "radius_mm": 0.3},
        ]
        r = robot_path(
            dh, [-45, 0], [45, 0], [[[14, -2, -1], [16, 2, 1]]], seed=4, iterations=600, query_budget=40000, step_deg=20
        )
        self.assertTrue(r["feasible"])
        self.assertGreater(len(r["joint_path_deg"]), 2)
        self.assertTrue(all(e["status"] == "separation_bounded" for e in r["edge_checks"]))
        self.assertFalse(r["release_authorized"])

    def test_robot_endpoint_blocked(self):
        p = example("cam", "cam.robot_path")
        p["obstacles"] = [[[4, -1, -1], [6, 1, 1]]]
        self.assertFalse(robot_path(**p)["feasible"])

    def test_corner_geometry(self):
        r = blended_polyline([[0, 0, 0], [10, 0, 0], [10, 10, 0]], 0.1, 100, 500)
        arc = r["pieces"][1]
        self.assertLessEqual(r["corners"][0]["deviation_bound_mm"], 0.1 + 1e-12)
        self.assertLessEqual(arc["sagitta_mm"], 0.01 + 1e-12)
        np.testing.assert_allclose(r["pieces"][0]["end"], arc["points"][0])
        np.testing.assert_allclose(r["pieces"][2]["start"], arc["points"][-1])
        self.assertLessEqual(arc["centripetal_speed_cap_mm_min"], 60 * math.sqrt(100 * arc["radius_mm"]) + 1e-9)

    def test_nc_trace_tampering(self):
        p = example("cam", "cam.nc_trace_match")
        self.assertTrue(nc_trace_match(**p)["matches"])
        p["program"] = p["program"].replace("F300.000", "F700.000")
        r = nc_trace_match(**p)
        self.assertFalse(r["matches"])
        self.assertIn("feed_mismatch", r["issues"][0]["reasons"])

    def test_nc_spindle_direction_tampering(self):
        p = example("cam", "cam.nc_trace_match")
        p["program"] = p["program"].replace(" M3\n", " M4\n")
        r = nc_trace_match(**p)
        self.assertFalse(r["matches"])
        self.assertIn("spindle_mismatch", r["issues"][0]["reasons"])

    def test_truss_analytic(self):
        p = example("cad", "science.nonlinear_truss_transient")
        r = nonlinear_truss_transient(**p)
        self.assertTrue(r["converged"])
        exact = 0.01 * math.cos(math.sqrt(1000) * 0.02)
        self.assertAlmostEqual(r["history"][-1]["displacement_m"][1][0], exact, places=6)
        self.assertLess(r["max_equilibrium_residual_N"], 1e-6)

    def test_truss_rigid_rotation(self):
        p = example("cad", "science.nonlinear_truss_transient")
        p["fixed"] = [{"node": 0, "component": i} for i in range(3)]
        p["initial_displacement"] = [[0, 0, 0], [-1, 1, 0]]
        r = nonlinear_truss_transient(**p)
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["history"][-1]["displacement_m"][1], [-1, 1, 0], atol=1e-9)
        self.assertAlmostEqual(r["history"][-1]["strain"][0], 0.0)

    def test_radiation_energy_balance(self):
        p = example("cad", "science.radiating_slab")
        r = radiating_slab(**p)
        self.assertTrue(r["converged"])
        self.assertLess(max(r["temperature_K"]), 400.00001)
        self.assertLess(r["temperature_K"][0], 400)
        self.assertLess(r["max_energy_balance_error_J_m2"], 1e-4)

    def test_gyroscopic_analytic(self):
        r = gyroscopic_modes([[1, 0], [0, 1]], [[100, 0], [0, 100]], [[0, 0], [0, 0]], [[0, -1], [1, 0]], 5)
        freq = sorted(abs(x["eigenvalue"]["imag"]) for x in r["modes"])
        np.testing.assert_allclose(freq, [math.sqrt(106.25) - 2.5] * 2 + [math.sqrt(106.25) + 2.5] * 2, atol=1e-10)
        self.assertLess(max(x["normalized_residual"] for x in r["modes"]), 1e-10)

    def test_registered_examples(self):
        common = (
            "cam.robot_path",
            "science.nonlinear_truss_transient",
            "science.radiating_slab",
            "science.gyroscopic_modes",
        )
        for sku in ("cad", "cam"):
            for route in common:
                self.assertIsInstance(execute(sku, route, example(sku, route)), dict)
        for route in (
            "cam.tool_assembly_clearance",
            "cam.ac_machine_clearance",
            "cam.blended_polyline",
            "cam.nc_trace_match",
        ):
            self.assertIsInstance(execute("cam", route, example("cam", route)), dict)
