import unittest
import numpy as np
from workbench import geometry_maturity as gm, motion_maturity as mm, sector_physics as sp
from workbench.operations import example, execute
from workbench.core import InputError


class Geometry(unittest.TestCase):
    def test_clearance(self):
        p = example("cad", "cad.assembly_clearance")
        a = gm.assembly_clearance(**p)
        self.assertFalse(a["clearance_screen_pass"])
        self.assertAlmostEqual(a["findings"][0]["distance_mm"], 0.5)
        p["parts"][1]["translation"] = [19, 0, 0]
        a = gm.assembly_clearance(**p)
        self.assertAlmostEqual(a["findings"][0]["overlap_mm3"], 50)
        p["parts"][1]["translation"] = [40, 0, 0]
        self.assertTrue(gm.assembly_clearance(**p)["clearance_screen_pass"])

    def test_broadphase_large_repeated(self):
        doc = example("cad", "cad.assembly_clearance")["parts"][0]["document"]
        p = [{"id": str(i), "document": doc, "translation": [100 * i, 0, 0]} for i in range(500)]
        r = gm.assembly_clearance(p)
        self.assertEqual(r["geometry_cache_size"], 1)
        self.assertEqual(r["exact_pairs"], 0)
        self.assertTrue(r["clearance_screen_pass"])

    def test_bezier(self):
        p = example("cad", "cad.bezier_join")
        self.assertTrue(gm.bezier_join(**p)["G2"])
        p["right"][2] = [5, 2, 0]
        r = gm.bezier_join(**p)
        self.assertTrue(r["G1"])
        self.assertFalse(r["G2"])
        p["right"][1] = [3, 0, 0]
        with self.assertRaises(InputError):
            gm.bezier_join(**p)

    def test_four_bar(self):
        p = example("cad", "cad.four_bar")
        r = gm.four_bar(**p)
        self.assertTrue(r["all_closed"])
        for row in r["positions"]:
            self.assertLess(row["closure_residual_mm"], 1e-8)
        r = gm.four_bar(100, 10, 10, 10, [0, 180])
        self.assertFalse(r["all_closed"])

    def test_scan(self):
        r = gm.plane_segments(**example("cad", "cad.plane_segments"))
        self.assertEqual(len(r["planes"]), 2)
        self.assertEqual(len(r["unassigned_indices"]), 0)
        self.assertTrue(all(p["max_mm"] < 1e-9 for p in r["planes"]))


class Motion(unittest.TestCase):
    def test_quintic(self):
        p = example("cam", "cam.quintic_timing")
        r = mm.quintic_timing(**p)
        for row in r["segments"]:
            for field, lim in [
                ("peak_axis_velocity", "axis_velocity"),
                ("peak_axis_acceleration", "axis_acceleration"),
                ("peak_axis_jerk", "axis_jerk"),
            ]:
                self.assertTrue(np.all(row[field] <= np.array(p[lim]) + 1e-8))
        t = r["cycle_time_s"]
        self.assertGreaterEqual(t, 1.875)

    def test_continuous(self):
        p = example("cam", "cam.continuous_ac")
        r = mm.continuous_ac(**p)
        self.assertTrue(r["feasible"])
        self.assertLessEqual(r["max_tcp_chord_error_bound_mm"], p.get("tcp_error_mm", 0.05))
        for i, row in enumerate(r["poses"]):
            n = np.array(p["points"][i]["axis"])
            n /= np.linalg.norm(n)
            self.assertTrue(
                np.allclose(row[:3] - p["tool_length_mm"] * mm._axis(*row[3:]), p["points"][i]["tcp"], atol=1e-6)
            )
        # Force large rotation relative to chord tolerance.
        p["points"][1]["axis"] = [0, -1, 0]
        self.assertFalse(mm.continuous_ac(**p)["feasible"])

    def test_collision_singularity(self):
        p = example("cam", "cam.continuous_ac")
        p["components"] = [{"id": "head", "bounds": [[-10, -10, -10], [10, 10, 10]]}]
        p["obstacles"] = [{"id": "fixture", "bounds": [[-100, -100, -100], [100, 100, 100]]}]
        r = mm.continuous_ac(**p)
        self.assertFalse(r["feasible"])
        self.assertFalse(r["collision_screen"]["screen_pass"])
        p = example("cam", "cam.continuous_ac")
        p["points"][0]["axis"] = [0, 0, 1]
        p["points"][1]["axis"] = [0, 0, 1]
        r = mm.continuous_ac(**p)
        self.assertFalse(r["feasible"])
        self.assertEqual(r["singular_waypoints"], [0, 1])

    def test_robot(self):
        p = example("cam", "cam.robot_ik")
        r = mm.robot_ik(**p)
        self.assertTrue(r["all_pose_targets_converged"])
        self.assertLess(r["targets"][0]["position_error_mm"], 0.01)
        p["targets"][0]["position_mm"] = [400, 400, 0]
        self.assertFalse(mm.robot_ik(**p)["all_pose_targets_converged"])


class Physics(unittest.TestCase):
    def test_creep(self):
        r = sp.creep_norton(100, 300, 5, 1e-10, 1, 0)
        self.assertAlmostEqual(r["accumulated_creep_strain"], 5e-8)

    def test_cstr(self):
        r = sp.cstr_species(1, 0.1, 10, 0.2)
        self.assertAlmostEqual(r["outlet_mol_m3"], 10 / 3)
        self.assertLess(r["mass_balance_residual_mol_s"], 1e-12)

    def test_optics(self):
        r = sp.optical_paraxial([{"kind": "lens", "focal_length_mm": 100}, {"kind": "drift", "length_mm": 100}], 1, 0)
        self.assertAlmostEqual(r["trace"][-1]["height_mm"], 0)
        self.assertLess(r["determinant_error"], 1e-12)

    def test_springback(self):
        r = sp.springback_beam(200e9, 250e6, 0.02, 0.002, 0.5)
        self.assertAlmostEqual(r["unloaded_curvature_per_m"], 0)
        r = sp.springback_beam(200e9, 250e6, 0.02, 0.002, 10)
        self.assertGreater(r["unloaded_curvature_per_m"], 0)
        self.assertLess(r["unloaded_curvature_per_m"], 10)

    def test_moisture(self):
        r = sp.moisture_strain([1, 1, 1], [0.1, 0.2, 0.3], 0.05)
        self.assertTrue(np.allclose(r["dimension_changes_m"], [0.005, 0.01, 0.015]))

    def test_registered_examples(self):
        for op in [
            "cad.assembly_clearance",
            "cad.bezier_join",
            "cad.four_bar",
            "cad.plane_segments",
            "cam.quintic_timing",
            "cam.continuous_ac",
            "cam.robot_ik",
            "science.creep",
            "science.cstr",
            "science.optical",
            "science.springback",
            "science.moisture",
        ]:
            p = "cam" if op.startswith("cam.") else "cad"
            self.assertIsInstance(execute(p, op, example(p, op)), dict)
