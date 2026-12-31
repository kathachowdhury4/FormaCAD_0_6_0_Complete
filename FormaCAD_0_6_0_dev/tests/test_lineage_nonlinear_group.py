import math
import unittest
import numpy as np
from workbench.core import InputError
from workbench.operations import example, execute
from workbench.topology_lineage import coincident_lineage
from workbench.scattered_surface import reconstruct_uv_surface
from workbench.turning_depth import radial_groove, thread_helix
from workbench.finite_strain_mixed import mixed_finite_strain, _element
from workbench.friction_equilibrium import friction_contact_equilibrium
from workbench.profile_post import verified_linear_post


class LineageNonlinearGroup(unittest.TestCase):
    def test_lineage_split_and_merge(self):
        p = example("cad", "cad.coincident_lineage")
        r = coincident_lineage(**p)
        split = [x for x in r["faces"]["before"] if x["state"] == "multiple_overlap_partial"]
        self.assertEqual(len(split), 1)
        self.assertAlmostEqual(split[0]["covered"], 80)
        self.assertEqual(len([x for x in r["faces"]["overlaps"] if x["before_index"] == split[0]["index"]]), 2)
        q = coincident_lineage(p["after"], p["before"])
        self.assertEqual(len([x for x in q["faces"]["after"] if x["state"] == "multiple_overlap_partial"]), 1)

    def test_lineage_unchanged(self):
        p = example("cad", "cad.coincident_lineage")["before"]
        r = coincident_lineage(p, p)
        self.assertEqual(len(r["faces"]["retained"]), 6)
        self.assertEqual(len(r["edges"]["retained"]), 12)

    def test_surface_exact_and_holdout(self):
        r = reconstruct_uv_surface(**example("cad", "cad.reconstruct_uv_surface"))
        self.assertTrue(r["converged"])
        self.assertLess(r["training"]["max_mm"], 1e-10)
        self.assertLess(r["validation"]["max_mm"], 1e-10)

    def test_surface_robust_outlier(self):
        p = example("cad", "cad.reconstruct_uv_surface")
        p["samples"][14]["point_mm"][2] += 5
        p["huber_mm"] = 0.005
        p["max_iterations"] = 50
        r = reconstruct_uv_surface(**p)
        self.assertGreaterEqual(r["downweighted_count"], 1)
        self.assertLess(r["validation"]["max_mm"], 0.02)
        for s in p["samples"]:
            s["uv"] = [0, 0]
        with self.assertRaises(InputError):
            reconstruct_uv_surface(**p)

    def test_groove_overlap_and_volume(self):
        p = example("cam", "cam.radial_groove")
        r = radial_groove(**p)
        self.assertAlmostEqual(r["removed_annular_volume_mm3"], math.pi * (20**2 - 15**2) * 10)
        self.assertLessEqual(np.diff(r["axial_centers_mm"]).max(), 3)
        self.assertEqual(len(r["radial_levels_mm"]), 5)
        self.assertAlmostEqual(r["passes"][0]["insert_interval_mm"][0], 10)
        self.assertAlmostEqual(r["passes"][-1]["insert_interval_mm"][1], 20)
        p["insert_width_mm"] = 11
        with self.assertRaises(InputError):
            radial_groove(**p)

    def test_thread_multistart(self):
        p = example("cam", "cam.thread_helix")
        r = thread_helix(**p)
        self.assertEqual(r["lead_mm"], 4)
        self.assertEqual(r["axial_feed_mm_min"], 1200)
        self.assertEqual(len(r["tracks"]), 10)
        self.assertLessEqual(r["chord_error_bound_mm"], 0.02)
        a, b = r["tracks"][:2]
        np.testing.assert_allclose(a["points_mm"][:, :2], -b["points_mm"][:, :2], atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(a["points_mm"][:, :2], axis=1), a["radius_mm"])
        self.assertAlmostEqual(a["points_mm"][-1, 2], 10)

    def test_consistent_tangent(self):
        g = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        Y = np.array([[0.1, 0.2, 0.3], [1.2, 0.3, 0.4], [0.2, 1.3, 0.5]])

        def response(Y):
            return _element(Y.T @ g, g, 4.0, 3.0, 0.5)

        f, K, _, _ = response(Y)
        fd = np.zeros_like(K)
        for i in range(Y.size):
            plus = Y.copy()
            minus = Y.copy()
            plus.flat[i] += 1e-6
            minus.flat[i] -= 1e-6
            fd[:, i] = (response(plus)[0] - response(minus)[0]) / 2e-6
        np.testing.assert_allclose(K, fd, rtol=1e-7, atol=1e-8)

    def test_finite_bar_analytic(self):
        p = example("cad", "science.mixed_finite_strain")
        r = mixed_finite_strain(**p)
        self.assertTrue(r["converged"])
        a = 1 + r["history"][-1]["displacement_m"][1, 0]
        self.assertAlmostEqual(1000 * a * (a * a - 1) / 2, 50, places=6)

    def test_mixed_element_rigid_rotation(self):
        nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        u = np.array(nodes) @ R.T - nodes
        p = {
            "nodes": nodes,
            "elements": [
                {"kind": "tet", "nodes": [0, 1, 2, 3], "E_pa": 1000, "nu": 0.25},
                {"kind": "membrane", "nodes": [0, 1, 2], "E_pa": 1000, "nu": 0.25, "thickness_m": 0.1},
                {"kind": "bar", "nodes": [0, 1], "E_pa": 1000, "area_m2": 0.1},
            ],
            "fixed": [{"node": i, "component": j, "value": float(u[i, j])} for i in range(4) for j in range(3)],
            "loads": [],
        }
        r = mixed_finite_strain(**p)
        self.assertTrue(r["converged"])
        self.assertLess(r["history"][-1]["strain_energy_J"], 1e-20)
        for e in r["history"][-1]["element_results"]:
            np.testing.assert_allclose(e["principal_stretches"], 1)

    def test_mixed_tet_membrane_force_coupling(self):
        nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        p = {
            "nodes": nodes,
            "elements": [
                {"kind": "tet", "nodes": [0, 1, 2, 3], "E_pa": 1000, "nu": 0.25},
                {"kind": "membrane", "nodes": [0, 1, 2], "E_pa": 1000, "nu": 0.25, "thickness_m": 0.1},
                {"kind": "bar", "nodes": [0, 1], "E_pa": 1000, "area_m2": 0.1},
            ],
            "fixed": [{"node": i, "component": j} for i in range(4) for j in range(3) if (i, j) != (1, 0)],
            "loads": [{"node": 1, "force_N": [10, 0, 0]}],
        }
        r = mixed_finite_strain(**p)
        self.assertTrue(r["converged"])
        a = 1 + r["history"][-1]["displacement_m"][1, 0]
        k = 1200 / 6 + 0.05 * 1000 / (1 - 0.25**2) + 0.1 * 1000
        self.assertAlmostEqual(k * a * (a * a - 1) / 2, 10, places=6)

    def test_friction_equilibrium_stick_slide(self):
        r = friction_contact_equilibrium(**example("cad", "science.friction_contact_equilibrium"))
        self.assertTrue(r["converged"])
        h = r["history"]
        np.testing.assert_allclose(h[1]["displacement_m"], [1 / 600, -0.01])
        np.testing.assert_allclose(h[2]["contact_force_local_N"], [[10, -3, 0]])
        np.testing.assert_allclose(h[3]["contact_force_local_N"], [[10, 3, 0]])
        np.testing.assert_allclose(h[-1]["contact_force_local_N"], 0)
        self.assertGreater(h[-2]["friction_dissipation_J"][0], 0)
        self.assertLess(max(x["force_residual_N"] for x in h), 1e-7)

    def test_friction_invalid_matrix(self):
        p = example("cad", "science.friction_contact_equilibrium")
        p["stiffness"] = [[1, 2], [2, 1]]
        with self.assertRaises(InputError):
            friction_contact_equilibrium(**p)

    def test_post_incremental_rounding(self):
        p = example("cam", "cam.verified_linear_post")
        p["moves"] = [
            {
                "kind": "feed",
                "end": [i * 0.123456, 0, 0, 0, 0, 0],
                "feed": 123,
                "spindle_direction": "ccw" if i > 20 else "cw",
            }
            for i in range(1, 51)
        ]
        r = verified_linear_post(**p)
        self.assertTrue(r["matches_requested_trace"])
        self.assertIn("G20 G91", r["program"])
        self.assertIn("M4", r["program"])
        self.assertLess(r["audit"]["maximum_axis_error_mm"], 0.001)

    def test_post_absolute_axis_rejection(self):
        p = example("cam", "cam.verified_linear_post")
        p["profile"] = {"units": "mm", "distance_mode": "absolute", "axes": "XYZ"}
        self.assertTrue(verified_linear_post(**p)["matches_requested_trace"])
        p["moves"][0]["end"][3] = 10
        with self.assertRaises(InputError):
            verified_linear_post(**p)

    def test_registered(self):
        for sku in ("cad", "cam"):
            ops = ["cad.coincident_lineage", "science.mixed_finite_strain", "science.friction_contact_equilibrium"]
            ops += (
                ["cad.reconstruct_uv_surface"]
                if sku == "cad"
                else ["cam.radial_groove", "cam.thread_helix", "cam.verified_linear_post"]
            )
            for op in ops:
                self.assertIsInstance(execute(sku, op, example(sku, op)), dict)
