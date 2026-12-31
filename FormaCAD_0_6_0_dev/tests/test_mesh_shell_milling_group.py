"""Analytical, invariant and rejection fixtures for UV, materials and machining."""

import unittest
import numpy as np
from workbench import operations
from workbench.core import InputError
from workbench.mesh_uv import harmonic_disk_uv
from workbench.scan_icp import point_plane_icp
from workbench.viscoelastic import maxwell_history
from workbench.shell_equilibrium import faceted_shell_equilibrium
from workbench.milling_force import helical_milling_forces, taylor_tool_life
from workbench.radiative_thermal import radiative_thermal


class MeshShellMillingTests(unittest.TestCase):
    def test_disk_chart(self):
        q = operations._uv_disk_example()
        r = harmonic_disk_uv(**q)
        self.assertTrue(r["valid_chart"])
        self.assertEqual(r["nonpositive_faces"], 0)
        np.testing.assert_allclose(np.linalg.norm(r["uv"][r["boundary"]], axis=1), 1)
        np.testing.assert_allclose(r["uv"][4], r["uv"][:4].mean(0), atol=1e-12)

    def test_wrong_winding(self):
        q = operations._uv_disk_example()
        q["triangles"][0].reverse()
        with self.assertRaises(InputError):
            harmonic_disk_uv(**q)

    def test_closed_mesh_rejected(self):
        with self.assertRaises(InputError):
            harmonic_disk_uv([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])

    def test_icp_translation(self):
        r = point_plane_icp(**operations._icp_example())
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["translation_mm"], [-0.02, -0.04, -0.06], atol=1e-9)
        np.testing.assert_allclose(r["rotation"], np.eye(3), atol=1e-9)

    def test_icp_planar_unobservable(self):
        x = [[i, j, 0] for i in range(3) for j in range(3)]
        with self.assertRaises(InputError):
            point_plane_icp(x, x, [[0, 0, 1]] * 9, 1)

    def test_maxwell_ramp_hold(self):
        r = maxwell_history(1e9, 2e6, [{"shear_pa": 3e6, "relaxation_s": 2}], [1, 3], [[0, 0, 0, 0.1, 0, 0]] * 2)
        q = 3e6 * 0.1 * (-np.expm1(-0.5)) / 0.5
        self.assertAlmostEqual(r["history"][0]["stress_pa"][0, 1], 2e5 + q, places=7)
        self.assertAlmostEqual(r["history"][1]["stress_pa"][0, 1], 2e5 + q * np.exp(-1), places=7)

    def test_maxwell_hydrostatic(self):
        r = maxwell_history(1e6, 2e6, [{"shear_pa": 1e6, "relaxation_s": 1}], [1], [[0.01, 0.01, 0.01, 0, 0, 0]])
        np.testing.assert_allclose(r["history"][0]["stress_pa"], np.eye(3) * 30000)

    def test_shell_free_equilibrium(self):
        q = operations._shell_solve_example()
        q["fixed"] = [r for r in q["fixed"] if (r["node"], r["component"]) != (3, 2)]
        q["loads"] = [{"node": 3, "force_N": [0, 0, 2]}]
        r = faceted_shell_equilibrium(**q)
        self.assertTrue(r["converged"])
        h = r["history"][-1]
        self.assertLess(h["normalized_residual"], 1e-6)
        self.assertGreater(h["displacement_m"][3, 2], 0)
        np.testing.assert_allclose(h["reaction_N"].sum(0), [0, 0, -2], atol=1e-6)

    def test_shell_zero_energy(self):
        q = operations._shell_solve_example()
        for row in q["fixed"]:
            row["value"] = 0
        r = faceted_shell_equilibrium(**q)
        self.assertTrue(r["converged"])
        self.assertLess(r["history"][-1]["membrane_energy_J"], 1e-20)

    def test_milling_analytic_one_tooth(self):
        r = helical_milling_forces(10, 1, 0, 2, 0.1, 1000, [0, 180], {"Kt": 1000, "Kr": 0, "Ka": 0}, 360, 5)
        self.assertAlmostEqual(r["peak_resultant_N"], 200, places=8)
        self.assertAlmostEqual(r["torque_Nm"][90], 1, places=8)
        self.assertAlmostEqual(r["power_W"][90], 1000 * 2 * np.pi / 60, places=8)

    def test_zero_depth(self):
        r = helical_milling_forces(10, 4, 30, 0, 0.1, 1000, [0, 180], {"Kt": 1000, "Kr": 10, "Ka": 1})
        self.assertEqual(r["peak_resultant_N"], 0)

    def test_taylor_fit_and_ood(self):
        q = operations._life_example()
        q["query_speed_m_min"] = [100, 1000]
        r = taylor_tool_life(**q)
        self.assertTrue(r["validation_passed"])
        self.assertAlmostEqual(r["taylor_n"], 0.25, places=10)
        self.assertAlmostEqual(r["predicted_life_min"][0], 16, places=8)
        self.assertIsNone(r["predicted_life_min"][1])

    def test_taylor_bad_holdout_rejects(self):
        q = operations._life_example()
        q["validation"][0]["life_min"] *= 2
        r = taylor_tool_life(**q)
        self.assertFalse(r["validation_passed"])
        self.assertEqual(r["predicted_life_min"], [None])

    def test_thermal_energy_balance(self):
        r = radiative_thermal(**operations._radiative_example())
        self.assertTrue(r["converged"])
        self.assertLess(r["energy_balance_error_W"], 1e-6)
        self.assertGreater(r["temperature_K"][3], 300)

    def test_thermal_ambient_constant(self):
        q = operations._radiative_example()
        q["loads"] = []
        r = radiative_thermal(**q)
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["temperature_K"], 300, atol=1e-9)

    def test_thermal_unanchored_rejected(self):
        q = operations._radiative_example()
        q["faces"] = []
        with self.assertRaises(InputError):
            radiative_thermal(**q)

    def test_registered_examples(self):
        ids = (
            "cad.harmonic_disk_uv",
            "cad.point_plane_icp",
            "science.maxwell_history",
            "science.faceted_shell_equilibrium",
            "cam.helical_milling_forces",
            "cam.taylor_tool_life",
            "science.radiative_thermal",
        )
        for key in ids:
            o = operations.BY_ID[key]
            for sku in o.products:
                self.assertIn(key, [row["id"] for row in operations.catalogue(sku)])
                self.assertFalse(operations.execute(sku, key, operations.example(sku, key))["release_authorized"])
