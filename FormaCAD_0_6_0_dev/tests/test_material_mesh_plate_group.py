import math
import unittest
import numpy as np
from workbench.core import InputError
from workbench.operations import example, execute
from workbench.finite_plasticity import hencky_j2_history
from workbench.mesh_transfer import transfer_tet_fields, untangle_tetrahedra
from workbench.scan_parameterization import reconstruct_scan_chart
from workbench.nonlinear_plate import nonlinear_clamped_plate
from workbench.phase_field import antiplane_phase_field
from workbench.chatter_screen import regenerative_lobes


class MaterialMeshPlateGroup(unittest.TestCase):
    def test_hencky_hydrostatic(self):
        E = 200e9
        nu = 0.3
        F = np.eye(3) * 1.02
        r = hencky_j2_history(E, nu, 250e6, 1e9, [F.tolist()])["history"][0]
        np.testing.assert_allclose(
            r["kirchhoff_stress_pa"], np.eye(3) * E / (3 * (1 - 2 * nu)) * 3 * math.log(1.02), rtol=1e-12, atol=1e-5
        )
        self.assertEqual(r["equivalent_plastic_strain"], 0)

    def test_hencky_return_and_objectivity(self):
        p = example("cad", "science.hencky_j2")
        r = hencky_j2_history(**p)
        self.assertGreater(r["history"][1]["equivalent_plastic_strain"], 0)
        self.assertLess(r["max_yield_excess_pa"], 1e-3)
        self.assertLess(r["max_plastic_volume_log_error"], 1e-12)
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        p["deformation_history"].append((R @ np.array(p["deformation_history"][-1])).tolist())
        q = hencky_j2_history(**p)["history"]
        np.testing.assert_allclose(
            q[-1]["cauchy_stress_pa"], R @ q[-2]["cauchy_stress_pa"] @ R.T, rtol=1e-10, atol=1e-4
        )
        self.assertAlmostEqual(q[-1]["equivalent_plastic_strain"], q[-2]["equivalent_plastic_strain"], places=10)

    def test_hencky_inversion(self):
        with self.assertRaises(InputError):
            hencky_j2_history(1e7, 0.3, 1e6, 0, [[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]])

    def test_transfer_affine_and_outside(self):
        p = example("cad", "science.tet_field_transfer")
        p["target_nodes"].append([2, 0, 0])
        r = transfer_tet_fields(**p)
        self.assertEqual(r["unresolved_count"], 1)
        self.assertAlmostEqual(r["targets"][0]["fields"]["temperature"][0], 314)
        self.assertAlmostEqual(r["targets"][1]["fields"]["temperature"][0], 315)
        self.assertEqual(r["targets"][-1]["status"], "outside_no_extrapolation")

    def test_transfer_common_face(self):
        p = example("cad", "science.tet_field_transfer")
        p["source_nodes"].append([0, 0, -1])
        p["source_elements"].append([0, 2, 1, 4])
        p["nodal_fields"]["temperature"].append([270])
        p["target_nodes"] = [[0.2, 0.3, 0]]
        r = transfer_tet_fields(**p)
        self.assertTrue(r["all_transferred"])
        self.assertAlmostEqual(r["targets"][0]["fields"]["temperature"][0], 308)

    def test_untangle_fixed_and_minimum(self):
        p = example("cad", "science.tet_untangle")
        r = untangle_tetrahedra(**p)
        self.assertTrue(r["repaired"])
        self.assertLess(r["initial_minimum_volume_ratio"], 0)
        self.assertGreaterEqual(r["final_minimum_volume_ratio"], 0.05 - 1e-8)
        np.testing.assert_allclose(r["nodes_m"][:3], p["current_nodes"][:3])

    def test_untangle_no_move_valid(self):
        p = example("cad", "science.tet_untangle")
        p["current_nodes"] = p["reference_nodes"]
        r = untangle_tetrahedra(**p)
        self.assertTrue(r["repaired"])
        self.assertEqual(r["maximum_movement_m"], 0)

    def test_scan_plane_rotated(self):
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        pts = (np.array([[i, j, 0] for i in range(6) for j in range(7)]) @ R.T + [5, 9, 10]).tolist()
        r = reconstruct_scan_chart(pts, 3, 3, 2, 0, validation_points=[[7.5, 9, 13.1]])
        self.assertLess(r["training"]["max_mm"], 1e-9)
        self.assertLess(r["validation"]["max_mm"], 1e-9)
        self.assertAlmostEqual(np.linalg.det(r["chart_basis"]), 1)

    def test_scan_degenerate(self):
        with self.assertRaises(InputError):
            reconstruct_scan_chart([[i, 0, 0] for i in range(20)], 3, 3, 2)

    def test_nonlinear_plate_symmetry_and_balance(self):
        p = example("cad", "science.nonlinear_plate")
        r = nonlinear_clamped_plate(**p)
        self.assertTrue(r["converged"])
        w = r["displacements_and_rotations"][:, 2].reshape(4, 4)
        np.testing.assert_allclose(w, w[::-1, :], atol=1e-10)
        np.testing.assert_allclose(w, w[:, ::-1], atol=1e-10)
        self.assertAlmostEqual(r["total_applied_transverse_force_N"], 1000)
        self.assertAlmostEqual(r["total_reaction_transverse_force_N"], -1000)

    def test_nonlinear_plate_stiffening(self):
        p = example("cad", "science.nonlinear_plate")
        p["pressure_pa"] = 1e4
        a = nonlinear_clamped_plate(**p)
        p["pressure_pa"] = 2e4
        b = nonlinear_clamped_plate(**p)
        self.assertTrue(a["converged"] and b["converged"])
        self.assertLess(
            b["history"][-1]["max_transverse_displacement_m"], 2 * a["history"][-1]["max_transverse_displacement_m"]
        )

    def test_phase_homogeneous_analytic_and_irreversibility(self):
        p = example("cad", "science.antiplane_phase_field")
        r = antiplane_phase_field(**p)
        self.assertTrue(r["converged"])
        last = r["history"][-1]
        expected = 1000 * 0.1**2 / (1000 * 0.1**2 + 10 / 0.2)
        np.testing.assert_allclose(last["damage"], expected, atol=1e-6)
        for a, b in zip(r["history"], r["history"][1:]):
            self.assertTrue(np.all(b["damage"] >= a["damage"] - 1e-12))

    def test_phase_initial_crack_preservation(self):
        p = example("cad", "science.antiplane_phase_field")
        p["initial_damage"] = [0.8, 0, 0, 0]
        r = antiplane_phase_field(**p)
        self.assertTrue(r["converged"])
        self.assertGreaterEqual(r["history"][-1]["damage"][0], 0.8)

    def test_chatter_characteristic(self):
        r = regenerative_lobes(**example("cam", "cam.regenerative_lobes"))
        self.assertGreater(r["sample_count"], 0)
        self.assertLess(r["max_characteristic_residual"], 1e-8)
        self.assertAlmostEqual(r["scalar_minimum_critical_depth_mm"], 2 * 10000 * 0.02 * 1.02 / 1000)
        self.assertTrue(
            all(
                p["critical_depth_mm"] >= r["scalar_minimum_critical_depth_mm"] - 1e-10
                for l in r["lobes"]
                for p in l["points"]
            )
        )

    def test_registered(self):
        for sku in ("cad", "cam"):
            ops = [
                "science.hencky_j2",
                "science.tet_field_transfer",
                "science.tet_untangle",
                "science.nonlinear_plate",
                "science.antiplane_phase_field",
            ]
            ops += ["cad.scan_chart"] if sku == "cad" else ["cam.regenerative_lobes"]
            for op in ops:
                self.assertIsInstance(execute(sku, op, example(sku, op)), dict)
