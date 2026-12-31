"""Analytical and invariant tests for the new bounded workflows."""

import unittest
import numpy as np
from workbench.operations import OPS, catalogue
from workbench.volumetric_fracture import phase_field_3d
from workbench.plastic_fem import plastic_tetrahedra
from workbench.conservative_transfer import conservative_tet_remap
from workbench.curved_shell import shell_hinge_energy
from workbench.manufacturing_physics import cutting_heat_slabs
from workbench.affine_calibration import affine_machine_calibration
from workbench.finite_plasticity import hencky_j2_history

X = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
T = [[0, 1, 2, 3]]


def fixed(u):
    return [{"node": i, "component": j, "value": float(u[i][j])} for i in range(4) for j in range(3)]


class VolumetricManufacturingTests(unittest.TestCase):
    def test_uniform_at2_closed_form(self):
        u = np.zeros((4, 3))
        u[1, 0] = 0.1
        E = 1000.0
        nu = 0.0
        Gc = 2.0
        ell = 0.2
        r = phase_field_3d(X, T, E, nu, Gc, ell, fixed(u), steps=3)
        self.assertTrue(r["converged"])
        expected = E * 0.1**2 / (E * 0.1**2 + Gc / ell)
        np.testing.assert_allclose(r["history"][-1]["damage"], expected, atol=1e-6)
        self.assertTrue(np.all(np.diff([h["damage"] for h in r["history"]], axis=0) >= -1e-12))

    def test_seed_damage_retained(self):
        r = phase_field_3d(X, T, 1000.0, 0.3, 2.0, 0.1, fixed(np.zeros((4, 3))), initial_damage=[0.8] * 4)
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["history"][-1]["damage"], 0.8, atol=1e-8)

    def test_plastic_matches_material_point(self):
        E = 200e9
        yield_pa = 250e6
        H = 1e9
        u = np.zeros((4, 3))
        u[1, 0] = 0.03
        r = plastic_tetrahedra(X, T, E, 0.3, yield_pa, H, fixed(u), steps=3)
        h = hencky_j2_history(E, 0.3, yield_pa, H, [np.diag([1 + i * 0.01, 1, 1]).tolist() for i in range(1, 4)])
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(
            r["history"][-1]["cauchy_stress_pa"][0], h["history"][-1]["cauchy_stress_pa"], rtol=1e-8, atol=1e-4
        )
        self.assertGreater(r["history"][-1]["equivalent_plastic_strain"][0], 0)

    def test_plastic_free_equilibrium(self):
        op = next(o for o in OPS if o.id == "science.plastic_tetrahedra")
        r = plastic_tetrahedra(**op.example())
        self.assertTrue(r["converged"])
        self.assertLess(r["history"][-1]["normalized_residual"], 1e-7)

    def test_inverted_step_not_committed(self):
        u = np.zeros((4, 3))
        u[1, 0] = -2
        r = plastic_tetrahedra(X, T, 1e6, 0.3, 1e5, 0, fixed(u), steps=2)
        self.assertFalse(r["converged"])
        self.assertEqual(r["history"], [])

    def test_remap_split_merge(self):
        new = X + [[0.5, 0, 0]]
        split = [[0, 4, 2, 3], [4, 1, 2, 3]]
        r = conservative_tet_remap(X, T, [9], new, split)
        self.assertTrue(r["complete_coverage"])
        np.testing.assert_allclose(r["target_values"], [9, 9])
        r = conservative_tet_remap(new, split, [2, 8], X, T)
        self.assertTrue(r["complete_coverage"])
        np.testing.assert_allclose(r["target_values"], [5])
        self.assertLess(r["conservation_error"], 1e-10)

    def test_remap_uncovered(self):
        r = conservative_tet_remap(X, T, [9], (np.array(X) + 4).tolist(), T)
        self.assertFalse(r["complete_coverage"])
        self.assertEqual(r["target_values"], [None])

    def test_hinge_objectivity(self):
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.2]])
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        r = shell_hinge_energy(x.tolist(), (x @ rot.T + 3).tolist(), [[0, 1, 2], [1, 3, 2]], 10)
        self.assertLess(r["energy_J"], 1e-20)

    def test_hinge_force_and_moment(self):
        o = next(o for o in OPS if o.id == "science.shell_hinges")
        r = o.function(**o.example())
        self.assertGreater(r["energy_J"], 0)
        np.testing.assert_allclose(r["net_force_N"], 0, atol=1e-8)
        np.testing.assert_allclose(r["net_moment_Nm"], 0, atol=1e-8)

    def test_multimode_characteristic(self):
        o = next(o for o in OPS if o.id == "cam.multimode_chatter")
        r = o.function(**o.example())
        self.assertGreater(r["sample_count"], 100)
        self.assertLess(r["max_characteristic_residual"], 1e-10)

    def test_heat_adiabatic(self):
        slab = {"cells": 10, "length_m": 0.01, "conductivity": 40, "volumetric_capacity": 3e6}
        r = cutting_heat_slabs(100, 2, 0.0001, 0.3, slab, slab, 0.01, 50)
        self.assertAlmostEqual(r["tool"]["stored_J"], 30, places=8)
        self.assertAlmostEqual(r["workpiece"]["stored_J"], 70, places=8)

    def test_heat_convection(self):
        o = next(o for o in OPS if o.id == "cam.cutting_heat_slabs")
        r = o.function(**o.example())
        for k in ("tool", "workpiece"):
            self.assertGreater(r[k]["ambient_loss_J"], 0)
            self.assertLess(abs(r[k]["energy_residual_J"]), 1e-8)

    def test_calibration_recovery_and_rejection(self):
        o = next(o for o in OPS if o.id == "cam.affine_calibration")
        args = o.example()
        r = affine_machine_calibration(**args)
        self.assertTrue(r["validation_passed"])
        np.testing.assert_allclose(r["proposed_command_mm"][0], [1.9, 3, 4], atol=1e-9)
        args["validation_measured_mm"][0][0] += 1
        r = affine_machine_calibration(**args)
        self.assertFalse(r["validation_passed"])
        self.assertEqual(r["proposed_command_mm"], [None, None])

    def test_registration(self):
        for o in [
            o
            for o in OPS
            if o.id
            in {
                "science.phase_field_3d",
                "science.plastic_tetrahedra",
                "science.shell_hinges",
                "science.conservative_tet_remap",
                "cam.multimode_chatter",
                "cam.cutting_heat_slabs",
                "cam.affine_calibration",
            }
        ]:
            for sku in o.products:
                self.assertIn(o.id, [row["id"] for row in catalogue(sku)])
            self.assertFalse(o.function(**o.example())["release_authorized"])
