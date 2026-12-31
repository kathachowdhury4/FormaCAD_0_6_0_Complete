import math
import unittest
import numpy as np
from scipy.integrate import quad
from workbench.core import InputError
from workbench.fracture_contact import frictional_interface, cohesive_interface, paris_crack_life
from workbench.adaptive_fem import adaptive_diffusion
from workbench.continuation import truss_arclength
from workbench.substructure import coupled_substructures
from workbench.trochoidal import straight_slot_trochoid
from workbench.operations import execute, example


class FractureContinuationGroup(unittest.TestCase):
    def test_friction_stick_slip_open(self):
        r = frictional_interface(**example("cad", "science.frictional_interface"))["history"]
        self.assertEqual([x["state"] for x in r], ["open", "sticking", "sticking", "sliding", "sticking", "open"])
        np.testing.assert_allclose(r[2]["tangential_force_N"], [-1, 0])
        np.testing.assert_allclose(r[3]["tangential_force_N"], [-3, 0])
        self.assertAlmostEqual(r[3]["friction_dissipation_J"], 3 * 0.014)
        self.assertEqual(r[4]["friction_dissipation_J"], r[3]["friction_dissipation_J"])
        np.testing.assert_allclose(r[4]["tangential_force_N"], [2, 0])
        self.assertAlmostEqual(r[-1]["released_tangential_energy_J"], 0.004)
        np.testing.assert_allclose(r[-1]["tangential_force_N"], [0, 0])

    def test_friction_rotational_invariance_and_recontact(self):
        p = [[0.0, 0, 0], [-0.01, 0, 0], [-0.01, 0.03, 0.04], [0.001, 0.03, 0.04], [-0.01, 0.08, 0.09]]
        r = frictional_interface(1000, 500, 0.2, p)
        self.assertAlmostEqual(np.linalg.norm(r["history"][2]["tangential_force_N"]), 2)
        self.assertAlmostEqual(r["history"][2]["friction_dissipation_J"], 2 * (0.05 - 0.004))
        self.assertEqual(r["history"][-1]["state"], "sticking")
        np.testing.assert_allclose(r["history"][-1]["tangential_force_N"], [0, 0])

    def test_cohesive_energy_and_unload(self):
        r = cohesive_interface(**example("cad", "science.cohesive_interface"))
        h = r["history"]
        self.assertAlmostEqual(h[1]["traction_pa"][0], 1e6)
        self.assertEqual(h[1]["damage"], 0)
        self.assertGreater(h[2]["damage"], 0)
        self.assertEqual(h[2]["damage"], h[3]["damage"])
        self.assertEqual(h[2]["dissipation_J_m2"], h[3]["dissipation_J_m2"])
        self.assertAlmostEqual(h[-1]["dissipation_J_m2"], 10)
        self.assertAlmostEqual(h[-1]["damage"], 1)

    def test_cohesive_compression_and_shear(self):
        r = cohesive_interface(1e12, 1e6, 10, [[-1e-5, 0, 0], [0, 3e-6, 4e-6], [-1e-5, 0, 0]])["history"]
        self.assertEqual(r[0]["damage"], 0)
        self.assertAlmostEqual(r[0]["traction_pa"][0], -1e7)
        self.assertGreater(r[1]["damage"], 0)
        self.assertAlmostEqual(r[2]["traction_pa"][0], -1e7)
        with self.assertRaises(InputError):
            cohesive_interface(1e12, 1e6, 0.1, [[0, 0, 0]])

    def test_paris_analytic_and_numeric(self):
        p = example("cad", "science.paris_crack_life")
        p["m"] = 2
        r = paris_crack_life(**p)
        k = p["C"] * (p["geometry_factor"] * p["stress_range_pa"]) ** 2 * math.pi
        self.assertAlmostEqual(r["cycles"] / (math.log(r["final_crack_m"] / p["initial_crack_m"]) / k), 1)
        p["m"] = 3
        r = paris_crack_life(**p)
        exact = quad(
            lambda a: 1 / (p["C"] * (p["geometry_factor"] * p["stress_range_pa"] * math.sqrt(math.pi * a)) ** 3),
            p["initial_crack_m"],
            r["final_crack_m"],
        )[0]
        self.assertAlmostEqual(r["cycles"] / exact, 1, places=10)

    def test_paris_stops(self):
        p = example("cad", "science.paris_crack_life")
        p["threshold_pa_sqrt_m"] = 1e8
        self.assertEqual(paris_crack_life(**p)["status"], "threshold_arrest")
        p["threshold_pa_sqrt_m"] = 0
        p["fracture_toughness_pa_sqrt_m"] = 10e6
        r = paris_crack_life(**p)
        self.assertEqual(r["status"], "fracture_limit")
        self.assertAlmostEqual(r["final_Kmax_pa_sqrt_m"] / 1e7, 1)
        p["fracture_toughness_pa_sqrt_m"] = 1e6
        self.assertEqual(paris_crack_life(**p)["status"], "initial_fracture_limit")

    def test_adaptive_analytic(self):
        p = [{"length_m": 1, "conductivity": 1, "source": 1}]
        r = adaptive_diffusion(p, [0, 0], 0.05)
        self.assertTrue(r["converged_estimator"])
        np.testing.assert_allclose(r["solution"], r["nodes_m"] * (1 - r["nodes_m"]) / 2, atol=1e-12)
        self.assertLess(r["exact_energy_error_piecewise_constant"], r["history"][-1]["residual_estimator"])
        self.assertLess(r["history"][-1]["residual_estimator"], r["history"][0]["residual_estimator"])

    def test_adaptive_material_interface(self):
        p = [{"length_m": 0.5, "conductivity": 1, "source": 0}, {"length_m": 0.5, "conductivity": 2, "source": 0}]
        r = adaptive_diffusion(p, [0, 1], 0.001)
        self.assertAlmostEqual(r["solution"][1], 2 / 3)
        np.testing.assert_allclose(r["element_flux"], [-4 / 3, -4 / 3])
        self.assertLess(r["exact_energy_error_piecewise_constant"], 1e-12)

    def test_adaptive_budget(self):
        r = adaptive_diffusion([{"length_m": 1, "conductivity": 1, "source": 1}], [0, 0], 1e-8, max_elements=3)
        self.assertFalse(r["converged_estimator"])
        self.assertEqual(r["history"][-1]["elements"], 3)

    def test_snapthrough_equilibrium(self):
        p = example("cad", "science.truss_arclength")
        r = truss_arclength(**p)
        self.assertTrue(r["completed"])
        self.assertGreaterEqual(len(r["limit_turn_indices"]), 2)
        self.assertLess(r["max_scaled_equilibrium_residual"], 1e-8)
        L0 = math.sqrt(1.04)
        for row in r["history"]:
            y = 0.2 + row["displacement_m"][2][1]
            L = math.hypot(1, y)
            load = -2 * 1000 * (L / L0 - 1) * y / L
            self.assertAlmostEqual(row["load_factor"], load, places=7)

    def test_singular_truss(self):
        p = example("cad", "science.truss_arclength")
        p["fixed"] = p["fixed"][:-1]
        with self.assertRaises(InputError):
            truss_arclength(**p)

    def test_substructure_tie(self):
        p = example("cad", "science.coupled_substructures")
        p["constraints"] = [{"terms": p["links"][0]["terms"]}]
        p["links"] = []
        r = coupled_substructures(**p)
        self.assertTrue(r["converged"])
        row = r["history"][-1]
        np.testing.assert_allclose(row["block_displacements"], [[1], [1]])
        self.assertLess(row["equilibrium_residual"], 1e-10)
        self.assertLess(row["constraint_residual"], 1e-10)
        self.assertAlmostEqual(row["constraint_multipliers"][0], -10)

    def test_substructure_nonlinear_link(self):
        r = coupled_substructures(**example("cad", "science.coupled_substructures"))
        self.assertTrue(r["converged"])
        row = r["history"][-1]
        x, y = [a[0] for a in row["block_displacements"]]
        d = x - y
        self.assertAlmostEqual(row["link_force"][0], d + 10 * d**3)
        self.assertAlmostEqual(10 * x + d + 10 * d**3, 0, places=6)
        self.assertAlmostEqual(20 * y - d - 10 * d**3, 30, places=6)

    def test_substructure_redundant_constraints(self):
        p = example("cad", "science.coupled_substructures")
        p["blocks"].append({"stiffness": [[10]], "loads": [0]})
        p["constraints"] = [{"terms": p["links"][0]["terms"]}] * 2
        with self.assertRaises(InputError):
            coupled_substructures(**p)

    def test_trochoidal_envelope(self):
        p = example("cam", "cam.slot_trochoid")
        p["wall_allowance_mm"] = 0.5
        r = straight_slot_trochoid(**p)
        xy = r["points_mm"]
        self.assertTrue(r["slot_containment_screen"])
        self.assertLessEqual(r["chord_error_bound_mm"], 0.01)
        self.assertGreaterEqual(xy[:, 0].min() - 1, 0.5 - 1e-10)
        self.assertLessEqual(xy[:, 0].max() + 1, 29.5 + 1e-10)
        self.assertLessEqual(abs(xy[:, 1]).max() + 1, 4.5)
        self.assertLessEqual(r["pitch_mm"], 2)
        p["slot_width_mm"] = 5
        with self.assertRaises(InputError):
            straight_slot_trochoid(**p)

    def test_registered(self):
        for sku in ("cad", "cam"):
            for name in (
                "frictional_interface",
                "cohesive_interface",
                "paris_crack_life",
                "adaptive_diffusion",
                "truss_arclength",
                "coupled_substructures",
            ):
                op = "science." + name
                self.assertIsInstance(execute(sku, op, example(sku, op)), dict)
        self.assertIsInstance(execute("cam", "cam.slot_trochoid", example("cam", "cam.slot_trochoid")), dict)
