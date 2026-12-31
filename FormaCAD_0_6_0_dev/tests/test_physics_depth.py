import math
import unittest
import numpy as np
from workbench.operations import execute, example
from workbench import physics_depth as p


class PhysicsDepthTests(unittest.TestCase):
    def test_conservative_transport(self):
        r = p.periodic_transport(1, 20, 30, 0.01, 1, 0.01, [1] + [0] * 19)
        self.assertAlmostEqual(r["mass_error"], 0, places=10)
        self.assertGreaterEqual(r["minimum"], 0)

    def test_steady_heat(self):
        r = p.heat_slab(1, 20, 100, 0.001, 0.1, [300 + 50 * i / 20 for i in range(1, 20)], [300, 350])
        np.testing.assert_allclose(r["temperature"], np.linspace(300, 350, 21), atol=1e-9)

    def test_reaction_exact(self):
        r = p.reaction_diffusion(1, 20, 1, 0.01, 2, [0.2] * 20)
        np.testing.assert_allclose(r["concentration"], 1 / (1 + 4 * math.exp(-2)), atol=1e-7)

    def test_poisson_symmetry(self):
        r = p.elliptic_rectangle(1, 1, 20, 20, 1, 1)
        np.testing.assert_allclose(r["field"], r["field"].T, atol=1e-12)
        self.assertGreater(r["peak"], 0.07)
        self.assertLess(r["relative_residual"], 1e-10)

    def test_darcy_exact(self):
        r = p.darcy_series(1, 1, 1, [1, 1], 2, 1)
        self.assertAlmostEqual(r["flow_m3_s"], 1)
        self.assertAlmostEqual(r["outlet_residual_pa"], 0)

    def test_particle_conservation(self):
        r = p.spherical_diffusion(0.01, 20, 100, 0.01, 1e-6, [1] * 20, 0.01)
        self.assertAlmostEqual(r["conservation_error"], 0, places=12)

    def test_beam_analytic(self):
        r = p.cantilever_beam(2, 200e9, 1e-6, 10, 1000, 500)
        self.assertAlmostEqual(r["tip_deflection"], r["analytic_tip_reference"], places=10)
        self.assertAlmostEqual(r["fixed_reaction"][0], -2000, places=6)

    def test_duct_modes(self):
        r = p.acoustic_duct(1, 343, 1.2, 100, 3)
        np.testing.assert_allclose(r["frequency_hz"], r["analytic_frequency_hz"], rtol=0.0005)

    def test_registered_examples_both_products(self):
        for product in ("cad", "cam"):
            for key in (
                "periodic_transport",
                "heat_slab",
                "reaction_diffusion",
                "elliptic_rectangle",
                "darcy_series",
                "spherical_diffusion",
                "cantilever_beam",
                "acoustic_duct",
            ):
                route = "science." + key
                result = execute(product, route, example(product, route))
                self.assertFalse(result["qualified"])
