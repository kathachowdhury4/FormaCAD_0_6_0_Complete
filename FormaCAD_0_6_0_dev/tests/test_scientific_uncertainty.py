import unittest
import numpy as np
from workbench.scientific_uncertainty import sobol_sensitivity, constrained_surrogate, multifidelity_gp
from workbench.core import InputError


class ScientificUncertainty(unittest.TestCase):
    def test_additive_sobol(self):
        r = sobol_sensitivity("x+2*y", ["x", "y"], [[0, 1], [0, 1]], power=12, consent=True)
        np.testing.assert_allclose([row["total_order"] for row in r["indices"]], [0.2, 0.8], atol=0.01)
        np.testing.assert_allclose([row["first_order"] for row in r["indices"]], [0.2, 0.8], atol=0.02)
        self.assertFalse(r["promoted"])

    def test_exact_constraints(self):
        x = np.linspace(0, 1, 20)
        r = constrained_surrogate(x.tolist(), (x * (1 - x)).tolist(), [0, 0.5, 1], consent=True)
        np.testing.assert_allclose(r["predictions"], [0, 0.25, 0], atol=1e-12)
        np.testing.assert_allclose(r["constraint_residuals"], [0, 0], atol=1e-12)

    def test_multifidelity_holdout(self):
        coarse = np.linspace(0, 1, 21)
        fine = np.linspace(0.1, 0.9, 9)
        validation = [0.05, 0.35, 0.65, 0.95]
        # Fine response differs from the coarse model by a scale and smooth correction.
        exact = lambda x: 2 * np.asarray(x) + 0.2 * np.asarray(x) ** 2
        r = multifidelity_gp(
            coarse.tolist(),
            coarse.tolist(),
            fine.tolist(),
            exact(fine).tolist(),
            [0.25, 0.75],
            validation,
            exact(validation).tolist(),
            consent=True,
        )
        self.assertLess(r["candidate_holdout_rmse"], r["baseline_holdout_rmse"])
        self.assertFalse(r["promoted"])
        with self.assertRaises(InputError):
            multifidelity_gp(
                coarse.tolist(),
                coarse.tolist(),
                fine.tolist(),
                exact(fine).tolist(),
                [0.25],
                validation,
                exact(validation).tolist(),
            )

    def test_workflow_consent_both_products(self):
        from workbench.operations import execute, example

        for product in ("cad", "cam"):
            for key in ("sobol_sensitivity", "constrained_surrogate", "multifidelity_gp"):
                route = "ai." + key
                p = example(product, route)
                self.assertFalse(execute(product, route, p)["research_executed"])
                p["consent"] = True
                self.assertFalse(execute(product, route, p)["promoted"])
