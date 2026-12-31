import unittest
import numpy as np
from workbench.numerical_portfolio import *
from workbench.core import InputError


class Portfolio(unittest.TestCase):
    def test_every_linear_algorithm(self):
        for method in LINEAR_METHODS:
            with self.subTest(method=method):
                r = linear_system([[4, 1], [1, 3]], [6, 7], method)
                np.testing.assert_allclose(r["solution"], [1, 2], atol=1e-7)
                self.assertTrue(r["converged"])

    def test_indefinite_ldl(self):
        r = linear_system([[0, 1, 0], [1, 0, 0], [0, 0, -2]], [2, 1, -6], "ldl")
        np.testing.assert_allclose(r["solution"], [1, 2, 3])
        with self.assertRaises(InputError):
            linear_system([[0, 1], [1, 0]], [2, 1], "cg")

    def test_every_root_algorithm(self):
        for method in ROOT_METHODS:
            with self.subTest(method=method):
                r = scalar_root("x*x-2", method, [1, 2], derivative="2*x", second_derivative="2")
                self.assertAlmostEqual(r["root"], 2**0.5, places=8)
                self.assertTrue(r["converged"])

    def test_every_optimizer(self):
        for method in OPT_METHODS:
            with self.subTest(method=method):
                r = local_optimization("(x-2)**2+(y+1)**2", ["x", "y"], [0, 0], method, consent=True)
                self.assertLess(r["candidate"], 1e-6)
                self.assertFalse(r["promoted"])
        with self.assertRaises(InputError):
            local_optimization("x*x", ["x"], [3])

    def test_registered_methods(self):
        from workbench.operations import execute, example

        for product in ("cad", "cam"):
            for route in ("science.linear_portfolio", "science.scalar_root", "ai.local_optimization"):
                p = example(product, route)
                if route.startswith("ai."):
                    self.assertFalse(execute(product, route, p)["research_executed"])
                    p["consent"] = True
                self.assertFalse(execute(product, route, p)["qualified"])
