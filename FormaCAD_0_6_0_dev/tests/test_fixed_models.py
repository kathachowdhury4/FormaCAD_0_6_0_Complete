"""Only models of flow, engineering and biology have an upgrade."""

import unittest

from kernels.fixed_models import fixed_reason
from kernels.quantitative import MODELS
from kernels.repository import repository
from workbench.core import InputError
from workbench.model_engine import solve, upgrade_lock
from workbench.model_service import run


class FixedModels(unittest.TestCase):
    def test_no_quantitative_model_can_be_upgraded(self):
        self.assertFalse(any(m["upgrade_supported"] for m in MODELS.values()))
        for r in repository().iterate("quantitative"):
            self.assertIsNotNone(upgrade_lock(r))

    def test_planning_statistics_and_physics_in_the_engineering_library(self):
        locked, free = {}, {}
        for r in repository().iterate("engineering"):
            (locked if upgrade_lock(r) else free).setdefault(r.method, r.id)
        for method in ("eoq", "mm1", "newsvendor", "qp", "box", "oscillator", "sdof", "string", "duct", "weibull_mean"):
            self.assertIn(method, locked)
            self.assertNotIn(method, free)
            with self.assertRaises(InputError):
                solve(locked[method], "engineering", upgraded=True)
            self.assertEqual(run(locked[method], "engineering", try_upgrade=True)["selected"], "core")
        for method in ("shaft", "fin", "paris", "poiseuille", "battery"):
            self.assertIn(method, free)

    def test_applied_models_stay_open(self):
        self.assertIsNone(fixed_reason("biology", "Epidemiology"))
        self.assertIsNone(fixed_reason("engineering", "Heat transfer", "fin"))


if __name__ == "__main__":
    unittest.main()
