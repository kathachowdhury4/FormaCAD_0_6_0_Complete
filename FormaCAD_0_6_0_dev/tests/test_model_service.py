"""Stored models: catalogue, ranges, reference values, and the rule 'core unless the upgrade is better'."""

import unittest

from kernels.repository import CatalogueError, ModelRepository, repository
from workbench import model_engine, principles
from workbench.core import InputError
from workbench.model_service import _choose, describe, run, search
from workbench.operations import OPS


class Catalogue(unittest.TestCase):
    def test_counts(self):
        rows = {r["discipline"]: r["executable"] for r in repository().counts()}
        self.assertEqual(rows, {"engineering": 23896, "biology": 23351, "quantitative": 3740, "field": 969})

    def test_search_needs_all_words_and_escapes_wildcards(self):
        found = search("straight fin", limit=5)
        self.assertGreater(found["matching"], 100)
        self.assertTrue(all("fin" in m["title"] for m in found["models"]))
        self.assertEqual(search("%_%")["matching"], 0)

    def test_damaged_or_missing_file_is_reported(self):
        from pathlib import Path

        with self.assertRaises(CatalogueError):
            ModelRepository(Path("/nowhere/x.sqlite3")).counts()

    def test_one_model_of_each_method_agrees_with_its_reference(self):
        """89 engineering and 60 biology methods, run in this process; closed formula or second method."""
        worst = 0.0
        for discipline, step in (("engineering", 1), ("biology", 5)):
            seen = {}
            for record in repository()._query(
                "SELECT id,method FROM models WHERE discipline=? GROUP BY method", (discipline,)
            ):
                seen[record[1]] = record[0]
            for model_id in list(seen.values())[::step]:
                with self.subTest(model=model_id):
                    error = model_engine.solve(model_id, discipline)["core"]["error"]
                    self.assertLess(error, 2e-3)
                    worst = max(worst, error)
        self.assertGreater(worst, 0)


class Running(unittest.TestCase):
    def test_core_is_the_default(self):
        r = run("UC10000")
        self.assertEqual((r["selected"], r["upgraded"], r["release_authorized"]), ("core", None, False))

    def test_shaft_value_by_hand(self):
        """Uniform shaft: twist = T L / (G J), J = pi r^4 / 2."""
        import math

        r = run("UC10000", inputs={"T": 1000.0, "L": 2.0, "G": 8e10, "r1": 0.04, "r2": 0.04 * (1 + 1e-9)})
        self.assertAlmostEqual(r["core"]["value"] / (1000 * 2 / (8e10 * math.pi * 0.04**4 / 2)), 1, places=6)

    def test_crack_life_has_correct_units(self):
        """Paris law with C for MPa sqrt(m), m = 3: closed integral by hand."""
        import math

        v = {"C": 1e-11, "m": 3.0, "dsigma": 100e6, "a0": 0.001, "ac": 0.025}
        by_hand = 2 / (1e-11 * (100 * math.sqrt(math.pi)) ** 3) * (0.001**-0.5 - 0.025**-0.5)
        model = search("paris law", limit=1)["models"][0]["id"]
        value = run(model, inputs=v)["core"]["value"]
        self.assertAlmostEqual(value / by_hand, 1, places=5)
        self.assertGreater(value, 1e5)

    def test_no_input_is_changed_in_silence(self):
        """Seven methods have a limit that depends on two inputs: refuse beyond it, show the stored inputs that are used."""
        from kernels.engineering.physics_models.validity import CEILINGS

        self.assertAlmostEqual(run("UC14017", inputs={"lam": 4.0, "mu": 8.0})["core"]["value"], 1.0, places=6)
        with self.assertRaisesRegex(InputError, "no steady state"):
            run("UC14017", inputs={"lam": 7.0, "mu": 6.0})
        for method in CEILINGS:
            for (model_id,) in (
                repository()
                ._query("SELECT id FROM models WHERE discipline='engineering' AND method=? LIMIT 40", (method,))
                .fetchall()
            ):
                with self.subTest(model_id):
                    self.assertLess(model_engine.solve(model_id, "engineering")["core"]["error"], 2e-3)

    def test_upgrade_wins_only_with_a_measured_value(self):
        plain = run("UC10000", try_upgrade=True)
        self.assertEqual(plain["selected"], "core")
        self.assertIn("without a measured value", plain["reason"])
        core, better = plain["core"]["value"], plain["upgraded"]["value"]
        self.assertEqual(_choose(plain, better, 0.05)[0], "upgraded")
        self.assertEqual(_choose(plain, core, 0.05)[0], "core")
        self.assertEqual(_choose(plain, (core + better) / 2, 0.05)[0], "core")

    def test_wrong_requests(self):
        for request in (
            {"model_id": "NONE-1"},
            {"model_id": "UC10000", "inputs": {"mass": 1}},
            {"model_id": "UC10000", "inputs": {"L": 1e6}},
            {"model_id": "UC10000", "discipline": "magic"},
        ):
            with self.subTest(request), self.assertRaises(InputError):
                run(**request)

    def test_description_only(self):
        blocked = next(repository().iterate("field", "description"))
        self.assertFalse(describe(blocked.id)["executable"])
        with self.assertRaises(InputError):
            run(blocked.id)

    def test_new_discipline_needs_no_change_of_the_engine(self):
        class Constant:
            pass

        model_engine.register("test_only", Constant)
        self.addCleanup(model_engine._PROVIDERS.pop, "test_only")
        with self.assertRaises(InputError):
            model_engine.register("test_only", Constant)


class Guide(unittest.TestCase):
    def test_all_steps_lead_to_something_that_runs(self):
        products = {o.id: o.products for o in OPS}
        for name, task in principles.TASKS.items():
            for step in task.steps:
                with self.subTest(task=name, question=step.question):
                    if step.workflow:
                        self.assertTrue(set(task.products) <= set(products[step.workflow]))
                    else:
                        self.assertGreater(search(step.models, limit=1)["matching"], 0)

    def test_facts_decide(self):
        few = principles.guide(
            "size_a_part", {"load_cycles": 10, "temperature_rise_K": 5, "load_scatter_percent": 2, "free_dimensions": 1}
        )
        many = principles.guide(
            "size_a_part",
            {"load_cycles": 1e7, "temperature_rise_K": 80, "load_scatter_percent": 20, "free_dimensions": 3},
        )
        unknown = principles.guide("size_a_part")
        self.assertEqual((len(few["needed"]), len(many["needed"]), len(unknown["needed"])), (2, 6, 6))
        with self.assertRaises(InputError):
            principles.guide("size_a_part", {"colour": 1})


if __name__ == "__main__":
    unittest.main()
