"""Program choice of the machining screen: core by default, a faster program only after the same checks."""

import copy
import unittest
from functools import cache

from workbench.core import InputError
from workbench.industry import example
from workbench.program import plan_program, propose_job, verify_program
from workbench.program_selector import select_program


@cache
def machine_tool_job():
    return propose_job(example(11)["cad"])


class ProgramSelector(unittest.TestCase):
    def test_core_without_permission(self):
        job = copy.deepcopy(machine_tool_job())
        r = select_program(job)
        self.assertEqual((r["selected"], r["alternatives_run"], r["release_authorized"]), ("core", False, False))
        self.assertEqual(r["selected_job"], job)

    def test_faster_program_passes_the_same_checks(self):
        job = copy.deepcopy(machine_tool_job())
        before = copy.deepcopy(job)
        r = select_program(job, max_stepdown_mm=12, opt_in=True)
        self.assertEqual(job, before)
        self.assertNotEqual(r["selected"], "core")
        new = r["selected_job"]
        self.assertLess(plan_program(new)["seconds"], 0.95 * plan_program(job)["seconds"])
        a, b = verify_program(job), verify_program(new)
        self.assertTrue(b["safe"])
        self.assertLessEqual(b["rest_mm"], a["rest_mm"] + 0.02)
        self.assertTrue(all(o.get("stepdown", 0) <= 12 for o in new["operations"]))

    def test_depth_limit_keeps_the_core(self):
        job = machine_tool_job()
        now = max(o["stepdown"] for o in job["operations"] if o["strategy"] == "adaptive")
        self.assertEqual(select_program(job, max_stepdown_mm=now, opt_in=True)["selected"], "core")

    def test_five_axis_and_wrong_requests(self):
        job = copy.deepcopy(machine_tool_job())
        job["operations"].append({"strategy": "five_axis", "tool": 1})
        self.assertIn("five-axis", select_program(job, max_stepdown_mm=5, opt_in=True)["reason"])
        for bad in ({"job": {"operations": []}}, {"job": machine_tool_job(), "opt_in": 1}):
            with self.assertRaises(InputError):
                select_program(**bad)
        with self.assertRaises(InputError):
            select_program(machine_tool_job(), opt_in=True)


if __name__ == "__main__":
    unittest.main()
