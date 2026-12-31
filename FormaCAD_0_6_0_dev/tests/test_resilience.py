"""Policies of the solver gateway, tested with a replaced process and a replaced clock."""

import errno
import json
import subprocess
import threading
import unittest

from kernels.runtime import CircuitBreaker, RetryPolicy
from workbench.core import InputError
from workbench.failures import (
    CapacityReached,
    CircuitOpen,
    OptionalComponentMissing,
    ResourceLimitExceeded,
    ServiceUnavailable,
    SolverRejected,
)
from workbench.solver_gateway import Completed, Limits, SolverGateway

GOOD = Completed(0, json.dumps({"ok": True, "result": 1, "source_sha256": "0" * 64}).encode())


def refusal(kind, text="reason"):
    return Completed(0, json.dumps({"ok": False, "kind": kind, "error": text}).encode())


class Script:
    """Launcher that plays a list of outcomes."""

    def __init__(self, *steps):
        self.steps, self.calls = list(steps), 0

    def __call__(self, request, limits):
        self.calls += 1
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return step


def gateway(launcher, **options):
    options.setdefault("retry", RetryPolicy(3, 0.0, 0.0))
    return SolverGateway({"a.x": "m:f", "b.x": "m:f"}, launcher=launcher, **options)


class Gateway(unittest.TestCase):
    def test_failed_start_is_retried_but_a_result_is_not(self):
        busy = OSError(errno.EAGAIN, "busy")
        script = Script(busy, busy, GOOD)
        self.assertEqual(gateway(script).call("a.x", {})["result"], 1)
        self.assertEqual(script.calls, 3)
        script = Script(refusal("rejected"))
        with self.assertRaises(SolverRejected):
            gateway(script).call("a.x", {})
        self.assertEqual(script.calls, 1)

    def test_each_failure_has_its_type(self):
        cases = (
            (subprocess.TimeoutExpired("w", 1), ResourceLimitExceeded),
            (Completed(-9, b""), ResourceLimitExceeded),
            (refusal("memory"), ResourceLimitExceeded),
            (refusal("missing_component", "torch"), OptionalComponentMissing),
            (Completed(1, b""), ServiceUnavailable),
            (Completed(0, b"no json"), ServiceUnavailable),
            (FileNotFoundError("python"), ServiceUnavailable),
        )
        for step, expected in cases:
            with self.subTest(expected.__name__), self.assertRaises(expected):
                gateway(Script(step)).call("a.x", {})
        self.assertTrue(issubclass(SolverRejected, InputError))
        self.assertFalse(issubclass(ServiceUnavailable, InputError))

    def test_circuit_opens_for_one_route_and_recovers(self):
        now = [0.0]
        script = Script(*[Completed(1, b"")] * 3, GOOD)
        g = gateway(script, breaker=lambda: CircuitBreaker(3, 10.0, lambda: now[0]))
        for _ in range(3):
            with self.assertRaises(ServiceUnavailable):
                g.call("a.x", {})
        with self.assertRaises(CircuitOpen):
            g.call("a.x", {})
        self.assertEqual(script.calls, 3)
        self.assertEqual(g.call("b.x", {})["result"], 1)
        now[0] = 11.0
        self.assertEqual(g.call("a.x", {})["result"], 1)
        self.assertEqual(g.health()["libraries"]["a"], {"completed": 1, "refused": 0, "failed": 3, "paused": 1})

    def test_user_errors_do_not_open_the_circuit(self):
        g = gateway(Script(refusal("rejected")))
        for _ in range(8):
            with self.assertRaises(SolverRejected):
                g.call("a.x", {})

    def test_slots_and_limits(self):
        release, entered = threading.Event(), threading.Event()

        def slow(request, limits):
            entered.set()
            release.wait(5)
            return GOOD

        g = gateway(slow, slots=1, slot_wait_s=0.05)
        worker = threading.Thread(target=g.call, args=("a.x", {}))
        worker.start()
        entered.wait(5)
        with self.assertRaises(CapacityReached):
            g.call("a.x", {})
        release.set()
        worker.join()
        small = gateway(Script(GOOD), limits=Limits(1, 40, 10))
        with self.assertRaises(InputError):
            small.call("a.x", {"text": "x" * 100})
        with self.assertRaises(ResourceLimitExceeded):
            small.call("a.x", {})
        with self.assertRaises(InputError):
            small.call("c.x", {})

    def test_api_answers_503_with_retry_time(self):
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from workbench.api import application

        with patch("workbench.api.invoke", side_effect=ServiceUnavailable("stopped")):
            r = TestClient(application("cad")).post("/api/solve", json={"route": "a", "params": {}})
        self.assertEqual((r.status_code, r.json()["retryable"], r.headers["Retry-After"]), (503, True, "15"))


if __name__ == "__main__":
    unittest.main()
