"""Fail-closed model upgrade tests. All standard IDs and signatures here are synthetic."""

import base64
import copy
import math
import os
from pathlib import Path
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from workbench.core import canonical, digest, InputError
from workbench.model_service import run
from workbench import upgrade, sector_upgrade, compliance


def keypair():
    key = Ed25519PrivateKey.generate()
    pub = base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
    return key, pub


def sign(key, body):
    return {"assessment": body, "signature": base64.b64encode(key.sign(canonical(body))).decode()}


def ode():
    return {
        "kind": "ode",
        "provenance": "analytic exponential decay test",
        "parameters": {"k": 1},
        "states": ["y"],
        "initial": [1],
        "derivatives": ["-k*y"],
        "time": [0, 4],
        "samples": 21,
    }


def shaft():
    return {"discipline": "engineering", "model_id": "UC10000", "inputs": {"L": 2.0}}


MEASURED = run("UC10000", "engineering", {"L": 2.0}, try_upgrade=True)["upgraded"]["value"] * (1 + 1e-9)


class UpgradePipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.author, self.author_pub = keypair()
        self.approver, self.approver_pub = keypair()
        self.country, self.country_pub = keypair()
        directory = Path(self.tmp.name)
        scopes = {"products": ["cad", "cam"], "industries": [10], "independent_scientific_review": True}
        u = directory / "upgrade.json"
        u.write_text(
            json.dumps(
                {
                    "threshold": {**scopes, "roles": ["threshold_author"], "public_key": self.author_pub},
                    "approval": {**scopes, "roles": ["candidate_approver"], "public_key": self.approver_pub},
                }
            )
        )
        c = directory / "country.json"
        c.write_text(json.dumps({"test-country": {"countries": compliance.COUNTRIES, "public_key": self.country_pub}}))
        env = patch.dict(os.environ, {"CADCAM_UPGRADE_TRUST_FILE": str(u), "CADCAM_TRUST_FILE": str(c)})
        env.start()
        self.addCleanup(env.stop)
        self.expires = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()

    def policy(self, product, payload, max_error=1e-7):
        sector = sector_upgrade.profile(10, product)
        body = {
            "policy": upgrade.POLICY,
            "reviewer": "threshold",
            "product": product,
            "industry": 10,
            "operation": "science.stored_model",
            "core_input_sha256": digest(payload),
            "sector_sha256": sector["profile_sha256"],
            "expires": self.expires,
            "independent_reference_verified": True,
            "reference_sha256": "a" * 64,
            "report_sha256": "b" * 64,
            "reference_provenance": "Synthetic analytic reference, test fixture only",
            "standards": [
                {"obligation_id": o["id"], "standard": "TEST ONLY", "edition": "1", "clause": "fixture"}
                for o in sector["obligations"]
            ],
            "metrics": {
                "model_value": {
                    "kind": "target",
                    "reference": MEASURED,
                    "max_error": max_error,
                }
            },
            "primary_metric": "model_value",
            "min_improvement_fraction": 0.01,
            "min_absolute_improvement": 0,
        }
        return sign(self.author, body)

    def country_assessments(self, binding, fail=None):
        rows = {}
        for country in compliance.COUNTRIES:
            body = {
                "country": country,
                "policy": compliance.POLICY,
                "binding": binding,
                "reviewer": "test-country",
                "complete": True,
                "standards": ["TEST ONLY"],
                "report_sha256": "c" * 64,
                "expires": self.expires,
                "checks": [{"clause": "test", "status": "fail" if country == fail else "pass"}],
            }
            rows[country] = sign(self.country, body)
        return {binding: rows}

    def approval(self, product, binding, policy):
        return sign(
            self.approver,
            {
                "policy": upgrade.APPROVAL,
                "reviewer": "approval",
                "product": product,
                "industry": 10,
                "binding": binding,
                "policy_sha256": digest(policy["assessment"]),
                "human_approved": True,
                "independent_reference_verified": True,
                "report_sha256": "d" * 64,
                "expires": self.expires,
            },
        )

    def test_default_core_no_candidate(self):
        for product in ("cad", "cam"):
            with patch("workbench.upgrade._alternatives", side_effect=AssertionError("Upgrade must not execute")):
                r = upgrade.pipeline(product, "science.stored_model", shaft())
                self.assertFalse(r["upgrade_executed"])
                self.assertEqual(r["retained"], "core")
                self.assertFalse(r["adoption_allowed"])

    def test_complete_signed_gate_both_products(self):
        for product in ("cad", "cam"):
            with self.subTest(product=product):
                payload = shaft()
                before = copy.deepcopy(payload)
                policy = self.policy(product, payload)
                r = upgrade.pipeline(product, "science.stored_model", payload, True, threshold_review=policy)
                self.assertEqual(payload, before)
                self.assertFalse(r["adoption_allowed"])
                row = next(c for c in r["candidates"] if c["comparison"]["passed"])
                binding = row["binding"]
                blocked = upgrade.pipeline(
                    product,
                    "science.stored_model",
                    payload,
                    True,
                    threshold_review=policy,
                    country_assessments=self.country_assessments(binding, "IN"),
                    customer_approve=True,
                    approved_binding=binding,
                    approval=self.approval(product, binding, policy),
                )
                self.assertFalse(blocked["adoption_allowed"])
                assessments = self.country_assessments(binding)
                pending = upgrade.pipeline(
                    product,
                    "science.stored_model",
                    payload,
                    True,
                    threshold_review=policy,
                    country_assessments=assessments,
                )
                self.assertIn(binding, pending["eligible_bindings"])
                self.assertFalse(pending["adoption_allowed"])
                valid = upgrade.pipeline(
                    product,
                    "science.stored_model",
                    payload,
                    True,
                    threshold_review=policy,
                    country_assessments=assessments,
                    customer_approve=True,
                    approved_binding=binding,
                    approval=self.approval(product, binding, policy),
                )
                self.assertTrue(valid["adoption_allowed"])
                self.assertFalse(valid["candidate_adopted"])
                self.assertEqual(valid["retained"], "core")
                self.assertEqual(payload, before)
                # A policy/approval or computed input from another revision cannot be replayed.
                changed = copy.deepcopy(payload)
                changed["inputs"]["L"] = 1.5
                wrong = upgrade.pipeline(
                    product,
                    "science.stored_model",
                    changed,
                    True,
                    threshold_review=policy,
                    country_assessments=assessments,
                    customer_approve=True,
                    approved_binding=binding,
                    approval=self.approval(product, binding, policy),
                )
                self.assertFalse(wrong["adoption_allowed"])

    def test_reject_below_threshold_and_incomplete_industry(self):
        p = shaft()
        strict = self.policy("cad", p, max_error=0)
        r = upgrade.pipeline("cad", "science.stored_model", p, True, threshold_review=strict)
        self.assertTrue(all(c["status"] == "rejected" for c in r["candidates"]))
        broken = self.policy("cad", p)
        body = broken["assessment"]
        body["standards"].pop()
        r = upgrade.pipeline("cad", "science.stored_model", p, True, threshold_review=sign(self.author, body))
        self.assertIn("Incomplete industry standards", r["threshold_rejection"])
        self.assertFalse(r["adoption_allowed"])

    def test_scope_and_no_legacy_bypass(self):
        from workbench.operations import example

        p = example("cad", "science.block_analysis")
        p["document"] = {**p["document"], "industry": 11}
        r = upgrade.pipeline("cad", "science.block_analysis", p, True, industry=10)
        self.assertEqual(r["decision"], "industry_scope_mismatch_core_retained")
        from workbench.science import request_promotion

        with self.assertRaises(InputError):
            request_promotion("x", {}, {}, 0, "x", True, {}, {})

    def test_cad_and_cam_candidates(self):
        from workbench.operations import example
        from workbench.industry import example as fixture

        p = example("cad", "science.block_analysis")
        p["divisions"] = [1, 1, 1]
        r = upgrade.pipeline("cad", "science.block_analysis", p, True, max_candidates=1)
        self.assertEqual(len(r["candidates"]), 1)
        self.assertTrue(r["candidates"][0]["engineering_screen_pass"])
        self.assertFalse(r["adoption_allowed"])
        e = fixture(11)
        p = {"document": e["cad"], "job": e["cam"]}
        r = upgrade.pipeline("cam", "cam.path_plan", p, True, industry=11, max_candidates=1)
        self.assertTrue(r["upgrade_executed"])
        self.assertEqual(len(r["candidates"]), 1)
        self.assertTrue(r["candidates"][0]["engineering_screen_pass"])
        self.assertFalse(r["adoption_allowed"])

    def test_source_variants_real_execution(self):
        for domain, model in [("engineering", "UC10000"), ("engineering", "UC0001"), ("biology", "BIO-17401")]:
            with self.subTest(domain=domain):
                r = upgrade.pipeline("cad", "science.stored_model", {"discipline": domain, "model_id": model}, True)
                self.assertTrue(r["upgrade_executed"])
                self.assertIn("model_value", r["candidates"][0]["metrics"])
                self.assertFalse(r["adoption_allowed"])

    def test_51_profiles_and_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        for product in ("cad", "cam"):
            rows = sector_upgrade.catalogue(product)
            self.assertEqual(len(rows), 51)
            self.assertEqual(len({p["profile_sha256"] for p in rows}), 51)
            self.assertEqual(len({p["name"] for p in rows}), 51)
            for p in rows:
                self.assertEqual(len(p["countries"]), 26)
            client = TestClient(application(product))
            self.assertEqual(len(client.get("/api/upgrade/industry").json()), 51)
            self.assertEqual(
                client.post("/api/upgrade/run", json={"operation": "science.ode", "payload": ode()}).json()["retained"],
                "core",
            )
            self.assertEqual(
                client.post(
                    "/api/upgrade/run", json={"product": "cam", "operation": "science.ode", "payload": ode()}
                ).status_code,
                422,
            )


class LearnedUpgrade(unittest.TestCase):
    def fixture(self):
        def row(i, prefix, g, noise=0):
            return dict(
                id=prefix + str(i),
                group=prefix + str(g),
                toolpath_length_mm=i * 10,
                feed_mm_min=100,
                spindle_rpm=2000,
                stock_volume_mm3=1000,
                operation_count=1,
                cycle_time_s=i * i * 0.5 + noise,
            )

        return {
            "layer": "manufacturing",
            "training": [row(i, "train", i % 2) for i in range(1, 31)],
            "validation": [row(i, "test", j % 2, 0.001) for j, i in enumerate(range(3, 23, 2))],
            "queries": [row(14, "q", 0)],
            "training_provenance": "synthetic nonlinear training",
            "validation_provenance": "synthetic independent reference",
        }

    def test_statistics_and_mathematics_stay_at_the_core(self):
        p = self.fixture()
        for operation, payload in (("science.ml_regression", p), ("science.ode", ode())):
            r = upgrade.pipeline("cam", operation, payload, True)
            self.assertEqual((r["decision"], r["upgrade_executed"]), ("core_model_is_final", False))
            self.assertIn(operation.split(".")[1][:3] and "stat" if "ml" in operation else "math", r["reason"])
        p["validation"][0]["group"] = "train0"
        with self.assertRaises(InputError):
            upgrade.pipeline("cad", "science.ml_regression", p)


if __name__ == "__main__":
    unittest.main()
