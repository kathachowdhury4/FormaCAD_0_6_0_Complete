import base64
from datetime import datetime, timezone, timedelta
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from workbench.clause_screen import evaluate, POLICY
from workbench.compliance import COUNTRIES
from workbench.core import canonical
from workbench.sector_upgrade import profile


class ClauseScreen(unittest.TestCase):
    def setUp(self):
        self.key = Ed25519PrivateKey.generate()
        self.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(self.tmp.name, "trust.json")
        with open(path, "w") as f:
            json.dump(
                {
                    "test": {
                        "public_key": base64.b64encode(
                            self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
                        ).decode(),
                        "countries": COUNTRIES,
                        "products": ["cad", "cam"],
                        "industries": [1],
                    }
                },
                f,
            )
        self.env = patch.dict(os.environ, {"CADCAM_RULE_TRUST_FILE": path})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def pack(self, country, product="cad", omit=False):
        p = profile(1, product)
        rules = [
            {
                "id": o["id"],
                "obligation": o["id"],
                "standard": "SYNTHETIC-TEST-ONLY",
                "edition": "test",
                "clause": "test",
                "metric": "x",
                "unit": "mm",
                "operator": "interval",
                "lower": 0,
                "upper": 10,
            }
            for o in p["obligations"]
        ]
        if omit:
            rules.pop()
        b = {
            "policy": POLICY,
            "country": country,
            "product": product,
            "industry": 1,
            "profile_sha256": p["profile_sha256"],
            "author": "test",
            "complete_for_declared_scope": True,
            "source_manifest_sha256": "a" * 64,
            "expires": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
            "rules": rules,
        }
        return {"pack": b, "signature": base64.b64encode(self.key.sign(canonical(b))).decode()}

    def test_all26(self):
        for p in ("cad", "cam"):
            packs = {c: self.pack(c, p) for c in COUNTRIES}
            result = evaluate(
                p,
                1,
                {"x": {"unit": "mm", "value": 5, "expanded_uncertainty": 1, "evidence_sha256": "c" * 64}},
                packs,
                "b" * 64,
            )
            self.assertTrue(result["all_rule_screens_pass"])
            self.assertFalse(result["official_standards_qualified"])
            self.assertFalse(result["adoption_allowed"])

    def test_missing_and_tampered(self):
        packs = {"IN": self.pack("IN", omit=True), "US": self.pack("US")}
        packs["US"]["pack"]["rules"][0]["upper"] = 100
        r = evaluate("cad", 1, {}, packs, "a" * 64)
        self.assertEqual(r["results"]["IN"]["status"], "invalid_or_incomplete_pack")
        self.assertEqual(r["results"]["US"]["status"], "invalid_or_incomplete_pack")
        self.assertEqual(r["results"]["UK"]["status"], "missing_pack")

    def test_uncertainty_and_units(self):
        packs = {"IN": self.pack("IN")}
        for value, unc, unit, expected in [
            (9.5, 1, "mm", "uncertain"),
            (12, 0.1, "mm", "fail"),
            (5, 1, "cm", "missing_or_untraceable_measurement"),
        ]:
            r = evaluate(
                "cad",
                1,
                {"x": {"unit": unit, "value": value, "expanded_uncertainty": unc, "evidence_sha256": "c" * 64}},
                packs,
                "a" * 64,
            )
            self.assertFalse(r["all_rule_screens_pass"])
            self.assertEqual(r["results"]["IN"]["rules"][0]["status"], expected)

    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        c = TestClient(application("cam"))
        r = c.post("/api/clause-screen/1", json={"candidate_binding": "a" * 64, "metrics": {}, "packs": {}})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["all_rule_screens_pass"])
