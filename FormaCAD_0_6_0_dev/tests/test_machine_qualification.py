import base64
from datetime import datetime, timezone, timedelta
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from workbench.machine_qualification import evaluate, POLICY, FAMILIES
from workbench.core import canonical, digest, InputError


class MachineQualification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.keys = {
            r: Ed25519PrivateKey.generate()
            for r in ("qualification_plan", "measurement_provider", "independent_machine_reviewer")
        }
        path = os.path.join(self.tmp.name, "keys.json")
        with open(path, "w") as f:
            json.dump(
                {
                    r: {
                        "roles": [r],
                        "machine_serials": ["SYNTHETIC-MACHINE"],
                        "public_key": base64.b64encode(
                            k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
                        ).decode(),
                    }
                    for r, k in self.keys.items()
                },
                f,
            )
        self.env = patch.dict(os.environ, {"CADCAM_MACHINE_TRUST_FILE": path})
        self.env.start()
        self.now = datetime.now(timezone.utc)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def date(self, d):
        return (self.now + timedelta(days=d)).isoformat()

    def sign(self, role, extra):
        b = {"policy": POLICY, "role": role, "author": role, "machine_serial": "SYNTHETIC-MACHINE", **extra}
        return {"body": b, "signature": base64.b64encode(self.keys[role].sign(canonical(b))).decode()}

    def fixture(self):
        p = self.sign(
            "qualification_plan",
            {
                "controller": "test",
                "machine_model": "test",
                "issued_at": self.date(-10),
                "expires": self.date(1),
                **{
                    k: "a" * 64
                    for k in (
                        "configuration_sha256",
                        "controller_version_sha256",
                        "tooling_sha256",
                        "program_sha256",
                        "acceptance_source_sha256",
                    )
                },
                "tests": [
                    {
                        "id": x,
                        "family": x,
                        "unit": "synthetic",
                        "reference": "synthetic fixture only",
                        "lower": 0,
                        "upper": 1,
                        "min_samples": 2,
                    }
                    for x in FAMILIES
                ],
            },
        )
        m = self.sign(
            "measurement_provider",
            {
                "plan_sha256": digest(p["body"]),
                "origin": "physical_machine",
                "configuration_sha256": "a" * 64,
                "started_at": self.date(-3),
                "completed_at": self.date(-2),
                "calibrated_at": self.date(-5),
                "calibration_expires": self.date(5),
                **{
                    k: "b" * 64
                    for k in ("calibration_artifact_sha256", "raw_capture_manifest_sha256", "environment_record_sha256")
                },
                "tests": [
                    {
                        "id": x,
                        "unit": "synthetic",
                        "raw_artifact_sha256": "c" * 64,
                        "values": [0.4, 0.5],
                        "expanded_uncertainty": 0.1,
                    }
                    for x in FAMILIES
                ],
            },
        )
        q = self.sign(
            "independent_machine_reviewer",
            {
                "plan_sha256": digest(p["body"]),
                "measurement_sha256": digest(m["body"]),
                "reviewed_at": self.date(-1),
                "review_artifact_sha256": "d" * 64,
                "accepted": True,
            },
        )
        return p, m, q

    def test_complete_synthetic_evidence(self):
        p, m, q = self.fixture()
        r = evaluate(p, m, q)
        self.assertTrue(r["all_evidence_accepted"])
        self.assertFalse(r["machine_release_authorized"])
        self.assertFalse(evaluate(p, m)["all_evidence_accepted"])
        self.assertEqual(evaluate(p, None)["status"], "physical_measurements_missing")

    def test_failed_guardband(self):
        p, m, q = self.fixture()
        b = m["body"]
        b["tests"][0]["values"] = [0.99, 1.01]
        r = evaluate(p, self.sign("measurement_provider", b))
        self.assertFalse(r["all_numeric_screens_pass"])

    def test_tampered_and_wrong_machine(self):
        p, m, q = self.fixture()
        m["body"]["configuration_sha256"] = "d" * 64
        with self.assertRaises(InputError):
            evaluate(p, m, q)

    def test_missing_family(self):
        p, m, q = self.fixture()
        p["body"]["tests"].pop()
        with self.assertRaises(InputError):
            evaluate(self.sign("qualification_plan", p["body"]), None)

    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        p, m, q = self.fixture()
        r = TestClient(application("cam")).post("/api/machine-qualification", json={"plan": p, "measurements": None})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["all_evidence_accepted"])
        self.assertEqual(
            TestClient(application("cad"))
            .post("/api/machine-qualification", json={"plan": p, "measurements": None})
            .status_code,
            422,
        )
