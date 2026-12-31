import base64
import json
import tempfile
import os
from datetime import datetime, timezone, timedelta
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from workbench.benchmark_maturity import run, POLICY
from workbench.core import digest, canonical, InputError
from workbench.sector_upgrade import profile


class Benchmarks(unittest.TestCase):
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
                        "products": ["cad", "cam"],
                        "industries": [1],
                        "independent_reference_provider": True,
                    }
                },
                f,
            )
        self.env = patch.dict(os.environ, {"CADCAM_BENCHMARK_TRUST_FILE": path})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def pack(self, product="cad", reference=0.001, unc=0.00001, atol=0.0001):
        params = {"length_m": 1, "alpha_per_k": 1e-5, "delta_k": 100, "E_pa": 200e9}
        b = {
            "policy": POLICY,
            "product": product,
            "industry": 1,
            "profile_sha256": profile(1, product)["profile_sha256"],
            "author": "test",
            "reference_manifest_sha256": "a" * 64,
            "reference_provenance": "synthetic analytical unit test only",
            "expires": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
            "cases": [
                {
                    "id": "T01",
                    "operation": "science.thermal_expansion",
                    "params": params,
                    "input_sha256": digest(params),
                    "reference_artifact_sha256": "b" * 64,
                    "metrics": [
                        {
                            "path": ["free_change_m"],
                            "reference": reference,
                            "atol": atol,
                            "rtol": 0,
                            "expanded_reference_uncertainty": unc,
                        }
                    ],
                }
            ],
        }
        return {"pack": b, "signature": base64.b64encode(self.key.sign(canonical(b))).decode()}

    def test_pass_both(self):
        for p in ("cad", "cam"):
            r = run(p, 1, self.pack(p))
            self.assertTrue(r["all_cases_pass"])
            self.assertFalse(r["independently_executed"])
            self.assertFalse(r["certified"])

    def test_fail_uncertainty(self):
        self.assertFalse(run("cad", 1, self.pack(reference=0.1))["all_cases_pass"])
        self.assertFalse(run("cad", 1, self.pack(unc=0.001))["all_cases_pass"])

    def test_tamper(self):
        b = self.pack()
        b["pack"]["cases"][0]["params"]["length_m"] = 3
        with self.assertRaises(InputError):
            run("cad", 1, b)

    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        client = TestClient(application("cad"))
        r = client.post("/api/benchmark/1", json={"envelope": self.pack()})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["all_cases_pass"])
