import unittest, math, base64, tempfile, json
from pathlib import Path
from datetime import datetime, timezone, timedelta
from workbench.models import run_model
from workbench.drafting import drawing
from workbench.licensing import validate_entitlement
from workbench.core import canonical, InputError


class Extensions(unittest.TestCase):
    def test_ode(self):
        r = run_model(
            {
                "kind": "ode",
                "provenance": "analytic decay",
                "parameters": {"k": 1.0},
                "states": ["y"],
                "initial": [1.0],
                "derivatives": ["-k*y"],
                "time": [0, 1],
            }
        )
        self.assertAlmostEqual(r["states"]["y"][-1], math.exp(-1), places=6)

    def test_expression_reject(self):
        with self.assertRaises(InputError):
            run_model({"kind": "algebraic", "provenance": "test", "parameters": {}, "expression": "().__class__"})

    def test_drawing(self):
        raw = drawing({"features": [{"op": "base", "shape": {"type": "box", "width": 10, "depth": 8, "height": 6}}]}, 2)
        self.assertIn(b"SECTION", raw)

    def test_signed_entitlement(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        key = Ed25519PrivateKey.generate()
        pub = base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        body = {
            "product": "cad",
            "customer": "fixture",
            "commercial": True,
            "expires": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "license.json"
            p.write_text(
                json.dumps({"license": body, "signature": base64.b64encode(key.sign(canonical(body))).decode()})
            )
            self.assertEqual(validate_entitlement("cad", p, pub)["customer"], "fixture")
            with self.assertRaises(InputError):
                validate_entitlement("cam", p, pub)


class IntegratedHandoff(unittest.TestCase):
    def test_cad_cam_handoff(self):
        from workbench.handoff import create_handoff
        from workbench.industry import example
        from workbench.cam import path_plan

        r = create_handoff(example(11)["cad"])
        self.assertTrue(r["complete"])
        self.assertTrue(path_plan(r["job"])["geometric_screen_pass"])

    def test_model_catalogue(self):
        from workbench.model_service import search

        r = search(limit=1)
        self.assertGreaterEqual(sum(d["executable"] for d in r["disciplines"]), 51900)
        self.assertEqual(len(r["models"]), 1)


class ParametricGeometry(unittest.TestCase):
    def test_parameter_regeneration(self):
        from workbench.cad import evaluate

        d = {
            "parameters": {"L": 20},
            "features": [{"op": "base", "shape": {"type": "box", "width": {"$expr": "L*2"}, "depth": 10, "height": 5}}],
        }
        self.assertAlmostEqual(evaluate(d)["properties"]["volume_mm3"], 2000)
        d["parameters"]["L"] = 30
        self.assertAlmostEqual(evaluate(d)["properties"]["volume_mm3"], 3000)

    def test_sweep(self):
        from workbench.cad import build

        s, _ = build([{"op": "base", "shape": {"type": "sweep", "path": [[0, 0, 0], [0, 0, 10]], "radius": 1}}])
        self.assertAlmostEqual(s.Volume(), math.pi * 10, places=6)
        s, _ = build(
            [{"op": "base", "shape": {"type": "sweep", "path": [[0, 0, 0], [0, 0, 10], [3, 0, 20]], "radius": 1}}]
        )
        self.assertTrue(s.isValid())

    def test_revolve(self):
        from workbench.cad import build

        s, _ = build([{"op": "base", "shape": {"type": "revolve", "points": [[0, 0], [5, 0], [5, 10], [0, 10]]}}])
        self.assertAlmostEqual(s.Volume(), math.pi * 25 * 10, places=5)


class SignedGate(unittest.TestCase):
    def test_all_country_signatures_and_fail_closed(self):
        from workbench.compliance import gate, COUNTRIES, POLICY
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        import os

        key = Ed25519PrivateKey.generate()
        pub = base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trust.json"
            p.write_text(json.dumps({"test": {"countries": COUNTRIES, "public_key": pub}}))
            os.environ["CADCAM_TRUST_FILE"] = str(p)
            try:
                rows = {}
                for country in COUNTRIES:
                    body = {
                        "policy": POLICY,
                        "binding": "fixture",
                        "country": country,
                        "reviewer": "test",
                        "complete": True,
                        "standards": ["fixture-edition"],
                        "report_sha256": "a" * 64,
                        "expires": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
                        "checks": [{"clause": "test", "status": "pass"}],
                    }
                    rows[country] = {
                        "assessment": body,
                        "signature": base64.b64encode(key.sign(canonical(body))).decode(),
                    }
                self.assertTrue(gate("fixture", rows)["all_pass"])
                rows["IN"]["assessment"]["checks"][0]["status"] = "fail"
                self.assertFalse(gate("fixture", rows)["all_pass"])
            finally:
                os.environ.pop("CADCAM_TRUST_FILE", None)
