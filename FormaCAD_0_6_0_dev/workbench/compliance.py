"""All-26 country fail-closed gate."""

from datetime import datetime, timezone
from pathlib import Path
import base64, json, os, re
from .core import canonical, require

COUNTRIES = "US UK DE CA BR MX ZA IN CN JP AE KR AU NZ SG MY ID PK IR FR IT ES PT RU TW IL".split()
POLICY = "cadcam-all26-v1"


def gate(binding, assessments):
    trust_path = os.environ.get("CADCAM_TRUST_FILE")
    trusted = json.loads(Path(trust_path).read_text()) if trust_path else {}
    rows = {}
    for country in COUNTRIES:
        a = assessments.get(country)
        if not a:
            rows[country] = "missing"
            continue
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

            body = a["assessment"]
            key = trusted[body["reviewer"]]
            require(
                country in key["countries"]
                and body["country"] == country
                and body["policy"] == POLICY
                and body["binding"] == binding,
                "Wrong assessment scope",
            )
            require(
                body["complete"] is True
                and bool(body["standards"])
                and bool(re.fullmatch("[0-9a-f]{64}", body["report_sha256"])),
                "Incomplete assessment",
            )
            require(
                datetime.fromisoformat(body["expires"].replace("Z", "+00:00")) > datetime.now(timezone.utc),
                "Expired assessment",
            )
            Ed25519PublicKey.from_public_bytes(base64.b64decode(key["public_key"], validate=True)).verify(
                base64.b64decode(a["signature"], validate=True), canonical(body)
            )
            checks = body["checks"]
            require(isinstance(checks, list) and len(checks) > 0, "No assessed clauses")
            rows[country] = (
                "pass" if all(c.get("status") == "pass" and c.get("clause") for c in checks) else "failed_or_incomplete"
            )
        except Exception:
            rows[country] = "invalid_or_untrusted"
    return {
        "policy": POLICY,
        "results": rows,
        "all_pass": all(v == "pass" for v in rows.values()),
        "scope": "release review only, not a statutory certification",
    }
