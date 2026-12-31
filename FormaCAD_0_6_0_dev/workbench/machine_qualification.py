"""Offline evidence screening for a specific physical machine configuration.

This module accepts externally signed evidence only. It never operates a
machine, issues an NC execution command, certifies a machine, or creates a
physical measurement. Numeric limits are supplied by authorized reviewers.
"""

from __future__ import annotations
from datetime import datetime, timezone
import base64
import json
import os
from pathlib import Path
import re
from .core import require, number, integer, canonical, digest, InputError

POLICY = "cadcam-physical-evidence-v1"
FAMILIES = (
    "axis_position",
    "axis_repeatability",
    "spindle_speed",
    "feed_tracking",
    "coupon_dimensions",
    "surface_finish",
    "safety_review",
)


def _sha(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def _date(v):
    require(isinstance(v, str), "Timestamp required")
    try:
        d = datetime.fromisoformat(v.replace("Z", "+00:00"))
        require(d.tzinfo is not None, "Timezone required")
        return d
    except (ValueError, TypeError) as exc:
        raise InputError("Invalid timestamp") from exc


def _text(v):
    require(isinstance(v, str) and 1 <= len(v.strip()) <= 200, "Nonempty identifier required")
    return v.strip()


def _verify(envelope, trust, role, machine):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    require(isinstance(envelope, dict), "Signed evidence missing")
    try:
        b = envelope["body"]
        author = trust[b["author"]]
        require(b["policy"] == POLICY and b["role"] == role and role in author["roles"], "Evidence role mismatch")
        require(machine in author["machine_serials"], "Reviewer outside machine scope")
        key = base64.b64decode(author["public_key"], validate=True)
        Ed25519PublicKey.from_public_bytes(key).verify(
            base64.b64decode(envelope["signature"], validate=True), canonical(b)
        )
        return b, key
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Untrusted physical-machine evidence") from exc


def evaluate(plan, measurements, review=None):
    """Screen complete signed measurement campaigns; no machine-release authority.

    The plan binds known hardware/controller/tooling/program hashes and
    acceptance criteria. Results bind to that exact plan, measurement dates
    and calibration evidence. Independent review is mandatory even if every
    numerical guard band passes.
    """
    path = os.environ.get("CADCAM_MACHINE_TRUST_FILE")
    require(path and isinstance(plan, dict), "No trusted machine evidence plan configured")
    try:
        trust = json.loads(Path(path).read_text())
        machine = _text(plan["body"]["machine_serial"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise InputError("Invalid machine trust configuration or plan") from exc
    p, pk = _verify(plan, trust, "qualification_plan", machine)
    now = datetime.now(timezone.utc)
    created = _date(p["issued_at"])
    expiry = _date(p["expires"])
    require(created <= now < expiry, "Plan expired or not yet valid")
    _text(p["controller"])
    _text(p["machine_model"])
    for field in (
        "configuration_sha256",
        "controller_version_sha256",
        "tooling_sha256",
        "program_sha256",
        "acceptance_source_sha256",
    ):
        require(
            _sha(p.get(field)),
            "Machine plan must bind configuration, controller, tooling, program and acceptance source",
        )
    ph = digest(p)
    rules = p["tests"]
    require(isinstance(rules, list) and 1 <= len(rules) <= 300, "Plan test count")
    expected = {}
    families = set()
    for rule in rules:
        tid = _text(rule["id"])
        family = rule["family"]
        require(tid not in expected and family in FAMILIES, "Duplicate or unsupported test")
        _text(rule["unit"])
        _text(rule["reference"])
        families.add(family)
        lo = number(rule["lower"], "lower criterion", -1e20, 1e20)
        hi = number(rule["upper"], "upper criterion", -1e20, 1e20)
        require(lo <= hi, "Inverted measurement acceptance range")
        integer(rule["min_samples"], "minimum samples", 1, 10000)
        expected[tid] = rule
    require(families == set(FAMILIES), "Missing mandatory measurement/review family")
    if measurements is None:
        return {
            "machine_serial": machine,
            "plan_sha256": ph,
            "status": "physical_measurements_missing",
            "all_evidence_accepted": False,
            "machine_release_authorized": False,
        }
    m, mk = _verify(measurements, trust, "measurement_provider", machine)
    require(
        m["machine_serial"] == machine and m["plan_sha256"] == ph and mk != pk,
        "Measurement scope or role separation mismatch",
    )
    require(
        m["origin"] == "physical_machine" and m["configuration_sha256"] == p["configuration_sha256"],
        "Measurement origin/configuration mismatch",
    )
    start = _date(m["started_at"])
    end = _date(m["completed_at"])
    require(created <= start <= end <= now and end < expiry, "Measurement time outside plan validity")
    cal = _date(m["calibrated_at"])
    cal_until = _date(m["calibration_expires"])
    require(cal <= start <= end <= cal_until, "Measurement outside calibration window")
    for field in ("calibration_artifact_sha256", "raw_capture_manifest_sha256", "environment_record_sha256"):
        require(_sha(m.get(field)), "Missing physical evidence provenance")
    rows = m["tests"]
    require(isinstance(rows, list) and len(rows) <= len(expected), "Measurement test count")
    outputs = {}
    sample_count = 0
    for row in rows:
        tid = row["id"]
        require(tid in expected and tid not in outputs, "Unknown or duplicate measurement test")
        r = expected[tid]
        require(
            row["unit"] == r["unit"] and _sha(row["raw_artifact_sha256"]), "Unit or raw measurement evidence mismatch"
        )
        vals = row["values"]
        require(isinstance(vals, list) and 1 <= len(vals) <= 10000, "Measurement count")
        sample_count += len(vals)
        require(sample_count <= 100000, "Qualification measurement budget")
        unc = number(row["expanded_uncertainty"], "expanded uncertainty", 0, 1e20)
        data = [number(v, "measurement", -1e20, 1e20) for v in vals]
        lo = min(data) - unc
        hi = max(data) + unc
        passed = len(data) >= r["min_samples"] and lo >= r["lower"] and hi <= r["upper"]
        outputs[tid] = {
            "family": r["family"],
            "sample_count": len(data),
            "guarded_lower": lo,
            "guarded_upper": hi,
            "pass": passed,
        }
    for tid in expected:
        if tid not in outputs:
            outputs[tid] = {"family": expected[tid]["family"], "pass": False, "status": "missing"}
    all_pass = all(row["pass"] for row in outputs.values())
    mh = digest(m)
    accepted = False
    if review is not None:
        q, qk = _verify(review, trust, "independent_machine_reviewer", machine)
        require(
            qk not in (pk, mk)
            and q["machine_serial"] == machine
            and q["plan_sha256"] == ph
            and q["measurement_sha256"] == mh,
            "Independent review binding mismatch",
        )
        require(
            end <= _date(q["reviewed_at"]) <= now and _sha(q["review_artifact_sha256"]),
            "Independent review timestamp or evidence missing",
        )
        accepted = all_pass and q.get("accepted") is True
    return {
        "machine_serial": machine,
        "plan_sha256": ph,
        "measurement_sha256": mh,
        "test_results": outputs,
        "all_numeric_screens_pass": all_pass,
        "all_evidence_accepted": accepted,
        "status": "reviewed_evidence_pass" if accepted else "review_or_measurement_incomplete",
        "machine_release_authorized": False,
        "physical_execution_performed_by_software": False,
        "scope": "offline signature, scope and guard-band screen only; physical measurement and formal machine qualification remain external",
    }
