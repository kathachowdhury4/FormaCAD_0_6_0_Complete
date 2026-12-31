"""Mandatory 26-jurisdiction gate for research candidates.

Local checks are partial. An independently qualified external assessment can
only count when signed by a country-scoped, server-configured trusted reviewer,
bound to the exact candidate and baseline. No request can configure trust.
This is a release-review gate, not a statutory approval or a safety certificate.
"""

import typing as _sl_typing

from copy import deepcopy
from datetime import datetime, timezone
import base64
import json
import os
import re
from pathlib import Path
from kernels.structures.schema import require, index_hash
from kernels.structures.country_codes import COUNTRIES, country_member_clause_review, country_member_rule_review
from kernels.structures.advanced_frame import extended_model

POLICY = "all_26_country_upgrade_v1"
ENDPOINT_MODES = ("clause", "rule_pack")


def _trust() -> "_sl_typing.Any":
    path = os.environ.get("STRUCTURAL_COMPLIANCE_TRUST_FILE")
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    require(isinstance(data, dict), "Invalid server trust store")
    return data


def _verify(
    country: "_sl_typing.Any", record: "_sl_typing.Any", binding: "_sl_typing.Any", trust: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Only trusted explicit complete signed external assessments count."""
    if record is None:
        return {"status": "missing_external_assessment"}
    require(
        isinstance(record, dict) and set(record) == {"assessment", "signature"},
        "Invalid signed assessment envelope",
    )
    a = record["assessment"]
    required = {
        "policy",
        "country",
        "binding_sha256",
        "reviewer_id",
        "standard_editions",
        "report_sha256",
        "coverage_complete",
        "checks",
        "valid_until",
    }
    require(isinstance(a, dict) and set(a) == required, "Incomplete external assessment fields")
    require(
        a["policy"] == POLICY and a["country"] == country and a["binding_sha256"] == binding,
        "Assessment bound to another candidate, country or policy",
    )
    rid = a["reviewer_id"]
    require(isinstance(rid, str) and rid in trust, "Reviewer not trusted")
    cfg = trust[rid]
    require(country in cfg["countries"], "Reviewer not authorized for jurisdiction")
    require(
        isinstance(a["standard_editions"], list)
        and a["standard_editions"]
        and all(isinstance(v, str) and v.strip() for v in a["standard_editions"]),
        "Edition provenance required",
    )
    require(
        isinstance(a["report_sha256"], str) and re.fullmatch("[a-f0-9]{64}", a["report_sha256"]) is not None,
        "Report digest required",
    )
    expires = datetime.fromisoformat(a["valid_until"].replace("Z", "+00:00"))
    require(
        expires.tzinfo is not None and expires > datetime.now(timezone.utc),
        "Expired or timezone-free assessment",
    )
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature

    public = Ed25519PublicKey.from_public_bytes(base64.b64decode(cfg["public_key"], validate=True))
    try:
        public.verify(
            base64.b64decode(record["signature"], validate=True),
            json.dumps(a, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
        )
    except InvalidSignature as exc:
        raise ValueError("Invalid assessment signature") from exc
    checks = a["checks"]
    require(isinstance(checks, list) and 1 <= len(checks) <= 10000, "External check evidence required")
    ids = set()
    violations = []
    for c in checks:
        require(
            isinstance(c, dict)
            and set(c) == {"id", "status", "reference"}
            and isinstance(c["id"], str)
            and c["id"]
            and c["id"] not in ids
            and isinstance(c["reference"], str)
            and c["reference"].strip(),
            "Invalid external check evidence",
        )
        ids.add(c["id"])
        require(c["status"] in ("pass", "fail", "not_applicable", "unknown"), "Invalid external check status")
        if c["status"] == "fail":
            violations.append(c["id"])
    status = (
        "violation_detected"
        if violations
        else (
            "complete_assessment_pass"
            if a["coverage_complete"] is True
            and all(c["status"] in ("pass", "not_applicable") for c in checks)
            and any(c["status"] == "pass" for c in checks)
            else "coverage_incomplete"
        )
    )
    return {
        "status": status,
        "reviewer_id": rid,
        "standard_editions": a["standard_editions"],
        "report_sha256": a["report_sha256"],
        "check_count": len(checks),
        "failed_checks": violations,
    }


def _local(
    country: "_sl_typing.Any", model: "_sl_typing.Any", checks: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    if not checks:
        return {"status": "not_configured", "runs": []}
    if model is None:
        return {"status": "unsupported_candidate_type", "runs": []}
    runs = []
    failure = False
    error = False
    for check in checks:
        try:
            require(isinstance(check, dict) and check.get("mode") in ENDPOINT_MODES, "Unknown local check mode")
            if check["mode"] == "clause":
                require(
                    set(check) == {"mode", "assignments", "context"},
                    "Clause check requires assignments and context only",
                )
                r = country_member_clause_review(country, model, check["assignments"], check["context"])["result"]
                failed = [
                    {
                        "member": v["member"],
                        "case": v["case"],
                        "clause": v["clause_operation"],
                        "utilization": v["result"]["utilization"],
                    }
                    for v in r["rows"]
                    if v["result"]["status"] == "exceeded" or v["result"]["utilization"] > 1
                ]
                runs.append(
                    {
                        "mode": "clause",
                        "count": len(r["rows"]),
                        "violations": failed,
                        "unassigned_members": r["unassigned_members"],
                        "scope": r["qualification"],
                    }
                )
            else:
                require(
                    set(check) == {"mode", "pack", "parameters", "context"},
                    "Rule pack check requires pack, parameters and context only",
                )
                r = country_member_rule_review(country, model, check["pack"], check["parameters"], check["context"])[
                    "result"
                ]
                failed = [
                    {
                        "member": v["member"],
                        "case": v["case"],
                        "end": v["end"],
                        "failed": [x for x in v["results"] if x["status"] == "criterion_not_met"],
                    }
                    for v in r["evaluations"]
                    if any(x["status"] == "criterion_not_met" for x in v["results"])
                ]
                runs.append(
                    {
                        "mode": "rule_pack",
                        "count": len(r["evaluations"]),
                        "violations": failed,
                        "inconclusive_end_checks": sum(v["applicable_checks"] == 0 for v in r["evaluations"]),
                        "scope": r["scope"],
                    }
                )
                if any(v["applicable_checks"] == 0 for v in r["evaluations"]):
                    error = True
            failure |= bool(failed)
        except (ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
            error = True
            runs.append({"status": "check_error", "message": str(exc)})
    return {
        "status": (
            "violation_detected" if failure else "check_error" if error else "partial_checks_no_violation_detected"
        ),
        "runs": runs,
    }


def candidate_compliance(
    binding: "_sl_typing.Any",
    model: "_sl_typing.Any" = None,
    country_checks: "_sl_typing.Any" = None,
    external_assessments: "_sl_typing.Any" = None,
    baseline_model: "_sl_typing.Any" = None,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Check every country; no selected-jurisdiction bypass and no default pass."""
    require(isinstance(binding, dict), "Candidate binding required")
    digest = index_hash(binding)
    checks = {} if country_checks is None else country_checks
    assess = {} if external_assessments is None else external_assessments
    require(isinstance(checks, dict) and set(checks) <= set(COUNTRIES), "Unknown local jurisdiction")
    require(isinstance(assess, dict) and set(assess) <= set(COUNTRIES), "Unknown assessment jurisdiction")
    require(
        all(isinstance(v, list) and 1 <= len(v) <= 8 for v in checks.values()) and sum(map(len, checks.values())) <= 80,
        "Local check budget",
    )
    trust_error = None
    try:
        trust = _trust()
    except (ValueError, OSError, TypeError) as exc:
        trust = {}
        trust_error = str(exc)
    rows = []
    for country, data in COUNTRIES.items():
        local = _local(country, model, checks.get(country))
        base = (
            _local(country, baseline_model, checks.get(country))
            if baseline_model is not None
            else {"status": "not_available", "runs": []}
        )
        try:
            ext = _verify(country, assess.get(country), digest, trust)
        except (ValueError, KeyError, TypeError, ImportError, OverflowError) as exc:
            ext = {"status": "invalid_external_assessment", "message": str(exc)}
        status = (
            "violation_detected"
            if "violation_detected" in (local["status"], ext["status"])
            else (
                "blocked_check_error"
                if local["status"] in ("check_error", "unsupported_candidate_type")
                else (
                    "pass_external_assessment" if ext["status"] == "complete_assessment_pass" else "coverage_unverified"
                )
            )
        )
        rows.append(
            {
                "country": country,
                "name": data["name"],
                "status": status,
                "baseline_local": base,
                "candidate_local": local,
                "external_assessment": ext,
            }
        )
    passed = sum(x["status"] == "pass_external_assessment" for x in rows)
    failed = sum(x["status"] == "violation_detected" for x in rows)
    return {
        "policy": POLICY,
        "binding_sha256": digest,
        "country_count": len(rows),
        "passed": passed,
        "violated": failed,
        "unverified_or_error": len(rows) - passed - failed,
        "eligible_for_engineering_review": passed == len(rows) and trust_error is None,
        "automatic_adoption": False,
        "status": (
            "blocked_violation"
            if failed
            else (
                "eligible_for_engineering_review"
                if passed == len(rows) and trust_error is None
                else "blocked_incomplete_coverage"
            )
        ),
        "countries": rows,
        "trust_configuration_error": trust_error,
        "scope": "Partial local structural clause and external pack screening; complete coverage requires independently signed, trusted jurisdiction-specific assessments. Not statutory approval.",
    }


def build_candidate_model(
    model: "_sl_typing.Any",
    upgrade: "_sl_typing.Any",
    params: "_sl_typing.Any",
    assignment: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    """Reconstruct the exact physical candidate, never accept a substituted caller model."""
    m = extended_model(deepcopy(model))
    if upgrade == "physics_ml_surrogate":
        scales = params["query"]
        for material in m["materials"]:
            if material["id"] in scales:
                material["E"] *= scales[material["id"]]
                material["G"] *= scales[material["id"]]
    elif upgrade == "risk_section_optimizer":
        groups = {g["id"]: g for g in params["groups"]}
        require(set(assignment) == set(groups), "Candidate group mismatch")
        for g, s in assignment.items():
            require(s in groups[g]["sections"], "Candidate section not allowed")
            for b in m["members"]:
                if b["id"] in groups[g]["members"]:
                    b["section"] = s
    else:
        raise ValueError("No frame mapping for candidate type")
    return extended_model(m)
