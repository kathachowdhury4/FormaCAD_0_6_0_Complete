"""Core-preserving intelligent model candidate evaluation.

Only registered alternatives may change explicitly permitted numerical or
planning settings. Signed independent engineering thresholds, a sector-bound
reference, all 26 country reviews and exact candidate approval are mandatory
before selection. No model, job, project revision or machine is modified.
"""

from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import base64
import hashlib
import json
import logging
import math
import os
import re
from threading import BoundedSemaphore
from functools import lru_cache
import numpy as np
from .core import canonical, clean, digest, require, number, integer, InputError
from . import compliance, sector_upgrade

LOG = logging.getLogger("workbench.upgrade")
POLICY = "cadcam-model-upgrade-v1"
APPROVAL = "cadcam-upgrade-approval-v1"
_SLOTS = BoundedSemaphore(2)
ROUTES = {
    "science.stored_model": {"products": ("cad", "cam"), "alternatives": "designated upgrade of the stored model"},
    "science.block_analysis": {"products": ("cad", "cam"), "alternatives": "conforming tetrahedron refinement"},
    "cam.path_plan": {"products": ("cam",), "alternatives": "bounded depth-pass search with stock verification"},
}

# Only models of flow, engineering and biology may be upgraded. These general methods always run as the core.
LOCKED = {
    "science.ode": "mathematics: the equation of the user is solved as given",
    "science.ml_regression": "statistics: the least-squares core stays as it is",
}


def catalogue(product):
    from .operations import catalogue as workflows

    require(product in ("cad", "cam"), "Unknown product")
    rows = {
        r["id"]: {"operation": r["id"], "title": r["title"], "default": "core", "upgrade_available": False}
        for r in workflows(product)
    }
    for key, val in ROUTES.items():
        if product in val["products"]:
            rows[key] = {
                "operation": key,
                "title": rows.get(key, {}).get("title", key),
                "default": "core",
                "upgrade_available": True,
                "alternatives": val["alternatives"],
            }
    return {
        "operations": list(rows.values()),
        "policy": POLICY,
        "country_count": 26,
        "sector_count": 51,
        "automatic_replacement": False,
    }


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _source_hash():
    # Local first-party sources, including route algorithms and controls.
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    # Bind dependency versions, not merely our wrapper code.
    from importlib.metadata import version

    for package in ("numpy", "scipy", "cadquery", "scikit-learn"):
        h.update(f"{package}=={version(package)}".encode())
    # The solver kernels are part of the product; their code belongs to the same fingerprint.
    h.update(_kernel_hash().encode())
    return h.hexdigest()


@lru_cache(maxsize=1)
def _kernel_hash():
    root = Path(__file__).resolve().parents[1] / "kernels"
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _verify(envelope, role, expected_policy):
    """Verify an independently configured, role-scoped Ed25519 reviewer."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    require(isinstance(envelope, dict), "Signed review missing")
    path = os.environ.get("CADCAM_UPGRADE_TRUST_FILE")
    require(bool(path), "No independent upgrade reviewer configured")
    try:
        trust = json.loads(Path(path).read_text())
        body = envelope["assessment"]
        person = trust[body["reviewer"]]
        require(
            role in person["roles"] and person.get("independent_scientific_review") is True, "Unauthorized review role"
        )
        require(body["policy"] == expected_policy, "Wrong review policy")
        require(
            datetime.fromisoformat(body["expires"].replace("Z", "+00:00")) > datetime.now(timezone.utc),
            "Expired review",
        )
        Ed25519PublicKey.from_public_bytes(base64.b64decode(person["public_key"], validate=True)).verify(
            base64.b64decode(envelope["signature"], validate=True), canonical(body)
        )
        return body, person
    except (InputError, KeyError, TypeError, ValueError, OSError) as exc:
        raise InputError("Invalid, expired or untrusted signed review") from exc
    except Exception as exc:
        raise InputError("Invalid review signature") from exc


def _run_core(product, operation, payload, variant=False):
    if operation == "science.ml_regression":
        from .model_learning import regression

        return regression(payload, algorithm="core_linear")
    if operation == "science.stored_model":
        from .model_service import run

        require(
            set(payload) <= {"discipline", "model_id", "inputs"} and "model_id" in payload,
            "Unknown stored model parameter",
        )
        if variant:
            from .model_engine import find, upgrade_lock

            locked = upgrade_lock(find(payload["model_id"], payload.get("discipline")))
            require(locked is None, str(locked))
        out = run(payload["model_id"], payload.get("discipline"), payload.get("inputs"), try_upgrade=bool(variant))
        return {
            "model_id": payload["model_id"],
            "variant": "designated_upgrade" if variant else "core",
            "execution": out,
        }
    if operation == "science.ode":
        from .models import run_model

        require(payload.get("kind") == "ode", "ODE model required")
        return run_model(payload)
    if operation == "cam.path_plan":
        require(product == "cam", "CAM route unavailable in CAD")
        from .cam import path_plan

        return path_plan(payload["job"])
    from .operations import execute

    return execute(product, operation, payload)


def _metrics(operation, payload, out, verify_stock=False):
    if operation == "science.stored_model":
        result = out["execution"]
        row = result["upgraded"] if out["variant"] != "core" else result["core"]
        return {"model_value": number(row["value"], "stored model value", -1e100, 1e100)}, True
    if operation == "science.block_analysis":
        a = out["analysis"]
        displacement = np.asarray(a["displacement_m"])
        r = np.asarray(a["reaction_N"])
        loads = np.asarray(out["load"]["total_force_N"])
        values = {
            "peak_displacement_m": float(np.linalg.norm(displacement, axis=1).max()),
            "strain_energy_J": a["strain_energy_J"],
            "equilibrium_residual_N": a["equilibrium_residual_N"],
            "reaction_balance_N": float(np.linalg.norm(r.sum(0) + loads)),
        }
        return values, True
    if operation == "cam.path_plan":
        if not out["geometric_screen_pass"]:
            return {"issue_count": out["issue_count"], "cycle_time_s": out["cycle_estimate_s"]}, False
        job = payload["job"]
        values = {
            "cycle_time_s": out["cycle_estimate_s"],
            "issue_count": out["issue_count"],
            "max_stepdown_mm": max(float(x["stepdown"]) for x in job["operations"]),
            "max_stepover_mm": max(
                float(x.get("stepover", job["tool_diameter"] * 0.45))
                if x["strategy"] in ("pocket", "zigzag", "contour", "face")
                else 0.0
                for x in job["operations"]
            ),
        }
        if verify_stock:
            from .manufacturing import exact_stock

            stock = exact_stock(payload["document"], job, out)
            values.update(overcut_mm3=stock["overcut_mm3"], excess_mm3=stock["excess_mm3"])
            return values, stock["finished_shape_pass"]
        return values, True
    raise InputError("No comparable metrics for this operation")


def _alternatives(operation, payload, count):
    """Only permitted settings vary; physics, loads, initial conditions and workholding remain unchanged."""
    if operation == "science.stored_model":
        yield "designated_source_upgrade", deepcopy(payload)
    elif operation == "science.block_analysis":
        for factor in (2, 3, 4)[:count]:
            divisions = [v * factor for v in payload["divisions"]]
            if max(divisions) > 16 or math.prod(v + 1 for v in divisions) > 3500:
                continue
            c = deepcopy(payload)
            c["divisions"] = divisions
            yield f"mesh_refinement_{factor}", c
    elif operation == "cam.path_plan":
        for factor in (1.25, 1.5, 2)[:count]:
            c = deepcopy(payload)
            for o in c["job"]["operations"]:
                o["stepdown"] = min(500.0, float(o["stepdown"]) * factor)
            yield f"depth_pass_{factor}", c


def _policy_body(envelope, product, industry, operation, payload, sector, metrics):
    body, reviewer = _verify(envelope, "threshold_author", POLICY)
    require(
        product in reviewer.get("products", []) and industry in reviewer.get("industries", []),
        "Reviewer outside product or industry scope",
    )
    require(
        body.get("product") == product
        and body.get("industry") == industry
        and body.get("operation") == operation
        and body.get("core_input_sha256") == digest(payload)
        and body.get("sector_sha256") == sector["profile_sha256"],
        "Threshold scope mismatch",
    )
    require(
        body.get("independent_reference_verified") is True
        and _hex(body.get("reference_sha256"))
        and _hex(body.get("report_sha256")),
        "Independent reference evidence required",
    )
    references = body.get("reference_provenance")
    require(isinstance(references, str) and len(references.strip()) >= 10, "Reference provenance required")
    required = {o["id"] for o in sector["obligations"]}
    standards = body.get("standards")
    require(isinstance(standards, list) and 1 <= len(standards) <= 200, "Standards list required")
    coverage = set()
    for entry in standards:
        require(
            all(
                isinstance(entry.get(k), str) and bool(entry[k].strip())
                for k in ("standard", "edition", "clause", "obligation_id")
            ),
            "Standard edition or clause missing",
        )
        require(entry["obligation_id"] in required, "Wrong sector obligation")
        coverage.add(entry["obligation_id"])
    require(coverage == required, "Incomplete industry standards coverage")
    rules = body.get("metrics")
    require(isinstance(rules, dict) and set(rules) == set(metrics), "All mandatory metrics must be assessed")
    for key, rule in rules.items():
        kind = rule.get("kind")
        require(kind in ("target", "min", "max", "range"), "Unknown acceptance direction")
        if key in (
            "peak_displacement_m",
            "strain_energy_J",
            "model_value",
        ):
            require(kind == "target", "Independent numerical reference required for this metric")
        if key in (
            "equilibrium_residual_N",
            "reaction_balance_N",
            "overcut_mm3",
            "excess_mm3",
            "issue_count",
            "max_stepdown_mm",
            "max_stepover_mm",
        ):
            require(kind in ("min", "range"), "Metric must have an upper engineering limit")
        if key == "cycle_time_s":
            require(kind == "min", "Cycle time objective must minimize")
        if kind == "target":
            ref = rule["reference"]
            value = metrics[key]
            if isinstance(value, list):
                require(isinstance(ref, list) and len(ref) == len(value), "Reference trajectory length mismatch")
                for v in ref:
                    number(v, "reference", -1e100, 1e100)
            else:
                number(ref, "reference", -1e100, 1e100)
            number(rule["max_error"], "maximum error", 0, 1e100)
        else:
            low = number(rule["min"], "minimum", -1e100, 1e100)
            number(rule["max"], "maximum", low, 1e100)
        number(rule.get("max_regression", 0), "maximum allowed error regression", 0, 1e100)
    primary = body["primary_metric"]
    require(primary in rules and rules[primary]["kind"] != "range", "Primary optimization metric required")
    number(body["min_improvement_fraction"], "minimum improvement fraction", 1e-9, 1)
    number(body.get("min_absolute_improvement", 0), "minimum absolute improvement", 0, 1e100)
    return body


def _compare(base, other, policy):
    rows = []
    losses = {}
    accepted = True
    for name, rule in policy["metrics"].items():
        a = base[name]
        b = other[name]
        kind = rule["kind"]
        if kind == "target":
            reference = np.asarray(rule["reference"], float)
            old = float(np.max(np.abs(np.asarray(a) - reference)))
            new = float(np.max(np.abs(np.asarray(b) - reference)))
            meets = new <= rule["max_error"]
        else:
            old = float(a if kind != "max" else -a)
            new = float(b if kind != "max" else -b)
            meets = rule["min"] <= b <= rule["max"]
        # Range checks are validity constraints. Other metrics cannot regress
        # beyond a maximum explicitly signed by an independent reviewer.
        nonregression = kind == "range" or new <= old + rule.get("max_regression", 0)
        rows.append(
            {
                "metric": name,
                "core_value": a,
                "candidate_value": b,
                "core_loss": old,
                "candidate_loss": new,
                "meets_threshold": bool(meets),
                "nonregression": bool(nonregression),
            }
        )
        accepted &= bool(meets and nonregression)
        losses[name] = (old, new)
    old, new = losses[policy["primary_metric"]]
    improvement = old - new
    scale = max(abs(old), 1e-30)
    threshold = max(policy.get("min_absolute_improvement", 0), scale * policy["min_improvement_fraction"])
    improved = improvement >= threshold and improvement > 0
    return {
        "metrics": rows,
        "improvement_fraction": improvement / scale,
        "meets_minimum_improvement": bool(improved),
        "passed": bool(accepted and improved),
    }


def _approval(envelope, product, industry, binding, policy):
    a, person = _verify(envelope, "candidate_approver", APPROVAL)
    require(product in person.get("products", []) and industry in person.get("industries", []), "Approval scope")
    require(
        a.get("product") == product
        and a.get("industry") == industry
        and a.get("binding") == binding
        and a.get("policy_sha256") == digest(policy)
        and a.get("human_approved") is True
        and a.get("independent_reference_verified") is True
        and _hex(a.get("report_sha256")),
        "Invalid approval binding",
    )
    # Separate policy author and candidate-review roles.
    require(
        a.get("reviewer") != policy.get("reviewer"), "Independent candidate reviewer must differ from threshold author"
    )
    return a


def pipeline(
    product,
    operation,
    payload,
    opt_in=False,
    industry=10,
    max_candidates=3,
    threshold_review=None,
    country_assessments=None,
    customer_approve=False,
    approved_binding=None,
    approval=None,
):
    require(product in ("cad", "cam"), "Invalid product")
    require(type(opt_in) is bool and type(customer_approve) is bool, "Explicit boolean consent and approval required")
    require(isinstance(payload, dict), "Core input object required")
    original = deepcopy(payload)
    core = _run_core(product, operation, original)
    out = {
        "product": product,
        "operation": operation,
        "core": core,
        "core_input_sha256": digest(original),
        "retained": "core",
        "upgrade_executed": False,
        "adoption_allowed": False,
        "candidate_adopted": False,
        "decision": "core_retained",
        "candidates": [],
    }
    if not opt_in:
        return out
    if operation not in ROUTES or product not in ROUTES[operation]["products"]:
        out["decision"] = "unsupported_upgrade_core_retained"
        if operation in LOCKED:
            out.update(decision="core_model_is_final", reason=LOCKED[operation])
        return out
    sector = sector_upgrade.profile(industry, product)
    out["industry_profile"] = sector
    declared = [
        v.get("industry")
        for v in (original, original.get("document", {}), original.get("job", {}))
        if isinstance(v, dict) and "industry" in v
    ]
    if any(v != industry for v in declared):
        out["decision"] = "industry_scope_mismatch_core_retained"
        return out
    count = integer(max_candidates, "candidate count", 1, 3)
    if not _SLOTS.acquire(blocking=False):
        out["decision"] = "upgrade_capacity_reached_core_retained"
        return out
    try:
        # Only opt-in invokes extra verification, including expensive Boolean stock removal.
        if operation == "cam.path_plan":
            require(
                original["job"].get("source_model_sha256") == digest(original["document"]),
                "CAM job must bind to the exact target CAD revision",
            )
        base_metrics, base_valid = _metrics(operation, original, core, True)
        out["core_metrics"] = base_metrics
        if not base_valid:
            out["decision"] = "invalid_core_engineering_screen_core_retained"
            return out
        policy = None
        try:
            policy = _policy_body(threshold_review, product, industry, operation, original, sector, base_metrics)
        except (InputError, KeyError, TypeError, ValueError) as exc:
            out["threshold_rejection"] = str(exc)
        identity = _source_hash()
        out["implementation_sha256"] = identity
        out["upgrade_executed"] = True
        candidates = {}
        for name, candidate in _alternatives(operation, original, count):
            try:
                result = _run_core(
                    product,
                    operation,
                    candidate,
                    variant=operation == "science.stored_model",
                )
                metrics, valid = _metrics(operation, candidate, result, True)
                row = {
                    "route": name,
                    "candidate_input_sha256": digest(candidate),
                    "candidate_result_sha256": digest(result),
                    "metrics": metrics,
                    "engineering_screen_pass": valid,
                    "adoption_allowed": False,
                }
                binding = digest(
                    {
                        "policy": POLICY,
                        "product": product,
                        "industry": industry,
                        "sector": sector["profile_sha256"],
                        "implementation": identity,
                        "core_input": out["core_input_sha256"],
                        "core_result": digest(core),
                        "candidate_input": row["candidate_input_sha256"],
                        "candidate_route": name,
                        "candidate_result": row["candidate_result_sha256"],
                        "threshold_policy": digest(policy) if policy else None,
                    }
                )
                row["binding"] = binding
                try:
                    row["country_gate"] = compliance.gate(binding, (country_assessments or {}).get(binding, {}))
                except Exception:
                    row["country_gate"] = {"all_pass": False, "reason": "Invalid country review configuration"}
                if policy is not None:
                    row["comparison"] = _compare(base_metrics, metrics, policy) if valid else {"passed": False}
                else:
                    row["comparison"] = {
                        "passed": False,
                        "reason": "No valid signed standard thresholds and independent reference",
                    }
                eligible = valid and row["comparison"]["passed"] and row["country_gate"]["all_pass"]
                row["eligible_for_customer_review"] = bool(eligible)
                row["status"] = "eligible_pending_customer_and_independent_approval" if eligible else "rejected"
                if eligible:
                    candidates[binding] = (row, candidate)
            except Exception as exc:
                LOG.warning(
                    "upgrade candidate failed operation=%s route=%s error_type=%s", operation, name, type(exc).__name__
                )
                row = {
                    "route": name,
                    "status": "rejected",
                    "reason": str(exc)[:200],
                    "adoption_allowed": False,
                    "eligible_for_customer_review": False,
                }
            out["candidates"].append(row)
        out["eligible_bindings"] = sorted(
            candidates, key=lambda b: -candidates[b][0]["comparison"]["improvement_fraction"]
        )
        out["decision"] = (
            "core_retained_pending_customer_approval" if candidates else "all_candidates_rejected_core_retained"
        )
        if customer_approve:
            if approved_binding not in candidates:
                out["approval_rejected"] = "Selected candidate failed one or more gates or binding is unknown"
            else:
                try:
                    review = _approval(approval, product, industry, approved_binding, policy)
                    row, candidate = candidates[approved_binding]
                    out.update(
                        adoption_allowed=True,
                        decision="approved_candidate_selection_core_preserved",
                        approved_binding=approved_binding,
                        approved_configuration={"payload": candidate, "variant": row["route"]},
                        approval_reviewer=review["reviewer"],
                    )
                    row["adoption_allowed"] = True
                except (InputError, KeyError, TypeError, ValueError) as exc:
                    out["approval_rejected"] = str(exc)
        return clean(out)
    except (InputError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        out["decision"] = "upgrade_failed_core_retained"
        out["upgrade_error"] = str(exc)[:250]
        return clean(out)
    finally:
        _SLOTS.release()
