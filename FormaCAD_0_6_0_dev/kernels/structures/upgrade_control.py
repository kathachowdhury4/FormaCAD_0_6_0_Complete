"""Explicit opt-in; baseline always preserved and never mutated or replaced."""

import typing as _sl_typing

from copy import deepcopy
from kernels.structures.schema import require, index_hash
from kernels.structures.upgrade_compliance import candidate_compliance, build_candidate_model, POLICY

ROUTES = {
    "advanced_frame": ["physics_ml_surrogate"],
    "engineering_workflow": ["risk_section_optimizer"],
    "fuse_response": ["fuse_comparison"],
}


def upgrade_pipeline(
    operation: "_sl_typing.Any",
    payload: "_sl_typing.Any",
    upgrade: "_sl_typing.Any" = None,
    upgrade_parameters: "_sl_typing.Any" = None,
    opt_in: "bool" = False,
    country_checks: "_sl_typing.Any" = None,
    external_assessments: "_sl_typing.Any" = None,
    customer_approve: "bool" = False,
    approved_candidate_binding: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    from kernels.structures.industry import execute_operation, OPS

    require(type(opt_in) is bool and type(customer_approve) is bool, "Explicit boolean opt-in and approval")
    require(
        operation in OPS and operation not in ("upgrade_pipeline", "operation_upgrade_catalogue"),
        "Invalid baseline operation",
    )
    original = deepcopy(payload)
    digest = index_hash(original)
    baseline = execute_operation(operation, deepcopy(original))
    result = {
        "baseline_operation": operation,
        "baseline": baseline,
        "baseline_input_sha256": digest,
        "customer_opt_in": opt_in,
        "retained": "baseline",
        "candidate": None,
        "comparison": None,
        "upgrade_executed": False,
        "decision": "baseline_retained",
        "adoption_allowed": False,
        "compliance_policy": POLICY,
        "compliance": None,
    }
    if not opt_in:
        return result
    require(upgrade in ROUTES.get(operation, []), "No verified matching upgrade route")
    require(isinstance(upgrade_parameters, dict), "Explicit upgrade parameters required")
    params = deepcopy(upgrade_parameters)
    require(
        not set(params) & {"model", "limits", "cases"},
        "Upgrade cannot override shared baseline model or limits",
    )
    if operation == "fuse_response":
        require(original.get("fuses") is None, "Fuse comparison requires an unfused baseline")
        require(set(params) == {"fuses"}, "Only fuse alternatives may differ")
        params = {**{k: v for k, v in original.items() if k != "fuses"}, **params}
    else:
        params["model"] = deepcopy(original["model"])
    if operation == "engineering_workflow":
        require(not original.get("member_limits"), "Risk screening does not support member overrides")
        params["limits"] = deepcopy(original["limits"])
        params["cases"] = list(baseline["results"])
    try:
        candidate = execute_operation(upgrade, params)
        comparison = candidate["query"] if upgrade == "physics_ml_surrogate" else candidate["comparison"]
        result.update(candidate=candidate, comparison=comparison, upgrade_executed=True)
        # Interrogate every research candidate, including each section alternative.
        # Bind the exact computed output and inputs; evidence for a different
        # design or route cannot authorize this candidate.
        assessments = {} if external_assessments is None else external_assessments
        require(isinstance(assessments, dict), "Assessments keyed by candidate binding SHA-256")
        model = original.get("model")
        choices = candidate["candidates"] if upgrade == "risk_section_optimizer" else [candidate]
        require(
            country_checks is None
            or isinstance(country_checks, dict)
            and all(isinstance(v, list) for v in country_checks.values()),
            "Country checks must be a jurisdiction-to-list mapping",
        )
        require(
            len(choices) * sum(len(v) for v in (country_checks or {}).values()) <= 240,
            "Country review work budget",
        )
        reports = []
        candidate_models = {}
        for item in choices:
            proposed = None if model is None else build_candidate_model(model, upgrade, params, item.get("assignment"))
            binding = {
                "policy": POLICY,
                "baseline_input_sha256": digest,
                "upgrade": upgrade,
                "parameters_sha256": index_hash(params),
                "candidate_result_sha256": index_hash(item),
                "candidate_model_sha256": None if proposed is None else index_hash(proposed),
            }
            key = index_hash(binding)
            report = candidate_compliance(binding, proposed, country_checks, assessments.get(key), model)
            if upgrade == "risk_section_optimizer" and item["feasible_in_scope"] is not True:
                report["eligible_for_engineering_review"] = False
                report["project_screening_blocked"] = True
            reports.append({"assignment": item.get("assignment"), "binding": binding, **report})
            candidate_models[key] = proposed
        result["compliance"] = reports
        eligible = [r for r in reports if r["eligible_for_engineering_review"]]
        result["eligible_candidate_bindings"] = [r["binding_sha256"] for r in eligible]
        result["candidate_adopted"] = False
        result["adoption_allowed"] = False
        result["decision"] = (
            "baseline_retained_pending_independent_engineer_review"
            if eligible
            else (
                "upgrade_blocked_country_code_violation"
                if any(r["violated"] for r in reports)
                else "upgrade_blocked_country_code_coverage"
            )
        )
        result["candidate_is_diagnostic_only"] = True
        if customer_approve:
            if approved_candidate_binding in result["eligible_candidate_bindings"]:
                result.update(
                    adoption_allowed=True,
                    decision="customer_approved_reviewed_candidate",
                    approved_candidate_binding=approved_candidate_binding,
                    candidate_is_diagnostic_only=False,
                )
                # Explicitly approved candidate may be exported/applied manually.
                # No project mutation, and baseline remains present.
                if candidate_models[approved_candidate_binding] is not None:
                    result["approved_model"] = candidate_models[approved_candidate_binding]
            else:
                result["approval_rejected"] = "Selected candidate is not fully verified or binding is missing"
    except (ValueError, ArithmeticError, KeyError, TypeError) as e:
        result.update(candidate_error=str(e), decision="candidate_failed_baseline_retained", adoption_allowed=False)
    return result


def operation_upgrade_catalogue() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.structures.industry import OPS

    return {
        "operations": [
            {
                "operation": k,
                "title": v[3],
                "implementation": v[0].__module__,
                "upgrades": ROUTES.get(k, []),
                "default": "baseline",
                "status": "opt_in_route_available" if k in ROUTES else "baseline_only",
            }
            for k, v in OPS.items()
        ],
        "upgrade_routes": ROUTES,
        "automatic_replacement": False,
        "mandatory_country_gate": POLICY,
        "country_count": 26,
    }
