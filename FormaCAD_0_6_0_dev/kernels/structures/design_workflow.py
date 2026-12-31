"""Explicit rule-pack application to solved frame end actions, with provenance."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, items, index_hash
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.rule_engine import execute_rules
from kernels.structures.engine import plain


def batch_member_rules(
    model: "_sl_typing.Any",
    pack: "_sl_typing.Any",
    parameters: "_sl_typing.Any",
    cases: "_sl_typing.Any" = None,
    members: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    m = extended_model(model)
    s = solve_advanced(m)["results"]
    mb = {b["id"]: b for b in m["members"]}
    secs = {r["id"]: r for r in m["sections"]}
    mats = {r["id"]: r for r in m["materials"]}
    cs = list(s) if cases is None else cases
    ids = list(mb) if members is None else members
    require(
        isinstance(cs, list) and 1 <= len(cs) <= 100 and len(set(cs)) == len(cs) and set(cs) <= set(s),
        "Unknown cases",
    )
    require(
        isinstance(ids, list) and 1 <= len(ids) <= 1000 and len(set(ids)) == len(ids) and set(ids) <= set(mb),
        "Unknown members",
    )
    require(len(cs) * len(ids) <= 2000, "Batch evaluation budget")
    require(
        isinstance(parameters, dict) and set(parameters) <= set(mb),
        "Member parameters use member identifiers",
    )
    required = [f["id"] for f in pack["inputs"]]
    out = []
    for c in cs:
        result = {r["id"]: r for r in s[c]["members"]}
        for id in ids:
            e = result[id]
            b = mb[id]
            sec = secs[b["section"]]
            mat = mats[b["material"]]
            base = {
                **{k: v for k, v in mat.items() if type(v) in (int, float)},
                **{k: v for k, v in sec.items() if type(v) in (int, float)},
                "L": e["length_m"],
            }
            if "cy" in sec:
                base.update({"Sy": sec["Iy"] / sec["cz"], "Sz": sec["Iz"] / sec["cy"]})
            args = parameters.get(id, {})
            require(
                isinstance(args, dict) and not set(args) & (set(base) | {"N", "Vy", "Vz", "T", "My", "Mz"}),
                "User parameters cannot override solved actions or section geometry",
            )
            for end in (0, 1):
                # Cut force sign: internal tension positive N at either end.
                v = np.array(e["local_end_actions"][6 * end : 6 * end + 6]) * (-1 if end == 0 else 1)
                env = {
                    **base,
                    **args,
                    **dict(zip(("N", "Vy", "Vz", "T", "My", "Mz"), v.tolist(), strict=False)),
                }
                require(set(required) <= set(env), "Missing pack inputs: " + str(sorted(set(required) - set(env))))
                ans = execute_rules(pack, {k: env[k] for k in required})
                checks = [r for r in ans["results"] if r["status"] in ("criterion_met", "criterion_not_met")]
                out.append(
                    {
                        "member": id,
                        "case": c,
                        "end": end,
                        "actions": v,
                        "applicable_checks": len(checks),
                        "all_criteria_met": bool(checks) and all(x["status"] == "criterion_met" for x in checks),
                        "results": ans["results"],
                    }
                )
    return plain(
        {
            "pack_sha256": index_hash(pack),
            "model_sha256": index_hash(m),
            "evaluations": out,
            "not_met": sum(not a["all_criteria_met"] for a in out),
            "scope": "Member-end-only checks of user supplied rule pack. No automatic code library or interior extrema qualification.",
        }
    )


def rule_revision_diff(before: "_sl_typing.Any", after: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(before, dict) and isinstance(after, dict), "Pack objects required")
    require(before.get("standard") == after.get("standard"), "Rule standard differs")
    a = {r["id"]: r for r in items(before["rules"], "before rules", 1000, 1)}
    b = {r["id"]: r for r in items(after["rules"], "after rules", 1000, 1)}
    require(len(a) == len(before["rules"]) and len(b) == len(after["rules"]), "Duplicate rule IDs")
    return {
        "before_sha256": index_hash(before),
        "after_sha256": index_hash(after),
        "added": sorted(set(b) - set(a)),
        "removed": sorted(set(a) - set(b)),
        "changed": [{"id": k, "before": a[k], "after": b[k]} for k in sorted(set(a) & set(b)) if a[k] != b[k]],
        "input_schema_changed": before.get("inputs") != after.get("inputs"),
        "scope": "Exact content revision comparison, not equivalence or code-standard review.",
    }
