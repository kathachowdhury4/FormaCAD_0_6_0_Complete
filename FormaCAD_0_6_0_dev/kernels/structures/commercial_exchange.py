"""Hash-bound external commercial static benchmark handoff and comparison.

Only the documented text subset exported by the existing original adapter
is used. External result authenticity cannot be established by SHA-256 alone.
"""

from __future__ import annotations

from typing import Any
import hashlib

from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.engine import plain
from kernels.structures.examples import cantilever, portal, simple_beam, rectangle
from kernels.structures.schema import index_hash, num, obj, require, string, integer
from kernels.structures.staad_text import staad_text_export

_QUANTITIES = {
    "displacement": ("m", "m", "m", "rad", "rad", "rad"),
    "reaction": ("N", "N", "N", "Nm", "Nm", "Nm"),
}


def commercial_handoff(model: dict[str, Any]) -> dict[str, Any]:
    """Export static deck and full global response request; no synthetic output substitution."""
    m = extended_model(model)
    deck = staad_text_export(m)
    case_ids = {
        **deck["case_ids"],
        **{c["id"]: i for i, c in enumerate(m["combinations"], len(m["cases"]) + 1)},
    }
    support_ids = {n["id"] for n in m["nodes"] if any(n["fix"]) or any(n["spring"])}
    rows = []
    for case, number in case_ids.items():
        for node, nid in deck["node_ids"].items():
            for kind, units in _QUANTITIES.items():
                if kind == "reaction" and node not in support_ids:
                    continue
                for component, unit in enumerate(units):
                    rows.append(
                        {
                            "case_number": number,
                            "node_number": nid,
                            "quantity": kind,
                            "component": component,
                            "unit": unit,
                        }
                    )
    require(len(rows) <= 20000, "External response request exceeds budget")
    body = {
        "schema": "forma-commercial-static-v1",
        "model_sha256": index_hash(m),
        "deck_sha256": hashlib.sha256(deck["std_text"].encode("utf-8")).hexdigest(),
        "deck": deck["std_text"],
        "node_ids": deck["node_ids"],
        "case_ids": case_ids,
        "member_ids": deck["member_ids"],
        "requested_outputs": rows,
        "scope": deck["scope"],
    }
    return {**body, "manifest_sha256": index_hash(body), "external_solver_executed": False}


def commercial_suite() -> dict[str, Any]:
    """Three independently runnable static specimens, with complete result requests."""
    cases = {}
    for name, fn in (("cantilever", cantilever), ("simply_supported", simple_beam), ("portal", portal)):
        m = fn()
        m["sections"] = [rectangle(s["id"], 0.2, 0.2) for s in m["sections"]]
        cases[name] = {"model": m, "handoff": commercial_handoff(m)}
    return {
        "specimens": cases,
        "external_solver_executed": False,
        "independence_verified": False,
        "scope": "Static prismatic symmetric frames only; external engineer must execute the furnished decks.",
    }


def compare_commercial_static(
    model: dict[str, Any],
    reference: dict[str, Any],
    relative_tolerance: float = 0.001,
    displacement_atol_m_rad: float = 1e-7,
    reaction_atol_N_Nm: float = 0.1,
) -> dict[str, Any]:
    """Demand every requested output, matching deck/manifest, signed SI and exact numeric IDs."""
    manifest = commercial_handoff(model)
    obj(
        reference,
        ("provider", "solver_version", "run_id", "manifest_sha256", "deck_sha256", "outputs"),
        ("provider", "solver_version", "run_id", "manifest_sha256", "deck_sha256", "outputs"),
        "commercial result",
    )
    for key in ("provider", "solver_version", "run_id"):
        string(reference[key], key, 300)
    require(
        reference["manifest_sha256"] == manifest["manifest_sha256"]
        and reference["deck_sha256"] == manifest["deck_sha256"],
        "Manifest/deck digest mismatch",
    )
    rt = num(relative_tolerance, "relative tolerance", 0, 1)
    atd = num(displacement_atol_m_rad, "displacement absolute tolerance", 0, 1)
    atr = num(reaction_atol_N_Nm, "reaction absolute tolerance", 0, 1e12)

    def key(row: dict[str, Any]) -> tuple[int, int, str, int, str]:
        return (row["case_number"], row["node_number"], row["quantity"], row["component"], row["unit"])

    expected_keys = {key(r) for r in manifest["requested_outputs"]}
    outputs = reference["outputs"]
    require(
        isinstance(outputs, list) and len(outputs) == len(expected_keys),
        "Incomplete or excessive reference output count",
    )
    received = {}
    for row in outputs:
        obj(
            row,
            ("case_number", "node_number", "quantity", "component", "unit", "value_si"),
            ("case_number", "node_number", "quantity", "component", "unit", "value_si"),
            "output row",
        )
        integer(row["case_number"], "case number", 1, 100000)
        integer(row["node_number"], "node number", 1, 100000)
        integer(row["component"], "component", 0, 5)
        require(isinstance(row["quantity"], str) and isinstance(row["unit"], str), "Invalid quantity or unit")
        k = key(row)
        require(
            k in expected_keys and k not in received,
            "Unknown/duplicate reference coordinate, or wrong SI unit",
        )
        received[k] = num(row["value_si"], "external signed SI value", -1e15, 1e15)
    require(set(received) == expected_keys, "Reference coordinates incomplete")
    solution = solve_advanced(model)
    cases = {v: k for k, v in manifest["case_ids"].items()}
    nodes = {v: k for k, v in manifest["node_ids"].items()}
    indexed_rows = {cid: {r["id"]: r for r in v["nodal"]} for cid, v in solution["results"].items()}
    comparisons = []
    for row in manifest["requested_outputs"]:
        cn, nn, kind, component, unit = key(row)
        source = indexed_rows[cases[cn]][nodes[nn]]
        actual = source["displacement" if kind == "displacement" else "total_reaction"][component]
        ref = received[key(row)]
        error = abs(actual - ref)
        limit = (atd if kind == "displacement" else atr) + rt * abs(ref)
        comparisons.append(
            {
                **row,
                "actual_si": actual,
                "reference_si": ref,
                "absolute_error": error,
                "allowed_error": limit,
                "within_tolerance": error <= limit,
            }
        )
    return plain(
        {
            "model_sha256": manifest["model_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "deck_sha256": manifest["deck_sha256"],
            "reference_sha256": index_hash(reference),
            "provider": reference["provider"],
            "solver_version": reference["solver_version"],
            "run_id": reference["run_id"],
            "compared_components": len(comparisons),
            "all_within_tolerance": all(r["within_tolerance"] for r in comparisons),
            "mismatches": sum(not r["within_tolerance"] for r in comparisons),
            "rows": comparisons,
            "external_execution_authenticated": False,
            "industrial_qualification": False,
        }
    )


def analytical_reference_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    """Independent quarter-turn-free axial static fixture; never commercial output."""
    m = cantilever()
    m["sections"] = [rectangle("S1", 0.2, 0.2)]
    m["cases"] = [{"id": "AXIAL", "nodal": [{"node": "N2", "f": [10000, 0, 0, 0, 0, 0]}]}]
    m["combinations"] = []
    manifest = commercial_handoff(m)
    data = []
    for r in manifest["requested_outputs"]:
        value = 0.0
        if r["quantity"] == "displacement" and r["node_number"] == 2 and r["component"] == 0:
            value = 10000 * 4 / (m["materials"][0]["E"] * m["sections"][0]["A"])
        if r["quantity"] == "reaction" and r["node_number"] == 1 and r["component"] == 0:
            value = -10000.0
        data.append({**r, "value_si": value})
    return m, {
        "provider": "Synthetic closed-form axial fixture (not commercial)",
        "solver_version": "EA/L formula",
        "run_id": "LOCAL-AXIAL",
        "manifest_sha256": manifest["manifest_sha256"],
        "deck_sha256": manifest["deck_sha256"],
        "outputs": data,
    }
