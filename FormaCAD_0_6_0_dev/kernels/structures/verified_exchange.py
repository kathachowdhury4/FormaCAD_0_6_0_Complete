"""Traceable original neutral interchange, numerical differential acceptance.
No external party endorsement is inferred from matching results."""

import typing as _sl_typing

from kernels.structures.schema import require, index_hash, num, string, obj
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.interchange_full import export_project_csv, import_project_csv
from kernels.structures.engine import plain


def exchange_bundle(model: "_sl_typing.Any", source: "str") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    source = string(source, "source provenance", 300)
    data = export_project_csv(m)["csv"]
    bundle = {
        "schema": "forma-exchange-1",
        "source": source,
        "units": "SI",
        "records_csv": data,
        "model_sha256": index_hash(m),
        "records_sha256": index_hash(data),
    }
    return {
        "bundle": bundle,
        "bundle_sha256": index_hash(bundle),
        "counts": {k: len(m[k]) for k in ("nodes", "members", "sections", "materials", "cases", "combinations")},
        "scope": "Original neutral analytical CSV exchange envelope; not a native commercial/BIM format.",
    }


def import_exchange_bundle(
    bundle: "dict[str, _sl_typing.Any]", bundle_sha256: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    obj(
        bundle,
        ("schema", "source", "units", "records_csv", "model_sha256", "records_sha256"),
        ("schema", "source", "units", "records_csv", "model_sha256", "records_sha256"),
        "exchange bundle",
    )
    require(bundle["schema"] == "forma-exchange-1" and bundle["units"] == "SI", "Unsupported bundle")
    string(bundle["source"], "source provenance", 300)
    require(index_hash(bundle) == bundle_sha256, "Bundle digest mismatch")
    require(index_hash(bundle["records_csv"]) == bundle["records_sha256"], "Record digest mismatch")
    r = import_project_csv(bundle["records_csv"])
    require(r["model_sha256"] == bundle["model_sha256"], "Model digest mismatch")
    return {**r, "source": bundle["source"], "bundle_sha256": bundle_sha256}


def reference_comparison(
    model: "_sl_typing.Any",
    references: "_sl_typing.Any",
    source: "str",
    relative_tolerance: "float | int" = 1e-5,
    absolute_tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    source = string(source, "reference provenance", 300)
    rt = num(relative_tolerance, "relative tolerance", 0, 1)
    at = num(absolute_tolerance, "absolute tolerance", 0, 1e12)
    require(isinstance(references, list) and 1 <= len(references) <= 10000, "Reference count bound")
    result = solve_advanced(model)
    rows = []
    seen = set()
    # Explicit SI output path grammar. No executable expressions or arbitrary access.
    for q in references:
        obj(
            q,
            ("case", "kind", "id", "component", "expected"),
            ("case", "kind", "id", "component", "expected"),
            "reference row",
        )
        c = q["case"]
        kind = q["kind"]
        id = q["id"]
        i = q["component"]
        require(
            c in result["results"] and kind in ("displacement", "reaction", "local_end_action"),
            "Unknown reference output",
        )
        require(
            type(i) is int and 0 <= i < (12 if kind == "local_end_action" else 6),
            "Unknown reference component",
        )
        key = (c, kind, id, i)
        require(key not in seen, "Duplicate reference row")
        seen.add(key)
        case = result["results"][c]
        if kind == "local_end_action":
            rows0 = case["members"]
            field = "local_end_actions"
        else:
            rows0 = case["nodal"]
            field = "displacement" if kind == "displacement" else "total_reaction"
        row = next((v for v in rows0 if v["id"] == id), None)
        require(row is not None, "Unknown reference entity")
        expected = num(q["expected"], "expected SI", -1e15, 1e15)
        actual = row[field][i]
        delta = abs(actual - expected)
        allow = at + rt * abs(expected)
        rows.append(
            {
                **q,
                "actual": actual,
                "absolute_error": delta,
                "allowed_error": allow,
                "within_tolerance": delta <= allow,
            }
        )
    return plain(
        {
            "model_sha256": result["model_sha256"],
            "reference_sha256": index_hash(references),
            "source": source,
            "rows": rows,
            "all_within_tolerance": all(r["within_tolerance"] for r in rows),
            "scope": "Differential numerical comparison against user-supplied references. The software does not authenticate their independent provenance or certify engineering adequacy.",
        }
    )
