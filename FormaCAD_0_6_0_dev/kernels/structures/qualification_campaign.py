"""Repeatable differential qualification ledger, not an independent approval."""

import typing as _sl_typing

from kernels.structures.schema import require, obj, index_hash, string, num
from kernels.structures.verified_exchange import reference_comparison
from kernels.structures import __version__


def qualification_campaign(
    suite: "_sl_typing.Any",
    reference_provider: "str",
    relative_tolerance: "float | int" = 1e-5,
    absolute_tolerance: "float | int" = 1e-8,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    provider = string(reference_provider, "reference provenance", 300)
    rt = num(relative_tolerance, "relative tolerance", 0, 1)
    at = num(absolute_tolerance, "absolute tolerance", 0, 1e12)
    require(isinstance(suite, list) and 1 <= len(suite) <= 20, "Suite must have 1–20 specimens")
    ids = set()
    rows = []
    coverage = set()
    count = 0
    for specimen in suite:
        obj(
            specimen,
            ("id", "category", "model", "references", "source"),
            ("id", "category", "model", "references", "source"),
            "specimen",
        )
        sid = string(specimen["id"], "specimen", 100)
        require(sid not in ids, "Duplicate specimen ID")
        ids.add(sid)
        cat = specimen["category"]
        require(
            cat
            in (
                "statics",
                "spring",
                "release",
                "distributed_load",
                "point_load",
                "combination",
                "truss",
                "settlement",
            ),
            "Unknown verification category",
        )
        refs = specimen["references"]
        require(isinstance(refs, list) and refs, "Nonempty references required")
        count += len(refs)
        require(count <= 20000, "Campaign reference budget")
        src = string(specimen["source"], "specimen source", 300)
        try:
            r = reference_comparison(specimen["model"], refs, src, rt, at)
            ok = r["all_within_tolerance"]
            if ok:
                coverage.add(cat)
            rows.append({"id": sid, "category": cat, "status": "within_tolerance" if ok else "mismatch", "result": r})
        except (ValueError, KeyError, TypeError) as e:
            rows.append({"id": sid, "category": cat, "status": "execution_failed", "error": str(e)})
    required = {
        "statics",
        "spring",
        "release",
        "distributed_load",
        "point_load",
        "combination",
        "truss",
        "settlement",
    }
    manifest = {
        "version": __version__,
        "reference_provider": provider,
        "suite_sha256": index_hash(suite),
        "relative_tolerance": rt,
        "absolute_tolerance": at,
        "rows": rows,
        "categories_with_passes": sorted(coverage),
        "categories_without_passes": sorted(required - coverage),
        "all_specimens_within_tolerance": all(v["status"] == "within_tolerance" for v in rows),
        "external_independence_verified": False,
        "industrial_qualification": False,
    }
    return {
        **manifest,
        "manifest_sha256": index_hash(manifest),
        "scope": "User/reference-provider supplied numeric fixtures; provenance is recorded but not authenticated. Coverage labels are declarative, not evidence of comprehensive qualification. No independent certification.",
    }


def analytical_qualification_suite(
    relative_tolerance: "int | float" = 1e-6, absolute_tolerance: "int | float" = 1e-8
) -> "_sl_typing.Any":
    """Closed-form specimen campaign: eight categories, separately derived targets.
    Internal reproducibility check only, not external validation."""
    from copy import deepcopy
    from kernels.structures.examples import cantilever, rectangle

    base = cantilever()
    base["sections"] = [rectangle("S1", 0.2, 0.2)]
    base["cases"] = [{"id": "LOAD", "nodal": [{"node": "N2", "f": [0, 0, -10000, 0, 0, 0]}]}]
    base["combinations"] = []
    L = 4.0
    F = 10000.0
    E = base["materials"][0]["E"]
    A = base["sections"][0]["A"]
    I = base["sections"][0]["Iy"]
    EI = E * I
    EA = E * A
    suite = []

    def ref(
        kind: "_sl_typing.Any",
        id: "_sl_typing.Any",
        c: "_sl_typing.Any",
        expected: "_sl_typing.Any",
        case: "str" = "LOAD",
    ) -> "dict[_sl_typing.Any, _sl_typing.Any]":
        return {"case": case, "kind": kind, "id": id, "component": c, "expected": expected}

    def add(
        id: "_sl_typing.Any",
        category: "_sl_typing.Any",
        m: "_sl_typing.Any",
        refs: "_sl_typing.Any",
        source: "_sl_typing.Any",
    ) -> "None":
        suite.append({"id": id, "category": category, "model": m, "references": refs, "source": source})

    add(
        "CANTILEVER",
        "statics",
        deepcopy(base),
        [ref("displacement", "N2", 2, -F * L**3 / (3 * EI)), ref("reaction", "N1", 2, F)],
        "Euler–Bernoulli cantilever tip load and force equilibrium",
    )
    m = deepcopy(base)
    m["nodes"][1]["spring"] = [0, 0, 2e5, 0, 0, 0]
    d = -F / (3 * EI / L**3 + 2e5)
    add(
        "SPRING",
        "spring",
        m,
        [
            ref("displacement", "N2", 2, d),
            ref("reaction", "N2", 2, -2e5 * d),
            ref("reaction", "N1", 2, F + 2e5 * d),
        ],
        "Parallel linear tip spring and cantilever stiffness",
    )
    m = deepcopy(base)
    m["members"][0]["release"] = [10, 11]
    add(
        "RELEASE",
        "release",
        m,
        [
            ref("displacement", "N2", 2, -F * L**3 / (3 * EI)),
            ref("local_end_action", "M1", 10, 0),
            ref("local_end_action", "M1", 11, 0),
        ],
        "Moment-free cantilever member end",
    )
    m = deepcopy(base)
    q = 1200.0
    m["cases"] = [{"id": "LOAD", "uniform": [{"member": "M1", "q": [0, 0, -q], "system": "global"}]}]
    add(
        "UDL",
        "distributed_load",
        m,
        [ref("displacement", "N2", 2, -q * L**4 / (8 * EI)), ref("reaction", "N1", 2, q * L)],
        "Euler–Bernoulli uniform load tip deflection and force equilibrium",
    )
    m = deepcopy(base)
    a = L * 0.4
    m["cases"] = [{"id": "LOAD", "point": [{"member": "M1", "t": 0.4, "system": "global", "f": [0, 0, -F, 0, 0, 0]}]}]
    add(
        "POINT",
        "point_load",
        m,
        [ref("displacement", "N2", 2, -F * a * a * (3 * L - a) / (6 * EI)), ref("reaction", "N1", 2, F)],
        "Castigliano / virtual work cantilever interior concentrated force",
    )
    m = deepcopy(base)
    m["cases"].append({"id": "HALF", "nodal": [{"node": "N2", "f": [0, 0, -F / 2, 0, 0, 0]}]})
    m["combinations"] = [{"id": "COMB", "factors": {"LOAD": 2, "HALF": -1}}]
    add(
        "COMBINATION",
        "combination",
        m,
        [
            ref("displacement", "N2", 2, -1.5 * F * L**3 / (3 * EI), "COMB"),
            ref("reaction", "N1", 2, 1.5 * F, "COMB"),
        ],
        "Elastic superposition with signed factors",
    )
    m = deepcopy(base)
    m["members"][0]["kind"] = "truss"
    m["nodes"][1]["fix"] = [False, True, True, False, False, False]
    m["cases"] = [{"id": "LOAD", "nodal": [{"node": "N2", "f": [F, 0, 0, 0, 0, 0]}]}]
    add(
        "BAR",
        "truss",
        m,
        [ref("displacement", "N2", 0, F * L / EA), ref("reaction", "N1", 0, -F)],
        "Axial Hooke-law displacement and force balance",
    )
    m = deepcopy(base)
    delta = 0.001
    m["nodes"][1]["fix"] = [True] * 6
    m["cases"] = [{"id": "LOAD", "settlement": [{"node": "N2", "u": [delta, 0, 0, 0, 0, 0]}]}]
    add(
        "SETTLEMENT",
        "settlement",
        m,
        [
            ref("displacement", "N2", 0, delta),
            ref("reaction", "N1", 0, -EA * delta / L),
            ref("reaction", "N2", 0, EA * delta / L),
        ],
        "Prescribed axial motion of restrained uniform bar",
    )
    return qualification_campaign(
        suite,
        "Internal independent closed-form formulae; no independent organisation",
        relative_tolerance,
        absolute_tolerance,
    )
