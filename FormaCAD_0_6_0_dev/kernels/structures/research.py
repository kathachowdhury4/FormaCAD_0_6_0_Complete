"""Evidence-first numerical/model refinement and research screening.
Analytical fixtures demonstrate scoped equality/improvement, never field certification.
"""

import typing as _sl_typing

import copy
import math
import numpy as np
from kernels.structures.schema import validate, require, num, integer, rectangle, index_hash
from kernels.structures.engine import System, solve_model, plain
from kernels.structures.examples import model, material, node, beam, load, FIX


def _case_beam(
    L: "_sl_typing.Any",
    b: "_sl_typing.Any",
    h: "_sl_typing.Any",
    P: "int | float" = 10000,
    n: "int | float" = 1,
    loadtype: "str" = "tip",
    planar: "bool" = False,
) -> "_sl_typing.Any":
    sec = rectangle("S1", b, h)
    nodes = [
        node(
            f"N{i}",
            L * i / n,
            0,
            0,
            FIX if i == 0 else ([True, True, False, True, False, True] if planar else None),
        )
        for i in range(n + 1)
    ]
    memb = [beam(f"M{i}", f"N{i - 1}", f"N{i}") for i in range(1, n + 1)]
    cases = [dict(id="CASE", nodal=[load(f"N{n}", [0, 0, -P, 0, 0, 0])])] if loadtype == "tip" else [dict(id="CASE")]
    return model("Analytic benchmark", nodes, memb, cases, [sec])


def _simple(
    L: "_sl_typing.Any",
    b: "_sl_typing.Any",
    h: "_sl_typing.Any",
    w: "_sl_typing.Any",
    point: "_sl_typing.Any",
) -> "_sl_typing.Any":
    n = 2 if point else 1
    nodes = [
        node(
            f"N{i}",
            L * i / n,
            0,
            0,
            (
                [True, True, True, True, False, True]
                if i == 0
                else ([False, True, True, True, False, True] if i == n else [False, True, False, True, False, True])
            ),
        )
        for i in range(n + 1)
    ]
    members = [beam(f"M{i}", f"N{i - 1}", f"N{i}") for i in range(1, n + 1)]
    c = (
        dict(id="CASE", nodal=[load("N1", [0, 0, -w * L, 0, 0, 0])])
        if point
        else dict(id="CASE", uniform=[dict(member="M1", q=[0, 0, -w])])
    )
    return model("Simple beam", nodes, members, [c], [rectangle("S1", b, h)])


def _u(m: "_sl_typing.Any", theory: "str" = "euler") -> "_sl_typing.Any":
    return solve_model(m, theory=theory)["results"]["CASE"]["summary"]["max_translation_m"]


def _buckling(
    L: "_sl_typing.Any", b: "_sl_typing.Any", h: "_sl_typing.Any", n: "_sl_typing.Any", P: "_sl_typing.Any"
) -> "_sl_typing.Any":
    m = _case_beam(L, b, h, P, n, loadtype="none", planar=True)
    # For buckling under axial load, retain axial DOFs; fixed base.
    for nd in m["nodes"][1:]:
        nd["fix"] = [False, True, False, True, False, True]
    m["cases"] = [dict(id="CASE", nodal=[load(f"N{n}", [-P, 0, 0, 0, 0, 0])])]
    r = solve_model(m, buckling_case="CASE")
    require(r["buckling"]["factors"], "No positive buckling factor")
    return r["buckling"]["factors"][0]["factor"] * P


def _gate(
    id: "_sl_typing.Any",
    title: "_sl_typing.Any",
    base_name: "_sl_typing.Any",
    candidate_name: "_sl_typing.Any",
    reference_name: "_sl_typing.Any",
    units: "_sl_typing.Any",
    rows: "_sl_typing.Any",
) -> "_sl_typing.Any":
    for r in rows:
        r["baseline_relative_error"] = abs(r["baseline"] - r["reference"]) / abs(r["reference"])
        r["candidate_relative_error"] = abs(r["candidate"] - r["reference"]) / abs(r["reference"])
    b = np.array([x["baseline_relative_error"] for x in rows])
    c = np.array([x["candidate_relative_error"] for x in rows])
    wins = float(np.mean(c < b))
    gain = float(1 - c.mean() / b.mean()) if b.mean() > 1e-12 else None
    # Handbook-style gates (80% strict improvement and >=5% mean relative-error gain),
    # bounded analytical context. No engineering deployment promotion.
    accepted = bool(gain is not None and gain >= 0.05 and wins >= 0.8 and np.all(np.isfinite(c)))
    return plain(
        dict(
            id=id,
            title=title,
            baseline_model=base_name,
            candidate_model=candidate_name,
            reference_model=reference_name,
            units=units,
            cases=rows,
            baseline_mean_relative_error=b.mean(),
            candidate_mean_relative_error=c.mean(),
            strict_win_fraction=wins,
            relative_error_reduction=gain,
            analytical_gate_passed=accepted,
            decision="candidate passes analytical fixture gate" if accepted else "retain baseline",
            deployment_promoted=False,
            scope="Synthetic analytical reference only; no independent experimental/field qualification",
        )
    )


def upgrade_studies() -> "list[_sl_typing.Any]":
    E = material()["E"]
    G = material()["G"]
    rho = material()["rho"]
    k = 5 / 6
    P = 10000
    shear = []
    udl = []
    modal = []
    buck = []
    for i in range(1, 9):
        L = 0.4 + 0.15 * i
        b = 0.12 + 0.005 * i
        h = 0.18 + 0.01 * i
        A = b * h
        I = b * h**3 / 12
        m = _case_beam(L, b, h, P)
        shear.append(
            dict(
                case=f"SH-{i:02d}",
                parameters=dict(L_m=L, b_m=b, h_m=h, P_N=P),
                baseline=_u(m),
                candidate=_u(m, "timoshenko"),
                reference=P * L**3 / (3 * E * I) + P * L / (k * G * A),
            )
        )
        l = 2.0 + 0.35 * i
        w = 3000 + 800 * i
        udl.append(
            dict(
                case=f"UD-{i:02d}",
                parameters=dict(L_m=l, b_m=b, h_m=h, w_N_m=w),
                baseline=_u(_simple(l, b, h, w, True)),
                candidate=_u(_simple(l, b, h, w, False)),
                reference=5 * w * l**4 / (384 * E * I),
            )
        )
        m = _case_beam(l, b, h, n=2, loadtype="none", planar=True)
        system = System(m)
        ref = 1.875104068711961**2 / (2 * math.pi * l * l) * math.sqrt(E * I / (rho * A))
        modal.append(
            dict(
                case=f"MO-{i:02d}",
                parameters=dict(L_m=l, b_m=b, h_m=h, elements=2),
                baseline=system.modal(1, "lumped")["modes"][0]["frequency_hz"],
                candidate=system.modal(1, "consistent")["modes"][0]["frequency_hz"],
                reference=ref,
            )
        )
        buck.append(
            dict(
                case=f"BU-{i:02d}",
                parameters=dict(L_m=l, b_m=b, h_m=h, reference_load_N=P),
                baseline=_buckling(l, b, h, 1, P),
                candidate=_buckling(l, b, h, 8, P),
                reference=math.pi**2 * E * I / (4 * l * l),
            )
        )
    return [
        _gate(
            "UPG-STR-001",
            "Shear flexibility correction",
            "Euler-Bernoulli",
            "Timoshenko, k=5/6",
            "Analytic shear-flexible end-loaded cantilever",
            "m",
            shear,
        ),
        _gate(
            "UPG-STR-002",
            "Distributed loading fidelity",
            "Total load lumped at centre",
            "Consistent uniform member load",
            "Analytic simply supported UDL deflection",
            "m",
            udl,
        ),
        _gate(
            "UPG-STR-003",
            "Modal mass representation",
            "CFDE lumped translational mass",
            "Consistent Euler-Bernoulli mass",
            "Cantilever fundamental-frequency continuum formula",
            "Hz",
            modal,
        ),
        _gate(
            "UPG-STR-004",
            "Buckling mesh refinement",
            "Single frame element",
            "Eight frame elements",
            "Euler cantilever elastic bifurcation reference",
            "N",
            buck,
        ),
    ]


def uncertainty(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    cv: "float | int" = 0.10,
    samples: "int" = 500,
    seed: "int" = 42,
    limit_m: "float | int" = 0.01,
) -> "_sl_typing.Any":
    """A single positive common load multiplier; not structural failure probability."""
    from kernels.quantitative import execute

    require(isinstance(case, str), "case ID required")
    cv = num(cv, "coefficient of variation", 0, 1, True)
    samples = integer(samples, "samples", 20, 5000)
    seed = integer(seed, "seed", 0, 2147483647)
    limit = num(limit_m, "research translation threshold", 0, 100, True)
    r = solve_model(model)
    require(case in r["results"], "Unknown case")
    u = r["results"][case]["summary"]["max_translation_m"]
    sigma = math.sqrt(math.log1p(cv * cv))
    scale = math.exp(-sigma * sigma / 2)
    q = execute(
        "STAT-002-01",
        {
            "parameters": {"s": sigma, "scale": scale},
            "quantiles": [0.05, 0.5, 0.95, 0.99],
            "samples": samples,
            "seed": seed,
        },
    )
    require(q["verified"], "Distribution identity check failed")
    v = u * np.asarray(q["value"]["sample"])
    return plain(
        dict(
            case=case,
            family=q["model_id"],
            parameter_sha256=q["parameter_sha256"],
            model_sha256=r["model_sha256"],
            cv=cv,
            samples=samples,
            seed=seed,
            mean_translation_m=v.mean(),
            quantiles_m={
                str(k): float(x)
                for k, x in zip([0.05, 0.5, 0.95, 0.99], np.quantile(v, [0.05, 0.5, 0.95, 0.99]), strict=False)
            },
            threshold_m=limit,
            exceedance_fraction=float(np.mean(v > limit)),
            sample_translation_m=v,
            scope="Only a common load multiplier at fixed stiffness and support state; not structural reliability or probability of collapse",
        )
    )


def screen_sections(
    model: "_sl_typing.Any",
    section_id: "_sl_typing.Any",
    alternatives: "_sl_typing.Any",
    limit_m: "float | int",
    stress_limit_pa: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Exhaustively enumerate all supplied replacement sections. No code sizing."""
    m = validate(model)
    require(isinstance(section_id, str) and section_id in {x["id"] for x in m["sections"]}, "Unknown section")
    require(
        isinstance(alternatives, list) and 1 <= len(alternatives) <= 15,
        "Provide 1–15 [width_m, depth_m] options",
    )
    require(any(b["section"] == section_id for b in m["members"]), "Section not used")
    lim = num(limit_m, "translation threshold", 0, 100, True)
    sl = num(stress_limit_pa, "normal-stress threshold", 0, 1e12, True)
    base_idx = next(i for i, s in enumerate(m["sections"]) if s["id"] == section_id)
    options = [("original", m["sections"][base_idx])]
    for i, alt in enumerate(alternatives, 1):
        require(isinstance(alt, list) and len(alt) == 2, "Alternative must have width and depth")
        options.append((f"option-{i}", rectangle(section_id, *alt)))
    rows = []
    for name, section in options:
        candidate = copy.deepcopy(m)
        candidate["sections"][base_idx] = section
        try:
            r = solve_model(candidate)
            stress = [v["summary"]["max_normal_stress_pa"] for v in r["results"].values()]
            u = max(v["summary"]["max_translation_m"] for v in r["results"].values())
            known = all(x is not None for x in stress)
            s = max(stress) if known else None
            rows.append(
                dict(
                    option=name,
                    section=section,
                    member_mass_kg=r["member_mass_kg"],
                    governing_translation_m=u,
                    governing_normal_stress_pa=s,
                    feasible=known and u <= lim and s <= sl,
                    model_sha256=r["model_sha256"],
                )
            )
        except ValueError as e:
            rows.append(dict(option=name, section=section, feasible=False, error=str(e)))
    feasible = [x for x in rows if x["feasible"]]
    best = min(feasible, key=lambda x: x["member_mass_kg"]) if feasible else None
    or_check = {"status": "not applicable: no feasible option"}
    if feasible:
        try:
            # Independent optimization of pre-screened options: simplex over
            # nonnegative option weights summing at most one, positive scores.
            # A maximum occurs at a least-mass vertex (ties may be fractional).
            from kernels.quantitative import execute

            masses = np.array([v["member_mass_kg"] for v in feasible])
            scale = max(float(masses.max()), 1.0)
            scores = 2 - masses / scale
            lp = execute("OR-001-01", {"profit": scores.tolist(), "A": [[1.0] * len(scores)], "b": [1.0]})
            weights = np.array(lp["value"]["solution"])
            agree = bool(
                lp["verified"]
                and abs(weights.sum() - 1) < 1e-7
                and abs(weights @ masses - best["member_mass_kg"]) <= 1e-7 * scale
            )
            or_check = {
                "status": "executed",
                "family": "OR-001-01",
                "agrees_with_enumeration": agree,
                "weights": weights.tolist(),
                "options": [x["option"] for x in feasible],
                "scope": "Optimization over pre-screened discrete alternatives; not independent engineering qualification",
            }
        # optional OR comparison failure cannot replace the deterministic screen.
        except Exception as e:  # noqa: BLE001 -- documented boundary above.
            or_check = {"status": "blocked: " + str(e)[:200]}
    return dict(
        model_sha256=index_hash(m),
        section=section_id,
        limits={"translation_m": lim, "normal_stress_pa": sl},
        options=rows,
        least_mass_feasible=best["option"] if best else None,
        or_crosscheck=or_check,
        automatically_applied=False,
        scope="Elastic normal-stress and translation screening only; no shear/torsional strength, stability, fatigue, connection or code checks",
    )


# General-purpose source reuse, separated from the structural solver. Default
# fixtures only, short bounded allowlist prevents arbitrary scripts or workload.
LAB_FAMILIES = {
    "MATH-001",
    "MATH-002",
    "MATH-003",
    "MATH-004",
    "MATH-005",
    "MATH-006",
    "MATH-007",
    "MATH-008",
    "MATH-012",
    "MATH-027",
    "STAT-001",
    "STAT-002",
    "STAT-027",
    "STAT-028",
    "OR-001",
    "OR-004",
    "OR-005",
    "OR-010",
}


def quantitative_catalogue() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.quantitative import FAMILIES, MODELS
    from collections import Counter

    return dict(
        family_count=len(FAMILIES),
        model_configurations=len(MODELS),
        domain_counts=dict(Counter(f.domain for f in FAMILIES.values())),
        families=[
            dict(
                id=f.key,
                title=f.title,
                domain=f.domain,
                category=f.category,
                equation=f.equation,
                refinement=f.upgrade is not None,
                executable_fixture=f.key in LAB_FAMILIES,
            )
            for f in sorted(FAMILIES.values(), key=lambda f: f.key)
        ],
        scope="Source quantitative catalogue; 18 families exposed for bounded default-fixture execution, not structural qualification",
    )


def quantitative_fixture(family: "_sl_typing.Any", variant: "int" = 1) -> "_sl_typing.Any":
    from kernels.quantitative import execute

    require(isinstance(family, str) and family in LAB_FAMILIES, "Family not enabled for fixture execution")
    integer(variant, "fixture variant", 1, 10)
    result = execute(f"{family}-{variant:02d}")
    return plain(result)
