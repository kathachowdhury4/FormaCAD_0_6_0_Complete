"""Transfer catalogue derived from the principle table, not blanket applicability."""

import typing as _sl_typing

import json
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.optimize import brentq
from scipy.signal import find_peaks
from kernels.structures.schema import require
from kernels.structures.engine import System, plain
from kernels.structures.advanced_frame import editor_model, has_extensions
from kernels.structures.second_order import get_case

PHYSICS = {
    "PH03": ["continuum", "isoparametric", "diffusion"],
    "PH11": ["thermal_section_response"],
    "PH13": ["phase_change"],
    "PH14": ["thermal_section_response"],
    "PH21": ["j2_material", "j2_continuum", "plastic_history", "fiber_history"],
    "PH22": ["prony", "kelvin_creep"],
    "PH23": ["paris_growth"],
    "PH24": ["fatigue_damage", "bridge_fatigue", "concrete_cycle"],
    "PH36": ["reaction_diffusion", "carbonation_depth"],
    "PH40": ["reaction_diffusion"],
    "PH43": ["nonlinear_history"],
    "PH44": ["rod3d"],
    "PH51": ["wetted_surface_load", "dam_added_mass"],
    "PH52": ["thermal_section_response", "wetted_surface_load"],
    "PH54": ["beam_soil", "pile_group_nonlinear"],
}
PHYSICS.update(
    {
        "PH12": ["physics_enclosure_radiation"],
        "PH13": PHYSICS["PH13"] + ["physics_stefan_phase_change"],
        "PH14": PHYSICS["PH14"] + ["physics_thermoelastic_bar"],
        "PH22": PHYSICS["PH22"] + ["physics_column_shortening", "physics_creep_damage"],
        "PH23": PHYSICS["PH23"] + ["physics_fracture_screen"],
        "PH42": ["physics_room_acoustic_modes"],
        "PH51": PHYSICS["PH51"] + ["physics_wind_panel_mapping"],
        "PH54": PHYSICS["PH54"]
        + ["physics_biot_consolidation", "physics_soil_structure_interaction", "physics_tunnel_lining"],
        "PH03": PHYSICS["PH03"] + ["physics_continuous_beam", "physics_large_deflection_cantilever"],
    }
)
PARTIAL = {"PH42", "PH11", "PH40", "PH43", "PH51", "PH52", "PH54"}
OUTSIDE = {
    "PH04",
    "PH05",
    "PH16",
    "PH17",
    "PH18",
    "PH19",
    "PH26",
    "PH27",
    "PH28",
    "PH29",
    "PH30",
    "PH31",
    "PH32",
    "PH33",
    "PH34",
    "PH35",
    "PH37",
    "PH47",
    "PH48",
    "PH55",
}
MATH = ["group", "ring", "field", "graph", "topology", "Q_tunnel", "OR_select"]
OR14 = [
    "lpp",
    "nlpp",
    "goal_programming",
    "integer_programming",
    "dynamic_programming",
    "markov",
    "monte_carlo",
    "game",
    "queue",
    "assignment",
    "inventory",
    "graph_theory",
    "network",
    "topology",
]


def principle_catalogue() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    d = json.loads((Path(__file__).parent / "data/science_principles.json").read_text())
    for p in d["principles"]:
        k = p["id"]
        p["existing_operation_evidence"] = PHYSICS.get(k, [])
        p["status"] = (
            "partial_related_kernel"
            if k in PARTIAL
            else (
                "related_existing_kernel"
                if k in PHYSICS
                else (
                    "outside_conventional_structural_scope"
                    if k in OUTSIDE
                    else "needs_domain_assessment_or_implementation"
                )
            )
        )
    return {
        **d,
        "mathematics": {
            "source": "upgrade_pipeline/maths7.py",
            "rules": MATH,
            "operation": "linear_math_probe",
        },
        "operations_research": {
            "source": "upgrade_bridge/or14.py",
            "methods": OR14,
            "operation": "decision_rank",
            "implementation": "CFD OR-14 with SciPy graph and network LP adaptations",
        },
        "warning": "Related kernel is not proof of complete physics coverage. Applicability is model-specific; no quantum or relativistic claim.",
    }


def decision_rank(
    benefits: "_sl_typing.Any",
    weights: "_sl_typing.Any",
    runtimes: "_sl_typing.Any",
    criteria: "_sl_typing.Any",
    budget: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    from kernels.structures.decision_methods.or14 import select

    x = np.asarray(benefits, float)
    w = np.asarray(weights, float)
    rt = np.asarray(runtimes, float)
    require(
        x.ndim == 2
        and 2 <= len(x) <= 30
        and 2 <= x.shape[1] <= 12
        and np.isfinite(x).all()
        and np.all((x >= 0) & (x <= 1)),
        "Normalized benefits matrix",
    )
    require(
        w.shape == (x.shape[1],)
        and np.isfinite(w).all()
        and np.all(w > 0)
        and rt.shape == (len(x),)
        and np.isfinite(rt).all()
        and np.all(rt > 0),
        "Positive weights and runtimes",
    )
    require(
        len(criteria) == x.shape[1]
        and len(set(criteria)) == len(criteria)
        and all(isinstance(v, str) and not v.startswith("o") for v in criteria),
        "Unique criteria IDs (not starting with o)",
    )
    require(budget is None or min(rt) <= budget <= 1e9, "Runtime budget")
    eligible = np.arange(len(x)) if budget is None else np.flatnonzero(rt <= budget)
    if len(eligible) == 1:
        return {
            "recommended_index": int(eligible[0]),
            "eligible": eligible.tolist(),
            "method": "only feasible alternative",
            "advisory_only": True,
        }
    r = select(x[eligible], w, rt[eligible], criteria, budget)
    return plain({"recommended_index": eligible[r["pick"]], "eligible": eligible, "ranking": r, "advisory_only": True})


def linear_math_probe(
    model: "_sl_typing.Any", cases: "_sl_typing.Any", node: "_sl_typing.Any", dof: "int | float" = 2
) -> "_sl_typing.Any":
    m = editor_model(model)
    require(not has_extensions(m), "Unextended linear model")
    sy = System(m)
    require(node in sy.ids and type(dof) is int and 0 <= dof < 6, "Node and DOF")
    require(1 <= len(cases) <= 6 and len(set(cases)) == len(cases), "Distinct cases")
    f = np.array([get_case(sy, c)[0][sy.free] for c in cases])
    j = 6 * sy.ids.index(node) + dof
    require(j in sy.free, "Free DOF required")
    ix = list(sy.free).index(j)

    def response(sc: "_sl_typing.Any") -> "float":
        return float(sy.D[ix] * linalg.solve(sy.Ks, sy.D * (np.asarray(sc) @ f), assume_a="pos")[ix])

    ones = np.ones(len(cases))
    base = response(ones)
    v = np.array([response(a) for a in np.eye(len(cases))])
    den = max(1e-20, np.max(abs(v)), abs(base))
    s = 1.37
    err = abs(response(s * ones) - s * base) / den
    add = abs(base - sum(v)) / den
    i = int(np.argmax(abs(v)))
    driver = ones.copy()

    def evaluate(t: "_sl_typing.Any") -> "_sl_typing.Any":
        a = driver.copy()
        a[i] = t
        return response(a)

    strength = abs(v[i]) / den
    target = evaluate(1.2)
    inverse = brentq(lambda t: evaluate(t) - target, 0.5, 1.5) if strength > 1e-8 else None
    sweep = np.array([evaluate(t) for t in np.linspace(0.5, 1.5, 81)])
    extrema = len(find_peaks(sweep, prominence=den * 1e-5)[0]) + len(find_peaks(-sweep, prominence=den * 1e-5)[0])
    return plain(
        {
            "baseline_qoi": base,
            "qoi_node": node,
            "qoi_dof": dof,
            "rules": {
                "group": {"status": "verified" if err < 1e-8 else "failed", "relative_error": err},
                "ring": {"status": "verified" if add < 1e-8 else "failed", "relative_error": add},
                "field": {
                    "status": ("verified" if inverse is not None and abs(inverse - 1.2) < 1e-6 else "not_present"),
                    "inverse_scale": inverse,
                },
                "graph": {
                    "status": "linear_dependency_measured",
                    "case_coefficients": dict(zip(cases, v, strict=False)),
                },
                "topology": {"status": "sweep_tested", "interior_extrema": extrema},
                "Q_tunnel": {"status": "not_present" if extrema < 2 else "requires_landscape_search"},
                "OR_select": {"status": "separate_explicit_ranking", "operation": "decision_rank"},
            },
            "scope": "Load multiplier probes of one linear FE response; inverse, superposition and scaling verified only in this scope.",
        }
    )
