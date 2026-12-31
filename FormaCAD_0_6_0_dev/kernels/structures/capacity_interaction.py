"""Exact simultaneous action screening against supplied resistance envelopes.
No embedded jurisdictional factors or automatic code compliance assertion."""

import typing as _sl_typing

import numpy as np
from numpy.polynomial import Polynomial as P
from kernels.structures.schema import require, num, obj, string, index_hash
from kernels.structures.advanced_frame import solve_advanced
from kernels.structures.action_recovery import recovery_context, recover_solved_actions
from kernels.structures.engine import plain

NAMES = ("tension", "compression", "shear_y", "shear_z", "torsion", "moment_y", "moment_z")


def _pack(row: "dict[str, _sl_typing.Any]") -> "tuple[_sl_typing.Any, ...]":
    obj(row, (*NAMES, "exponent"), NAMES, "resistance profile")
    p = row.get("exponent", 2)
    require(type(p) is int and p in (1, 2), "Interaction exponent must be 1 or 2")
    return {k: num(row[k], k, 1e-9, 1e15) for k in NAMES}, p


def _roots(poly: "_sl_typing.Any", a: "_sl_typing.Any", b: "_sl_typing.Any") -> "list[_sl_typing.Any]":
    return [float(r.real) for r in poly.roots() if abs(r.imag) < 1e-8 and a < r.real < b]


def _maximum(intervals: "_sl_typing.Any", cap: "_sl_typing.Any", p: "_sl_typing.Any") -> "_sl_typing.Any":
    best = None
    for interval in intervals:
        a, b = interval["interval_m"]
        # use normalized interval for root conditioning
        x = P([a, b - a])
        pol = [P(q)(x) for q in interval["polynomial_coefficients"]]
        cuts = sorted({0.0, 1.0, *(r for q in pol for r in _roots(q, 0.0, 1.0))})
        for lo, hi in zip(cuts, cuts[1:], strict=False):
            mid = (lo + hi) / 2
            limits = [
                cap["tension"] if pol[0](mid) >= 0 else cap["compression"],
                *[cap[k] for k in NAMES[2:]],
            ]
            terms = [q / l for q, l in zip(pol, limits, strict=False)]
            measure = sum((q**2 if p == 2 else (q if q(mid) >= 0 else -q) for q in terms), P([0.0]))
            for t in [lo, hi, *_roots(measure.deriv(), lo, hi)]:
                v = max(0.0, float(measure(t))) ** (1 / p)
                if best is None or v > best["utilization"]:
                    best = {
                        "utilization": v,
                        "x_m": a + t * (b - a),
                        "actions_N_Nm": [float(q(t)) for q in pol],
                        "capacities_N_Nm": limits,
                    }
    require(best is not None, "No member force intervals")
    return best


def capacity_interaction(
    model: "_sl_typing.Any",
    profiles: "_sl_typing.Any",
    assignments: "_sl_typing.Any",
    source: "str",
    cases: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    m, els = recovery_context(model)
    source = string(source, "resistance source", 300)
    require(isinstance(profiles, dict) and 1 <= len(profiles) <= 100, "Resistance profiles required")
    packs = {k: _pack(v) for k, v in profiles.items()}
    members = {b["id"]: b for b in m["members"]}
    require(
        isinstance(assignments, dict) and set(assignments) == set(members),
        "Every member must have an explicit resistance profile",
    )
    require(all(isinstance(v, str) and v in packs for v in assignments.values()), "Unknown resistance profile")
    raw = solve_advanced(m)
    selected = list(raw["results"]) if cases is None else cases
    require(
        isinstance(selected, list)
        and selected
        and len(set(selected)) == len(selected)
        and set(selected) <= set(raw["results"]),
        "Invalid case selection",
    )
    require(len(selected) * len(members) <= 4000, "Case-member work bound")
    rows = []
    for c in selected:
        for row in raw["results"][c]["members"]:
            member = row["id"]
            cap, p = packs[assignments[member]]
            if member in els:
                intervals = recover_solved_actions(m, els[member], c, row)["piecewise_coefficients"]
            else:
                end = np.array(row["local_end_actions"])
                L = row["length_m"]
                intervals = [
                    {
                        "interval_m": [0.0, L],
                        "polynomial_coefficients": [
                            [float(-end[i]), float((end[i] + end[i + 6]) / L)] for i in range(6)
                        ],
                    }
                ]
            q = _maximum(intervals, cap, p)
            rows.append(
                {
                    "member": member,
                    "case": c,
                    "profile": assignments[member],
                    "interaction_exponent": p,
                    **q,
                    "status": "exceeded" if q["utilization"] > 1 else "within_supplied_envelope",
                }
            )
    return plain(
        {
            "model_sha256": raw["model_sha256"],
            "resistance_sha256": index_hash({"profiles": profiles, "assignments": assignments, "source": source}),
            "source": source,
            "rows": rows,
            "governing": max(rows, key=lambda r: r["utilization"]),
            "scope": "Exact piecewise simultaneous signed axial/biaxial bending/torsion/shear interaction under user-supplied L1 or L2 envelopes; envelopes and resistance factors require independent verification. Not a national-code implementation.",
        }
    )
