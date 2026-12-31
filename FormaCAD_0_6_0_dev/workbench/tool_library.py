"""Revisioned tools, holders, inserts and fixtures with compatibility and setup checks."""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import linprog
from .core import require, number, integer, vector, digest

FIELDS = {
    "tool": {"diameter_mm", "flute_length_mm", "overall_length_mm", "shank_diameter_mm", "flutes", "max_rpm", "kind"},
    "holder": {"interface", "bore_mm", "gauge_length_mm", "diameter_mm", "max_rpm"},
    "insert": {"shape", "nose_radius_mm", "inscribed_circle_mm", "grade"},
    "fixture": {"boxes", "contacts"},
}
KINDS = {"flat": 0, "ball": 0, "bull": 0, "drill": 0, "reamer": 1, "tap": 1, "boring": 1, "face": 0}


def build_library(items):
    """Validate a library; each item gets a fingerprint and the library a version fingerprint."""
    require(isinstance(items, list) and 1 <= len(items) <= 5000, "Library size")
    out = {}
    for q in items:
        k = (q["id"], integer(q["revision"], "revision", 1, 10**6))
        t = q["type"]
        require(t in FIELDS and k not in out, "Unknown type or repeated revision")
        d = q["data"]
        miss = FIELDS[t] - set(d)
        require(not miss, f"{q['id']}: missing {sorted(miss)}")
        if t == "tool":
            require(d["kind"] in KINDS, "Tool kind")
            for f in ("diameter_mm", "flute_length_mm", "overall_length_mm", "shank_diameter_mm", "max_rpm"):
                number(d[f], f, 0.01, 1e6)
            integer(d["flutes"], "flutes", 1, 100)
            require(d["flute_length_mm"] < d["overall_length_mm"], "Flute length exceeds the tool")
        if t == "holder":
            [number(d[f], f, 0.01, 1e6) for f in ("bore_mm", "gauge_length_mm", "diameter_mm", "max_rpm")]
        for m in q.get("materials", []):
            for f in ("vc_m_min", "fz_mm"):
                a, b = vector(m[f], 2, f, 1e-5, 1e5)
                require(a <= b, f"{f} range")
        out[k] = {
            **q,
            "sha256": digest(q),
            "source": q.get("source"),
            "evidence": "vendor data supplied" if q.get("source") else "no source given",
        }
    rows = [out[k] for k in sorted(out)]
    latest = {}
    for (i, r), q in out.items():
        latest[i] = max(r, latest.get(i, 0))
    return {"items": rows, "latest": latest, "library_sha256": digest([q["sha256"] for q in rows])}


def tool_assembly(
    library, tool, holder, stickout_mm, machine, material=None, depth_mm=None, rpm=None, feed_mm_min=None
):
    """Compatibility of tool, holder and machine, with the envelope used in collision checks."""
    by = {(q["id"], q["revision"]): q for q in library["items"]}
    get = lambda r, t: by.get((r["id"], r["revision"]))
    T, H = get(tool, "tool"), get(holder, "holder")
    require(T and H and T["type"] == "tool" and H["type"] == "holder", "Tool or holder revision not in the library")
    require(
        digest({k: v for k, v in T.items() if k not in ("sha256", "evidence") and not (k == "source" and v is None)})
        == T["sha256"],
        "Library item was changed",
    )
    t, h = T["data"], H["data"]
    s = number(stickout_mm, "stickout", 1, 2000)
    bad = []

    def rule(ok, why):
        if not ok:
            bad.append(why)

    rule(h["interface"] == machine["interface"], f"holder {h['interface']} does not fit spindle {machine['interface']}")
    rule(abs(h["bore_mm"] - t["shank_diameter_mm"]) <= 0.021, "shank and bore differ")
    rule(
        s <= t["overall_length_mm"] - 3 * min(t["shank_diameter_mm"], 20),
        "grip length is under three shank diameters (or 60 mm)",
    )
    rule(s >= t["flute_length_mm"], "flutes would be inside the holder")
    if depth_mm is not None:
        rule(number(depth_mm, "depth", 0, 2000) <= s, "holder would enter the cut")
        rule(depth_mm <= t["flute_length_mm"] or bool(KINDS[t["kind"]]), "deeper than the flutes")
    top = min(t["max_rpm"], h["max_rpm"], machine["max_rpm"])
    cut = None
    if rpm is not None:
        rule(rpm <= top, f"speed is above the limit of {top:g} rpm")
    if material is not None:
        m = next((q for q in T.get("materials", []) if q["material"] == material), None)
        if m is None:
            bad.append(f"no cutting data for {material}")
        elif rpm is not None and feed_mm_min is not None:
            vc = math.pi * t["diameter_mm"] * rpm / 1000
            fz = feed_mm_min / rpm / t["flutes"]
            cut = {"vc_m_min": vc, "fz_mm": fz}
            rule(m["vc_m_min"][0] <= vc <= m["vc_m_min"][1], f"cutting speed {vc:.0f} m/min is outside {m['vc_m_min']}")
            rule(m["fz_mm"][0] <= fz <= m["fz_mm"][1], f"feed per tooth {fz:.3f} mm is outside {m['fz_mm']}")
    rd = t["diameter_mm"] / 2
    return {
        "compatible": not bad,
        "problems": bad,
        "cutting": cut,
        "rpm_limit": top,
        "slenderness": s / t["diameter_mm"],
        "envelope": [
            {"id": "cutter", "start_mm": 0, "end_mm": t["flute_length_mm"], "radius_mm": rd},
            {"id": "shank", "start_mm": t["flute_length_mm"], "end_mm": s, "radius_mm": t["shank_diameter_mm"] / 2},
            {"id": "holder", "start_mm": s, "end_mm": s + h["gauge_length_mm"], "radius_mm": h["diameter_mm"] / 2},
        ],
        "assembly_sha256": digest([T["sha256"], H["sha256"], s]),
        "evidence": [T["evidence"], H["evidence"]],
        "qualified_for_machine": False,
    }


def setup_robustness(
    contacts, loads, position_uncertainty_mm=0, clamp_force_tolerance=0.1, friction_tolerance=0.2, facets=16
):
    """Smallest load factor before slip or lift-off over all worst cases of clamp force, friction and location.

    contacts: point, normal (into the part), friction, clamp_force_N (null for a passive locator).
    """
    require(isinstance(contacts, list) and 2 <= len(contacts) <= 20, "Contact count")
    require(isinstance(loads, list) and 1 <= len(loads) <= 50, "Load case count")
    du = number(position_uncertainty_mm, "location uncertainty", 0, 10)
    ct = number(clamp_force_tolerance, "clamp tolerance", 0, 0.9)
    ft = number(friction_tolerance, "friction tolerance", 0, 0.9)
    K = integer(facets, "friction facets", 4, 32)
    C = []
    for c in contacts:
        n = np.array(vector(c["normal"], 3, "normal", -1, 1))
        n /= np.linalg.norm(n)
        t = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.7 else [0, 1, 0])
        t /= np.linalg.norm(t)
        C.append(
            (
                np.array(vector(c["point"], 3, "point")),
                n,
                t,
                np.cross(n, t),
                number(c["friction"], "friction", 0, 2),
                c.get("clamp_force_N"),
            )
        )

    def factor(p_shift, cs, mu_s, load):
        np.zeros((6, 0))
        F = np.zeros(6)
        G = []
        cols = []
        for (p, n, t, b, mu, clamp), dp in zip(C, p_shift):
            q = p + dp
            m = mu * mu_s
            if clamp is not None:
                N = clamp * cs
                F[:3] += N * n
                F[3:] += np.cross(q, N * n)
                ncol = None
            else:
                ncol = len(cols)
                cols.append(np.concatenate([n, np.cross(q, n)]))
            i = len(cols)
            cols += [np.concatenate([t, np.cross(q, t)]), np.concatenate([b, np.cross(q, b)])]
            G.append((i, ncol, m, None if clamp is None else clamp * cs))
        nvar = len(cols) + 1
        f = np.array(vector(load["force"], 3, "force", -1e7, 1e7))
        at = np.array(vector(load["at"], 3, "load point"))
        w = np.concatenate([f, np.cross(at, f)])
        Aeq = np.column_stack(cols + [w])
        beq = -F
        Au = []
        bu = []
        for i, nc, m, N in G:
            for k in range(K):
                a = 2 * math.pi * k / K
                r = np.zeros(nvar)
                r[i], r[i + 1] = math.cos(a), math.sin(a)
                c = m * math.cos(math.pi / K)
                if nc is None:
                    bu.append(c * N)
                else:
                    r[nc] = -c
                    bu.append(0)
                Au.append(r)
        bounds = [(None, None)] * nvar
        bounds[-1] = (0, 1e3)
        for _, nc, _, _ in G:
            if nc is not None:
                bounds[nc] = (0, None)
        S = np.array([1, 1, 1] + [1 / max(1, np.max([np.linalg.norm(p) for p, *_ in C]))] * 3)
        c = np.zeros(nvar)
        c[-1] = -1
        s = linprog(c, A_ub=np.array(Au), b_ub=bu, A_eq=Aeq * S[:, None], b_eq=beq * S, bounds=bounds, method="highs")
        return s.x[-1] if s.status == 0 else 0.0

    zero = [np.zeros(3)] * len(C)
    rows = []
    rng = np.random.default_rng(0)
    shifts = [zero] + ([[rng.choice([-du, du], 3) for _ in C] for _ in range(24)] if du else [])
    for i, l in enumerate(loads):
        nominal = factor(zero, 1, 1, l)
        w = min(
            (factor(s, cs, ms, l), j, cs, ms)
            for j, s in enumerate(shifts)
            for cs in (1 - ct, 1 + ct)
            for ms in (1 - ft,)
        )
        rows.append(
            {
                "load": i,
                "nominal_factor": nominal,
                "worst_factor": min(w[0], nominal),
                "worst_clamp_scale": w[2],
                "holds": min(w[0], nominal) >= 1,
            }
        )
    return {
        "holds": all(r["holds"] for r in rows),
        "cases": rows,
        "scope": "rigid part, Coulomb friction (inner polygon), clamp limits checked at both ends; location uncertainty checked at 24 random extreme combinations; no part deflection",
    }
