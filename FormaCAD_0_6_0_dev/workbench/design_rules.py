"""Company design rules with measured witnesses: wall thickness, undercuts, holes, draft and tolerances."""

from __future__ import annotations
import ast, math
import numpy as np
from .core import require, integer, vector, InputError
from .identity import named_build


def _samples(s, n):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec, gp_Pnt2d

    out = []
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    cl = BRepClass_FaceClassifier()
    for name, fs in s.names.items():
        for f in fs:
            w = f.wrapped
            S = BRepAdaptor_Surface(w)
            a, b, c, d = BRepTools.UVBounds_s(w)
            for u in np.linspace(a, b, n + 2)[1:-1]:
                for v in np.linspace(c, d, n + 2)[1:-1]:
                    cl.Perform(w, gp_Pnt2d(u, v), 1e-7)
                    if cl.State() != TopAbs_IN:
                        continue
                    S.D1(u, v, p, du, dv)
                    q = du.Crossed(dv)
                    m = q.Magnitude()
                    if m > 1e-9:
                        k = (-1 if w.Orientation() == TopAbs_REVERSED else 1) / m
                        out.append((name, np.array([p.X(), p.Y(), p.Z()]), np.array([q.X(), q.Y(), q.Z()]) * k))
    return out


def _ray(shape):
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Lin, gp_Pnt, gp_Dir

    I = IntCurvesFace_ShapeIntersector()
    I.Load(shape, 1e-7)

    def go(p, d, eps=1e-5):
        I.PerformNearest(gp_Lin(gp_Pnt(*p), gp_Dir(*d)), eps, 1e7)
        return (I.WParameter(1), (I.Pnt(1).X(), I.Pnt(1).Y(), I.Pnt(1).Z())) if I.NbPnt() else None

    return go


def measure_model(document, pull_direction=(0, 0, 1), samples_per_face=5):
    """All quantities that rules can use, each with the place where it was measured."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    s = named_build(document)
    n = integer(samples_per_face, "samples per face", 1, 25)
    P = _samples(s, n)
    require(len(P) <= 40000, "Too many samples")
    go = _ray(s.shape.wrapped)
    d = np.array(vector(pull_direction, 3, "pull direction", -1, 1))
    d /= np.linalg.norm(d)
    b = s.shape.BoundingBox()
    wall = []
    gap = []
    under = []
    draft = []
    for name, p, q in P:
        h = go(p, -q)
        if h:
            wall.append((h[0], {"face": name, "from": p, "to": h[1]}))
        h = go(p, q)
        if h:
            gap.append((h[0], {"face": name, "from": p, "to": h[1]}))
        c = float(q @ d)
        draft.append((90 - math.degrees(math.acos(min(1, abs(c)))), {"face": name, "at": p}))
        # surface facing away from both openings, or facing one opening but covered on that side
        e = d if c > 1e-6 else -d if c < -1e-6 else None
        if e is not None and go(p, e):
            under.append({"face": name, "at": p, "covered_by": go(p, e)[1]})
    holes = []
    for name, fs in s.names.items():
        for f in fs:
            if f.geomType() == "CYLINDER":
                c = BRepAdaptor_Surface(f.wrapped).Cylinder()
                q = next((x for x in P if x[0] == name), None)
                if q is None:
                    continue
                o = np.array([c.Axis().Location().X(), c.Axis().Location().Y(), c.Axis().Location().Z()])
                a = np.array([c.Axis().Direction().X(), c.Axis().Direction().Y(), c.Axis().Direction().Z()])
                r = q[1] - o
                r -= a * (a @ r)
                if r @ q[2] < 0:
                    x = np.array([[v.X, v.Y, v.Z] for v in f.Vertices()]) @ a
                    L = float(np.ptp(x))
                    holes.append(
                        {
                            "face": name,
                            "diameter_mm": 2 * c.Radius(),
                            "depth_mm": L,
                            "depth_ratio": L / (2 * c.Radius()),
                            "axis": a,
                            "at": o,
                        }
                    )
    lo = lambda v: min(v, key=lambda q: q[0]) if v else (math.inf, None)
    w, g = lo(wall), lo(gap)
    side = [x for x in draft if x[0] < 89.9]
    dr = lo(side)
    m = {
        "min_wall_mm": w[0],
        "min_gap_mm": g[0],
        "undercut_count": len(under),
        "min_draft_deg": dr[0],
        "hole_count": len(holes),
        "min_hole_mm": min((h["diameter_mm"] for h in holes), default=math.inf),
        "max_hole_depth_ratio": max((h["depth_ratio"] for h in holes), default=0.0),
        "width_mm": b.xlen,
        "depth_mm": b.ylen,
        "height_mm": b.zlen,
        "volume_mm3": s.shape.Volume(),
        "area_mm2": s.shape.Area(),
        "face_count": sum(map(len, s.names.values())),
        "solid_count": len(s.shape.Solids()),
    }
    m = {k: None if v == math.inf else v for k, v in m.items()}
    return {
        "metrics": m,
        "witnesses": {
            "min_wall_mm": w[1],
            "min_gap_mm": g[1],
            "min_draft_deg": dr[1],
            "undercut_count": under[:50],
            "min_hole_mm": min(holes, key=lambda h: h["diameter_mm"]) if holes else None,
            "max_hole_depth_ratio": max(holes, key=lambda h: h["depth_ratio"]) if holes else None,
        },
        "holes": holes,
        "face_names": list(s.names),
        "sample_count": len(P),
    }


_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}
_CMP = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def _eval(n, env, used):
    if isinstance(n, ast.Constant) and type(n.value) in (int, float, str, bool):
        return n.value
    if isinstance(n, ast.Name):
        require(n.id in env, f"Unknown quantity {n.id}")
        used.add(n.id)
        return env[n.id]
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        a, b = _eval(n.left, env, used), _eval(n.right, env, used)
        require(
            not isinstance(a, str) and not isinstance(b, str) and not (isinstance(n.op, ast.Div) and b == 0),
            "Invalid arithmetic in rule",
        )
        return _OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp):
        v = _eval(n.operand, env, used)
        if isinstance(n.op, ast.Not):
            return not v
        if isinstance(n.op, ast.USub):
            return -v
    if isinstance(n, ast.Compare):
        a = _eval(n.left, env, used)
        r = True
        for o, c in zip(n.ops, n.comparators):
            b = _eval(c, env, used)
            require(type(o) in _CMP and isinstance(a, str) == isinstance(b, str), "Invalid comparison in rule")
            r = r and _CMP[type(o)](a, b)
            a = b
        return r
    if isinstance(n, ast.BoolOp):
        v = [_eval(q, env, used) for q in n.values]
        return all(v) if isinstance(n.op, ast.And) else any(v)
    if (
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in ("min", "max")
        and n.args
        and not n.keywords
    ):
        return {"min": min, "max": max}[n.func.id](_eval(a, env, used) for a in n.args)
    raise InputError("Unsupported element in rule")


def _rule(text):
    require(isinstance(text, str) and 0 < len(text) <= 500, "Rule text")
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise InputError(f"Rule cannot be read: {text}") from exc


PMI_KINDS = {
    "flatness": (False, False),
    "straightness": (False, True),
    "cylindricity": (False, False),
    "roundness": (False, False),
    "perpendicularity": (True, True),
    "parallelism": (True, True),
    "angularity": (True, True),
    "position": (True, True),
    "profile_surface": (None, False),
    "runout": (True, False),
    "total_runout": (True, False),
}


def check_gdt(document, datums, tolerances):
    """Semantic check of datums and geometric tolerances against named faces."""
    from .core import digest

    s = named_build(document)
    bad = []
    used = set()
    D = {}
    for k, f in datums.items():
        if f not in s.names:
            bad.append({"datum": k, "issue": f"face {f} does not exist"})
        elif f in D.values():
            bad.append({"datum": k, "issue": "face is already a datum"})
        else:
            D[k] = f
    for t in tolerances:
        i = t["id"]
        kind = t["kind"]
        say = lambda x: bad.append({"tolerance": i, "issue": x})
        if kind not in PMI_KINDS:
            say("unknown kind")
            continue
        needs, mod = PMI_KINDS[kind]
        refs = t.get("datums", [])
        if t["face"] not in s.names:
            say("face does not exist")
            continue
        g = {f.geomType() for f in s.names[t["face"]]}
        if (
            not isinstance(t.get("value_mm"), (int, float))
            or t["value_mm"] < 0
            or (t["value_mm"] == 0 and t.get("modifier") != "M")
        ):
            say("value must be positive (zero only with maximum material)")
        if needs is True and not refs:
            say("datum reference needed")
        if needs is False and refs:
            say("form tolerance cannot have a datum")
        if len(set(refs)) != len(refs) or len(refs) > 3:
            say("datum references must differ and be at most three")
        for r in refs:
            if r not in D:
                say(f"datum {r} is not defined")
            elif D[r] == t["face"]:
                say("a face cannot refer to itself")
            used.add(r)
        if t.get("modifier") and (not mod or g != {"CYLINDER"}):
            say("material modifier needs a feature of size")
        if kind == "flatness" and g != {"PLANE"}:
            say("flatness needs a plane")
        if (
            kind in ("cylindricity", "roundness", "runout", "total_runout")
            and "PLANE" in g
            and kind in ("cylindricity", "roundness")
        ):
            say("round feature needed")
        for r in tolerances:
            if (
                r is not t
                and r["face"] == t["face"]
                and kind == "flatness"
                and r["kind"] in ("parallelism", "perpendicularity", "angularity")
                and r["value_mm"] < t["value_mm"]
            ):
                say(f"form tolerance is larger than {r['id']}")
    for k in set(D) - used:
        bad.append({"datum": k, "issue": "datum is never used"})
    return {"valid": not bad, "issues": bad, "datums": D, "model_sha256": digest(document)}


def run_rules(document, rule_set, properties=None, pull_direction=(0, 0, 1), samples_per_face=5):
    """Evaluate a versioned company rule set; every failure comes with the measured place."""
    R = rule_set["rules"]
    require(
        isinstance(rule_set.get("version"), str) and rule_set.get("owner") and 1 <= len(R) <= 500,
        "Rule set needs owner, version and rules",
    )
    ids = [r["id"] for r in R]
    require(len(set(ids)) == len(ids), "Unique rule ids needed")
    trees = [(_rule(r["require"]), _rule(r["when"]) if r.get("when") else None) for r in R]
    M = measure_model(document, pull_direction, samples_per_face)
    env = {**(properties or {}), **{k: math.inf if v is None else v for k, v in M["metrics"].items()}}
    require(not set(properties or {}) & set(M["metrics"]), "A property has the name of a measured quantity")
    out = []
    for r, (t, w) in zip(R, trees):
        sev = r.get("severity", "error")
        require(sev in ("error", "warning"), "Severity")
        u = set()
        if w is not None and not _eval(w, env, set()):
            out.append({"id": r["id"], "result": "not_applicable"})
            continue
        ok = bool(_eval(t, env, u))
        out.append(
            {
                "id": r["id"],
                "result": "pass" if ok else sev,
                "require": r["require"],
                "measured": {k: M["metrics"].get(k, env[k]) for k in sorted(u)},
                "witness": None if ok else {k: M["witnesses"][k] for k in u if M["witnesses"].get(k)},
                "source": r.get("source"),
                "advice": None if ok else r.get("advice"),
            }
        )
    from .core import digest

    return {
        "accepted": not any(r["result"] == "error" for r in out),
        "rules": out,
        "metrics": M["metrics"],
        "rule_set": {"owner": rule_set["owner"], "version": rule_set["version"], "sha256": digest(rule_set)},
        "sample_count": M["sample_count"],
        "scope": "thickness, gap, draft and undercut are measured with rays from sampled face points",
    }
