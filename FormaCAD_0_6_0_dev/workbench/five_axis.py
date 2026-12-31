"""Five-axis finishing on a trimmed CAD face with a general two-rotary kinematic model."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, vector
from .machine_twin import _rot
from .identity import named_build

# tool axis in part = R(u, s1*q1) R(w, s2*q2) z ; first is the axis nearest the part/spindle root
KINEMATICS = {
    "table_AC": (("C", (0, 0, 1), -1), ("A", (1, 0, 0), -1)),
    "table_BC": (("C", (0, 0, 1), -1), ("B", (0, 1, 0), -1)),
    "head_AC": (("C", (0, 0, 1), 1), ("A", (1, 0, 0), 1)),
    "head_BC": (("C", (0, 0, 1), 1), ("B", (0, 1, 0), 1)),
    "head_B_table_C": (("C", (0, 0, 1), -1), ("B", (0, 1, 0), 1)),
    "nutating_45": (("C", (0, 0, 1), -1), ("B", (0, math.sqrt(0.5), math.sqrt(0.5)), 1)),
}


def inverse(n, kin):
    """All rotary solutions (degrees, principal values) that point the tool along n."""
    (_, u, s1), (_, w, s2) = kin
    u, w = np.array(u, float), np.array(w, float)
    z = np.array([0, 0, 1.0])
    n = np.asarray(n, float)
    zp = w * (w @ z)
    a = u @ (z - zp)
    b = u @ np.cross(w, z)
    c = u @ n - u @ zp
    m = math.hypot(a, b)
    require(m > 1e-9, "Rotary axes cannot tilt the tool")
    if abs(c) > m * (1 + 1e-9):
        return []
    phi = math.atan2(b, a)
    d = math.acos(max(-1, min(1, c / m)))
    out = []
    for q in {phi + d, phi - d}:
        v = _rot(w, q) @ z
        p, r = v - u * (u @ v), n - u * (u @ n)
        sing = np.linalg.norm(r) < 1e-9
        t = 0.0 if sing else math.atan2(u @ np.cross(p, r), p @ r)
        out.append((math.degrees(t) * s1, math.degrees(math.atan2(math.sin(q), math.cos(q))) * s2, sing))
    return out


def forward(q1, q2, kin):
    (_, u, s1), (_, w, s2) = kin
    return (
        _rot(np.array(u, float), math.radians(s1 * q1))
        @ _rot(np.array(w, float), math.radians(s2 * q2))
        @ np.array([0, 0, 1.0])
    )


def _surface(document, face, step, spacing):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec, gp_Pnt2d

    s = named_build(document)
    require(face in s.names and len(s.names[face]) == 1, "Named face not found or split")
    f = s.names[face][0].wrapped
    S = BRepAdaptor_Surface(f)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    S.D1((u0 + u1) / 2, (v0 + v1) / 2, p, du, dv)
    # steps are set from the largest derivative on a coarse grid
    mu = mv = 1e-9
    for u in np.linspace(u0, u1, 9):
        for v in np.linspace(v0, v1, 9):
            S.D1(u, v, p, du, dv)
            mu = max(mu, du.Magnitude())
            mv = max(mv, dv.Magnitude())
    nu, nv = math.ceil((u1 - u0) * mu / step), math.ceil((v1 - v0) * mv / spacing)
    require(1 <= nu and (nu + 1) * (nv + 1) <= 6000, "Too many surface points; increase the step")
    cl = BRepClass_FaceClassifier()
    passes = []
    flip = f.Orientation() == TopAbs_REVERSED
    for j, v in enumerate(np.linspace(v0, v1, nv + 1)):
        run = []
        for u in np.linspace(u0, u1, nu + 1) if j % 2 == 0 else np.linspace(u1, u0, nu + 1):
            cl.Perform(f, gp_Pnt2d(u, v), 1e-7)
            if cl.State() in (TopAbs_IN, TopAbs_ON):
                S.D1(u, v, p, du, dv)
                n = du.Crossed(dv)
                if n.Magnitude() > 1e-9:
                    q = np.array([n.X(), n.Y(), n.Z()]) / n.Magnitude()
                    run.append(
                        (
                            np.array([p.X(), p.Y(), p.Z()]),
                            -q if flip else q,
                            np.array([du.X(), du.Y(), du.Z()]) * (1 if j % 2 == 0 else -1),
                            (u, v),
                        )
                    )
                    continue
            if len(run) > 1:
                passes.append(run)
            run = []
        if len(run) > 1:
            passes.append(run)

    def at(u, v):
        S.D1(u, v, p, du, dv)
        n = du.Crossed(dv)
        q = np.array([n.X(), n.Y(), n.Z()]) / n.Magnitude()
        return np.array([p.X(), p.Y(), p.Z()]), -q if flip else q

    return s, passes, at


def plan_surface(
    document,
    face,
    ball_radius_mm,
    tool_length_mm,
    shank_radius_mm,
    kinematics="table_AC",
    limits=None,
    step_mm=2.0,
    stepover_mm=1.0,
    tilts_deg=(0, 10, 20, 30),
    preferred_tilt_deg=10,
    singular_cone_deg=2.0,
    max_rotary_step_deg=30.0,
    gouge_tolerance_mm=0.005,
    shank_clearance_mm=0.2,
    fixtures=(),
):
    """Ball-end finishing: tool axes chosen by dynamic programming over tilts and machine branches."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    import cadquery as cq

    r = number(ball_radius_mm, "ball radius", 0.05, 200)
    L = number(tool_length_mm, "tool length", r * 1.01, 2000)
    rs = number(shank_radius_mm, "shank radius", 0.05, 500)
    require(kinematics in KINEMATICS, "Machine kinematics")
    kin = KINEMATICS[kinematics]
    step = number(step_mm, "step", 0.05, 100)
    so = number(stepover_mm, "stepover", 0.02, 100)
    cone = math.radians(number(singular_cone_deg, "singular cone", 0, 45))
    mx = number(max_rotary_step_deg, "rotary step", 0.1, 180)
    gt = number(gouge_tolerance_mm, "gouge tolerance", 1e-4, 1)
    sc = number(shank_clearance_mm, "shank clearance", 0, 100)
    n1, n2 = kin[0][0], kin[1][0]
    limits = limits or {n1: [-360, 360], n2: [-110, 110]}
    lim = [vector(limits[k], 2, k, -36000, 36000) for k in (n1, n2)]
    solid, passes, at = _surface(document, face, step, so)
    require(passes, "Face has no reachable points")
    obs = [solid.shape.wrapped]
    for f in fixtures:
        lo, hi = vector(f[0], 3, "fixture"), vector(f[1], 3, "fixture")
        obs.append(cq.Solid.makeBox(*(b - a for a, b in zip(lo, hi)), cq.Vector(*lo)).wrapped)
    count = sum(len(q) for q in passes)
    require(count <= 6000, f"The face needs {count} tool points; choose a larger step or step over")
    top = max([solid.shape.BoundingBox().zmax] + [number(f[1][2], "fixture top", -1e5, 1e5) for f in fixtures])
    tilts = [number(t, "tilt", 0, 85) for t in tilts_deg]
    axisC = np.array(kin[0][1], float)
    cache = 0
    rows = []
    blocked = []

    def dist(shape, o):
        d = BRepExtrema_DistShapeShape(shape, o)
        return d.Value() if d.IsDone() else 0.0

    def allowed(c, n):
        """ball centre c: ball touches but does not cut the part; shank stays clear"""
        nonlocal cache
        cache += 1
        a = c + n * (2 * r if rs > r else r)
        b = c + n * L
        h = np.linalg.norm(b - a)
        need = sc if rs >= r else -gt + sc
        # a shank whose lowest point lies above everything needs no exact distance
        if min(a[2], b[2]) - rs * math.sqrt(max(0, 1 - n[2] * n[2])) >= top + min(sc, max(need, 1e-6)):
            return True
        cyl = cq.Solid.makeCylinder(rs, h, cq.Vector(*a), cq.Vector(*n)).wrapped
        return all(dist(cyl, o) >= min(sc, max(need, 1e-6)) for o in obs)

    for run in passes:
        good = []
        for p, n, t, uv in run:
            c = p + r * n
            v = cq.Vertex.makeVertex(*c).wrapped
            gap = min(dist(v, o) for o in obs) - r
            if gap < -gt:
                blocked.append({"point": p, "reason": "ball would cut neighbouring geometry", "gap_mm": gap})
                good.append(None)
                continue
            t = t / np.linalg.norm(t)
            side = np.cross(n, t)
            C = []
            for tilt in tilts:
                for az in (0,) if tilt == 0 else range(0, 360, 45):
                    d = math.cos(math.radians(az)) * t + math.sin(math.radians(az)) * side
                    a = math.cos(math.radians(tilt)) * n + math.sin(math.radians(tilt)) * d
                    if (
                        np.linalg.norm(np.cross(a, axisC)) < math.sin(cone)
                        and np.linalg.norm(np.cross(a, axisC)) > 1e-9
                    ):
                        continue
                    q = [
                        (x + 360 * k, y, s)
                        for x, y, s in inverse(a, kin)
                        for k in (-2, -1, 0, 1, 2)
                        if lim[0][0] <= x + 360 * k <= lim[0][1] and lim[1][0] <= y <= lim[1][1]
                    ]
                    if q:
                        C.append((a, tilt, q))
            good.append((p, n, c, C, uv))
        # split at blocked points, then solve every piece
        piece = []
        for g in good + [None]:
            if g is not None:
                piece.append(g)
                continue
            if len(piece) > 1:
                rows.append(piece)
            piece = []
    out = []
    fail = []
    worst = 0.0
    for piece in rows:
        layers = []
        memo = {}

        def ok(i, j):
            if (i, j) not in memo:
                memo[i, j] = allowed(piece[i][2], piece[i][3][j][0])
            return memo[i, j]

        for i, (p, n, c, C, _) in enumerate(piece):
            cand = [(j, k) for j, (_, _, Q) in enumerate(C) if ok(i, j) for k in range(len(Q))]
            if not cand:
                fail.append({"point": p, "reason": "no reachable tool axis without contact"})
                layers = []
                break
            q = np.array([C[j][2][k][:2] for j, k in cand])
            own = np.array([abs(C[j][1] - preferred_tilt_deg) * 0.05 for j, k in cand])
            if i == 0:
                tot = own + 0.001 * np.abs(q).sum(1)
                bk = np.zeros(len(cand), int)
            else:
                prev = layers[-1]
                D = np.max(np.abs(q[:, None] - prev[1][None]), axis=2)
                D = np.where(D > mx, 1e9, D)
                z = D + prev[2][None]
                bk = z.argmin(1)
                tot = z[np.arange(len(q)), bk] + own
                if tot.min() >= 1e9:
                    fail.append({"point": p, "reason": "rotary step limit or singular region"})
                    layers = []
                    break
            layers.append((cand, q, tot, bk))
        if not layers:
            continue
        j = int(layers[-1][2].argmin())
        path = []
        for i in range(len(layers) - 1, -1, -1):
            path.append(j)
            j = int(layers[i][3][j])
        path = path[::-1]
        pts = []
        for i, j in enumerate(path):
            a, tilt, _ = piece[i][3][layers[i][0][j][0]]
            c = piece[i][2]
            pts.append(
                {
                    "uv": piece[i][4],
                    "contact": piece[i][0],
                    "tcp": c - r * a,
                    "axis": a,
                    "tilt_deg": tilt,
                    n1: layers[i][1][j][0],
                    n2: layers[i][1][j][1],
                }
            )

        # refine: between points the axes run linearly; insert surface points until the ball stays within tolerance
        def mid_gap(a, b):
            m = forward((a[n1] + b[n1]) / 2, (a[n2] + b[n2]) / 2, kin)
            c = (a["tcp"] + b["tcp"]) / 2 + r * m
            return min(dist(cq.Vertex.makeVertex(*c).wrapped, o) for o in obs) - r

        fine = [pts[0]]
        todo = [(b, 0) for b in pts[:0:-1]]
        while todo:
            a, (b, d) = fine[-1], todo[-1]
            g = mid_gap(a, b)
            if g < -gt and d < 7:
                uv = ((a["uv"][0] + b["uv"][0]) / 2, b["uv"][1])
                p, n = at(*uv)
                x, y = (a[n1] + b[n1]) / 2, (a[n2] + b[n2]) / 2
                ax = forward(x, y, kin)
                c = p + r * n
                if not allowed(c, ax):
                    fail.append({"point": p, "reason": "shank contact between points"})
                todo[-1] = (b, d + 1)
                todo.append(
                    (
                        {
                            "uv": uv,
                            "contact": p,
                            "tcp": c - r * ax,
                            "axis": ax,
                            "tilt_deg": math.degrees(math.acos(min(1, max(-1, float(ax @ n))))),
                            n1: x,
                            n2: y,
                        },
                        d + 1,
                    )
                )
                continue
            worst = min(worst, g)
            fine.append(b)
            todo.pop()
        pts = fine
        out.append(pts)
    top = max((abs(b[k] - a[k]) for p in out for a, b in zip(p, p[1:]) for k in (n1, n2)), default=0)
    return {
        "status": "complete"
        if out and not fail and not blocked and worst >= -gt
        else "partial"
        if out
        else "infeasible",
        "passes": out,
        "point_count": sum(map(len, out)),
        "blocked": blocked,
        "unreachable": fail,
        "largest_rotary_step_deg": top,
        "worst_mid_step_gouge_mm": worst,
        "axes": [n1, n2],
        "clearance_checks": cache,
        "qualified_for_machine": False,
        "scope": "gouge check against the exact solid at every contact point and mid step, with points inserted until the tolerance holds; shank check at every contact point; machine envelope is checked separately by the machine twin",
    }
