"""Finishing paths with constant cusp height on CAD faces, for ball and barrel cutters."""

from __future__ import annotations
import math
import numpy as np
from .core import require, number, integer, InputError
from .identity import named_build


class _Face:
    def __init__(self, document, face):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepClass import BRepClass_FaceClassifier
        from OCP.BRepTools import BRepTools
        from OCP.TopAbs import TopAbs_REVERSED

        s = named_build(document)
        require(face in s.names and len(s.names[face]) == 1, "Named face not found or split")
        self.f = s.names[face][0].wrapped
        self.S = BRepAdaptor_Surface(self.f)
        self.b = BRepTools.UVBounds_s(self.f)
        self.sg = -1 if self.f.Orientation() == TopAbs_REVERSED else 1
        self.cl = BRepClass_FaceClassifier()

    def at(self, uv):
        from OCP.gp import gp_Pnt, gp_Vec

        p = gp_Pnt()
        d = [gp_Vec() for _ in range(5)]
        self.S.D2(float(uv[0]), float(uv[1]), p, *d)
        x, y, xx, yy, xy = (np.array([v.X(), v.Y(), v.Z()]) for v in d)
        n = np.cross(x, y)
        l = np.linalg.norm(n)
        require(l > 1e-12, "Surface has a pole on the path")
        n = n / l * self.sg
        return (
            np.array([p.X(), p.Y(), p.Z()]),
            n,
            x,
            y,
            np.array([[x @ x, x @ y], [x @ y, y @ y]]),
            np.array([[xx @ n, xy @ n], [xy @ n, yy @ n]]),
        )

    def inside(self, uv):
        from OCP.gp import gp_Pnt2d
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON

        a, b, c, d = self.b
        if not (a - 1e-9 <= uv[0] <= b + 1e-9 and c - 1e-9 <= uv[1] <= d + 1e-9):
            return False
        self.cl.Perform(self.f, gp_Pnt2d(float(uv[0]), float(uv[1])), 1e-7)
        return self.cl.State() in (TopAbs_IN, TopAbs_ON)


def _cusp(F, a, b, R):
    """cusp height between two contacts in the surface, from the two tool circles"""
    p, n, *_ = F.at(a)
    q, m, *_ = F.at(b)
    c, d = p + R * n, q + R * m
    l = np.linalg.norm(d - c)
    if l >= 2 * R:
        return math.inf
    w = n + m
    e = (d - c) / max(l, 1e-15)
    w -= e * (w @ e)
    w /= np.linalg.norm(w)
    k = (c + d) / 2 - w * math.sqrt(R * R - l * l / 4)
    uv = (np.asarray(a) + b) / 2
    for _ in range(12):
        x, nn, xu, xv, I, _2 = F.at(uv)
        r = k - x
        s = np.linalg.solve(I, np.array([r @ xu, r @ xv]))
        uv = uv + s
        if np.abs(s).max() < 1e-12:
            break
    return float((k - F.at(uv)[0]) @ F.at(uv)[1])


def iso_scallop(document, face, tool, scallop_mm, start_side="v0", step_mm=1.0, max_passes=400, tolerance=0.02):
    """Every next pass is placed so that the cusp to the previous pass has the wanted height at every point.

    tool: {kind: ball, radius_mm} or {kind: barrel, barrel_radius_mm, shank_radius_mm, side_tilt_deg}.
    """
    F = _Face(document, face)
    h = number(scallop_mm, "scallop", 1e-6, 5)
    st = number(step_mm, "step", 0.01, 100)
    require(tool["kind"] in ("ball", "barrel"), "Tool kind")
    R = number(tool["radius_mm"] if tool["kind"] == "ball" else tool["barrel_radius_mm"], "tool radius", 0.05, 2000)
    require(h < R / 4, "Scallop is too large for the tool")
    require(start_side in ("u0", "u1", "v0", "v1"), "Start side")
    u0, u1, v0, v1 = F.b
    ax = 0 if start_side[0] == "v" else 1
    eps = 1e-6
    fix = [v0 + (v1 - v0) * eps, v1 - (v1 - v0) * eps, u0 + (u1 - u0) * eps, u1 - (u1 - u0) * eps][
        ("v0", "v1", "u0", "u1").index(start_side)
    ]
    lo, hi = (u0, u1) if ax == 0 else (v0, v1)
    sign = 1 if start_side[1] == "0" else -1
    g = np.linspace(lo, hi, 33)
    mk = lambda t, f: np.array([t, f]) if ax == 0 else np.array([f, t])
    P = np.array([F.at(mk(t, fix))[0] for t in g])
    n = max(3, math.ceil(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / st) + 1)
    require(n <= 2000, "Too many points per pass")
    T = np.linspace(lo, hi, n)
    cur = np.array([mk(t, fix) for t in T])
    passes = []
    heights = []
    steps = []
    gouge = 0

    def frame(U, i):
        """cross direction in uv, unit length on the surface, pointing away from the start side"""
        a, b = U[max(i - 1, 0)], U[min(i + 1, len(U) - 1)]
        p, nn, x, y, I, II = F.at(U[i])
        t = x * (b - a)[0] + y * (b - a)[1]
        t /= np.linalg.norm(t)
        c = np.cross(nn, t)
        d = np.linalg.solve(I, np.array([c @ x, c @ y]))
        if d[1 - ax] * sign < 0:
            d = -d
        return d, float(d @ II @ d)

    def emit(U):
        nonlocal gouge
        out = []
        run = []
        for i, uv in enumerate(U):
            if not F.inside(uv):
                if len(run) > 1:
                    out.append(run)
                run = []
                continue
            p, nn, x, y, I, II = F.at(uv)
            k = np.linalg.eigvals(np.linalg.solve(I, II)).real.max()
            if k * R > 1 + 1e-6:
                gouge += 1
            a, b = U[max(i - 1, 0)], U[min(i + 1, len(U) - 1)]
            t = x * (b - a)[0] + y * (b - a)[1]
            t /= np.linalg.norm(t)
            c = np.cross(nn, t)
            if tool["kind"] == "ball":
                q = {
                    "contact": p,
                    "normal": nn,
                    "tip": p + R * nn - np.array([0, 0, R]) if tool.get("axis") == "z" else p,
                    "axis": np.array([0, 0, 1.0]) if tool.get("axis") == "z" else nn,
                }
            else:
                be = math.radians(number(tool.get("side_tilt_deg", 0), "side tilt", -60, 60))
                require(
                    R * abs(math.sin(be)) <= number(tool.get("barrel_length_mm", 20), "barrel length", 0.1, 500) / 2,
                    "Contact would lie outside the barrel; reduce the side tilt",
                )
                sg = -1.0 if c[2] < 0 else 1.0
                w = nn * math.sin(be) + sg * c * math.cos(be)
                e = nn * math.cos(be) - sg * c * math.sin(be)
                r = number(tool["shank_radius_mm"], "barrel max radius", 0.05, R)
                q = {"contact": p, "normal": nn, "barrel_center": p + R * nn - (R - r) * e, "axis": w}
            run.append(q)
        if len(run) > 1:
            out.append(run)
        return out

    done = False
    while len(passes) < integer(max_passes, "passes", 1, 5000):
        passes.append(emit(cur))
        nxt = []
        hs = []
        for i in range(len(cur)):
            d, k = frame(cur, i)
            curv = 1 / R - k
            if curv <= 1e-9:
                gouge += 1
                curv = 1e-9
            s = math.sqrt(8 * h / curv)
            _a, _b = 0.0, None
            # secant on the real cusp height
            for _ in range(12):
                try:
                    c = _cusp(F, cur[i], cur[i] + d * s, R)
                except InputError:
                    c = math.inf
                if not math.isfinite(c):
                    s *= 0.6
                    continue
                if abs(c - h) <= tolerance * 0.2 * h:
                    break
                s *= min(1.6, max(0.5, math.sqrt(h / max(c, 1e-12 * h + 1e-15))))
            nxt.append(cur[i] + d * s)
            hs.append(c)
            steps.append(s)
        N = np.array(nxt)
        lim = (v0, v1) if ax == 0 else (u0, u1)
        o = N[:, 1 - ax]
        if done:
            break
        if np.all(o >= lim[1]) if sign > 0 else np.all(o <= lim[0]):
            if np.all(np.abs(cur[:, 1 - ax] - lim[1 if sign > 0 else 0]) <= 2e-6 * (lim[1] - lim[0])):
                break
            o = np.clip(o, lim[0] + (lim[1] - lim[0]) * eps, lim[1] - (lim[1] - lim[0]) * eps)
            done = True
        else:
            heights += hs
        o = np.clip(o, lim[0] - (lim[1] - lim[0]) * 0.05, lim[1] + (lim[1] - lim[0]) * 0.05)
        # equal parameter spacing along the pass, light smoothing against drift
        order = np.argsort(N[:, ax])
        t = np.interp(T, N[order, ax], o[order])
        cur = np.array([mk(a, b) for a, b in zip(T, t)])
        if done:
            passes.append(emit(cur))
            break
    H = np.array(heights) if heights else np.zeros(1)
    return {
        "passes": passes,
        "pass_count": len(passes),
        "scallop_min_mm": float(H.min()),
        "scallop_max_mm": float(H.max()),
        "within_tolerance": bool(H.max() <= h * (1 + tolerance)),
        "stepover_range_mm": [float(min(steps)), float(max(steps))],
        "points_with_too_small_surface_radius": gouge,
        "complete": done or len(passes) < max_passes,
        "qualified_for_machine": False,
        "scope": "cusp measured between neighbouring passes; neighbouring geometry is checked by the five-axis planner",
    }
