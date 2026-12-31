"""Remaining stock on a height map and rest machining with the next smaller tool."""

from __future__ import annotations
import math
import numpy as np
from scipy import ndimage as nd
from .core import require, number, vector


def _profile(tool, h):
    """height of the tool surface above its tip on the grid; cells are widened/narrowed on the safe side"""
    r = number(tool["radius_mm"], "tool radius", h, 500)
    c = number(tool.get("corner_radius_mm", 0), "corner radius", 0, r)
    n = math.ceil(r / h)
    g = np.arange(-n, n + 1) * h
    R = np.hypot(*np.meshgrid(g, g, indexing="ij"))
    f = r - c
    z = np.where(R <= f, 0, c - np.sqrt(np.maximum(c * c - (R - f) ** 2, 0)))
    return np.where(R <= r + 1e-9, z, np.inf)


def height_map(document, cell_mm, margin_mm=0):
    """Top surface of a CAD solid by vertical rays on a regular grid."""
    from .cad import build
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Lin, gp_Pnt, gp_Dir

    s, _ = build(document["features"], document.get("parameters"))
    b = s.BoundingBox()
    h = number(cell_mm, "cell size", 0.01, 100)
    m = number(margin_mm, "margin", 0, 1000)
    nx, ny = (math.ceil((q + 2 * m) / h) for q in (b.xlen, b.ylen))
    require(nx * ny <= 60000, "Grid is too fine")
    I = IntCurvesFace_ShapeIntersector()
    I.Load(s.wrapped, 1e-7)
    Z = np.full((nx, ny), b.zmin)
    for i in range(nx):
        for j in range(ny):
            I.PerformNearest(
                gp_Lin(gp_Pnt(b.xmin - m + (i + 0.5) * h, b.ymin - m + (j + 0.5) * h, b.zmax + 1), gp_Dir(0, 0, -1)),
                0,
                b.zlen + 2,
            )
            if I.NbPnt():
                Z[i, j] = I.Pnt(1).Z()
    return {"origin": [b.xmin - m, b.ymin - m], "cell_mm": h, "height": Z, "bottom": b.zmin, "top": b.zmax}


def _tip(part, T, pad):
    """lowest tip height at each cell so that the tool does not cut the part"""
    n = T.shape[0] // 2
    P = np.pad(part, n, constant_values=pad)
    out = np.full(part.shape, -np.inf)
    for i, j in np.argwhere(np.isfinite(T)):
        out = np.maximum(out, P[i : i + part.shape[0], j : j + part.shape[1]] - T[i, j])
    return out


def _cut(stock, tip, T):
    n = T.shape[0] // 2
    P = np.pad(tip, n, constant_values=np.inf)
    out = stock.copy()
    for i, j in np.argwhere(np.isfinite(T)):
        out = np.minimum(out, P[i : i + stock.shape[0], j : j + stock.shape[1]] + T[i, j])
    return out


def rest_machining(
    part,
    stock,
    tools,
    allowance_mm=0,
    tolerance_mm=0.05,
    step_down_mm=2,
    stepover_ratio=0.4,
    cell_mm=1,
    origin=(0, 0),
    clearance_mm=5,
):
    """Cut the stock with each tool in turn. Later tools only go where stock is left that they can reach."""
    P = np.array(part, float)
    S = np.array(stock, float) if not isinstance(stock, (int, float)) else np.full(P.shape, float(stock))
    require(
        P.ndim == 2 and P.shape == S.shape and 9 <= P.size <= 250000 and np.isfinite(P).all() and np.isfinite(S).all(),
        "Height maps must match",
    )
    require(np.all(S >= P - 1e-9), "Stock is below the part")
    h = number(cell_mm, "cell", 0.001, 100)
    al = number(allowance_mm, "allowance", 0, 50)
    tol = number(tolerance_mm, "tolerance", 1e-4, 10)
    dz = number(step_down_mm, "step down", 0.01, 500)
    so = number(stepover_ratio, "stepover ratio", 0.05, 1)
    goal = P + al
    S0 = S.copy()
    o = vector(origin, 2, "origin")
    safe = float(S.max()) + number(clearance_mm, "clearance", 0.1, 1000)
    out = []
    for t in tools:
        T = _profile(t, h)
        tip = _tip(goal, T, -1e9)
        reach = _cut(np.full(P.shape, np.inf), tip, T)
        left = S - goal > tol
        gain = left & (S - reach > tol)
        lab, n = nd.label(gain, np.ones((3, 3)))
        moves = []
        r = int(np.sum(np.isfinite(T[T.shape[0] // 2])) // 2)
        before = float((S - goal).sum() * h * h)
        cut = 0.0
        line = max(1, round(so * r))
        for k in range(1, n + 1):
            zone = nd.binary_dilation(lab == k, np.isfinite(T)) & (tip < S.max() - 1e-9)
            ix = np.argwhere(zone)
            top = float(S[lab == k].max())
            low = float(tip[zone].min())
            z = top
            S.copy()
            while z > low + 1e-9:
                z = max(z - dz, low)
                level = np.maximum(tip, z)
                run = []
                for a, i in enumerate(range(ix[:, 0].min(), ix[:, 0].max() + line, line)):
                    i = min(i, P.shape[0] - 1)
                    js = np.where(zone[i])[0]
                    if not len(js):
                        continue
                    for seg in np.split(js, np.where(np.diff(js) > 1)[0] + 1):
                        seg = seg if a % 2 == 0 else seg[::-1]
                        run.append([(i, j, level[i, j]) for j in seg])
                S.copy()
                for seg in run:
                    path = []
                    for i, j, zz in seg:
                        a, b = max(i - T.shape[0] // 2, 0), min(i + T.shape[0] // 2 + 1, P.shape[0])
                        c, d = max(j - T.shape[0] // 2, 0), min(j + T.shape[0] // 2 + 1, P.shape[1])
                        w = (
                            T[
                                a - i + T.shape[0] // 2 : b - i + T.shape[0] // 2,
                                c - j + T.shape[0] // 2 : d - j + T.shape[0] // 2,
                            ]
                            + zz
                        )
                        v = S[a:b, c:d]
                        if np.any(w < v - 1e-9):
                            path.append((i, j, zz))
                            S[a:b, c:d] = np.minimum(v, w)
                        elif len(path) > 1:
                            moves.append(path)
                            path = []
                        else:
                            path = []
                    if path:
                        moves.append(path)
        M = [[[o[0] + (i + 0.5) * h, o[1] + (j + 0.5) * h, z] for i, j, z in p] for p in moves]
        cut = sum(math.dist(a, b) for p in M for a, b in zip(p, p[1:]))
        out.append(
            {
                "tool": t.get("id"),
                "regions": n,
                "passes": M,
                "cutting_length_mm": cut,
                "removed_mm3": before - float((S - goal).sum() * h * h),
                "left_mm3": float((S - goal).sum() * h * h),
                "max_left_mm": float((S - goal).max()),
                "unreachable_cells": int((reach - goal > tol).sum()),
            }
        )
    worst = float((S - goal).min())
    return {
        "tools": out,
        "stock": S,
        "gouge_mm": max(0.0, -worst),
        "finished_within_tolerance": bool((S - goal <= tol).all()),
        "cells_left": int((S - goal > tol).sum()),
        "safe_height_mm": safe,
        "removed_total_mm3": float((S0 - S).sum() * h * h),
        "scope": "three-axis height map; undercuts are not represented and features smaller than a cell can be missed",
        "qualified_for_machine": False,
    }
