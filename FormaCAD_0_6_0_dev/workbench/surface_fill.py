"""Closing an open region between trimmed faces with a tangent- or curvature-continuous surface."""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from .core import require, number, integer, vector, InputError
from .identity import named_build


def fill_region(document, remove_faces, continuity="G1", guide_points=(), samples=24, smooth_below_deg=5):
    """Remove named faces and close the hole with one surface that follows all neighbouring trimmed faces.

    Any number of boundary edges is allowed. Join quality is measured on the result, not taken from the kernel.
    """
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.GeomAbs import GeomAbs_C0, GeomAbs_G1, GeomAbs_G2
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS

    require(continuity in ("G0", "G1", "G2"), "Continuity")
    s = named_build(document)
    require(remove_faces and all(k in s.names for k in remove_faces), "Unknown face name")
    gone = [f for k in remove_faces for f in s.names[k]]
    rest = [f for f in s.shape.Faces() if not any(f.wrapped.IsSame(g.wrapped) for g in gone)]
    require(rest, "No faces are left")
    edges = []
    for g in gone:
        for e in g.Edges():
            n = [f for f in rest if any(e.wrapped.IsSame(q.wrapped) for q in f.Edges())]
            if n:
                # the wanted continuity holds only where the old face met its neighbour smoothly; real corners stay corners
                a = e.positionAt(0.5)
                x = g.normalAt(a)
                y = n[0].normalAt(a)
                edges.append(
                    (
                        e,
                        n[0],
                        math.degrees(math.acos(min(1, abs(x.dot(y)))))
                        < number(smooth_below_deg, "smooth edge limit", 0.1, 45),
                    )
                )
    require(2 <= len(edges) <= 60, "Region has no usable boundary")
    M = BRepOffsetAPI_MakeFilling(3, 15, 2, False, 1e-5, 1e-4, 1e-2, 0.1, 8, 9)
    C = {"G0": GeomAbs_C0, "G1": GeomAbs_G1, "G2": GeomAbs_G2}[continuity]
    for e, f, soft in edges:
        if continuity == "G0" or not soft:
            M.Add(e.wrapped, GeomAbs_C0)
        else:
            M.Add(e.wrapped, f.wrapped, C)
    for p in guide_points:
        M.Add(gp_Pnt(*vector(p, 3, "guide point")))
    try:
        M.Build()
    except Exception as exc:
        raise InputError("The kernel could not fill this region") from exc
    require(M.IsDone(), "The kernel could not fill this region")
    new = cq.Shape.cast(M.Shape()).Faces()
    require(len(new) == 1, "Filling gave several faces")
    F = new[0]
    BRep_Tool.Surface_s(F.wrapped)

    def props(face, p):
        q = BRep_Tool.Surface_s(face.wrapped)
        j = GeomAPI_ProjectPointOnSurf(p, q)
        u, v = j.LowerDistanceParameters()
        l = GeomLProp_SLProps(q, u, v, 2, 1e-9)
        n = l.Normal()
        return j.LowerDistance(), np.array([n.X(), n.Y(), n.Z()]), l

    gap = ang = cur = 0.0
    for e, f, soft in edges:
        for t in np.linspace(0.03, 0.97, integer(samples, "samples", 5, 200)):
            a = e.positionAt(float(t))
            p = gp_Pnt(a.x, a.y, a.z)
            d1, n1, l1 = props(F, p)
            d2, n2, l2 = props(f, p)
            gap = max(gap, d1)
            if not soft:
                continue
            ang = max(ang, math.degrees(math.acos(min(1, abs(float(n1 @ n2))))))
            t_ = e.tangentAt(float(t))
            c = np.cross(n1, [t_.x, t_.y, t_.z])
            c /= np.linalg.norm(c)
            k = []
            for l in (l1, l2):
                x, y = (
                    np.array([l.D1U().X(), l.D1U().Y(), l.D1U().Z()]),
                    np.array([l.D1V().X(), l.D1V().Y(), l.D1V().Z()]),
                )
                n = l.Normal()
                n = np.array([n.X(), n.Y(), n.Z()])
                sg = 1 if n @ n1 > 0 else -1
                h = [np.array([q.X(), q.Y(), q.Z()]) @ n for q in (l.D2U(), l.DUV(), l.D2V())]
                I = np.array([[x @ x, x @ y], [x @ y, y @ y]])
                w = np.linalg.solve(I, [c @ x, c @ y])
                k.append(sg * float(w @ np.array([[h[0], h[1]], [h[1], h[2]]]) @ w))
            cur = max(cur, abs(k[0] - k[1]))
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid

    w = BRepBuilderAPI_Sewing(max(1e-4, 3 * gap))
    [w.Add(f.wrapped) for f in rest + [F]]
    w.Perform()
    sh = cq.Shape.cast(w.SewedShape()).Shells()
    solid = None
    if len(sh) == 1 and w.NbFreeEdges() == 0:
        k = cq.Shape.cast(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sh[0].wrapped)).Shape())
        solid = k if k.isValid() else None
    from .cad import mesh

    limit = {"G0": 180, "G1": 1.0, "G2": 1.0}[continuity]
    ok = gap <= 0.01 and ang <= limit and solid is not None and (continuity != "G2" or cur <= 0.01)
    return {
        "accepted": ok,
        "continuity": continuity,
        "boundary_edges": len(edges),
        "smooth_edges": sum(q[2] for q in edges),
        "max_gap_mm": gap,
        "max_angle_deg": ang,
        "max_curvature_jump_per_mm": cur,
        "closed_solid": solid is not None,
        "volume_mm3": abs(solid.Volume()) if solid is not None else None,
        "mesh": mesh(solid) if solid is not None else None,
        "scope": "measured at points along every boundary edge; appearance needs a surface designer",
    }
