"""Manufacturing process planning, multi-tool posting and stock verification."""

from __future__ import annotations
from copy import deepcopy
import math
import numpy as np
import cadquery as cq
from .core import require, number, integer, vector, digest
from .cam import path_plan, box
from .cad import build
from .nc import post, verify


def select_tool(feature, tools):
    """Choose a feasible cutter with documented geometric machining constraints."""
    require(isinstance(tools, list) and 1 <= len(tools) <= 100, "Tool library size")
    kind = feature["strategy"]
    depth = number(feature["depth_mm"], "depth", 0.001, 1000)
    width = number(feature["width_mm"], "width", 0.001, 1000)
    candidates = []
    for t in tools:
        dia = number(t["diameter_mm"], "diameter", 0.01, 1000)
        length = number(t["flute_mm"], "flute", 0.01, 2000)
        if length + 1e-8 < depth:
            continue
        if kind == "drill":
            if t["kind"] != "drill" or abs(dia - width) > 1e-5:
                continue
        elif t["kind"] != "flat_end" or dia > width / 2:
            continue
        candidates.append((dia, t))
    require(bool(candidates), "No compatible tool")
    return max(candidates, key=lambda p: p[0])[1]


def multi_tool(job, tools):
    """Consecutive setups with explicit tool changes and independent posted-code screening."""
    require(isinstance(tools, list) and 1 <= len(tools) <= 100, "Tool library size")
    lookup = {}
    for t in tools:
        tid = integer(t["id"], "tool ID", 1, 9999)
        require(tid not in lookup, "Duplicate tool ID")
        lookup[tid] = t
    ops = job["operations"]
    require(1 <= len(ops) <= 100, "Operation count")
    moves = []
    screens = []
    summaries = []
    current = None
    for i, op in enumerate(ops):
        tool = lookup.get(op["tool"])
        require(tool is not None, "Unknown operation tool")
        sub = deepcopy(job)
        sub["operations"] = [{k: v for k, v in op.items() if k != "tool"}]
        diameter = number(tool["diameter_mm"], "tool diameter", 0.01, 1000)
        sub.update(
            tool_diameter=diameter,
            tool_length=number(tool["length_mm"], "tool length", 0.01, 2000),
            holder_radius=number(tool["holder_radius_mm"], "holder radius", diameter / 2, 1000),
            holder_length=number(tool.get("holder_length_mm", 30), "holder length", 0.01, 2000),
            feed=number(tool["feed_mm_min"], "tool feed", 1, 100000),
            rpm=number(tool["rpm"], "rpm", 1, 100000),
        )
        result = path_plan(sub)
        screens.append(result["geometric_screen_pass"])
        summaries.append(
            {"operation": i, "tool": op["tool"], "move_count": len(result["moves"]), "issues": result["issues"]}
        )
        start = tuple(result["start"]) + (0, 0, 0)
        if current != start:
            moves.append({"kind": "rapid", "end": start, "tool": op["tool"], "rpm": sub["rpm"]})
        for m in result["moves"]:
            moves.append(
                {
                    "kind": "rapid" if m["kind"] == "rapid" else "feed",
                    "end": tuple(m["end"]) + (0, 0, 0),
                    "tool": op["tool"],
                    "rpm": sub["rpm"],
                    "feed": m["feed"],
                }
            )
        current = moves[-1]["end"]
    program = post(moves) if all(screens) else None
    screen = None
    if program:
        machine = {"xyz": job["machine"], "rapid_mm_min": job.get("rapid", 3000)}
        envelopes = {
            str(t["id"]): {
                "radius_mm": t["diameter_mm"] / 2,
                "length_mm": t["length_mm"],
                "holder_radius_mm": t["holder_radius_mm"],
            }
            for t in tools
        }
        screen = verify(program, machine, job.get("fixtures", []), envelopes, start=moves[0]["end"])
    return {
        "operations": summaries,
        "move_count": len(moves),
        "program_preview": program if screen and screen["screen_pass"] else None,
        "posted_code_screen": screen,
        "screen_pass": all(screens) and bool(screen and screen["screen_pass"]),
        "qualified_for_machine": False,
        "job_sha256": digest(job),
    }


def exact_stock(document, job, plan, max_segments=160):
    """Exact solid subtraction of swept vertical flat-end cutter for linear motions.
    Tracks remaining stock and potential overcut against the target B-rep. Does not
    model tool deflection, dynamic limits, controller compensation, or machine motion.
    """
    reference = path_plan(job)
    require(reference["geometric_screen_pass"] is True, "Reject failed toolpath")
    require(digest(plan) == digest(reference), "Supplied toolpath differs from independently regenerated plan")
    plan = reference
    max_segments = integer(max_segments, "Boolean segment budget", 1, 2000)
    target, _ = build(document["features"], document.get("parameters"))
    lo, hi = box(job["stock"], "stock")
    stock = cq.Solid.makeBox(*(b - a for a, b in zip(lo, hi)), cq.Vector(*lo))
    initial = stock.Volume()
    r = number(job["tool_diameter"], "diameter", 0.01, 1000) / 2
    prev = tuple(plan["start"])
    segments = 0
    for m in plan["moves"]:
        end = tuple(m["end"])
        if m["kind"] == "cut":
            segments += 1
            require(segments <= max_segments, "Exact stock boolean budget")
            x0, y0, z0 = prev
            x1, y1, z1 = end
            z = min(z0, z1)
            height = max(0, hi[2] - z)
            if height > 1e-8:
                require(
                    abs(z0 - z1) < 1e-7 or math.hypot(x1 - x0, y1 - y0) < 1e-7,
                    "Ramped cutting requires a different swept-volume solver",
                )
                a = cq.Solid.makeCylinder(r, height, cq.Vector(x0, y0, z))
                b = cq.Solid.makeCylinder(r, height, cq.Vector(x1, y1, z))
                dx = x1 - x0
                dy = y1 - y0
                dist = math.hypot(dx, dy)
                sweep = a
                if dist > 1e-8:
                    bridge = (
                        cq.Solid.makeBox(dist, 2 * r, height, cq.Vector(0, -r, z))
                        .rotate((0, 0, 0), (0, 0, 1), math.degrees(math.atan2(dy, dx)))
                        .translate((x0, y0, 0))
                    )
                    sweep = sweep.fuse(b, bridge)
                stock = stock.cut(sweep)
                require(stock.isValid(), "Invalid result during stock Boolean")
        prev = end
    overcut = target.cut(stock).Volume()
    excess = stock.cut(target).Volume()
    tol = number(job.get("volume_tolerance_mm3", 0.001), "volume tolerance", 1e-9, 1000)
    return {
        "initial_mm3": initial,
        "remaining_mm3": stock.Volume(),
        "removed_mm3": initial - stock.Volume(),
        "overcut_mm3": overcut,
        "excess_mm3": excess,
        "overcut_pass": overcut <= tol,
        "finished_shape_pass": overcut <= tol and excess <= tol,
        "segments": segments,
        "qualified_for_machine": False,
        "method": "analytic vertical flat-end swept solid subtraction",
    }


def indexed_kinematics(points, tool_length, limits, initial=None):
    """Inverse TCP for an ideal calibrated A/C swivel head; continuous branch choice.
    Tool axis = Rz(C) Rx(A) e_z. Machine reference point = TCP + L*axis.
    This coordinate convention must match actual machine calibration independently.
    """
    require(isinstance(points, list) and 1 <= len(points) <= 20000, "Pose count")
    length = number(tool_length, "tool length", 0.01, 2000)
    al, ah = vector(limits["A"], 2, "A limits", -360, 360)
    cl, ch = vector(limits["C"], 2, "C limits", -1080, 1080)
    require(al <= ah and cl <= ch, "Inverted rotary limits")
    previous = np.array(vector(initial or [0, 0], 2, "initial angles"))
    rows = []
    issues = []
    for i, row in enumerate(points):
        tcp = np.array(vector(row["tcp"], 3, "TCP"))
        n = np.array(vector(row["axis"], 3, "tool axis", -1, 1))
        norm = np.linalg.norm(n)
        require(norm > 1e-8, "Zero tool axis")
        n /= norm
        a = math.degrees(math.acos(np.clip(n[2], -1, 1)))
        c = math.degrees(math.atan2(n[0], -n[1])) if abs(math.sin(math.radians(a))) > 1e-8 else float(previous[1])
        candidates = []
        for aa, cc in [(a, c), (-a, c + 180)]:
            for k in range(-4, 5):
                ccc = cc + 360 * k
                if al <= aa <= ah and cl <= ccc <= ch:
                    candidates.append(np.array([aa, ccc]))
        if not candidates:
            issues.append({"point": i, "issue": "no_rotary_solution"})
            continue
        angles = min(candidates, key=lambda x: np.linalg.norm(x - previous))
        previous = angles
        ra, rc = np.radians(angles)
        actual = np.array([math.sin(ra) * math.sin(rc), -math.sin(ra) * math.cos(rc), math.cos(ra)])
        err = float(np.linalg.norm(actual - n))
        require(err < 1e-6, "Inverse kinematics residual")
        origin = tcp + length * actual
        rows.append(
            {
                "point": i,
                "axes": [*origin.tolist(), float(angles[0]), 0.0, float(angles[1])],
                "axis": actual.tolist(),
                "residual": err,
            }
        )
    return {
        "poses": rows,
        "issues": issues,
        "feasible": not issues,
        "qualified_for_machine": False,
        "convention": "ideal A/C head, Rz(C)Rx(A), pivot length only",
    }


def probing(nominal, observed):
    """Kabsch rigid registration and residual-based work-offset proposal."""
    a = np.array([vector(p, 3, "nominal") for p in nominal])
    b = np.array([vector(p, 3, "observed") for p in observed])
    require(a.shape == b.shape and 3 <= len(a) <= 10000, "Probe correspondence size")
    ac = a.mean(axis=0)
    bc = b.mean(axis=0)
    require(np.linalg.matrix_rank(a - ac) >= 2, "Probe points must not be collinear")
    u, s, vt = np.linalg.svd((a - ac).T @ (b - bc))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    t = bc - r @ ac
    err = np.linalg.norm((r @ a.T).T + t - b, axis=1)
    return {
        "rotation": r.tolist(),
        "translation_mm": t.tolist(),
        "rms_mm": float(np.sqrt(np.mean(err * err))),
        "max_error_mm": float(err.max()),
        "scope": "offline work-offset estimate; no automatic write to machine",
    }
