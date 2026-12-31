"""Versioned CAD-to-CAM handoff for explicit box-stock planar features."""

from .cad import build, properties, resolve_parameters
from .core import require, number, digest, integer, vector
import math


def create_handoff(document, tool_diameter=None, feed=300, rpm=3000):
    model, history = build(document["features"], document.get("parameters"))
    features = resolve_parameters(document["features"], document.get("parameters"))
    base = features[0]
    require(
        base["op"] == "base" and base["shape"]["type"] == "box",
        "Automatic handoff requires a box stock and planar machining features",
    )
    shape = base["shape"]
    at = shape.get("at", [0, 0, 0])
    x, y, z = at
    w, d, h = shape["width"], shape["depth"], shape["height"]
    top = z + h
    ops = []
    unsupported = []
    diameters = []
    for i, f in enumerate(features[1:], 1):
        if f.get("suppressed", False):
            continue
        p = f.get("shape", {})
        pos = p.get("at", [0, 0, 0])
        op = f.get("op")
        if (
            op == "feature_pattern"
            and f.get("combine", "cut") == "cut"
            and p.get("type") == "cylinder"
            and abs(pos[2] + p.get("height", 0) - top) < 1e-6
        ):
            count = integer(f["count"], "pattern count", 1, 100)
            centers = []
            if f.get("layout", "linear") == "linear":
                dx, dy, dz = vector(f["pitch"], 3, "pitch")
                if abs(dz) < 1e-9:
                    centers = [[pos[0] + j * dx, pos[1] + j * dy] for j in range(count)]
            elif f.get("layout") == "circular":
                ax, ay, az = vector(f.get("axis", [0, 0, 1]), 3, "axis")
                if abs(ax) + abs(ay) < 1e-9 and abs(az) > 1e-9:
                    ox, oy, _ = vector(f.get("origin", [0, 0, 0]), 3, "origin")
                    step = math.radians(
                        number(f.get("step_deg", 360 / count), "angular pitch", -360, 360)
                    ) * math.copysign(1, az)
                    centers = [
                        [
                            ox + (pos[0] - ox) * math.cos(j * step) - (pos[1] - oy) * math.sin(j * step),
                            oy + (pos[0] - ox) * math.sin(j * step) + (pos[1] - oy) * math.cos(j * step),
                        ]
                        for j in range(count)
                    ]
            if centers:
                diam = 2 * p["radius"]
                diameters.append(diam)
                ops.append(
                    {
                        "feature_id": f.get("id", i),
                        "strategy": "drill",
                        "holes": centers,
                        "depth": pos[2],
                        "stepdown": max(0.1, p["height"] / 3),
                        "required_diameter": diam,
                    }
                )
                continue
        if op != "cut" or p.get("type") not in ("cylinder", "box") or abs(pos[2] + p.get("height", 0) - top) > 1e-6:
            unsupported.append(f.get("id", i))
            continue
        if p["type"] == "cylinder":
            diam = 2 * p["radius"]
            diameters.append(diam)
            ops.append(
                {
                    "feature_id": f.get("id", i),
                    "strategy": "drill",
                    "holes": [pos[:2]],
                    "depth": pos[2],
                    "stepdown": max(0.1, p["height"] / 3),
                    "required_diameter": diam,
                }
            )
        else:
            a, b = pos[:2]
            u, v = p["width"], p["depth"]
            ops.append(
                {
                    "feature_id": f.get("id", i),
                    "strategy": "zigzag",
                    "boundary": [[a, b], [a + u, b], [a + u, b + v], [a, b + v]],
                    "depth": pos[2],
                    "stepdown": max(0.1, p["height"] / 3),
                }
            )
    require(bool(ops), "No supported machining features")
    dia = number(
        tool_diameter if tool_diameter is not None else (diameters[0] if diameters else min(w, d) / 10),
        "tool diameter",
        0.01,
        500,
    )
    require(all(abs(v - dia) < 1e-6 for v in diameters), "Different hole diameters require separate tool jobs")
    return {
        "schema": "forma-cadcam-handoff-1",
        "source_model_sha256": digest(document),
        "source_properties": properties(model),
        "unplanned_feature_ids": unsupported,
        "complete": not unsupported,
        "job": {
            "name": document.get("name", "CAD handoff"),
            "source_model_sha256": digest(document),
            "stock": [[x, y, z], [x + w, y + d, top]],
            "machine": [[x - 50, y - 50, z - 30], [x + w + 50, y + d + 50, top + 100]],
            "tool_diameter": dia,
            "tool_length": h + 20,
            "holder_length": 30,
            "holder_radius": dia,
            "safe_z": top + 10,
            "rapid": 1500,
            "feed": feed,
            "rpm": rpm,
            "operations": ops,
            "fixtures": [],
        },
        "scope": "synthetic proposed setup, machine/workholding and full stock validation mandatory",
    }


def reconcile_handoff(before, after, job, regenerate=False):
    """Fail closed on stale CAD source revision; proposed replacement remains unapproved."""
    from .cad_engineering import model_difference
    from .cam import path_plan, box, inside

    require(job.get("source_model_sha256") == digest(before), "Job does not bind to supplied original model")
    change = model_difference(before, after)
    revision_changed = digest(before) != digest(after)
    result = {
        "source_changed": revision_changed,
        "geometry_change": change,
        "existing_plan_usable": not revision_changed,
        "replacement": None,
        "promoted": False,
    }
    if not revision_changed:
        return result
    if regenerate is True:
        proposal = create_handoff(
            after, tool_diameter=job.get("tool_diameter"), feed=job.get("feed", 300), rpm=job.get("rpm", 3000)
        )
        # Preserve actual setup constraints rather than silently using the synthetic defaults.
        for key in ("stock", "machine", "safe_z", "tool_length", "holder_length", "holder_radius", "rapid", "fixtures"):
            if key in job:
                proposal["job"][key] = job[key]
        require(proposal["complete"], "Replacement contains unplanned features")
        stock = box(proposal["job"]["stock"], "original stock")
        require(
            all(inside(p, stock) for p in proposal["source_properties"]["bounds_mm"]),
            "Changed target exceeds original stock",
        )
        plan = path_plan(proposal["job"])
        result["replacement"] = {"job": proposal["job"], "plan": plan, "requires_review": True}
    return result
