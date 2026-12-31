"""Feature-to-operation links that survive model revisions (uses persistent face names)."""

from __future__ import annotations
from .core import require, digest
from .identity import named_build, resolve_references


def bind_operations(document, operations, tools, fixtures, stock):
    """Store with every operation the faces it machines and fingerprints of all its inputs."""
    s = named_build(document)
    rows = []
    require(isinstance(operations, list) and 1 <= len(operations) <= 300, "Operation list")
    for o in operations:
        require(o["tool"] in tools, f"Unknown tool {o['tool']}")
        refs = o["faces"]
        require(refs and all(r in s.names for r in refs), f"Operation {o['id']} refers to a missing face")
        rows.append(
            {
                "id": o["id"],
                "strategy": o["strategy"],
                "faces": refs,
                "datum": o.get("datum"),
                "tool": o["tool"],
                "parameters": o.get("parameters", {}),
                "after": o.get("after", []),
                "tool_sha256": digest(tools[o["tool"]]),
            }
        )
        require(o.get("datum") is None or o["datum"] in s.names, "Datum face missing")
    ids = [r["id"] for r in rows]
    require(
        len(set(ids)) == len(ids) and all(a in ids for r in rows for a in r["after"]), "Operation identifiers and order"
    )
    return {
        "model_sha256": digest(document),
        "operations": rows,
        "fixtures_sha256": digest(fixtures),
        "stock_sha256": digest(stock),
    }


def update_operations(before, after, binding, tools, fixtures, stock, released_program_sha256=None):
    """Decide for each operation: reuse, regenerate, or stop for an unresolved face."""
    require(binding["model_sha256"] == digest(before), "Binding belongs to another model revision")
    refs = sorted({r for o in binding["operations"] for r in o["faces"] + ([o["datum"]] if o["datum"] else [])})
    res = resolve_references(before, after, refs)
    st = {q["reference"]: q["status"] for q in res["references"]}
    new = named_build(after)
    fx = digest(fixtures) != binding["fixtures_sha256"]
    sk = digest(stock) != binding["stock_sha256"]
    out = []
    state = {}
    for o in _ordered(binding["operations"]):
        why = []
        stop = []
        for r in o["faces"] + ([o["datum"]] if o["datum"] else []):
            if st[r] == "modified":
                why.append(f"face {r} changed" if r != o["datum"] else f"datum {r} changed")
            elif st[r] in ("split", "merged"):
                why.append(f"face {r} was {st[r]}")
            elif st[r] != "unchanged":
                stop.append(f"face {r}: {st[r]}")
        if o["tool"] not in tools:
            stop.append(f"tool {o['tool']} missing")
        elif digest(tools[o["tool"]]) != o["tool_sha256"]:
            why.append("tool changed")
        if fx:
            why.append("fixture changed: clearance must be checked again")
        if sk:
            why.append("stock changed")
        up = [a for a in o["after"] if state[a] != "reuse"]
        if up:
            why.append("remaining stock depends on " + ", ".join(up))
        state[o["id"]] = "blocked" if stop else ("regenerate" if why else "reuse")
        out.append(
            {
                "id": o["id"],
                "action": state[o["id"]],
                "reasons": stop + why,
                "faces_now": {r: len(new.names.get(r, [])) for r in o["faces"]},
            }
        )
    clean = all(v == "reuse" for v in state.values()) and digest(before) == digest(after)
    return {
        "operations": out,
        "summary": {k: sum(v == k for v in state.values()) for k in ("reuse", "regenerate", "blocked")},
        "unmachined_new_faces": res["new_faces"],
        "released_program_valid": bool(released_program_sha256) and clean,
        "new_verification_required": not clean,
        "face_status": st,
        "after_sha256": digest(after),
    }


def _ordered(ops):
    by = {o["id"]: o for o in ops}
    done = []
    seen = {}

    def go(k):
        if seen.get(k) == 2:
            return
        require(seen.get(k) != 1, "Operations depend on each other in a cycle")
        seen[k] = 1
        for a in by[k]["after"]:
            go(a)
        seen[k] = 2
        done.append(by[k])

    for k in by:
        go(k)
    return done


def regenerate_holes(after, operations, update):
    """New drilling positions for hole operations that were marked for regeneration."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    s = named_build(after)
    act = {o["id"]: o["action"] for o in update["operations"]}
    rows = []
    for o in operations:
        if o["strategy"] != "drill" or act.get(o["id"]) != "regenerate":
            continue
        holes = []
        for r in o["faces"]:
            for f in s.names[r]:
                require(f.geomType() == "CYLINDER", f"{r} is not a hole")
                c = BRepAdaptor_Surface(f.wrapped).Cylinder()
                b = f.BoundingBox()
                p, d = c.Axis().Location(), c.Axis().Direction()
                require(abs(d.Z()) > 1 - 1e-9, "Hole axis is not vertical; an indexed setup is needed")
                holes.append(
                    {
                        "face": r,
                        "center": [p.X(), p.Y()],
                        "diameter_mm": 2 * c.Radius(),
                        "z_top": b.zmax,
                        "z_bottom": b.zmin,
                    }
                )
        rows.append({"id": o["id"], "holes": holes, "verified": False})
    return {"operations": rows, "scope": "proposed geometry; path verification and approval still needed"}
