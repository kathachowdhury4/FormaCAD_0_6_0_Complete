"""Exact proof of a job with several setups: remove the material, carry it to the next setup, compare with the part."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .core import InputError, clean, digest, number, require
from .part_plan import TURN, setup_jobs
from .part_view import turn_matrix, view_of
from .program import Grid, cut_height_map, job_tools, plan_program, tap_operations
from .solid_stock import REAL_THICKNESS, Solid, compare, heights, packed, placed, solid_of_shape, swept

GRID_CELLS = 60_000


def _blank_solid(job: dict) -> Solid:
    """The raw material in the coordinates of the part."""
    lo, hi = (np.array(v, float) for v in (job.get("blank") or job["stock"]))
    require(bool((hi > lo).all()), "The blank needs increasing limits")
    block = Solid.cube(tuple(hi - lo)).translate(tuple(lo))
    first = (job.get("setups") or [{}])[0].get("axis")
    return placed(block, turn_matrix(first).T) if first and job.get("blank") else block


def _nearest_face(view, box: list) -> str:
    """Name of the face next to the middle of a piece."""
    import cadquery as cq

    middle = cq.Vertex.makeVertex(*np.mean(box, axis=0).tolist())
    from .part_features import named_faces

    return min(named_faces(view), key=lambda r: r.face.distance(middle)).key


def _piece_rows(view, rows: list[dict]) -> list[dict]:
    return [
        {
            "volume_mm3": r["volume_mm3"],
            "thickness_mm": r["thickness_mm"],
            "box": r["box"],
            "near": _nearest_face(view, r["box"]) if k < 12 else "",
        }
        for k, r in enumerate(rows)
    ]


def _start_heights(stock: Solid, job: dict) -> dict:
    """Upper and lower side of the material at the start of a setup, for the picture and the height check."""
    import base64

    (x0, y0, z0), (x1, y1, _) = job["stock"]
    cell = max(np.sqrt((x1 - x0) * (y1 - y0) / GRID_CELLS), max(x1 - x0, y1 - y0) / 420)
    nx, ny = max(2, int(np.ceil((x1 - x0) / cell - 1e-9))), max(2, int(np.ceil((y1 - y0) / cell - 1e-9)))
    x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    y = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    top, bottom = heights(stock, x, y, z0)
    pack = lambda a: base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode("ascii")
    return {"grid": [nx, ny], "top": pack(top), "bottom": pack(bottom)}


def _findings(job: dict, plan: dict, stock: Solid) -> list[dict]:
    """Rapid moves through material, cuts deeper than the cutting edge and contact of the holder, from the carried material."""
    if any("axis" in m for m in plan["moves"]) or not plan["moves"]:
        return []
    grid = Grid.for_job(job, None)
    x = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.cell
    y = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.cell
    top, _ = heights(stock, x, y, grid.low)
    return cut_height_map(plan, job_tools(job), grid, top, 0.05, tap_operations(job))[0]


def plan_proof(
    job: dict, tolerance_mm3: float = 1.0, meshes: bool = True, tick: Callable[[], None] = lambda: None
) -> dict:
    """Run all setups on one solid. Threads are left out, because the part model has no thread shape."""
    limit = number(tolerance_mm3, "volume tolerance", 0, 1e6)
    require(isinstance(job, dict) and isinstance(job.get("part"), dict), "The proof needs the part model")
    base = {**job["part"], "features": [f for f in job["part"]["features"] if f.get("id") != TURN]}
    view = view_of(base)
    part = solid_of_shape(view.shape)
    stock = _blank_solid(job)
    begin = stock.volume()
    require((part - stock).volume() <= limit + 1e-6 * part.volume(), "The part is not inside the blank")
    rows, threads = [], 0
    for one in setup_jobs(job):
        turn = turn_matrix(one.get("axis") or (0, 0, 1))
        plan = plan_program(one)
        errors = [f"{o['name']}: {o['error']}" for o in plan["operations"] if o["error"]]
        ops = one["operations"]
        taps = {k for k, o in enumerate(ops) if o.get("cycle") == "tap" and o.get("enabled", True) is not False}
        threads += len(taps)
        local = placed(stock, turn)
        start = _start_heights(local, one) if meshes else None
        findings = _findings(one, plan, local)
        top = max(local.bounding_box()[5], one["stock"][1][2])
        # moves of a tap stay in the list, so that the next move starts at the right place
        moves = [{**m, "kind": "rapid"} if m["operation"] in taps else m for m in plan["moves"]]
        cuts = swept(moves, plan["start"], job_tools(one), top, tick)
        removed = {}
        for op, solid in cuts.items():
            before = local.volume()
            local = local - solid
            removed[str(op)] = before - local.volume()
            tick()
        stock = placed(local, turn.T)
        rows.append(
            {
                "id": one.get("setup"),
                "seconds": plan["seconds"],
                "tool_changes": plan["tool_changes"] + 1 if plan["moves"] else 0,
                "issues": plan["issue_count"],
                "errors": errors,
                "findings": findings[:200],
                "finding_count": len(findings),
                "removed_mm3": removed,
                "start": start,
            }
        )
    result = compare(stock, part)
    skin = (part.surface_area()) * 0.002
    over, rest = result["overcut_real_mm3"], result["remaining_real_mm3"]
    found = {
        "setups": rows,
        "seconds": sum(r["seconds"] for r in rows),
        "blank_mm3": begin,
        "part_mm3": view.shape.Volume(),
        "removed_mm3": begin - stock.volume(),
        "remaining_mm3": result["remaining_mm3"],
        "overcut_mm3": result["overcut_mm3"],
        "remaining_real_mm3": rest,
        "overcut_real_mm3": over,
        "rest_pieces": _piece_rows(view, result["real_rest"]),
        "overcut_pieces": _piece_rows(view, result["real_overcut"]),
        "smallest_real_thickness_mm": REAL_THICKNESS,
        "skin_mm3": skin,
        "no_overcut": over <= limit,
        "finished": over <= limit and rest <= limit,
        "programs_ok": all(not r["issues"] and not r["errors"] and not r["findings"] for r in rows),
        "threads_left_out": threads,
        "job_sha256": digest(job),
        "qualified_for_machine": False,
        "scope": "exact sweep of each tool through a solid blank; arcs are drawn with chords of a few thousandths, "
        "so skins thinner than the limit do not count; bending and heat are not included",
    }
    if meshes:
        found["result"] = packed(stock)
        found["rest"] = packed(_only(result["real_rest"]))
        found["overcut"] = packed(_only(result["real_overcut"]))
    return clean(found)


def _only(rows: list[dict]) -> Solid:
    from .solid_stock import join

    return join([r["solid"] for r in rows])


__all__ = ["InputError", "plan_proof"]
