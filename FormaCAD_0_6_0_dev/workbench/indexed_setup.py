"""Add a setup for one more tool direction: the rotary axes turn the part (3+2), or the part is clamped again."""

from __future__ import annotations

import numpy as np

from .core import clean, require, vector
from .cutting_data import ToolBox, material, spindle_of
from .machine_model import Machine
from .part_features import named_faces
from .part_plan import (
    SETUP_KEYS,
    Setup,
    TURN,
    _blank,
    _setup_name,
    _turn_feature,
    read_side,
    setup_jobs,
    turned_part,
    write_setup,
)
from .part_view import turn_matrix


def _with_setups(job: dict) -> dict:
    """An older job with one setup in the form with a list of setups."""
    if job.get("setups"):
        return job
    row = {
        "id": "s1",
        "name": "Setup 1, from above",
        "axis": [0, 0, 1],
        "turn": None,
        **{k: job.get(k, []) for k in SETUP_KEYS},
    }
    return {**job, "setups": [row], "setup": "s1", "blank": job.get("blank") or job["stock"]}


def _done(part: dict, rows: list[dict]) -> set[str]:
    """Faces that the present setups can finish."""
    out: set[str] = set()
    for r in rows:
        if any(o.get("enabled", True) is not False for o in r["operations"]):
            out |= read_side(part, r["axis"]).faces
    return out


def add_setup(job: dict, direction: list, kind: str = "rotary", with_operations: bool = True) -> dict:
    """A new setup whose tool direction is given in the coordinates of the open setup."""
    require(kind in ("rotary", "clamp"), "A setup is either rotary or clamp")
    require(isinstance(job, dict) and isinstance(job.get("part"), dict), "The setup needs the part model")
    job = _with_setups(job)
    open_row = next(r for r in job["setups"] if r["id"] == job["setup"])
    n = np.array(vector(direction, 3, "tool direction", -1e6, 1e6))
    require(np.linalg.norm(n) > 1e-9, "The tool direction needs a length")
    n = turn_matrix(open_row["axis"]).T @ (n / np.linalg.norm(n))
    n = np.where(np.abs(n) < 1e-9, 0.0, n)
    n = n / np.linalg.norm(n)
    axis = tuple(float(v) for v in n)
    require(
        not any(np.allclose(r["axis"], axis, atol=1e-6) for r in job["setups"]),
        "There is already a setup with this tool direction",
    )
    rows = [
        {**r, "operations": q["operations"], **{k: q[k] for k in SETUP_KEYS}}
        for r, q in zip(job["setups"], setup_jobs(job))
    ]
    clamped, place = _clamping(rows, job["setup"])
    angles = _angles(job, rows[clamped], axis) if kind == "rotary" else None
    place = place if kind == "rotary" else len(rows)
    base = {**job["part"], "features": [f for f in job["part"]["features"] if f.get("id") != TURN]}
    side = read_side(base, axis)
    setup = Setup(
        f"s{max(int(r['id'].lstrip('s') or 0) for r in rows) + 1}",
        side,
        _blank(side.view, 0.0, 0.0, 0.0),
        False,
        False,
        angles,
    )
    m = material(job.get("material", "aluminium"))
    box = ToolBox(m, spindle_of(job.get("spindle")))
    box.rows = [dict(t) for t in job["tools"]]
    if with_operations:
        write_setup(setup, box, _done(base, rows), 16.0)
    (x0, y0, z0), (x1, y1, z1) = setup.stock
    row = {
        "id": setup.id,
        "name": _setup_name(len(rows) + 1, setup),
        "kind": kind,
        "axis": list(axis),
        "turn": _turn_feature(axis),
        "angles": angles,
        "stock": setup.stock,
        "safe_z": round(z1 + 10, 3),
        "machine": [[x0 - 250, y0 - 250, z0 - 150], [x1 + 250, y1 + 250, z1 + 350]],
        "fixtures": [],
        "operations": setup.lines,
        "notes": setup.notes,
        "features": [f.row() for f in side.features],
    }
    faces = {q.key for q in named_faces(side.view)}
    return clean(
        {
            **job,
            "tools": box.rows,
            "setups": [*rows[:place], row, *rows[place:]],
            "setup": row["id"],
            "part": turned_part(job["part"], row["turn"]),
            "faces_not_reached": sorted(faces - _done(base, [*rows, {**row, "operations": [{}]}])),
            **{k: row[k] for k in SETUP_KEYS},
        }
    )


def _clamping(rows: list[dict], open_id: str) -> tuple[int, int]:
    """Clamped setup that the open one belongs to, and the place after its last rotary setup."""
    first = next(k for k, r in enumerate(rows) if r["id"] == open_id)
    while first > 0 and rows[first].get("kind", "clamp") == "rotary":
        first -= 1
    after = first + 1
    while after < len(rows) and rows[after].get("kind", "clamp") == "rotary":
        after += 1
    return first, after


def _angles(job: dict, clamped: dict, axis: tuple) -> dict:
    """Rotary positions for the new direction in the present clamping."""
    machine = Machine.read(job.get("machine_model"))
    require(bool(machine.axes), f"{machine.name} has no rotary axis; choose another machine or clamp the part again")
    direction = turn_matrix(clamped["axis"]) @ np.array(axis)
    found = machine.angles(direction)
    limits = ", ".join(f"{k} {machine.travel[k][0]:g} to {machine.travel[k][1]:g}°" for k in machine.axes)
    require(found is not None, f"{machine.name} cannot reach this direction ({limits})")
    return dict(zip(machine.axes, found))


__all__ = ["add_setup"]
