"""Assemblies for the 3D screen: placing, mates, dragging, collisions, exploded view and parts list.

An assembly is part of the project: ``parts`` holds the documents, ``components`` the placed copies and
``mates`` the relations between faces or edges, named as in the part.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .collision import ContactMesh, box_of, close_pairs, exact_collisions, meshes_meet, placed
from .core import InputError, integer, number, require, vector
from .mates import Anchor, Body, Mate, Mechanism, anchor_value
from .part_store import STORE, BuiltPart

LIMIT_COMPONENTS = 5000
LIMIT_MATES = 2000
_CONTACT: dict[str, ContactMesh] = {}


class Assembly:
    """The assembly of one request with its built parts."""

    def __init__(self, parts: dict, components: list, mates: list | None = None) -> None:
        require(isinstance(parts, dict) and 1 <= len(parts) <= 300, "An assembly needs 1 to 300 different parts")
        require(
            isinstance(components, list) and 1 <= len(components) <= LIMIT_COMPONENTS,
            f"An assembly needs 1 to {LIMIT_COMPONENTS} placed parts",
        )
        require(isinstance(mates or [], list) and len(mates or []) <= LIMIT_MATES, "Too many mates")
        used = OrderedDict((row.get("part"), None) for row in components)
        missing = [str(k) for k in used if k not in parts]
        require(not missing, f"Unknown part: {', '.join(missing[:5])}")
        self.parts: dict[str, BuiltPart] = {k: STORE.get(parts[k], f"Part {k}") for k in used}
        self.rows = components
        self.bodies = [Body.from_row(self._named(row), self.parts[row["part"]].centre) for row in components]
        self.part_of = {b.id: self.parts[row["part"]] for b, row in zip(self.bodies, components, strict=True)}
        self.mechanism = Mechanism(self.bodies, [self._mate(m) for m in mates or []], self._length())

    @staticmethod
    def _named(row: dict) -> dict:
        require(isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"], "A placed part needs a name")
        return row

    def _length(self) -> float:
        return max(p.size for p in self.parts.values()) / 2

    def _mate(self, row: dict) -> Mate:
        key = str(row.get("id", "mate"))
        ends = [row.get("a"), row.get("b")]
        for end in ends:
            require(isinstance(end, dict) and end.get("component") in self.part_of, f"Mate {key}: a part is missing")
        kind = row.get("kind")
        anchors = [anchor(self.part_of[end["component"]], end, key) for end in ends]
        value = anchor_value(row.get("value", 0), kind, key)
        return Mate(key, kind, ends[0]["component"], ends[1]["component"], *anchors, value, row.get("aligned"))

    # -- collisions ------------------------------------------------------------------------------
    def boxes(self) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        for body in self.bodies:
            low, high = np.array(self.part_of[body.id].facts["bounds_mm"])
            rows.append(box_of(low, high, body.turn, body.at))
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def quick_collisions(self, moved: set[str] | None = None) -> list[tuple[str, str]]:
        """Pairs that share material, tested on triangles. With ``moved`` only pairs with a moved part."""
        found = []
        for a, b in close_pairs(*self.boxes()):
            one, two = self.bodies[a], self.bodies[b]
            if moved is not None and one.id not in moved and two.id not in moved:
                continue
            if meshes_meet(
                contact_mesh(self.part_of[one.id]),
                (one.turn, one.at),
                contact_mesh(self.part_of[two.id]),
                (two.turn, two.at),
            ):
                found.append((one.id, two.id))
        return found

    def exact(self, seconds: float) -> dict:
        solids = [placed(self.part_of[b.id].shape, b.turn, b.at) for b in self.bodies]
        pairs = close_pairs(*self.boxes(), gap=-1e-6)
        result = exact_collisions(solids, pairs, seconds)
        name = lambda i: self.bodies[i].id
        return {
            "collisions": [{"a": name(a), "b": name(b), "volume_mm3": v} for a, b, v in result["hits"]],
            "not_checked": [[name(a), name(b)] for a, b in result["not_checked"]],
            "pairs_checked": result["checked"],
        }

    def places(self, names: list[str] | None = None) -> dict[str, dict]:
        rows = self.bodies if names is None else [self.mechanism.bodies[k] for k in names]
        return {b.id: b.place() for b in rows}


def contact_mesh(part: BuiltPart) -> ContactMesh:
    if part.sha256 not in _CONTACT:
        if len(_CONTACT) > 200:
            _CONTACT.clear()
        _CONTACT[part.sha256] = ContactMesh(part.shape, float(np.clip(part.size / 1000, 0.02, 0.3)))
    return _CONTACT[part.sha256]


def anchor(part: BuiltPart, end: dict, mate: str) -> Anchor:
    """Point and direction of a named face or edge."""
    if "edge" in end:
        return _edge_anchor(part, end["edge"], mate)
    row = next((f for f in part.scene["faces"] if f["name"] == end.get("face")), None)
    require(row is not None, f"Mate {mate}: the face {end.get('face')} is not on {part.name} any more")
    if row["type"] == "PLANE":
        return Anchor("plane", np.array(row["center"]), np.array(row["plane"]["normal"]))
    if row["type"] in ("CYLINDER", "CONE"):
        return Anchor("axis", np.array(row["axis_at"]), np.array(row["axis"]))
    if row["type"] == "SPHERE":
        return Anchor("point", np.array(row["axis_at"]), np.array([0.0, 0, 1]))
    raise InputError(f"Mate {mate}: choose a flat, round, conical or spherical face")


def _edge_anchor(part: BuiltPart, name: str, mate: str) -> Anchor:
    row = next((e for e in part.scene["edges"] if e["name"] == name), None)
    require(row is not None, f"Mate {mate}: the edge {name} is not on {part.name} any more")
    edge = next(e for n, e in part.solid.edges() if n == name)
    a, b = (np.array(edge.positionAt(t).toTuple()) for t in (0.0, 0.25))
    if row["type"] == "CIRCLE":
        centre = np.array(row["center"])
        normal = np.cross(a - centre, b - centre)
        if np.linalg.norm(normal) < 1e-9 * row["radius"] ** 2:
            normal = np.cross(a - centre, np.array(edge.positionAt(0.1).toTuple()) - centre)
        return Anchor("circle", centre, normal / np.linalg.norm(normal))
    require(row["type"] == "LINE", f"Mate {mate}: choose a straight or a round edge")
    return Anchor("axis", a, (b - a) / np.linalg.norm(b - a))


# -- workflows -----------------------------------------------------------------------------------
def solve_assembly(
    parts: dict, components: list, mates: list | None = None, exact_check: bool = True, seconds: float = 20
) -> dict[str, Any]:
    """Place all parts by their mates; report freedom, open mates, collisions, exploded places and the parts list."""
    require(type(exact_check) is bool, "exact_check must be true or false")
    work = Assembly(parts, components, mates)
    failed = work.mechanism.solve()
    freedom = work.mechanism.freedom()
    collisions = work.exact(number(seconds, "time for the collision check", 0.1, 60)) if exact_check else None
    return {
        "places": work.places(),
        "mates": [
            {"id": m.id, "ok": m.id not in failed, "off_mm": m.error_mm, "aligned": bool(m.aligned)}
            for m in work.mechanism.mates
        ],
        "solved": not failed,
        "freedom": freedom,
        "degrees_of_freedom": sum(row.get("group_count", 0) for row in freedom.values()),
        "collision_check": collisions,
        "explode": explode_ways(work),
        "parts_list": parts_list(work),
        "parts": {k: {"sha256": p.sha256, "name": p.name} for k, p in work.parts.items()},
    }


def drag_component(
    parts: dict,
    components: list,
    mates: list | None,
    component: str,
    grip: list,
    target: list,
    stop_at_contact: bool = False,
) -> dict[str, Any]:
    """Pull one point of a part. All mates stay true; parts that would share material are named."""
    work = Assembly(parts, components, mates)
    grip, target = np.array(vector(grip, 3, "grip")), np.array(vector(target, 3, "target"))
    body = work.mechanism.bodies.get(component)
    require(body is not None, "This part is not in the assembly")
    start, begin = work.mechanism._keep(list(work.mechanism.bodies)), body.point(grip)
    before = set(work.quick_collisions()) if stop_at_contact else set()
    names = work.mechanism.drag(component, grip, target)
    hits = work.quick_collisions(set(names))
    stopped = False
    if stop_at_contact and set(hits) - before:
        stopped, hits = True, _last_free(work, start, names, component, grip, begin, target, before)
    return {"places": work.places(names), "collisions": [list(p) for p in hits], "stopped": stopped}


def _last_free(work, start, names, component, grip, begin, target, before) -> list[tuple[str, str]]:
    """Halve the way until the part stands just in front of the contact."""
    low, high = 0.0, 1.0
    free = start
    for _ in range(9):
        middle = (low + high) / 2
        work.mechanism._restore(start)
        work.mechanism.drag(component, grip, begin + middle * (target - begin))
        if set(work.quick_collisions(set(names))) - before:
            high = middle
        else:
            low, free = middle, work.mechanism._keep(list(work.mechanism.bodies))
    work.mechanism._restore(free)
    return work.quick_collisions(set(names))


def explode_ways(work: Assembly) -> dict[str, list[float]]:
    """Shift of each part in a fully exploded view.

    A part leaves its neighbour along the common mate direction, on the side where it stands already.
    Parts without mates leave the middle of the assembly.
    """
    low, high = work.boxes()
    middle = {b.id: (low[i] + high[i]) / 2 for i, b in enumerate(work.bodies)}
    half = {b.id: (high[i] - low[i]) / 2 for i, b in enumerate(work.bodies)}
    heart = (low.min(axis=0) + high.max(axis=0)) / 2
    shift: dict[str, np.ndarray] = {b.id: np.zeros(3) for b in work.bodies if b.fixed}
    if not shift:
        shift[work.bodies[0].id] = np.zeros(3)
    links: dict[str, list[Mate]] = {}
    for m in work.mechanism.mates:
        links.setdefault(m.a, []).append(m)
        links.setdefault(m.b, []).append(m)
    queue = list(shift)
    while queue:
        host = queue.pop(0)
        for m in links.get(host, []):
            other = m.b if m.a == host else m.a
            if other in shift:
                continue
            pair = [q for q in links[host] if other in (q.a, q.b)]
            way = _way_out(work, host, pair, middle[other] - middle[host])
            inside = way @ (middle[host] - middle[other]) + np.abs(way) @ (half[host] + half[other])
            need = max(float(inside), 0.0) + 0.5 * float(np.abs(way) @ half[other])
            shift[other] = shift[host] + way * need
            queue.append(other)
    for name in middle:
        if name not in shift:
            way = middle[name] - heart
            shift[name] = way * 0.8 if np.linalg.norm(way) > 1e-6 else np.zeros(3)
    return {k: [float(q) for q in v] for k, v in shift.items()}


def _way_out(work: Assembly, host: str, mates: list[Mate], offset: np.ndarray) -> np.ndarray:
    """Away from the flat face on which the part sits; else along the common axis to the nearer side."""
    for m in mates:
        end = m.anchor_a if m.a == host else m.anchor_b
        if end.kind == "plane" and m.kind in ("coincident", "distance"):
            return work.mechanism.bodies[host].turn @ end.direction
    m = mates[0]
    way = work.mechanism.bodies[m.a].turn @ m.anchor_a.direction
    side = float(way @ offset)
    if abs(side) < 1e-6 * np.linalg.norm(offset) + 1e-9:
        side = float(way[int(np.argmax(np.abs(way)))])
    return way * np.sign(side)


def parts_list(work: Assembly) -> dict[str, Any]:
    """Position, quantity and mass of every different part. A part without material has no mass."""
    rows: OrderedDict[str, dict] = OrderedDict()
    for row in work.rows:
        part = work.parts[row["part"]]
        line = rows.setdefault(
            part.sha256,
            {
                "position": len(rows) + 1,
                "part": row["part"],
                "name": part.name,
                "quantity": 0,
                "volume_mm3": part.facts["volume_mm3"],
                "size_mm": part.facts["dimensions_mm"],
                "density_kg_m3": part.density,
                "mass_kg": part.facts.get("mass_kg"),
                "components": [],
            },
        )
        line["quantity"] += 1
        line["components"].append(row["id"])
    for line in rows.values():
        line["total_mass_kg"] = None if line["mass_kg"] is None else line["mass_kg"] * line["quantity"]
    known = [r["total_mass_kg"] for r in rows.values() if r["total_mass_kg"] is not None]
    return {
        "rows": list(rows.values()),
        "total_mass_kg": sum(known),
        "without_material": [r["name"] for r in rows.values() if r["mass_kg"] is None],
        "component_count": len(work.rows),
    }


def part_scene(document: dict) -> dict[str, Any]:
    """Selectable scene of one part; the part stays known, so later calls send its fingerprint only."""
    return {**STORE.of_document(document).scene, "name": document.get("name", "Part")}


def repeat_component(
    component: dict, layout: str, count: int, step: list, count2: int = 1, step2: list | None = None, prefix: str = ""
) -> dict[str, Any]:
    """Places for more copies of a placed part in a row, a grid or a circle (``step`` is the axis, ``step2`` its point)."""
    require(isinstance(component, dict) and "part" in component, "A placed part is needed")
    count, count2 = integer(count, "count", 1, 1000), integer(count2, "second count", 1, 1000)
    require(count * count2 <= LIMIT_COMPONENTS, f"At most {LIMIT_COMPONENTS} copies")
    body = Body.from_row({"id": "copy", **component}, np.zeros(3))
    one = np.array(vector(step, 3, "step"))
    two = np.array(vector(step2 or [0, 0, 0], 3, "second step"))
    require(np.linalg.norm(one) > 1e-9 or count == 1, "The step must not be zero")
    out = []
    for index in range(1, count * count2):
        i, j = index % count, index // count
        if layout == "circular":
            spin = Rotation.from_rotvec(one / np.linalg.norm(one) * 2 * np.pi * i / count).as_matrix()
            copy = Body("copy", spin @ (body.at - two) + two, spin @ body.turn, body.centre)
        else:
            require(layout in ("linear", "grid"), "Layout must be linear, grid or circular")
            copy = Body("copy", body.at + i * one + j * two, body.turn, body.centre)
        name = f"{prefix or component['part']}-{index + 1}"
        out.append({"part": component["part"], "index": index, "id": name, **copy.place()})
    return {"copies": out}
