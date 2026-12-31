"""Mates between rigid parts: solving, remaining freedom and dragging.

Every mate is written as equations between a point and a direction on each of two parts. The equations
are solved with Newton steps of least length, so a part moves no further than its mates ask for.
Lengths are in mm. Directions are multiplied with a length of the assembly, so one tolerance fits all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .core import InputError, number, require

KINDS = ("coincident", "concentric", "distance", "angle", "parallel")
TOLERANCE_MM = 1e-5
UNIT = np.eye(3)


@dataclass(frozen=True)
class Anchor:
    """Point and direction on a part, in the coordinates of the part."""

    kind: str  # plane, axis, circle or point
    at: np.ndarray
    direction: np.ndarray


@dataclass
class Body:
    """A part in the assembly. ``centre`` is the point about which it turns, in part coordinates."""

    id: str
    at: np.ndarray
    turn: np.ndarray  # rotation matrix
    centre: np.ndarray
    fixed: bool = False

    @classmethod
    def from_row(cls, row: dict, centre: np.ndarray) -> Body:
        from .core import vector

        at = np.array(vector(row.get("at", (0, 0, 0)), 3, "part position"))
        turn = np.radians(vector(row.get("turn", (0, 0, 0)), 3, "part rotation", -720, 720))
        return cls(row["id"], at, Rotation.from_rotvec(turn).as_matrix(), centre, bool(row.get("fixed", False)))

    def place(self) -> dict:
        """Position and rotation vector in degrees; the same form as the input."""
        turn = np.degrees(Rotation.from_matrix(self.turn).as_rotvec())
        return {"at": [round(float(v), 9) + 0 for v in self.at], "turn": [round(float(v), 9) + 0 for v in turn]}

    def point(self, local: np.ndarray) -> np.ndarray:
        return self.at + self.turn @ local

    def shift(self, move: np.ndarray, spin: np.ndarray) -> None:
        """Small rigid motion: ``spin`` turns about the centre of the part, then ``move`` is added."""
        pivot = self.point(self.centre)
        self.turn = Rotation.from_rotvec(spin).as_matrix() @ self.turn
        self.at = pivot + move - self.turn @ self.centre


@dataclass
class Mate:
    id: str
    kind: str
    a: str
    b: str
    anchor_a: Anchor
    anchor_b: Anchor
    value: float = 0.0
    aligned: bool | None = None
    error_mm: float = field(default=0.0, compare=False)


def _cross(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class _Side:
    """World point and direction of one end of a mate with their derivatives (move, spin)."""

    def __init__(self, body: Body, anchor: Anchor, column: int) -> None:
        self.p = body.point(anchor.at)
        self.u = body.turn @ anchor.direction
        self.dp = np.zeros((3, 12))
        self.du = np.zeros((3, 12))
        self.dp[:, column : column + 3] = UNIT
        self.dp[:, column + 3 : column + 6] = -_cross(self.p - body.point(body.centre))
        self.du[:, column + 3 : column + 6] = -_cross(self.u)


def _check(mate: Mate) -> None:
    pair = {mate.anchor_a.kind, mate.anchor_b.kind}
    flat, line = pair <= {"plane", "circle"}, pair <= {"axis", "circle"}
    has = lambda *kinds: pair <= set(kinds)
    allowed = {
        "coincident": flat or line or pair == {"plane", "axis"} or "point" in pair and has("point", "plane"),
        "concentric": line or pair == {"point"},
        "distance": flat or line or pair == {"plane", "axis"} or pair == {"plane", "point"},
        "angle": "point" not in pair,
        "parallel": "point" not in pair,
    }
    require(mate.kind in allowed, f"Mate {mate.id}: unknown kind {mate.kind}")
    require(
        allowed[mate.kind],
        f"Mate {mate.id}: {mate.kind} does not fit {mate.anchor_a.kind} and {mate.anchor_b.kind}",
    )


def equations(mate: Mate, bodies: dict[str, Body], length: float) -> tuple[np.ndarray, np.ndarray]:
    """Errors in mm and their derivatives for (move a, spin a, move b, spin b)."""
    a, b = _Side(bodies[mate.a], mate.anchor_a, 0), _Side(bodies[mate.b], mate.anchor_b, 6)
    kinds = (mate.anchor_a.kind, mate.anchor_b.kind)
    if kinds[1] == "plane" and kinds[0] != "plane":  # the plane is always the first side
        a, b, kinds = b, a, kinds[::-1]
    d, dd = b.p - a.p, b.dp - a.dp
    sign = 1.0 if mate.aligned else -1.0
    same = lambda: (length * (a.u - sign * b.u), length * (a.du - sign * b.du))
    square = lambda: ([length * (a.u @ b.u)], length * (a.u @ b.du + b.u @ a.du)[None])
    along = lambda goal: ([d @ a.u - goal], (a.u @ dd + d @ a.du)[None])
    across = lambda: (d - a.u * (d @ a.u), dd - np.outer(a.u, a.u @ dd + d @ a.du) - (d @ a.u) * a.du)
    flat = kinds[0] == "plane" or kinds == ("circle", "circle")
    if mate.kind == "parallel":
        rows = [same()]
    elif mate.kind == "angle":
        rows = [_angle(a, b, math.radians(mate.value), length)]
    elif mate.kind == "concentric":
        rows = [(d, dd)] if "point" in kinds else [same(), across()]
    elif "point" in kinds:
        rows = [along(mate.value)]
    elif kinds == ("plane", "axis"):
        rows = [square(), along(mate.value)]
    elif kinds == ("circle", "circle") and mate.kind == "coincident":
        rows = [same(), (d, dd)]
    elif flat and kinds[0] == "plane":
        rows = [same(), along(mate.value)]
    elif mate.kind == "coincident":
        rows = [same(), across()]
    else:
        rows = [same(), _apart(across(), mate.value)]
    return np.concatenate([np.atleast_1d(r) for r, _ in rows]), np.vstack([j for _, j in rows])


def _angle(a: _Side, b: _Side, goal: float, length: float) -> tuple[list[float], np.ndarray]:
    """Angle between two directions. Its derivative stays finite except at exactly 0 and 180 degrees."""
    cosine = float(np.clip(a.u @ b.u, -1, 1))
    sine = float(np.linalg.norm(np.cross(a.u, b.u)))
    slope = -(a.u @ b.du + b.u @ a.du) / max(sine, 1e-6)
    return [length * (math.atan2(sine, cosine) - goal)], (length * slope)[None]


def _apart(across: tuple[np.ndarray, np.ndarray], goal: float) -> tuple[list[float], np.ndarray]:
    """Distance between two parallel axes."""
    gap, slope = across
    size = float(np.linalg.norm(gap))
    direction = gap / size if size > 1e-9 else np.array([1.0, 0, 0])
    return [size - goal], (direction @ slope)[None]


class Mechanism:
    """All parts and mates of an assembly. Parts that are joined by mates are solved together."""

    def __init__(self, bodies: list[Body], mates: list[Mate], length: float) -> None:
        self.bodies = {b.id: b for b in bodies}
        require(len(self.bodies) == len(bodies), "Two parts have the same name in the assembly")
        self.mates = mates
        self.length = max(length, 1.0)
        for mate in mates:
            require(mate.a in self.bodies and mate.b in self.bodies, f"Mate {mate.id}: a part is not in the assembly")
            require(mate.a != mate.b, f"Mate {mate.id}: choose two different parts")
            _check(mate)
            if mate.aligned is None:
                mate.aligned = self._nearest(mate)

    def _nearest(self, mate: Mate) -> bool:
        """Flat faces look at each other. Axes and round edges keep the direction that needs the smaller turn."""
        if mate.kind == "coincident" and mate.anchor_a.kind == mate.anchor_b.kind == "plane":
            return False
        u = self.bodies[mate.a].turn @ mate.anchor_a.direction
        v = self.bodies[mate.b].turn @ mate.anchor_b.direction
        return bool(u @ v > 0)

    def groups(self) -> list[tuple[list[str], list[Mate]]]:
        """Movable parts that depend on each other. A fixed part separates groups."""
        parent = {k: k for k, b in self.bodies.items() if not b.fixed}

        def root(k: str) -> str:
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for m in self.mates:
            if m.a in parent and m.b in parent:
                parent[root(m.a)] = root(m.b)
        rows: dict[str, tuple[list[str], list[Mate]]] = {}
        for k in parent:
            rows.setdefault(root(k), ([], []))[0].append(k)
        for m in self.mates:
            free = m.a if m.a in parent else m.b if m.b in parent else None
            if free is not None:
                rows[root(free)][1].append(m)
        return list(rows.values())

    def system(self, names: list[str], mates: list[Mate]) -> tuple[np.ndarray, np.ndarray]:
        """Errors and derivatives of one group. Turning is counted as the path at the length of the assembly."""
        column = {k: 6 * i for i, k in enumerate(names)}
        errors, rows = [], []
        for m in mates:
            r, j = equations(m, self.bodies, self.length)
            m.error_mm = float(np.abs(r).max())
            row = np.zeros((len(r), 6 * len(names)))
            for name, first in ((m.a, 0), (m.b, 6)):
                if name in column:
                    row[:, column[name] : column[name] + 6] += j[:, first : first + 6]
            errors.append(r)
            rows.append(row)
        jac = np.vstack(rows) if rows else np.zeros((0, 6 * len(names)))
        jac[:, np.arange(jac.shape[1]) % 6 >= 3] /= self.length
        return (np.concatenate(errors) if errors else np.zeros(0)), jac

    def _move(self, names: list[str], step: np.ndarray) -> None:
        biggest = np.abs(step.reshape(-1, 6)[:, 3:]).max(initial=0) / self.length
        step = step * min(1.0, 0.7 / max(biggest, 1e-12))
        for name, q in zip(names, step.reshape(-1, 6)):
            self.bodies[name].shift(q[:3], q[3:] / self.length)

    def _keep(self, names: list[str]) -> dict:
        return {k: (self.bodies[k].at.copy(), self.bodies[k].turn.copy()) for k in names}

    def _restore(self, kept: dict) -> None:
        for k, (at, turn) in kept.items():
            self.bodies[k].at, self.bodies[k].turn = at.copy(), turn.copy()

    def _newton(self, names: list[str], mates: list[Mate], rounds: int = 60) -> float:
        """Newton steps of least length with a shorter step whenever the error would grow."""
        damping = 0.0
        r, j = self.system(names, mates)
        for _ in range(rounds):
            size = float(np.abs(r).max(initial=0))
            if size <= TOLERANCE_MM * 1e-3:
                break
            kept, before = self._keep(names), float(r @ r)
            for _ in range(8):
                self._move(names, _least(j, -r, damping))
                new_r, new_j = self.system(names, mates)
                if float(new_r @ new_r) < before:
                    r, j, damping = new_r, new_j, damping / 10 if damping > 1e-6 else 0.0
                    break
                self._restore(kept)
                damping = max(damping * 10, 1e-4)
            else:
                break
        r, _ = self.system(names, mates)
        return float(np.abs(r).max(initial=0))

    def solve(self) -> list[str]:
        """Bring all parts into place. Returns the mates that cannot be met together with the others."""
        failed = []
        for names, mates in self.groups():
            if not mates:
                continue
            start, rng = self._keep(names), np.random.default_rng(3)
            best, place = self._newton(names, mates), self._keep(names)
            for _ in range(8):  # a part that lies exactly the wrong way round needs a first push
                if best <= TOLERANCE_MM:
                    break
                self._restore(start)
                self._move(
                    names, rng.normal(0, 0.5 * self.length, 6 * len(names)) * np.tile([0, 0, 0, 1, 1, 1], len(names))
                )
                error = self._newton(names, mates)
                if error < best:
                    best, place = error, self._keep(names)
            self._restore(place)
            self.system(names, mates)
            if best > TOLERANCE_MM:
                failed += [m.id for m in mates if m.error_mm > TOLERANCE_MM]
        for m in self.mates:  # mates between two fixed parts are only checked
            if self.bodies[m.a].fixed and self.bodies[m.b].fixed:
                m.error_mm = float(np.abs(equations(m, self.bodies, self.length)[0]).max())
                if m.error_mm > TOLERANCE_MM:
                    failed.append(m.id)
        return failed

    def freedom(self) -> dict[str, dict]:
        """What each part can still do, from the motions that change no mate."""
        out = {k: {"count": 0, "moves": 0, "turns": 0, "text": "Fixed"} for k in self.bodies}
        for names, mates in self.groups():
            _, j = self.system(names, mates)
            motions = _free_motions(j)
            for i, name in enumerate(names):
                out[name] = _describe(motions[6 * i : 6 * i + 6])
            out[names[0]]["group_count"] = motions.shape[1]
        return out

    def total_freedom(self) -> int:
        return sum(row.get("group_count", 0) for row in self.freedom().values())

    def drag(self, name: str, grip: np.ndarray, target: np.ndarray, rounds: int = 25) -> list[str]:
        """Pull the point ``grip`` of a part towards ``target`` and keep all mates. Returns the parts that may move."""
        body = self.bodies.get(name)
        require(body is not None, "This part is not in the assembly")
        require(not body.fixed, f"{name} is fixed; release it before moving it")
        names, mates = next((n, m) for n, m in self.groups() if name in n)
        column = 6 * names.index(name)
        self._newton(names, mates)
        for turning in (False, True):  # a part slides first; it turns only when sliding does not reach the target
            for _ in range(rounds):
                if self._pull(names, mates, body, column, grip, target, turning) < 1e-7 * self.length:
                    break
            if np.linalg.norm(target - body.point(grip)) < 1e-4 * self.length:
                break
        kept = self._keep(names)
        if mates and self._newton(names, mates) > TOLERANCE_MM:
            self._restore(kept)
            raise InputError("The mates cannot be kept in this place")
        return names

    def _pull(self, names, mates, body, column, grip, target, turning) -> float:
        """One step towards the target inside the free motions, then back onto the mates."""
        r, j = self.system(names, mates)
        motions = _free_motions(j)
        if not turning:
            motions = _without_turning(motions)
        fix = _least(j, -r, 0.0) if len(r) else np.zeros(6 * len(names))
        point = body.point(grip)
        slope = np.zeros((3, 6 * len(names)))
        slope[:, column : column + 3] = UNIT
        slope[:, column + 3 : column + 6] = -_cross(point - body.point(body.centre)) / self.length
        way = slope @ motions
        if way.size and np.abs(way).max() > 1e-9:
            wish = target - point - slope @ fix
            fix = fix + motions @ np.linalg.lstsq(way, wish, rcond=1e-6)[0]
        self._move(names, fix)
        return float(np.linalg.norm(fix))


def _least(j: np.ndarray, r: np.ndarray, damping: float) -> np.ndarray:
    """Shortest step that solves ``j step = r`` as well as possible."""
    if damping:
        return j.T @ np.linalg.solve(j @ j.T + damping * np.trace(j @ j.T) / len(j) * np.eye(len(j)), r)
    return np.linalg.lstsq(j, r, rcond=1e-9)[0]


def _free_motions(j: np.ndarray) -> np.ndarray:
    """Columns that span all motions with ``j motion = 0``."""
    if not len(j):
        return np.eye(j.shape[1])
    _, s, vt = np.linalg.svd(j, full_matrices=True)
    rank = int(np.sum(s > 1e-7 * max(s[0], 1e-12))) if len(s) else 0
    return vt[rank:].T


def _without_turning(motions: np.ndarray) -> np.ndarray:
    """The part of the free motions in which nothing turns."""
    if not motions.size:
        return motions
    turns = motions[np.arange(len(motions)) % 6 >= 3]
    _, s, vt = np.linalg.svd(turns, full_matrices=True)
    return motions @ vt[int(np.sum(s > 1e-7)) :].T


def _describe(block: np.ndarray) -> dict:
    """Count and plain words for the motions of one part. The block has rows for move and turn."""
    if not block.size:
        return {"count": 0, "moves": 0, "turns": 0, "text": "Held by its mates"}
    rank = lambda m: int(np.sum(np.linalg.svd(m, compute_uv=False) > 1e-6)) if m.size else 0
    count, turns = rank(block), rank(block[3:])
    moves = count - turns
    if count == 0:
        return {"count": 0, "moves": 0, "turns": 0, "text": "Held by its mates"}
    words = []
    if moves:
        words.append(f"move {_directions(_without_turning_block(block), moves)}")
    if turns:
        words.append(f"turn {_directions(block[3:], turns, 'about')}")
    return {"count": count, "moves": moves, "turns": turns, "text": "Can " + " and ".join(words)}


def _without_turning_block(block: np.ndarray) -> np.ndarray:
    _, s, vt = np.linalg.svd(block[3:], full_matrices=True)
    return block[:3] @ vt[int(np.sum(s > 1e-6)) :].T


def _directions(rows: np.ndarray, count: int, word: str = "along") -> str:
    if count >= 3:
        return "in every direction"
    u, _, _ = np.linalg.svd(rows, full_matrices=True)
    if count == 2:
        return f"in the plane across {_axis(u[:, 2])}" if word == "along" else "about two axes"
    return f"{word} {_axis(u[:, 0])}"


def _axis(v: np.ndarray) -> str:
    k = int(np.argmax(np.abs(v)))
    if abs(v[k]) > 1 - 1e-6:
        return "XYZ"[k]
    v = v * np.sign(v[k])
    return "(" + ", ".join(f"{q:.2f}" for q in v) + ")"


def anchor_value(value, kind: str, mate_id: str) -> float:
    """Distance in mm or angle in degrees of a mate."""
    if kind == "distance":
        return number(value, f"distance of mate {mate_id}", -1e5, 1e5)
    if kind == "angle":
        return number(value, f"angle of mate {mate_id}", 0, 180)
    return 0.0
