"""Settings of the post-processor: the user's own lines, codes and number format on top of the checked kits.

The kit writes the program. The settings change the text, and a separate reader takes the changes back before the
decoder of the kit turns the text into motions. The motions must agree with the plan, or no program is given out.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .arc_fit import fit_arcs
from .controller_posts import KITS, _check, _events, _heidenhain, _iso, _siemens, compare_events, decode
from .core import InputError, digest, integer, number, require

MARK = "PROPOSAL - CHECK ON THE MACHINE - NOT RELEASED"
WRITERS = {"iso": _iso, "siemens": _siemens, "heidenhain": _heidenhain}
MOTION = re.compile(
    r"(?<![A-Z])[XYZUVWABCIJK]\s*[=+-]?\s*[\d.]|(?<![A-Z\d])G0*[0-3](?![\d.])|\bL\s+[XYZ]|MCALL|CYCL", re.I
)
TOOL_LINE = {"iso": "T{t} M6"}
TOLERANCE = 0.0011


@dataclass(frozen=True)
class PostSettings:
    """What the user may change in the program text."""

    first_lines: tuple[str, ...] = ()
    last_lines: tuple[str, ...] = ()
    line_step: int = 0
    decimals: int = 3
    arcs: bool = False
    tool_line: str = ""
    coolant_on: str = "M8"
    coolant_off: str = "M9"
    stop_at_tool: bool = False
    tool_names: bool = True

    @classmethod
    def read(cls, row: dict | None, family: str) -> "PostSettings":
        row = row or {}
        unknown = set(row) - set(cls.__dataclass_fields__)
        require(not unknown, f"Unknown setting: {', '.join(sorted(unknown))}")
        out = cls(
            _own_lines(row.get("first_lines", []), "first lines"),
            _own_lines(row.get("last_lines", []), "last lines"),
            integer(row.get("line_step", 0), "step of the line numbers", 0, 100),
            integer(row.get("decimals", 3), "decimals", 2, 4),
            row.get("arcs", False),
            str(row.get("tool_line") or TOOL_LINE.get(family, "")),
            _code(row.get("coolant_on", "M8")),
            _code(row.get("coolant_off", "M9")),
            row.get("stop_at_tool", False),
            row.get("tool_names", True),
        )
        require(
            all(type(v) is bool for v in (out.arcs, out.stop_at_tool, out.tool_names)), "Switches must be true or false"
        )
        require(not (out.arcs and out.decimals < 3), "Arcs need at least three decimals")
        require(out.coolant_on != out.coolant_off, "Coolant on and off need different codes")
        if family == "iso":
            require(
                out.tool_line.count("{t}") >= 1 and len(out.tool_line) <= 60,
                "The tool line needs {t} for the tool number",
            )
            require(
                not MOTION.search(out.tool_line.replace("{t}", "1").replace("T1", "")),
                "The tool line must not move an axis",
            )
        return out


def _own_lines(rows, label: str) -> tuple[str, ...]:
    require(isinstance(rows, list) and len(rows) <= 40, f"At most 40 {label}")
    out = []
    for r in rows:
        require(isinstance(r, str) and len(r) <= 120 and r.isprintable(), f"The {label} must be short plain text")
        text = r.strip()
        if text:
            bare = re.sub(r"\([^)]*\)|;.*", "", text)
            require(
                not MOTION.search(bare),
                f"'{text[:40]}' moves an axis. Own lines cannot be checked against the plan, so motions are not allowed here",
            )
            out.append(text)
    return tuple(out)


def _code(value) -> str:
    text = str(value).strip().upper()
    require(bool(re.fullmatch(r"M\d{1,3}", text)), "A coolant code looks like M8")
    require(int(text[1:]) not in (0, 2, 3, 4, 5, 6, 30), f"{text} has another meaning")
    return text


# ---- arcs ------------------------------------------------------------------------------------------------


def with_arcs(ops: list[dict], tolerance: float = 0.002) -> list[dict]:
    """Runs of level feed moves as lines and arcs. Every point left out lies on the arc within the tolerance."""
    out: list[dict] = []
    run: list[dict] = []
    at: list | None = None

    def close() -> None:
        nonlocal run
        if len(run) < 4:
            out.extend(run)
        else:
            z, f = run[0]["to"][2], run[0]["f"]
            for step in fit_arcs([tuple(start[:2]), *(tuple(o["to"][:2]) for o in run)], tolerance):
                to = [float(step["to"][0]), float(step["to"][1]), z]
                if "center" in step:
                    out.append(
                        {
                            "op": "arc",
                            "to": to,
                            "center": [round(c, 7) for c in step["center"]],
                            "cw": step["clockwise"],
                            "f": f,
                        }
                    )
                else:
                    out.append({"op": "feed", "to": to, "f": f})
        run = []

    start: list = []
    for o in ops:
        level = o["op"] == "feed" and at is not None and abs(o["to"][2] - at[2]) < 1e-9
        if level and run and run[-1]["f"] != o["f"]:
            close()
        if level:
            if not run:
                start = at
            run.append(o)
        else:
            if run:
                close()
            out.append(o)
        if "to" in o:
            at = o["to"]
    if run:
        close()
    return out


# ---- tilted plane ------------------------------------------------------------------------------------------


def _rot(axis: str, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array(
        {
            "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
            "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
        }[axis]
    )


def plane_lines(controller: str, turn: np.ndarray) -> tuple[list[str], list[str]]:
    """Lines that set and cancel a plane whose axes are the columns of ``turn``."""
    r, deg = turn, math.degrees
    clip = lambda v: float(np.clip(v, -1, 1))
    number_ = lambda v: f"{v + 0.0:.4f}" if abs(v) > 5e-5 else "0.0000"
    if controller == "fanuc_31i":
        j = math.acos(clip(r[2, 2]))
        upright = abs(math.sin(j)) < 1e-9
        i = math.atan2(r[1, 0], r[0, 0]) if upright else math.atan2(r[0, 2], -r[1, 2])
        k = 0.0 if upright else math.atan2(r[2, 0], r[2, 1])
        return [f"G68.2 X0.000 Y0.000 Z0.000 I{number_(deg(i))} J{number_(deg(j))} K{number_(deg(k))}", "G53.1"], [
            "G69"
        ]
    b = math.asin(clip(r[0, 2] if controller == "siemens_840d" else -r[2, 0]))
    level = abs(math.cos(b)) > 1e-9
    if controller == "siemens_840d":
        a, c = (
            (math.atan2(-r[1, 2], r[2, 2]), math.atan2(-r[0, 1], r[0, 0]))
            if level
            else (math.atan2(r[2, 1], r[1, 1]), 0.0)
        )
        return [f'CYCLE800(0,"",0,57,0,0,0,{number_(deg(a))},{number_(deg(b))},{number_(deg(c))},0,0,0,1)'], [
            'CYCLE800(0,"",0,57,0,0,0,0,0,0,0,0,0,1)'
        ]
    if controller == "heidenhain_640":
        a, c = (
            (math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0]))
            if level
            else (math.atan2(-r[1, 2], r[1, 1]), 0.0)
        )
        sign = lambda v: ("" if number_(v).startswith("-") else "+") + number_(v)
        return [f"PLANE SPATIAL SPA{sign(deg(a))} SPB{sign(deg(b))} SPC{sign(deg(c))} MOVE FMAX"], [
            "PLANE RESET MOVE FMAX"
        ]
    raise InputError("This controller kit has no command for a tilted plane")


def read_plane(controller: str, line: str) -> np.ndarray | None:
    """Rotation that a plane line describes, built from single turns."""
    num = r"([+-]?\d+\.\d+)"
    if controller == "fanuc_31i":
        m = re.fullmatch(rf"G68\.2 X0\.000 Y0\.000 Z0\.000 I{num} J{num} K{num}", line)
        return m and _rot("z", float(m[1])) @ _rot("x", float(m[2])) @ _rot("z", float(m[3]))
    if controller == "siemens_840d":
        m = re.fullmatch(rf'CYCLE800\(0,"",0,57,0,0,0,{num},{num},{num},0,0,0,1\)', line)
        return m and _rot("x", float(m[1])) @ _rot("y", float(m[2])) @ _rot("z", float(m[3]))
    m = re.fullmatch(rf"PLANE SPATIAL SPA{num} SPB{num} SPC{num} MOVE FMAX", line)
    return m and _rot("z", float(m[3])) @ _rot("y", float(m[2])) @ _rot("x", float(m[1]))


# ---- text ----------------------------------------------------------------------------------------------------


def _comment(family: str, text: str) -> str:
    clean = re.sub(r"[()]", " ", text).encode("ascii", "replace").decode().replace("?", "D")
    return f"({clean})" if family == "iso" else f"; {clean}"


def _plain_lines(family: str, lines: list[str]) -> list[str]:
    """Kit lines without their numbers."""
    pattern = {"siemens": r"^N\d+ ", "heidenhain": r"^\d+ "}.get(family)
    return [re.sub(pattern, "", line) for line in lines] if pattern else list(lines)


def _number_lines(family: str, lines: list[str], step: int) -> list[str]:
    if family == "heidenhain":
        return [f"{i} {line}" for i, line in enumerate(lines)]
    if step == 0:
        return lines
    out, n = [], step
    for line in lines:
        if line in ("%", "") or line.startswith("O"):
            out.append(line)
            continue
        out.append(f"N{n} {line}")
        n += step
    return out


def _digits(line: str, decimals: int) -> str:
    """Coordinates with the wanted number of decimals; feeds and speeds stay."""
    if decimals == 3 or not re.match(r"(G[0123]\s|G9\d\s|X|L\s|CC\s|C\s)", line):
        return line
    keep = max(decimals, 3)
    change = lambda m: (
        f"{m[1]}{float(m[2]):{'+' if m[2][0] in '+-' and 'L ' in line[:2] + ' ' else ''}.{keep if m[1][0] in 'IJ' else decimals}f}"
    )
    return re.sub(r"((?<![A-Z])[XYZIJABC]=?)([+-]?\d+\.\d+)", change, line)


def _letters(line: str, letters: dict[str, str]) -> str:
    """Names of the rotary axes on a motion line."""
    if not re.match(r"(G[01]\s|L\s)", line):
        return line
    return re.sub(r"(?<![A-Z])([AC])(?==?[+-]?\d)", lambda m: letters[m[1]], line)


@dataclass(frozen=True)
class PostJob:
    """Everything the text needs besides the motions."""

    controller: str
    settings: PostSettings
    tool_names: tuple[str, ...] = ()
    plane: np.ndarray | None = None
    letters: tuple[tuple[str, str], ...] = (("A", "A"), ("C", "C"))

    @property
    def family(self) -> str:
        return KITS[self.controller]["family"]


def write_text(ops: list[dict], job: PostJob) -> str:
    """Program text of the kit with the settings of the user."""
    s, family = job.settings, job.family
    lines = _plain_lines(family, WRITERS[family](ops, KITS[job.controller], job.controller))
    letters, names = dict(job.letters), list(job.tool_names)
    start, end = plane_lines(job.controller, job.plane) if job.plane is not None else ([], [])
    out: list[str] = []
    seen_tool = False
    offset_done = False
    for line in lines:
        tool = re.fullmatch(
            {"iso": r"T(\d+) M6", "siemens": r"T(\d+)", "heidenhain": r"TOOL CALL (\d+) Z S[\d.e+]+"}[family], line
        )
        if tool:
            if seen_tool and s.stop_at_tool:
                out.append("M1")
            if s.tool_names and names and not (family == "heidenhain" and names[0] == ""):
                out.append(_comment(family, names.pop(0)))
            seen_tool = True
            line = s.tool_line.replace("{t}", tool[1]) if family == "iso" else line
        if line in ("M30",) and end:
            out += end
            end = []
        line = {"M8": s.coolant_on, "M9": s.coolant_off}.get(line, line)
        out.append(_letters(_digits(line, s.decimals), letters))
        if start and not offset_done and re.match(r"G5[4-9]$|G50\d$|Q339=", line):
            out += start
            offset_done = True
    require(not start or offset_done, "The tilted plane needs a work offset before it")
    head = [_comment(family, MARK), *s.first_lines]
    place = {"iso": 2, "siemens": 0, "heidenhain": 1}[family]
    tail = {"iso": lambda q: q == "M30", "siemens": lambda q: q == "M30", "heidenhain": lambda q: q == "M30"}[family]
    last = max(k for k, line in enumerate(out) if tail(line))
    out = [*out[:place], *head, *out[place:last], *s.last_lines, *out[last:]]
    return "\n".join(_number_lines(family, out, s.line_step or (10 if family == "siemens" else 0))) + "\n"


def read_text(text: str, job: PostJob) -> tuple[list, np.ndarray | None]:
    """Motions of a program with these settings, and its tilted plane. Works from the text alone."""
    s, family = job.settings, job.family
    require(isinstance(text, str) and len(text) <= 20_000_000, "Program text")
    lines = [line.strip() for line in text.splitlines()]
    lines = (
        [re.sub(r"^N\d+\s+", "", q) for q in lines]
        if family != "heidenhain"
        else [re.sub(r"^\d+\s+", "", q) for q in lines]
    )
    own = [*s.first_lines, *s.last_lines]
    back = {v: k for k, v in job.letters}
    pattern = (
        re.escape(s.tool_line).replace(re.escape("{t}"), r"(\d+)", 1).replace(re.escape("{t}"), r"\d+")
        if family == "iso"
        else None
    )
    cancel = set()
    if family != "iso" or job.controller == "fanuc_31i":
        cancel = (
            set(plane_lines(job.controller, np.eye(3))[1])
            if job.controller in ("fanuc_31i", "siemens_840d", "heidenhain_640")
            else set()
        )
    out, plane = [], None
    for line in lines:
        if line in own:
            own.remove(line)
            continue
        if (
            line == "M1"
            or line == "G53.1"
            or line in cancel
            or (family == "iso" and re.fullmatch(r"\([^)]*\)", line))
            or (family != "iso" and line.startswith(";"))
        ):
            continue
        if job.controller in ("fanuc_31i", "siemens_840d", "heidenhain_640"):
            found = read_plane(job.controller, line)
            if found is not None:
                require(plane is None, "The program sets the plane twice")
                plane = found
                continue
        tool = re.fullmatch(pattern, line) if pattern else None
        if tool:
            line = f"T{tool[1]} M6"
        line = {s.coolant_on: "M8", s.coolant_off: "M9"}.get(line, line)
        if any(k != v for k, v in job.letters) and re.match(r"(G[01]\s|L\s)", line):
            line = re.sub(r"(?<![A-Z])([ABC])(?==?[+-]?\d)", lambda m: back.get(m[1], m[1]), line)
        out.append(line)
    if family == "heidenhain":
        out = [f"{i} {q}" for i, q in enumerate(out)]
    if family == "siemens":
        out = [f"N{10 * (i + 1)} {q}" for i, q in enumerate(out)]
    return decode("\n".join(out) + "\n", job.controller), plane


def post_with_settings(neutral: list[dict], job: PostJob) -> dict:
    """Write, read back and compare. Without agreement no program is returned."""
    require(job.controller in KITS, "Unknown controller")
    ops = _check(with_arcs(neutral) if job.settings.arcs else neutral)
    text = write_text(ops, job)
    events, plane = read_text(text, job)
    tolerance = max(TOLERANCE, 0.51 * 10.0**-job.settings.decimals + 1e-9)
    bad = compare_events(_events(ops), events, tolerance)
    if (plane is None) != (job.plane is None) or (plane is not None and np.abs(plane - job.plane).max() > 5e-6):
        bad.append({"index": -1, "expected": "tilted plane of the setup", "decoded": "another plane"})
    return {
        "program": text if not bad else None,
        "trace_matches": not bad,
        "differences": bad[:20],
        "program_sha256": digest(text),
        "arcs": sum(o["op"] == "arc" for o in ops),
        "lines": text.count("\n"),
    }


# ---- comparison of any text with the plan -----------------------------------------------------------------------


def _path_points(events: list) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Corner points of the decoded path; arcs as short chords."""
    points, kinds, at = [], [], None
    for n, e in enumerate(events):
        if e[0] not in ("rapid", "feed", "arc", "move5"):
            continue
        end = np.array(e[1], float)
        if e[0] == "arc" and at is not None:
            c = np.array(e[2], float)
            a, b = math.atan2(*(at[:2] - c)[::-1]), math.atan2(*(end[:2] - c)[::-1])
            turn = -((a - b) % (2 * math.pi)) if e[3] else (b - a) % (2 * math.pi)
            r = np.linalg.norm(at[:2] - c)
            chord = math.sqrt(8 * 0.0005 / max(r, 0.01))
            for t in np.linspace(0, 1, max(3, math.ceil(abs(turn) / chord)))[1:-1]:
                points.append(
                    [c[0] + r * math.cos(a + turn * t), c[1] + r * math.sin(a + turn * t), at[2] + (end[2] - at[2]) * t]
                )
                kinds.append((n, "cut"))
        points.append(end)
        kinds.append((n, "rapid" if e[0] == "rapid" or (e[0] == "move5" and e[3] is None) else "cut"))
        at = end
    return np.array(points).reshape(-1, 3), kinds


def _away(points: np.ndarray, line: np.ndarray, start: int, reach: int, limit: float) -> tuple[float, int]:
    """Distance from the end of a planned move to the first piece ahead that comes near enough, else to the nearest."""
    a, b = line[start : start + reach], line[start + 1 : start + 1 + reach]
    a = a[: len(b)]
    if not len(b):
        return float(np.linalg.norm(points - line[-1])), start
    d = b - a
    t = np.clip(((points - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    gap = np.linalg.norm(points - a - t[:, None] * d, axis=1)
    near = np.where(gap <= limit)[0]
    k = int(near[0]) if len(near) else int(gap.argmin())
    return float(gap[k]), start + k


def compare_text(moves: list[dict], start, text: str, job: PostJob, limit_mm: float = 0.005) -> dict:
    """Turn any program text into motions and follow the plan along them."""
    limit = number(limit_mm, "limit", 1e-4, 10)
    events, plane = read_text(text, job)
    path, kinds = _path_points(events)
    require(len(path) >= 1, "The program holds no motions")
    line = np.vstack([np.array(start, float), path])
    worst, first, at = 0.0, None, 0
    for k, m in enumerate(moves):
        gap, place = _away(np.array(m["end"], float), line, at, 1500, limit)
        if gap <= limit:
            at = place
        worst = max(worst, gap)
        if gap > limit and first is None:
            first = {"move": k, "operation": m["operation"], "gap_mm": gap, "planned": [float(v) for v in m["end"]]}
    planned = sum(math.dist(a, b) for a, b in zip([start, *(m["end"] for m in moves)], (m["end"] for m in moves)))
    read = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    same_length = abs(planned - read) <= max(0.002 * planned, 1.0)
    same_plane = (plane is None) == (job.plane is None) and (plane is None or np.abs(plane - job.plane).max() < 5e-6)
    return {
        "agrees": first is None and same_length and same_plane,
        "largest_gap_mm": worst,
        "first_difference": first,
        "planned_length_mm": planned,
        "read_length_mm": read,
        "same_plane": same_plane,
        "motions": len(kinds),
        "path": path.tolist() if len(path) <= 40_000 else path[:: math.ceil(len(path) / 40_000)].tolist(),
        "limit_mm": limit,
        "qualified_for_machine": False,
    }


__all__ = ["PostJob", "PostSettings", "compare_text", "plane_lines", "post_with_settings", "read_plane", "with_arcs"]
