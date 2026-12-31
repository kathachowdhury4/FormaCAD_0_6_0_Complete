"""Bounded RS-274 subset interpreter, postprocessor and independent motion verifier.

This is an offline engineering verifier. No machine communications or controller
qualification are implied. Unimplemented modal groups/cycles fail closed.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import re
from .core import require, number, integer, vector, InputError, digest
from .cam import box, inside, intersects_segment_box

WORD = re.compile(r"([A-Z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
COMMENT = re.compile(r"\([^()]*\)")
AXES = "XYZABC"


@dataclass
class Modal:
    position: list[float] = field(default_factory=lambda: [0.0] * 6)
    scale: float = 1.0
    absolute: bool = True
    plane: str = "XY"
    motion: int = 0
    feed: float = 0.0
    spindle: float = 0.0
    spindle_on: bool = False
    spindle_direction: str = "stopped"
    work: int = 54
    tool: int = 0
    pending_tool: int = 0
    end: bool = False


def tokenize(line):
    line = COMMENT.sub("", line).split(";", 1)[0].strip().upper()
    if line in ("", "%"):
        return []
    matches = list(WORD.finditer(line))
    require(bool(matches) and not WORD.sub("", line).strip(), "Unsupported NC lexical token")
    return [(m.group(1), number(float(m.group(2)), "NC word", -1e8, 1e8)) for m in matches]


def _arc(start, end, words, plane, cw, chord):
    p, q, orth, letters = {"XY": (0, 1, 2, "IJ"), "XZ": (2, 0, 1, "KI"), "YZ": (1, 2, 0, "JK")}[plane]
    a = (start[p], start[q])
    b = (end[p], end[q])
    if "R" in words:
        require(not any(k in words for k in "IJK"), "Mixed radius and center arc")
        r = abs(words["R"])
        d = math.dist(a, b)
        require(0 < d <= 2 * r + 1e-7, "Invalid radius arc")
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        h = math.sqrt(max(0, r * r - d * d / 4))
        dx, dy = (b[0] - a[0]) / d, (b[1] - a[1]) / d
        centers = [(mx - dy * h, my + dx * h), (mx + dy * h, my - dx * h)]
    else:
        require(any(k in words for k in letters), "Arc center missing")
        centers = [(a[0] + words.get(letters[0], 0), a[1] + words.get(letters[1], 0))]

    def sweep(c):
        aa = math.atan2(a[1] - c[1], a[0] - c[0])
        bb = math.atan2(b[1] - c[1], b[0] - c[0])
        delta = -((aa - bb) % (2 * math.pi)) if cw else (bb - aa) % (2 * math.pi)
        if abs(delta) < 1e-10:
            delta = -2 * math.pi if cw else 2 * math.pi
        return aa, delta

    if len(centers) == 2:
        center = (
            min(centers, key=lambda c: abs(sweep(c)[1]))
            if words["R"] > 0
            else max(centers, key=lambda c: abs(sweep(c)[1]))
        )
    else:
        center = centers[0]
    radius = math.dist(a, center)
    require(
        radius > 1e-8 and abs(math.dist(b, center) - radius) <= min(chord, 0.001 + radius * 1e-8),
        "Inconsistent arc radius",
    )
    aa, delta = sweep(center)
    # Sagitta bound, plus an angular cap to retain all quadrants.
    dtheta = min(math.pi / 12, 2 * math.acos(max(-1.0, 1 - min(chord, radius) / radius)))
    count = max(1, math.ceil(abs(delta) / max(dtheta, 1e-5)))
    require(count <= 10000, "Arc subdivision budget")
    out = []
    for i in range(1, count + 1):
        t = i / count
        v = [x + (y - x) * t for x, y in zip(start, end)]
        v[p] = center[0] + radius * math.cos(aa + t * delta)
        v[q] = center[1] + radius * math.sin(aa + t * delta)
        out.append(v)
    out[-1] = end
    return out


def interpret(program, offsets=None, start=None, chord_mm=0.05):
    require(isinstance(program, str) and 0 < len(program) <= 2_000_000, "NC program byte budget")
    chord = number(chord_mm, "arc chord", 0.001, 2)
    offsets = offsets or {}
    offsets = {int(k): vector(v, 3, "work offset") for k, v in offsets.items()}
    require(all(54 <= k <= 59 for k in offsets), "Only G54-G59 work offsets supported")
    m = Modal(position=list(vector(start or [0] * 6, 6, "start")))
    motions = []
    events = []
    for ln, line in enumerate(program.splitlines(), 1):
        try:
            words = tokenize(line)
            if not words:
                continue
            require(not m.end, "Commands after program end")
            data = {}
            gs = []
            ms = []
            for key, value in words:
                if key in ("G", "M"):
                    require(value == int(value), "Fractional modal codes unsupported")
                    (gs if key == "G" else ms).append(int(value))
                elif key == "N":
                    continue
                else:
                    require(key not in data and key in "XYZABCIJKRFST", "Unsupported or duplicate word")
                    data[key] = value
            groups = [{0, 1, 2, 3}, {17, 18, 19}, {20, 21}, {90, 91}, {54, 55, 56, 57, 58, 59}, {94}]
            require(all(g in set().union(*groups) for g in gs), "Unsupported G code")
            require(all(sum(g in group for g in gs) <= 1 for group in groups), "Conflicting modal group")
            for g in gs:
                if g in (0, 1, 2, 3):
                    m.motion = g
                elif g in (17, 18, 19):
                    m.plane = {17: "XY", 18: "XZ", 19: "YZ"}[g]
                elif g in (20, 21):
                    m.scale = 25.4 if g == 20 else 1.0
                elif g in (90, 91):
                    m.absolute = g == 90
                elif 54 <= g <= 59:
                    m.work = g
            if "F" in data:
                m.feed = number(data["F"] * m.scale, "feed", 0.001, 1e6)
            if "S" in data:
                m.spindle = number(data["S"], "spindle", 0, 1e6)
            if "T" in data:
                require(data["T"] == int(data["T"]), "Noninteger tool number")
                m.pending_tool = integer(int(data["T"]), "tool", 0, 9999)
            require(
                len(set(ms)) == len(ms) and all(code in (0, 1, 2, 3, 4, 5, 6, 8, 9, 30) for code in ms),
                "Unsupported M code",
            )
            require(not ({3, 4, 5} & set(ms) and len({3, 4, 5} & set(ms)) > 1), "Conflicting spindle commands")
            require(
                not (6 in ms and (any(k in data for k in AXES) or any(k in data for k in "IJKR"))),
                "Tool change with motion unsupported",
            )
            for code in ms:
                if code in (3, 4):
                    require(m.spindle > 0, "Spindle speed missing")
                    m.spindle_on = True
                    m.spindle_direction = "cw" if code == 3 else "ccw"
                elif code == 5:
                    m.spindle_on = False
                    m.spindle_direction = "stopped"
                elif code == 6:
                    require(not m.spindle_on, "Tool change with spindle running")
                    require(m.pending_tool > 0, "Tool change requires selected tool")
                    m.tool = m.pending_tool
                elif code in (2, 30):
                    m.end = True
                events.append({"line": ln, "M": code, "tool": m.tool, "spindle_on": m.spindle_on})
            off = offsets.get(m.work)
            if m.work != 54:
                require(off is not None, "Work offset not configured")
            off = off or (0, 0, 0)
            startpos = m.position.copy()
            end = startpos.copy()
            for i, k in enumerate(AXES):
                if k in data:
                    v = data[k] * (m.scale if i < 3 else 1)
                    end[i] = v + (off[i] if i < 3 else 0) if m.absolute else startpos[i] + v
            motion_requested = any(k in data for k in AXES) or (m.motion in (2, 3) and any(k in data for k in "IJKR"))
            if motion_requested:
                require(not m.end, "Motion on end block ambiguous")
                require(m.motion == 0 or m.feed > 0, "Cutting feed missing")
                require(m.motion in (2, 3) or not any(k in data for k in "IJKR"), "Arc data on linear motion")
                arcwords = {k: v * m.scale for k, v in data.items() if k in "IJKR"}
                if m.motion in (2, 3):
                    require(
                        all(abs(end[i] - startpos[i]) < 1e-9 for i in range(3, 6)),
                        "Simultaneous rotary arc unsupported",
                    )
                path = _arc(startpos, end, arcwords, m.plane, m.motion == 2, chord) if m.motion in (2, 3) else [end]
                for point in path:
                    motions.append(
                        {
                            "line": ln,
                            "kind": "rapid" if m.motion == 0 else "feed",
                            "start": m.position.copy(),
                            "end": point,
                            "feed_mm_min": m.feed if m.motion else None,
                            "tool": m.tool,
                            "spindle_on": m.spindle_on,
                            "spindle_direction": m.spindle_direction,
                            "spindle_rpm": m.spindle,
                            "arc_error_bound_mm": 2 * chord if m.motion in (2, 3) else 0.0,
                        }
                    )
                    m.position = point.copy()
                require(len(motions) <= 100000, "NC motion budget")
        except (InputError, ValueError) as exc:
            raise InputError(f"NC line {ln}: {exc}") from exc
    require(bool(motions), "No NC motion")
    return {
        "motions": motions,
        "events": events,
        "program_end": m.end,
        "final": m.position,
        "scope": "offline supported modal subset; unsupported commands rejected",
    }


def post(moves, profile=None):
    profile = profile or {}
    precision = integer(profile.get("precision", 4), "decimal precision", 3, 6)
    require(isinstance(moves, list) and 1 <= len(moves) <= 100000, "Move count")
    lines = ["(OFFLINE PREVIEW - NOT MACHINE QUALIFIED)", "G21 G90 G17 G94 G54"]
    previous_tool = None
    previous_rpm = None
    for m in moves:
        end = vector(m["end"], 6, "axis pose")
        tool = integer(m.get("tool", 1), "tool", 1, 9999)
        rpm = number(m.get("rpm", 3000), "rpm", 1, 100000)
        if tool != previous_tool:
            lines.extend(["M5", f"T{tool} M6", f"S{rpm:.3f} M3"])
            previous_tool = tool
            previous_rpm = rpm
        elif rpm != previous_rpm:
            lines.append(f"S{rpm:.3f}")
            previous_rpm = rpm
        mode = m["kind"]
        require(mode in ("rapid", "feed"), "Invalid move type")
        line = ("G0" if mode == "rapid" else "G1") + " " + " ".join(f"{k}{v:.{precision}f}" for k, v in zip(AXES, end))
        if mode == "feed":
            line += f" F{number(m['feed'], 'feed', 0.01, 100000):.3f}"
        lines.append(line)
    lines.extend(["M5", "M30"])
    return "\n".join(lines) + "\n"


def verify(program, machine, fixtures=None, tools=None, offsets=None, start=None):
    parsed = interpret(program, offsets, start)
    bounds = box(machine["xyz"], "machine XYZ")
    rotary = machine.get("rotary", [[-180, -180, -360], [180, 180, 360]])
    lo = vector(rotary[0], 3, "rotary min")
    hi = vector(rotary[1], 3, "rotary max")
    require(all(a <= b for a, b in zip(lo, hi)), "Invalid rotary range")
    fixtures = [box(f, "fixture") for f in (fixtures or [])]
    tools = tools or {}
    findings = []
    distance = 0.0
    seconds = 0.0
    rapid = number(machine.get("rapid_mm_min", 5000), "rapid", 1, 1e6)
    feed_limit = number(machine.get("feed_max_mm_min", 1e6), "maximum feed", 0.001, 1e6)
    rpm_limit = number(machine.get("rpm_max", 1e6), "maximum spindle speed", 0.001, 1e6)
    rotary_motion = False
    for m in parsed["motions"]:
        a, b = m["start"], m["end"]
        distance += math.dist(a[:3], b[:3])
        f = m["feed_mm_min"] or rapid
        seconds += math.dist(a[:3], b[:3]) / f * 60
        rotary_motion |= any(abs(x - y) > 1e-10 for x, y in zip(a[3:], b[3:]))
        if m["kind"] == "feed" and f > feed_limit:
            findings.append({"line": m["line"], "code": "machine_feed_limit"})
        if m["spindle_on"] and (m["spindle_rpm"] > rpm_limit or m["spindle_rpm"] <= 0):
            findings.append({"line": m["line"], "code": "machine_spindle_limit"})
        margin = m["arc_error_bound_mm"]
        safe_bounds = ([v + margin for v in bounds[0]], [v - margin for v in bounds[1]])
        if (
            not inside(a[:3], safe_bounds)
            or not inside(b[:3], safe_bounds)
            or any(not l <= v <= h for pose in (a, b) for v, l, h in zip(pose[3:], lo, hi))
        ):
            findings.append({"line": m["line"], "code": "axis_limit"})
        if m["kind"] == "feed" and not m["spindle_on"]:
            findings.append({"line": m["line"], "code": "feed_with_spindle_off"})
        entry = tools.get(str(m["tool"]))
        if not entry:
            findings.append({"line": m["line"], "code": "unknown_tool_envelope"})
            continue
        r = number(entry["radius_mm"], "tool radius", 0.01, 1000)
        length = number(entry["length_mm"], "tool length", 0.01, 2000)
        holder = number(entry.get("holder_radius_mm", r), "holder radius", r, 1000)
        if (
            "rpm_max" in entry
            and m["spindle_on"]
            and m["spindle_rpm"] > number(entry["rpm_max"], "tool rpm maximum", 0.001, 1e6)
        ):
            findings.append({"line": m["line"], "code": "tool_spindle_limit"})
        if (
            "feed_max_mm_min" in entry
            and m["kind"] == "feed"
            and f > number(entry["feed_max_mm_min"], "tool feed maximum", 0.001, 1e6)
        ):
            findings.append({"line": m["line"], "code": "tool_feed_limit"})
        # Enclose rotating tool and holder in a conservative spherical envelope.
        # For vertical tools use a significantly tighter cylindrical AABB sweep.
        tilted = any(abs(v) > 1e-8 for p in (a, b) for v in p[3:])
        extension = (length + holder if tilted else holder) + margin
        for j, (l, h) in enumerate(fixtures):
            expanded = (
                [l[0] - extension, l[1] - extension, l[2] - (extension if tilted else length + margin)],
                [h[0] + extension, h[1] + extension, h[2] + (extension if tilted else margin)],
            )
            if intersects_segment_box(a[:3], b[:3], expanded):
                findings.append({"line": m["line"], "code": "possible_fixture_collision", "fixture": j})
    if not parsed["program_end"]:
        findings.append({"line": 0, "code": "missing_program_end"})
    return {
        "screen_pass": not findings,
        "issue_count": len(findings),
        "issues": findings[:500],
        "motion_count": len(parsed["motions"]),
        "distance_mm": distance,
        "linear_time_estimate_s": seconds,
        "rotary_time_unmodelled": rotary_motion,
        "qualified_for_machine": False,
        "program_sha256": digest(program),
        "scope": "conservative axis/fixture screen of emitted NC; no controller or machine certification",
    }
