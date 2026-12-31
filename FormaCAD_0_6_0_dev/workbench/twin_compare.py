"""Plan against reality: readings of a machine are laid on the planned axis positions, operation by operation."""

from __future__ import annotations

import base64
import math

import numpy as np

from .core import InputError, clean, integer, number, require
from .cutting_choice import cutting_values
from .cutting_data import MATERIALS, Material, spindle_of
from .machine_model import simulate
from .twin_data import FILE_ROWS, read_samples

LIMITS = {"position_mm": 0.5, "load_share": 0.3, "time_share": 0.25, "stop_s": 10.0}
OVERRIDE, SLACK_S, DRIFT_MM_S = 2.0, 2.0, 0.05  # how far a reading may run ahead of the clock
LOST_READINGS, LOST_MM, FOUND_MM = 5, 2.0, 0.2  # when the place is looked for again
IDLE_LOAD = 4.0  # percent, spindle turning without a cut
MILLS = {"rough", "rest", "floor", "window", "outline", "corners", "adaptive", "pocket", "zigzag", "contour", "face"}


def _speeds(op: dict, tool: dict) -> tuple[float, float]:
    return float(op.get("rpm", tool["rpm"])), float(op.get("feed_mm_min", tool["feed_mm_min"]))


def drill_power(m: Material, diameter: float, rpm: float, feed: float) -> float:
    """Power in kW of a twist drill with two edges and a point of 118 degrees, after Kienzle."""
    per_turn = feed / rpm
    chip = max(per_turn / 2 * math.sin(math.radians(59)), 1e-3)
    torque_nm = m.kc11 * chip**-m.mc * per_turn * diameter**2 / 8000
    return torque_nm * 2 * math.pi * rpm / 60000


def _expected_loads(job: dict, result: dict) -> dict[int, float]:
    """Mean spindle load in percent while an operation cuts, from its cutting values."""
    limits = spindle_of(job.get("spindle"))
    m = MATERIALS.get(job.get("material", "aluminium"), MATERIALS["aluminium"])
    tools = {t["id"]: t for t in job["tools"]}
    out = {}
    for key in result["seconds_by_operation"]:
        op = job["operations"][int(key)]
        t = tools.get(op.get("tool"))
        if t and t["kind"] == "drill":
            power = drill_power(m, float(t["diameter_mm"]), *_speeds(op, t))
            out[int(key)] = IDLE_LOAD + 100 * power / limits["power_kw"]
            continue
        if not t or op.get("strategy") not in MILLS or t["kind"] != "flat_end":
            continue
        d, z = float(t["diameter_mm"]), int(t.get("flutes") or m.flutes)
        rpm, feed = _speeds(op, t)
        finish = not op.get("allowance") and op["strategy"] not in ("adaptive", "face")
        ae = (
            float(op.get("allowance") or 0.3)
            if op["strategy"] == "outline"
            else min(float(op.get("stepover") or d * 0.45), d)
        )
        ap = (
            0.2
            if finish and op["strategy"] == "floor"
            else min(float(op.get("stepdown") or d / 2), float(t.get("flute_mm", d)))
        )
        try:
            v = cutting_values(
                job.get("material", "aluminium"),
                d,
                z,
                float(t.get("flute_mm", 3 * d)),
                float(t["length_mm"]),
                math.pi * d * rpm / 1000,
                feed / rpm / z,
                ap,
                ae,
                spindle=limits,
            )
        except InputError:
            continue
        out[int(key)] = IDLE_LOAD + 100 * v["power_kw"] / limits["power_kw"]
    return out


def _planned(result: dict) -> tuple[np.ndarray, np.ndarray]:
    width = len(result["machine"]["axes"])
    values = np.frombuffer(base64.b64decode(result["axis_values"]), "<f4").reshape(-1, width).astype(float)
    return values, np.frombuffer(base64.b64decode(result["times"]), "<f4").astype(float)


def _nearest(q: np.ndarray, use: np.ndarray, line: np.ndarray, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Distance of one reading to each planned move from first to last, and the share of the move at the near point."""
    a, b = line[first:last][:, use], line[first + 1 : last + 1][:, use]
    d = b - a
    share = np.clip(((q[use] - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    return np.linalg.norm(q[use] - a - share[:, None] * d, axis=1), share


def _follow(
    points: np.ndarray, known: np.ndarray, line: np.ndarray, start: np.ndarray, clock: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place of each reading on the planned line: move, share of the move and distance.

    The first reading may lie anywhere. After it the place never goes back and may run ahead of the clock by the
    factor of a feed override only, so a wrong position is not taken for a later part of the program. When the
    readings stay away from this stretch but fit exactly further on, the place is taken up there.
    """
    size = len(points)
    move, share, gap = np.zeros(size, int), np.zeros(size), np.zeros(size)
    count, steps = len(line) - 1, np.diff(clock, prepend=clock[0])
    usual = float(np.median(steps[1:])) if size > 1 else 1.0
    at, part, lost = 0, 0.0, 0
    for n, (q, use) in enumerate(zip(points, known)):
        whole = n == 0 or lost >= LOST_READINGS
        now, dt = start[at] + part * (start[at + 1] - start[at]), min(steps[n], 3 * usual)
        last = count if whole else min(int(np.searchsorted(start, now + OVERRIDE * dt + SLACK_S)) + 1, count)
        away, t = _nearest(q, use, line, at, max(last, at + 1))
        if t[0] < part:
            a, b = line[at][use], line[at + 1][use]
            t[0], away[0] = part, np.linalg.norm(q[use] - a - part * (b - a))
        when = start[at : at + len(t)] + t * np.diff(start[at : at + len(t) + 1])
        # looking everywhere, the first of equally near places counts; else the one that fits the clock best
        cost = away + DRIFT_MM_S * np.abs(when - now - dt)
        k = int(np.argmax(away <= away.min() + 0.05)) if whole else int(cost.argmin())
        if whole and n and away[k] > FOUND_MM:
            k = 0
        at, part = at + k, float(t[k])
        move[n], share[n], gap[n] = at, part, away[k]
        lost = lost + 1 if away[k] > LOST_MM else 0
    return move, share, gap


def twin_compare(job: dict, samples: list, machine: dict | None = None, limits: dict | None = None) -> dict:
    """Time, load and position of each operation in plan and reality, with warnings."""
    limit = {**LIMITS, **(limits or {})}
    require(set(limit) == set(LIMITS), "Unknown limit for the twin")
    limit = {k: number(v, k.replace("_", " "), 1e-6, 1e6) for k, v in limit.items()}
    rows = read_samples(samples, FILE_ROWS)
    require(len(rows) >= 2, "The twin needs at least two readings")
    require(
        all(a["time"] <= b["time"] for a, b in zip(rows, rows[1:])), "The readings must be in the order of their time"
    )
    result = simulate(job, machine or job.get("machine_model"), contacts_wanted=False)
    values, times = _planned(result)
    names = result["machine"]["axes"]
    line = np.vstack([values[:1], values])
    shown = np.array([[q["axes"].get(k, np.nan) for k in names] for q in rows])
    known = np.isfinite(shown)
    require(bool(known.any(1).all()), "Every reading needs at least one axis position of this machine")
    start = np.concatenate([[0.0], times])
    clock = np.array([q["time"] for q in rows]) - rows[0]["time"]
    move, share, gap = _follow(np.nan_to_num(shown), known, line, start, clock)
    planned_time = start[move] + share * (start[np.minimum(move + 1, len(times))] - start[move])
    move = np.minimum(move, len(times) - 1)
    from .program import plan_program

    plan = plan_program(
        {k: v for k, v in job.items() if k != "setups"} | {"setups": job["setups"]} if job.get("setups") else job
    )
    owner = np.array([m["operation"] for m in plan["moves"]])[move]
    cutting = np.array([m["kind"] == "cut" for m in plan["moves"]])[move]
    load = np.array([q.get("load", np.nan) for q in rows])
    state = [q["state"] for q in rows]
    expected = _expected_loads(job, result)
    warnings: list[dict] = []
    warn = lambda k, kind, text: warnings.append(
        {"sample": int(k), "time": float(clock[k]), "operation": int(owner[k]), "kind": kind, "text": text}
    )
    operations = []
    for op in np.unique(owner):
        mine = np.where(owner == op)[0]
        operations.append(
            _operation(int(op), mine, job, result, expected, clock, load, gap, cutting, planned_time, limit, warn)
        )
    for k, s in enumerate(state):
        if s == "alarm" and (k == 0 or state[k - 1] != "alarm"):
            warn(k, "alarm", "The machine reports an alarm")
    _stops(state, clock, limit["stop_s"], warn)
    warnings.sort(key=lambda w: w["sample"])
    return clean(
        {
            "simulated": any(q.get("simulated") for q in rows),
            "samples": len(rows),
            "axes": names,
            "clock": clock,
            "planned_time": planned_time,
            "positions": np.where(known, shown, line[np.minimum(move + 1, len(line) - 1)]),
            "gap_mm": gap,
            "load": [None if math.isnan(v) else v for v in load],
            "expected_load": [expected.get(int(o)) if c else IDLE_LOAD for o, c in zip(owner, cutting)],
            "rpm": [q.get("rpm") for q in rows],
            "feed": [q.get("feed") for q in rows],
            "state": state,
            "move": move,
            "operation_of": owner,
            "share": share,
            "operations": operations,
            "warnings": warnings[:300],
            "warning_count": len(warnings),
            "real_seconds": float(clock[-1]),
            "planned_seconds": float(planned_time[-1] - planned_time[0]),
            "largest_gap_mm": float(gap.max()),
            "limits": limit,
            "machine": result["machine"],
            "bodies": result["bodies"],
            "to_base": result["to_base"],
            "shift": result["shift"],
            "qualified_for_machine": False,
            "scope": "the twin only reads; the expected load is an estimate from cutting force and spindle power",
        }
    )


def _operation(op, mine, job, result, expected, clock, load, gap, cutting, planned_time, limit, warn) -> dict:
    """One row of the comparison; warnings are written on the way."""
    span = lambda t: float(t[mine[-1]] - t[mine[0]])
    real, plan = span(clock), span(planned_time)
    cuts = mine[cutting[mine] & np.isfinite(load[mine])]
    mean = float(load[cuts].mean()) if len(cuts) else None
    want = expected.get(op)
    row = {
        "operation": op,
        "name": job["operations"][op].get("name") or job["operations"][op]["strategy"],
        "real_seconds": real,
        "planned_seconds": plan,
        "mean_load": mean,
        "largest_load": float(load[cuts].max()) if len(cuts) else None,
        "expected_load": want,
        "largest_gap_mm": float(gap[mine].max()),
        "state": "good",
    }
    worst = mine[int(gap[mine].argmax())]
    if gap[worst] > limit["position_mm"]:
        warn(worst, "position", f"{gap[worst]:.2f} mm away from the planned path")
        row["state"] = "bad"
    if want and mean is not None:
        top = cuts[int(load[cuts].argmax())]
        if load[top] > want * (1 + limit["load_share"]) + IDLE_LOAD:
            warn(top, "load", f"Spindle load {load[top]:.0f} %, expected about {want:.0f} %")
            row["state"] = "bad"
    if plan > 5 and real > plan * (1 + limit["time_share"]):
        warn(mine[-1], "time", f"Took {real:.0f} s instead of {plan:.0f} s")
        row["state"] = "bad"
    return row


def _stops(state: list[str], clock: np.ndarray, longest: float, warn) -> None:
    first = None
    for k, s in enumerate([*state, "running"]):
        if s in ("stopped", "ready", "off"):
            first = k if first is None else first
        elif first is not None:
            last = min(k, len(clock) - 1)
            if clock[last] - clock[first] > longest:
                warn(first, "stop", f"The machine stood still for {clock[last] - clock[first]:.0f} s")
            first = None


def simulated_machine(
    job: dict, machine: dict | None = None, step_s: float = 1.0, faults: list | None = None, seed: int = 1
) -> dict:
    """Readings of an imaginary machine that runs this job. Every reading is marked as simulated."""
    step = number(step_s, "time between readings", 0.05, 60)
    planted = faults if faults is not None else []
    require(
        isinstance(planted, list) and set(planted) <= {"position", "load", "slow", "stop"},
        "Faults must be among position, load, slow and stop",
    )
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**31 - 1))
    result = simulate(job, machine or job.get("machine_model"), contacts_wanted=False)
    values, times = _planned(result)
    names = result["machine"]["axes"]
    line = np.vstack([values[:1], values])
    start = np.concatenate([[0.0], times])
    count = min(max(int(start[-1] / step), 2), FILE_ROWS)
    t = np.linspace(0, start[-1], count)
    k = np.clip(np.searchsorted(start, t, side="right") - 1, 0, len(times) - 1)
    share = np.clip((t - start[k]) / np.maximum(start[k + 1] - start[k], 1e-9), 0, 1)
    where = line[k] + share[:, None] * (line[np.minimum(k + 1, len(line) - 1)] - line[k])
    from .program import plan_program

    moves = plan_program(job)["moves"]
    expected = _expected_loads(job, result)
    cut = np.array([m["kind"] == "cut" for m in moves])[k]
    owner = np.array([m["operation"] for m in moves])[k]
    load = np.array([expected.get(int(o), 12.0) if c else IDLE_LOAD for o, c in zip(owner, cut)]) * rng.normal(
        0.93, 0.04, count
    )
    real = t * 1.03
    zone = lambda a, b: slice(int(a * count), max(int(b * count), int(a * count) + 1))
    state = ["running"] * count
    if "load" in planted:
        busy = np.where(cut & (load > IDLE_LOAD * 1.5))[0]
        if len(busy):
            peak = busy[len(busy) // 3 : len(busy) // 3 + max(3, len(busy) // 60)]
            load[peak] *= 2.2
    if "position" in planted:
        where[zone(0.6, 0.62), 0] += 1.4
    if "slow" in planted:
        real[zone(0.3, 0.5).start :] += np.linspace(0, 0.25 * start[-1], count - zone(0.3, 0.5).start)
    if "stop" in planted:
        q = int(0.8 * count)
        real[q + 1 :] += 45.0
        state[q] = "stopped"
    where = where + rng.normal(0, 0.003, where.shape)
    rows = [
        {
            "time": round(float(real[n]), 3),
            "axes": {a: round(float(v), 4) for a, v in zip(names, where[n])},
            "load": round(float(max(load[n], 0)), 2),
            "rpm": float(moves[k[n]]["rpm"]),
            "feed": float(moves[k[n]]["feed"]),
            "state": state[n],
            "simulated": True,
        }
        for n in range(count)
    ]
    return clean({"samples": rows, "simulated": True, "machine": result["machine"]["name"], "faults": planted})


__all__ = ["simulated_machine", "twin_compare"]
