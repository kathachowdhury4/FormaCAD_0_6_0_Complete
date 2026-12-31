"""Lean manufacturing calculators: takt time, line balancing, value-stream metrics, kanban sizing.

* takt_time: available time / customer demand.
* balance_line: assembly-line balancing with precedence constraints.
    Traditional:  largest-candidate rule (longest task first among the feasible ones).
    Upgraded:     ranked positional weight (Helgeson-Birnie) followed by a pairwise-swap improvement that reduces
                  the station count or, at equal count, the smoothness index.
* value_stream: lead time, value-added time and process-cycle efficiency from a list of process steps and
  inventories (Little's law converts inventory to waiting time).
* kanban_count: N = D x L x (1 + safety) / container size, rounded up.
"""

from __future__ import annotations

import math


class LeanError(ValueError):
    pass


def takt_time(available_s: float, demand_units: float) -> float:
    if available_s <= 0 or demand_units <= 0:
        raise LeanError("available time and demand must be positive")
    return available_s / demand_units


def _check(tasks: dict, prec: dict, cycle: float):
    for t, d in tasks.items():
        if d <= 0:
            raise LeanError(f"task {t!r} needs a positive duration")
        if d > cycle + 1e-12:
            raise LeanError(f"task {t!r} ({d}) is longer than the cycle time ({cycle})")
    for t, ps in prec.items():
        for p in ps:
            if p not in tasks or t not in tasks:
                raise LeanError(f"precedence refers to unknown task {p!r} or {t!r}")
    # cycle check
    seen, stack = set(), set()

    def dfs(u):
        stack.add(u)
        for v in [k for k, ps in prec.items() if u in ps]:
            if v in stack:
                raise LeanError("precedence graph has a cycle")
            if v not in seen:
                dfs(v)
        stack.discard(u)
        seen.add(u)

    for t in tasks:
        if t not in seen:
            dfs(t)


def _assign(order: list, tasks: dict, prec: dict, cycle: float) -> list[list]:
    stations: list[list] = []
    done: set = set()
    remaining = list(order)
    while remaining:
        cur, load = [], 0.0
        while True:
            pick = None
            for t in remaining:
                if all(p in done for p in prec.get(t, ())) and load + tasks[t] <= cycle + 1e-9:
                    pick = t
                    break
            if pick is None:
                break
            cur.append(pick)
            load += tasks[pick]
            done.add(pick)
            remaining.remove(pick)
        if not cur:
            raise LeanError("no feasible assignment (check precedence and cycle time)")
        stations.append(cur)
    return stations


def _metrics(stations, tasks, cycle):
    loads = [sum(tasks[t] for t in s) for s in stations]
    total = sum(tasks.values())
    n = len(stations)
    return {
        "stations": stations,
        "loads": loads,
        "n_stations": n,
        "theoretical_min": math.ceil(total / cycle - 1e-9),
        "efficiency": total / (n * cycle),
        "balance_delay": 1 - total / (n * cycle),
        "smoothness_index": math.sqrt(sum((max(loads) - x) ** 2 for x in loads)),
    }


def balance_largest_candidate(tasks: dict, prec: dict, cycle: float) -> dict:
    _check(tasks, prec, cycle)
    order = sorted(tasks, key=lambda t: -tasks[t])
    return _metrics(_assign(order, tasks, prec, cycle), tasks, cycle)


def balance_rpw(tasks: dict, prec: dict, cycle: float, improve: bool = True) -> dict:
    _check(tasks, prec, cycle)
    succ = {t: [k for k, ps in prec.items() if t in ps] for t in tasks}
    memo: dict = {}

    def follow(t):
        if t not in memo:
            s = set()
            for v in succ[t]:
                s.add(v)
                s |= follow(v)
            memo[t] = s
        return memo[t]

    pw = {t: tasks[t] + sum(tasks[v] for v in follow(t)) for t in tasks}
    order = sorted(tasks, key=lambda t: -pw[t])
    best = _metrics(_assign(order, tasks, prec, cycle), tasks, cycle)
    if improve:
        improved = True
        while improved:
            improved = False
            for i in range(len(order)):
                for j in range(i + 1, min(i + 6, len(order))):
                    o = order[:]
                    o[i], o[j] = o[j], o[i]
                    try:
                        m = _metrics(_assign(o, tasks, prec, cycle), tasks, cycle)
                    except LeanError:
                        continue
                    if (m["n_stations"], m["smoothness_index"]) < (best["n_stations"], best["smoothness_index"] - 1e-9):
                        best, order, improved = m, o, True
    return best


def value_stream(steps: list[dict], takt_s: float) -> dict:
    """steps: [{"name", "cycle_s", "inventory_units"}...]; inventory before each step, waiting = inventory x takt."""
    va = sum(s["cycle_s"] for s in steps)
    wait = sum(s.get("inventory_units", 0) * takt_s for s in steps)
    lead = va + wait
    return {
        "value_added_s": va,
        "waiting_s": wait,
        "lead_time_s": lead,
        "pce": va / lead if lead else float("nan"),
        "bottleneck": max(steps, key=lambda s: s["cycle_s"])["name"],
        "over_takt": [s["name"] for s in steps if s["cycle_s"] > takt_s],
    }


def kanban_count(demand_per_h: float, lead_time_h: float, container: int, safety: float = 0.1) -> int:
    if container < 1:
        raise LeanError("container size must be >= 1")
    return math.ceil(demand_per_h * lead_time_h * (1 + safety) / container)


def verify() -> dict:
    # Classic 11-task example (Groover, Automation, Production Systems and CIM, Ex. 15.x style data), cycle 1.0 min
    tasks = {
        "1": 0.2,
        "2": 0.4,
        "3": 0.7,
        "4": 0.1,
        "5": 0.3,
        "6": 0.11,
        "7": 0.32,
        "8": 0.6,
        "9": 0.27,
        "10": 0.38,
        "11": 0.5,
        "12": 0.12,
    }
    prec = {
        "2": ["1"],
        "3": ["1"],
        "4": ["2"],
        "5": ["2"],
        "6": ["3"],
        "7": ["3"],
        "8": ["6"],
        "9": ["4", "5"],
        "10": ["9", "8", "7"],
        "11": ["10"],
        "12": ["11"],
    }
    lc = balance_largest_candidate(tasks, prec, 1.0)
    rp = balance_rpw(tasks, prec, 1.0)
    feasible = all(_feasible(m["stations"], tasks, prec, 1.0) for m in (lc, rp))
    return {
        "largest_candidate_stations": lc["n_stations"],
        "rpw_stations": rp["n_stations"],
        "theoretical_min": rp["theoretical_min"],
        "rpw_efficiency": rp["efficiency"],
        "takt": takt_time(27000, 450),
        "kanban": kanban_count(120, 2, 25, 0.1),
        "pass": feasible
        and rp["n_stations"] <= lc["n_stations"]
        and rp["n_stations"] >= rp["theoretical_min"]
        and kanban_count(120, 2, 25, 0.1) == 11,
    }


def _feasible(stations, tasks, prec, cycle) -> bool:
    pos = {t: i for i, s in enumerate(stations) for t in s}
    if set(pos) != set(tasks):
        return False
    if any(sum(tasks[t] for t in s) > cycle + 1e-9 for s in stations):
        return False
    return all(pos[p] <= pos[t] for t, ps in prec.items() for p in ps)
