"""Offline channel synchronization with start barriers and exclusive resources."""

from __future__ import annotations
from collections import defaultdict
from .core import require, number


def synchronized_channels(channels):
    """Deterministic feasible list schedule; start-group jobs run concurrently.

    All jobs in a group reserve their own declared resources only for their
    respective durations. Subsequent channel jobs may start after completion
    of the entire group (conservative finish barrier).
    """
    require(isinstance(channels, list) and 1 <= len(channels) <= 12, "Channel count")
    jobs = {}
    groups = defaultdict(list)
    edges = defaultdict(set)
    channel_ids = set()

    def identifier(v, label):
        require(isinstance(v, str) and 1 <= len(v) <= 80, label)
        return v

    for ch in channels:
        name = identifier(ch["id"], "Channel ID")
        require(name not in channel_ids, "Duplicate channel")
        channel_ids.add(name)
        ops = ch["operations"]
        require(isinstance(ops, list) and 1 <= len(ops) <= 150, "Channel operation count")
        previous = None
        for op in ops:
            oid = identifier(op["id"], "Operation ID")
            require(oid not in jobs, "Duplicate operation")
            grp = ("barrier", identifier(op["start_group"], "Start group")) if "start_group" in op else ("single", oid)
            duration = number(op["duration_s"], "Duration", 1e-6, 1e6)
            resources = op.get("resources", [])
            deps = op.get("after", [])
            require(
                isinstance(resources, list) and len(resources) <= 40 and isinstance(deps, list) and len(deps) <= 100,
                "Resource/dependency count",
            )
            resources = [identifier(r, "Resource ID") for r in resources]
            deps = [identifier(d, "Predecessor ID") for d in deps]
            require(len(set(resources)) == len(resources), "Duplicate resource")
            jobs[oid] = {
                "id": oid,
                "channel": name,
                "group": grp,
                "duration": duration,
                "resources": resources,
                "after": deps,
            }
            groups[grp].append(oid)
            if previous is not None:
                edges[grp].add(previous)
            previous = grp
    require(len(jobs) <= 500, "Operation budget")
    for oid, row in jobs.items():
        for dep in row["after"]:
            require(dep in jobs, "Unknown predecessor")
            edges[row["group"]].add(jobs[dep]["group"])
    for grp, ids in groups.items():
        seen = set()
        for oid in ids:
            r = jobs[oid]
            tokens = [("channel", r["channel"])] + [("resource", v) for v in r["resources"]]
            require(not seen.intersection(tokens), "Synchronized group has conflicting exclusive resources")
            seen.update(tokens)
        require(grp not in edges[grp], "Contradictory intra-group sequencing")
    remaining = set(groups)
    finish = {}
    calendar = defaultdict(list)
    result = []
    while remaining:
        ready = sorted(g for g in remaining if edges[g] <= finish.keys())
        require(bool(ready), "Channel synchronization deadlock")
        candidates = []
        for g in ready:
            t = max((finish[h] for h in edges[g]), default=0.0)
            pending = [
                (
                    jobs[oid]["duration"],
                    [("channel", jobs[oid]["channel"])] + [("resource", r) for r in jobs[oid]["resources"]],
                )
                for oid in groups[g]
            ]
            # Jump past every colliding reservation, until all intervals fit.
            while True:
                conflicts = [
                    end
                    for duration, tokens in pending
                    for token in tokens
                    for start, end in calendar[token]
                    if t < end and t + duration > start
                ]
                if not conflicts:
                    break
                t = max(conflicts)
            candidates.append((t, g))
        start, g = min(candidates)
        for oid in groups[g]:
            row = jobs[oid]
            end = start + row["duration"]
            tokens = [("channel", row["channel"])] + [("resource", r) for r in row["resources"]]
            for token in tokens:
                calendar[token].append((start, end))
            result.append(
                {
                    "id": oid,
                    "channel": row["channel"],
                    "start_s": start,
                    "end_s": end,
                    "resources": row["resources"],
                    "start_group": g[1] if g[0] == "barrier" else None,
                }
            )
        finish[g] = max(start + jobs[oid]["duration"] for oid in groups[g])
        remaining.remove(g)
    return {
        "operations": sorted(result, key=lambda r: (r["start_s"], r["channel"], r["id"])),
        "makespan_s": max(finish.values()),
        "scope": "offline fixed-order multi-channel start/finish barrier and resource scheduling; not controller M-code generation, collision or optimality certification",
        "release_authorized": False,
    }
