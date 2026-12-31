"""Feed, speed and depth for one milling operation, judged by force, power, tool life and chatter.

``cutting_values`` calculates one set of values with the core models: chip force after Kienzle, force and power of
a helical mill, tool life after Taylor, stability of milling. ``cutting_choice`` starts from the usual values. With
permission a search that learns from these calculations looks for cheaper values; each proposal is calculated by
the same core models, and the usual values stay unless the gain is clear.
"""

from __future__ import annotations

import math
from typing import Any

from .core import InputError, clean, integer, number, require
from .cutting_data import SOURCE, Material, material, spindle_of
from .milling_force import helical_milling_forces
from .milling_stability import Spring, damped_limit, tool_spring

RADIAL_SHARE, AXIAL_SHARE = 0.35, 0.15  # radial and axial force as a share of the tangential force
LIFE_FEED, LIFE_DEPTH = 0.3, 0.12  # exponents of feed and depth in V * T^n * f^a * d^b = C
HELIX_DEG = 35.0
POWER_SHARE = 0.85
CHATTER_SHARE = 0.8
ECONOMY = {"machine_per_h": 60.0, "tool_price": 45.0, "edges": 1.0, "change_min": 2.0}
LIMIT_NAMES = {
    "speed": "Spindle speed",
    "feed": "Machine feed",
    "power": "Spindle power",
    "torque": "Spindle torque",
    "bending": "Bending of the tool",
    "chatter": "Chatter",
    "tooth": "Load on a tooth",
    "length": "Cutting length",
    "life": "Shortest tool life",
}


def _economy(row: dict | None) -> dict:
    out = {**ECONOMY, **(row or {})}
    return {k: number(out[k], k.replace("_", " "), 1e-6, 1e6) for k in ECONOMY}


def _engagement(ae: float, diameter: float) -> tuple[float, float]:
    """Entry and exit angle of a climb cut."""
    return math.pi - math.acos(1 - 2 * min(ae / diameter, 1.0)), math.pi


def _chip(fz: float, ae: float, diameter: float) -> float:
    """Mean chip thickness over the engaged arc."""
    start, end = _engagement(ae, diameter)
    return fz * (math.cos(start) - math.cos(end)) / (end - start)


def tooth_limit(m: Material, diameter: float) -> float:
    """Largest sound feed per tooth: twice the usual one."""
    return 2.0 * m.fz_share * diameter


def cutting_values(
    material_key: str,
    diameter_mm: float,
    flutes: int,
    flute_mm: float,
    length_mm: float,
    vc_m_min: float,
    fz_mm: float,
    ap_mm: float,
    ae_mm: float,
    volume_mm3: float = 10_000.0,
    spindle: dict | None = None,
    economy: dict | None = None,
    spring: dict | None = None,
    bending_limit_mm: float = 0.05,
    life_limit_min: float = 10.0,
) -> dict:
    """Time, cost and the use of every limit for one set of cutting values."""
    m, limits, money = material(material_key), spindle_of(spindle), _economy(economy)
    d = number(diameter_mm, "tool diameter", 0.2, 200)
    z = integer(flutes, "teeth", 1, 20)
    flute, length = number(flute_mm, "cutting length", 0.1, 500), number(length_mm, "tool length", 0.1, 1000)
    vc, fz = number(vc_m_min, "cutting speed", 1, 5000), number(fz_mm, "feed per tooth", 1e-4, 5)
    ap, ae = number(ap_mm, "depth of cut", 1e-3, 500), number(ae_mm, "width of cut", 1e-3, d)
    volume = number(volume_mm3, "volume", 1e-3, 1e12)
    soft = Spring.read(spring or tool_spring(d, length))
    rpm = 1000 * vc / (math.pi * d)
    feed = rpm * z * fz
    kc = m.kc11 * max(_chip(fz, ae, d), 1e-3) ** -m.mc
    start, end = _engagement(ae, d)
    force = helical_milling_forces(
        d,
        z,
        HELIX_DEG,
        ap,
        fz,
        rpm,
        [math.degrees(start), math.degrees(end)],
        {"Kt": kc, "Kr": RADIAL_SHARE * kc, "Ka": AXIAL_SHARE * kc},
        angular_samples=120,
        axial_slices=12,
    )
    power = force["mean_power_W"] / 1000
    torque = force["mean_power_W"] / (rpm * 2 * math.pi / 60)
    peak = force["peak_resultant_N"]
    # a wave on the surface changes the force by the slope of the force law, not by its mean
    stable = damped_limit(soft, z, kc * (1 - m.mc), RADIAL_SHARE, (start, end), rpm, vc)
    usual_fz, usual_ap = m.fz_share * d, d / 2
    life = m.life_min * (m.vc_mill / vc * (usual_fz / fz) ** LIFE_FEED * (usual_ap / ap) ** LIFE_DEPTH) ** (
        1 / m.taylor_n
    )
    minutes = volume / (ap * ae * feed)
    wear = minutes / life
    cost = (minutes + wear * money["change_min"]) * money["machine_per_h"] / 60 + wear * money["tool_price"] / money[
        "edges"
    ]
    use = {
        "speed": rpm / limits["rpm_max"],
        "feed": feed / limits["feed_max_mm_min"],
        "power": power / (POWER_SHARE * limits["power_kw"]),
        "torque": torque / (POWER_SHARE * limits["torque_nm"]),
        "bending": peak / soft.stiffness_n_mm / number(bending_limit_mm, "bending limit", 1e-4, 10),
        "chatter": ap / (CHATTER_SHARE * stable) if math.isfinite(stable) else 0.0,
        "tooth": fz / tooth_limit(m, d),
        "length": ap / flute,
        "life": number(life_limit_min, "shortest tool life", 0.1, 1e5) / life,
    }
    worst = max(use, key=use.get)
    return clean(
        {
            "rpm": rpm,
            "feed_mm_min": feed,
            "vc_m_min": vc,
            "fz_mm": fz,
            "ap_mm": ap,
            "ae_mm": ae,
            "cutting_time_min": minutes,
            "cost": cost,
            "tool_life_min": life,
            "peak_force_N": peak,
            "power_kw": power,
            "torque_nm": torque,
            "bending_mm": peak / soft.stiffness_n_mm,
            "stable_depth_mm": stable if math.isfinite(stable) else None,
            "specific_force_n_mm2": kc,
            "removal_mm3_min": ap * ae * feed,
            "use": use,
            "highest_use": use[worst],
            "tightest_limit": LIMIT_NAMES[worst],
            "allowed": use[worst] <= 1 + 1e-9,
            "qualified_for_machine": False,
            "scope": "mean chip force, ideal helical teeth, zero-order stability with equal bending in x and y; "
            + SOURCE,
        }
    )


def _tool_input(tool: dict, m: Material) -> dict:
    return {
        "diameter_mm": float(tool["diameter_mm"]),
        "flutes": int(tool.get("flutes", m.flutes)),
        "flute_mm": float(tool.get("flute_mm", tool["length_mm"])),
        "length_mm": float(tool["length_mm"]),
    }


def usual_values(m: Material, tool: dict, ap: float, ae: float, judge) -> tuple[dict, int]:
    """Table values; the depth and then the speed go down until every limit holds."""
    d = tool["diameter_mm"]
    values = {"vc_m_min": m.vc_mill, "fz_mm": m.fz_share * d, "ap_mm": min(ap, tool["flute_mm"]), "ae_mm": min(ae, d)}
    top = judge(values)["use"]["speed"]
    if top > 1:
        values["vc_m_min"] /= top
    for step in range(60):
        found = judge(values)
        if found["allowed"]:
            return values, step
        tight = max(found["use"], key=found["use"].get)
        name = {"feed": "fz_mm", "tooth": "fz_mm", "speed": "vc_m_min", "life": "vc_m_min"}.get(tight, "ap_mm")
        values[name] *= 0.85
        if values["ap_mm"] < 0.003 * d:
            break
    raise InputError("No usual cutting values keep all limits; use a shorter tool or smaller width of cut")


def cutting_choice(
    material_key: str,
    tools: list[dict],
    ap_mm: float,
    ae_mm: float,
    volume_mm3: float,
    max_ap_mm: float | None = None,
    spindle: dict | None = None,
    economy: dict | None = None,
    spring: dict | None = None,
    bending_limit_mm: float = 0.05,
    life_limit_min: float = 10.0,
    runs: int = 40,
    seed: int = 7,
    min_improvement: float = 0.05,
    try_upgrade: bool = False,
) -> dict:
    """Usual values for the first tool, or learned values that the core models show to be clearly cheaper."""
    m = material(material_key)
    require(isinstance(tools, list) and 1 <= len(tools) <= 4, "Give one to four tools")
    require(type(try_upgrade) is bool, "Permission must be true or false")
    depth = number(max_ap_mm if max_ap_mm is not None else ap_mm, "largest depth of cut", 1e-3, 500)
    fixed = {
        "material_key": material_key,
        "volume_mm3": volume_mm3,
        "spindle": spindle,
        "economy": economy,
        "bending_limit_mm": bending_limit_mm,
        "life_limit_min": life_limit_min,
    }
    first = _tool_input(tools[0], m)
    judge = lambda tool, values, k=0: cutting_values(**fixed, **tool, **values, spring=spring if k == 0 else None)
    values, reduced = usual_values(
        m,
        first,
        number(ap_mm, "depth of cut", 1e-3, 500),
        number(ae_mm, "width of cut", 1e-3, 500),
        lambda v: judge(first, v),
    )
    core = judge(first, values)
    out = {
        "selected": "core",
        "tool": tools[0],
        "values": core,
        "core": core,
        "core_reduced": reduced > 0,
        "comparison": [
            {
                "route": "usual values",
                "tool": tools[0].get("name", "first tool"),
                "cost": core["cost"],
                "time_min": core["cutting_time_min"],
                "wins": False,
            }
        ],
        "reason": "usual values are the default; no permission to search",
        "source": SOURCE,
        "release_authorized": False,
    }
    if not try_upgrade:
        return clean(out)
    best: dict[str, Any] | None = None
    quality = []
    for k, tool in enumerate(tools):
        found = _search(
            m,
            _tool_input(tool, m),
            min(values["ae_mm"], tool["diameter_mm"]),
            depth,
            lambda t, v, k=k: judge(t, v, k),
            integer(runs, "runs", 12, 80),
            seed + k,
            values if k == 0 else None,
        )
        quality.append(found["quality"])
        row = {
            "route": "learned search",
            "tool": tool.get("name", f"tool {k + 1}"),
            "cost": None,
            "time_min": None,
            "wins": False,
            "plain_cost": found["plain"],
        }
        if found["best"]:
            row.update(cost=found["best"]["cost"], time_min=found["best"]["cutting_time_min"])
            if best is None or row["cost"] < best["values"]["cost"]:
                best = {"tool": tool, "values": found["best"], "row": row}
        out["comparison"].append(row)
    gain = 1 - best["values"]["cost"] / core["cost"] if best else 0.0
    out["learning"] = {
        "calculations": 2 * runs * len(tools),
        "median_error_of_forecast": min((q for q in quality if q is not None), default=None),
        "trained_on": "calculations of the core models made in this search",
    }
    if best and gain >= number(min_improvement, "minimum improvement", 0.001, 0.9):
        best["row"]["wins"] = True
        out.update(
            selected="learned",
            tool=best["tool"],
            values=best["values"],
            reason=f"the core models show {100 * gain:.0f} % lower cost with all limits kept",
        )
    else:
        out["reason"] = "core retained: no learned values are cheaper by the minimum gain"
    out["active_limits"] = [
        LIMIT_NAMES[k] for k, v in sorted(out["values"]["use"].items(), key=lambda q: -q[1]) if v >= 0.9
    ]
    return clean(out)


def _search(
    m: Material, tool: dict, width: float, depth: float, judge, runs: int, seed: int, start: dict | None
) -> dict:
    """Learned search over speed, feed, depth and width; the plain search with equal effort stands beside it."""
    import numpy as np

    from .ai_design_loop import DesignLoop, Limit, Variable, _latin

    d = tool["diameter_mm"]
    deepest = min(depth, tool["flute_mm"])
    known = [
        Variable("vc_m_min", "vc", 0.3 * m.vc_mill, 2.0 * m.vc_mill),
        Variable("fz_mm", "fz", 0.3 * m.fz_share * d, tooth_limit(m, d)),
        Variable("ap_mm", "ap", 0.05 * deepest, deepest),
        Variable("ae_mm", "ae", 0.1 * min(width, d / 2), max(width, 0.2 * d) if width < d else d),
    ]
    results: dict[tuple, dict] = {}

    def calculate(values: dict) -> dict:
        found = judge(tool, values)
        results[tuple(values.values())] = found
        return found

    loops = []
    for k in (0, 1):
        loop = DesignLoop(
            calculate, known, [{"result": "cost", "weight": 1.0}], [Limit("highest_use", 1.0, None)], True, seed + k
        )
        if start:
            shares = np.clip([(start[v.name] - v.low) / (v.high - v.low) for v in known], 0, 1)
            loop.try_design(shares, "usual values")
        for row in _latin(10 if k == 0 else runs, len(known), np.random.default_rng(seed + k)):
            loop.try_design(row, "start plan")
        while k == 0 and len(loop.runs) < runs:
            point, forecast = loop.propose()
            loop.try_design(point, "learned proposal", forecast)
        loops.append(loop)
    best, plain = loops[0].best(), loops[1].best()
    checks = [abs(r.predicted - r.goal) / r.goal for r in loops[0].runs if r.predicted is not None and r.goal]
    return {
        "best": results[tuple(best.values.values())] if best else None,
        "plain": plain.goal if plain else None,
        "quality": float(np.median(checks)) if checks else None,
    }


def as_choice(params: dict, gain: float) -> dict[str, Any]:
    """The learned search as an upgrade of the pipeline."""
    from .heavy_runner import RUNNER

    r = RUNNER.run("cutting_choice", {**params, "try_upgrade": True, "min_improvement": gain}, 170.0)
    rows = [{"route": f"{c['route']}, {c['tool']}", "value": c["cost"], "wins": c["wins"]} for c in r["comparison"]]
    return {
        "locked": False,
        "ran": True,
        "evidence": "cost with all limits, calculated by the core models",
        "reason": r["reason"],
        "selected": r["selected"],
        "result": r,
        "comparison": rows,
    }
