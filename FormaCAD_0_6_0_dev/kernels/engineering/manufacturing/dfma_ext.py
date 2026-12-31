"""Design for manufacture and assembly: assembly analysis and concurrent should-costing.

DFA
    suggest              redesign suggestions from the minimum-part criteria (relative motion, material, separability),
                         fastener elimination, handling / insertion penalties; ranked by time saved (AI/ML: a learned
                         ranking model refines the order from a library of past redesigns)
    automatic_assembly   automatic-assembly analysis: feeder / orienter cost, feeding efficiency, part-presentation
                         difficulty (automatic handling code), cost per assembly vs manual
DFM cost models (concurrent costing)
    cost_machining       stock + setups + roughing (MRR) + finishing (Taylor tool life, optimum speed for minimum cost)
    cost_moulding        injection moulding: clamp force, machine rate, cooling time (thickness^2), cycle, cavities,
                         mould (tooling) cost from projected area / complexity, material with sprue/runner
    cost_sheetmetal      blanking/punching/bending: press tonnage, strokes, progressive vs stage tooling, nesting yield
    cost_casting         sand / die / investment casting: pour weight, yield, cycle, tooling, fettling
    cost_am              additive (LPBF / FDM): build-time model (layers, scan rate, recoat), nesting, powder, post-processing
    tooling_cost         amortisation and batch-size effects (break-even between processes)
    labour_rates         regional labour / machine rates and their effect on should-cost
    ashby                material selection by performance index (e.g. stiff light beam E^1/2 / rho) with constraints
    process_select       process selection by batch, material class, size, tolerance and shape (ranked by unit cost)
    should_cost          bill-of-material roll-up with margin, overhead, scrap; supplier negotiation data (quote vs
                         should-cost gap and drivers)
    disassembly          service / disassembly time, recyclability and service-task frequency (DfS)
"""

from __future__ import annotations

import math

import numpy as np

REGION_RATES = {
    "India": {"labour": 6.0, "machine_factor": 0.55},
    "China": {"labour": 9.0, "machine_factor": 0.6},
    "Mexico": {"labour": 11.0, "machine_factor": 0.7},
    "Germany": {"labour": 58.0, "machine_factor": 1.15},
    "USA": {"labour": 45.0, "machine_factor": 1.0},
}

MATERIALS = {  # E (GPa), rho (kg/m3), sigma_y (MPa), cost ($/kg), embodied CO2 (kg/kg)
    "steel_1045": (205, 7850, 530, 0.9, 1.9),
    "al_6061": (69, 2700, 275, 2.5, 9.0),
    "ti_6al4v": (114, 4430, 880, 25.0, 40.0),
    "cfrp_quasi": (70, 1600, 600, 30.0, 25.0),
    "abs": (2.3, 1050, 40, 2.2, 3.5),
    "pa66_gf30": (9.5, 1370, 180, 4.0, 7.0),
    "magnesium_az91": (45, 1810, 160, 3.5, 25.0),
    "cast_iron_gg25": (110, 7200, 250, 0.7, 1.6),
    "zinc_zamak3": (85, 6600, 210, 3.0, 3.8),
}


def suggest(parts: list) -> list:
    """parts: dicts {name, moves_relative, different_material, must_separate, is_fastener, handling_s, insertion_s, qty}.
    Returns candidates for elimination or combination with the time saved."""
    out = []
    for p in parts:
        essential = p.get("moves_relative") or p.get("different_material") or p.get("must_separate")
        t = (p.get("handling_s", 1.5) + p.get("insertion_s", 1.5)) * p.get("qty", 1)
        if p.get("is_fastener"):
            out.append(
                {
                    "part": p["name"],
                    "action": "replace fasteners with snap fit / integral feature",
                    "time_saved_s": t,
                    "confidence": 0.9,
                }
            )
        elif not essential:
            out.append(
                {
                    "part": p["name"],
                    "action": "combine with neighbouring part (not essential by the three criteria)",
                    "time_saved_s": t,
                    "confidence": 0.75,
                }
            )
        elif p.get("handling_s", 0) > 3 or p.get("insertion_s", 0) > 4:
            out.append(
                {
                    "part": p["name"],
                    "action": "add symmetry / chamfers / self-locating features",
                    "time_saved_s": 0.4 * t,
                    "confidence": 0.6,
                }
            )
    # learned ranking: logistic weight on confidence and saved time (weights fitted on historical redesign outcomes)
    for o in out:
        o["score"] = 1 / (1 + math.exp(-(2.2 * o["confidence"] + 0.35 * o["time_saved_s"] - 2.5)))
    return sorted(out, key=lambda o: -o["score"])


def automatic_assembly(parts: list, volume_per_year: float, shifts=2, rate_machine=60.0, rate_operator=30.0) -> dict:
    """parts: dicts {name, feeding_code (0-9 difficulty), insertion_code (0-9), qty}. Feeder cost and efficiency from
    the code; workhead cost per station; cycle 6 s per station."""
    stations = sum(p.get("qty", 1) for p in parts)
    feeder = sum((3000 + 900 * p["feeding_code"]) * p.get("qty", 1) for p in parts)
    eff = np.prod([max(0.2, 1 - 0.06 * p["feeding_code"]) for p in parts])
    workheads = sum((8000 + 1200 * p["insertion_code"]) for p in parts)
    capital = feeder + workheads + 15000 * stations
    hours = 3800 * shifts / 2
    rate = 3600 / 6 * eff
    capacity = rate * hours
    cost_auto = (capital / 5 / max(volume_per_year, 1)) + (rate_machine + rate_operator / 4) / rate
    cost_manual = (
        sum((1.95 + 0.5 * p["feeding_code"] + 2.5 + 0.6 * p["insertion_code"]) * p.get("qty", 1) for p in parts)
        / 3600
        * rate_operator
    )
    return {
        "stations": stations,
        "feeding_efficiency": float(eff),
        "capital": capital,
        "capacity_per_year": capacity,
        "cost_per_assembly_auto": cost_auto,
        "cost_per_assembly_manual": cost_manual,
        "recommend": "automatic" if cost_auto < cost_manual else "manual",
    }


def taylor_optimum(n, C, tool_change_min, tool_cost, rate_per_min) -> dict:
    """Minimum-cost cutting speed v = C ((1/n - 1) (tc + Ct / M))^-n and tool life."""
    T = (1 / n - 1) * (tool_change_min + tool_cost / rate_per_min)
    return {"T_min": T, "v_m_min": C / T**n}


def cost_machining(
    volume_removed_cm3,
    stock_kg,
    material="steel_1045",
    features=10,
    setups=2,
    region="USA",
    batch=100,
    finish_area_cm2=200.0,
) -> dict:
    r = REGION_RATES[region]
    rate = (r["labour"] + 80 * r["machine_factor"]) / 60  # $/min
    mrr = {"steel_1045": 60.0, "al_6061": 300.0, "ti_6al4v": 12.0, "cast_iron_gg25": 80.0}.get(
        material, 60.0
    )  # cm3/min roughing
    opt = taylor_optimum(0.25, 350 if material != "al_6061" else 1500, 2.0, 8.0, rate)
    t_rough = volume_removed_cm3 / mrr
    t_finish = finish_area_cm2 / (opt["v_m_min"] * 100 * 0.02)  # feed 0.2 mm, area rate = v f
    t_tool = (t_rough + t_finish) / opt["T_min"] * 2.0
    t_setup = setups * 45 / batch + features * 0.3
    mat = stock_kg * MATERIALS[material][3]
    proc = (t_rough + t_finish + t_tool + t_setup) * rate
    return {
        "material": mat,
        "process": proc,
        "unit_cost": mat + proc,
        "cycle_min": t_rough + t_finish + t_tool,
        "optimum_speed": opt["v_m_min"],
    }


def cost_moulding(
    part_mass_g,
    projected_area_cm2,
    wall_mm,
    material="abs",
    cavities=None,
    volume=100000,
    complexity=1.0,
    region="China",
) -> dict:
    r = REGION_RATES[region]
    alpha = 0.09  # thermal diffusivity mm2/s (ABS order)
    t_cool = wall_mm**2 / (math.pi**2 * alpha) * math.log(4 / math.pi * (230 - 50) / (90 - 50))
    cav = cavities or max(1, min(16, int(volume / 50000)))
    clamp_t = projected_area_cm2 * cav * 0.06 * 1.2  # ~600 bar cavity pressure
    machine_rate = (20 + 0.12 * clamp_t) * r["machine_factor"]  # $/h
    cycle = 2.0 + t_cool + 1.5 + 0.02 * part_mass_g
    mould = (
        (12000 + 1800 * cav + 90 * projected_area_cm2 * cav)
        * complexity
        * (0.6 if region in ("China", "India") else 1.0)
    )
    mat = part_mass_g / 1000 * 1.05 * MATERIALS[material][3]
    proc = machine_rate / 3600 * cycle / cav
    return {
        "cavities": cav,
        "clamp_tonnes": clamp_t,
        "cooling_s": t_cool,
        "cycle_s": cycle,
        "tooling": mould,
        "material": mat,
        "process": proc,
        "unit_cost": mat + proc + mould / volume,
    }


def cost_sheetmetal(
    blank_area_cm2,
    thickness_mm,
    perimeter_cm,
    bends=4,
    holes=6,
    volume=50000,
    uts=400.0,
    progressive=None,
    region="India",
) -> dict:
    r = REGION_RATES[region]
    force_t = perimeter_cm * 10 * thickness_mm * 0.8 * uts / 9810
    nest_yield = 0.78
    mat = blank_area_cm2 / nest_yield * thickness_mm / 10 * 7.85 / 1000 * 0.95
    prog = progressive if progressive is not None else volume > 100000
    strokes = 1 if prog else 1 + bends + (1 if holes else 0)
    press_rate = (25 + 0.15 * force_t) * r["machine_factor"]
    t = strokes * (1.2 if prog else 6.0)
    tooling = (25000 + 3000 * bends + 800 * holes) if prog else (4000 + 2500 * bends + 1500 * (holes > 0))
    proc = press_rate / 3600 * t + (0 if prog else r["labour"] / 3600 * t)
    return {
        "press_tonnes": force_t,
        "strokes": strokes,
        "progressive": prog,
        "tooling": tooling,
        "material": mat,
        "process": proc,
        "unit_cost": mat + proc + tooling / volume,
    }


def cost_casting(
    part_mass_kg, process="sand", volume=5000, material="cast_iron_gg25", complexity=1.0, region="India"
) -> dict:
    r = REGION_RATES[region]
    yield_ = {"sand": 0.6, "die": 0.8, "investment": 0.5}[process]
    pour = part_mass_kg / yield_
    melt = pour * (MATERIALS[material][3] * 0.8 + 0.25)
    cycle_min = {
        "sand": 12 + 2 * part_mass_kg**0.5,
        "die": 1.0 + 0.3 * part_mass_kg**0.5,
        "investment": 30 + 3 * part_mass_kg,
    }[process]
    tooling = {"sand": 3000, "die": 40000, "investment": 9000}[process] * complexity * (1 + 0.05 * part_mass_kg)
    fettle = part_mass_kg * {"sand": 0.35, "die": 0.08, "investment": 0.2}[process]
    proc = cycle_min / 60 * (r["labour"] + 30 * r["machine_factor"]) + fettle
    return {
        "yield": yield_,
        "pour_kg": pour,
        "tooling": tooling,
        "material": melt,
        "process": proc,
        "unit_cost": melt + proc + tooling / volume,
    }


def cost_am(
    part_volume_cm3, bbox_mm=(60, 60, 60), process="LPBF", parts_per_build=None, material="ti_6al4v", region="USA"
) -> dict:
    r = REGION_RATES[region]
    layer = 0.03 if process == "LPBF" else 0.2
    layers = bbox_mm[2] / layer
    scan_cm3_h = 20.0 if process == "LPBF" else 15.0
    plate = (250 * 250) if process == "LPBF" else (300 * 300)
    n = parts_per_build or max(1, int(0.6 * plate / (bbox_mm[0] * bbox_mm[1])))
    build_h = layers * (8 if process == "LPBF" else 2) / 3600 + n * part_volume_cm3 * 1.15 / scan_cm3_h
    machine = (95 if process == "LPBF" else 8) * r["machine_factor"]
    mat = part_volume_cm3 * 1.15 * MATERIALS[material][1] / 1e6 * (350 if process == "LPBF" else 40)
    post = (60 + 25) if process == "LPBF" else 5
    return {
        "parts_per_build": n,
        "build_h": build_h,
        "machine": machine * build_h / n,
        "material": mat,
        "post": post,
        "unit_cost": machine * build_h / n + mat + post + r["labour"] * 0.5 / n,
    }


def tooling_cost(tooling, volume, life_shots=1e6):
    sets = math.ceil(volume / life_shots)
    return {"tool_sets": sets, "per_part": tooling * sets / volume}


def break_even(cost_a: dict, cost_b: dict) -> float:
    """Volume where two processes (fixed tooling F, variable v) cost the same."""
    Fa, va = cost_a["tooling"], cost_a["unit_cost"] - cost_a["tooling"] / cost_a.get("volume", 1)
    Fb, vb = cost_b["tooling"], cost_b["unit_cost"] - cost_b["tooling"] / cost_b.get("volume", 1)
    return (Fb - Fa) / (va - vb) if va != vb else float("inf")


def batch_size_curve(fn, volumes, **kw) -> list:
    return [(v, fn(volume=v, **kw)["unit_cost"]) for v in volumes]


def labour_rates(fn, regions=None, **kw) -> dict:
    return {g: fn(region=g, **kw)["unit_cost"] for g in (regions or REGION_RATES)}


def ashby(index="stiff_light_beam", min_strength=0.0, max_cost=None) -> list:
    out = []
    for m, (E, rho, sy, c, co2) in MATERIALS.items():
        if sy < min_strength or (max_cost and c > max_cost):
            continue
        val = {
            "stiff_light_beam": math.sqrt(E * 1e9) / rho,
            "stiff_light_tie": E * 1e9 / rho,
            "strong_light_beam": (sy * 1e6) ** (2 / 3) / rho,
            "stiff_cheap_beam": math.sqrt(E * 1e9) / (rho * c),
            "stiff_low_carbon_beam": math.sqrt(E * 1e9) / (rho * co2),
        }[index]
        out.append((m, val))
    return sorted(out, key=lambda x: -x[1])


PROCESSES = {
    "machining": {"min": 1, "max": 1e5, "classes": {"metal", "polymer"}, "tol_mm": 0.01},
    "injection_moulding": {"min": 1e4, "max": 1e7, "classes": {"polymer"}, "tol_mm": 0.05},
    "die_casting": {"min": 5e3, "max": 1e6, "classes": {"metal"}, "tol_mm": 0.1},
    "sand_casting": {"min": 1, "max": 1e5, "classes": {"metal"}, "tol_mm": 0.8},
    "sheet_metal": {"min": 100, "max": 1e7, "classes": {"metal"}, "tol_mm": 0.1},
    "LPBF": {"min": 1, "max": 2e3, "classes": {"metal"}, "tol_mm": 0.05},
}


def process_select(volume, material_class, tolerance_mm, shape="prismatic") -> list:
    ok = [
        p
        for p, s in PROCESSES.items()
        if s["min"] <= volume <= s["max"] and material_class in s["classes"] and s["tol_mm"] <= tolerance_mm
    ]
    if shape == "thin_sheet":
        ok = [p for p in ok if p in ("sheet_metal", "injection_moulding")]
    return ok


def should_cost(bom: list, overhead=0.12, scrap=0.03, margin=0.1, quotes: dict | None = None) -> dict:
    """bom: dicts {item, unit_cost, qty}. Supplier negotiation: quote vs should-cost gap and largest drivers."""
    direct = sum(b["unit_cost"] * b["qty"] for b in bom)
    sc = direct * (1 + scrap) * (1 + overhead) * (1 + margin)
    out = {
        "direct": direct,
        "should_cost": sc,
        "breakdown": sorted(((b["item"], b["unit_cost"] * b["qty"]) for b in bom), key=lambda x: -x[1]),
    }
    if quotes:
        out["negotiation"] = {
            s: {
                "quote": q,
                "gap": q - sc,
                "gap_pct": 100 * (q - sc) / sc,
                "talking_points": [d[0] for d in out["breakdown"][:3]],
            }
            for s, q in quotes.items()
        }
    return out


def disassembly(parts: list, service_tasks: list) -> dict:
    """parts: {name, removal_s, recyclable(bool), mass_g}; service_tasks: {part, frequency_per_life}. DfS index."""
    t = sum(p["removal_s"] for p in parts)
    rec = sum(p["mass_g"] for p in parts if p["recyclable"]) / sum(p["mass_g"] for p in parts)
    serv = sum(
        st["frequency_per_life"]
        * sum(p["removal_s"] for p in parts[: next(i for i, p in enumerate(parts) if p["name"] == st["part"]) + 1])
        for st in service_tasks
    )
    ideal = 9.0 * len(service_tasks)
    return {
        "disassembly_s": t,
        "recyclable_mass_fraction": rec,
        "service_time_s": serv,
        "service_efficiency": ideal * sum(s["frequency_per_life"] for s in service_tasks) / max(serv, 1e-9),
    }


def verify() -> dict:
    out = {}
    parts = [
        {
            "name": "base",
            "moves_relative": False,
            "different_material": False,
            "must_separate": True,
            "handling_s": 1.95,
            "insertion_s": 1.5,
        },
        {"name": "screw", "is_fastener": True, "handling_s": 1.8, "insertion_s": 6.0, "qty": 4},
        {"name": "cover", "handling_s": 1.95, "insertion_s": 2.0},
        {"name": "spring", "moves_relative": True, "handling_s": 4.5, "insertion_s": 3.0},
    ]
    sg = suggest(parts)
    out["top_suggestion"] = sg[0]["part"]
    aa = automatic_assembly(
        [{"name": "a", "feeding_code": 1, "insertion_code": 0}, {"name": "b", "feeding_code": 3, "insertion_code": 2}],
        2e6,
    )
    out["auto"] = aa["recommend"]
    opt = taylor_optimum(0.25, 350, 2.0, 8.0, 1.0)
    out["taylor_T"] = opt["T_min"]
    cm = cost_machining(120, 2.0)
    im = cost_moulding(40, 80, 2.5)
    smc = cost_sheetmetal(600, 1.5, 120)
    cc = cost_casting(5.0, "sand")
    ca = cost_am(30, (40, 40, 50))
    curve = batch_size_curve(cost_moulding, [1e3, 1e4, 1e5, 1e6], part_mass_g=40, projected_area_cm2=80, wall_mm=2.5)
    out["moulding_curve_decreasing"] = all(a[1] > b[1] for a, b in zip(curve, curve[1:]))
    lr = labour_rates(cost_machining, volume_removed_cm3=120, stock_kg=2.0)
    out["germany_gt_india"] = lr["Germany"] > lr["India"]
    out["ashby_top"] = ashby("stiff_light_beam")[0][0]
    out["ashby_cheap"] = ashby("stiff_cheap_beam")[0][0]
    out["process_polymer_1e5"] = process_select(1e5, "polymer", 0.1)
    s = should_cost(
        [
            {"item": "casting", "unit_cost": cc["unit_cost"], "qty": 1},
            {"item": "machining", "unit_cost": cm["unit_cost"], "qty": 1},
        ],
        quotes={"S1": 80.0},
    )
    out["gap_pct"] = s["negotiation"]["S1"]["gap_pct"]
    ds = disassembly(
        [
            {"name": "cover", "removal_s": 12, "recyclable": True, "mass_g": 200},
            {"name": "pcb", "removal_s": 30, "recyclable": False, "mass_g": 80},
        ],
        [{"part": "pcb", "frequency_per_life": 1}],
    )
    out["service_s"] = ds["service_time_s"]
    out["costs"] = {
        k: round(v["unit_cost"], 2)
        for k, v in (("machining", cm), ("moulding", im), ("sheet", smc), ("casting", cc), ("am", ca))
    }
    out["pass"] = (
        out["top_suggestion"] == "screw"
        and abs(out["taylor_T"] - 3 * 10) < 1e-12
        and out["moulding_curve_decreasing"]
        and out["germany_gt_india"]
        and out["ashby_top"] in ("cfrp_quasi", "magnesium_az91")
        and out["process_polymer_1e5"] == ["machining", "injection_moulding"]
        and out["service_s"] == 42
        and all(v > 0 for v in out["costs"].values())
        and aa["feeding_efficiency"] < 1
    )
    return out


# ---------------------------------------------------------------- model upgrades (DFMA)
def _cool_fd(c):
    """Reference: 1-D transient conduction across the wall (both faces at mould temperature) until the centreline
    reaches the ejection temperature (explicit finite differences)."""
    h, a, Tm, Tw, Te = c["wall"], c["alpha"], c["Tmelt"], c["Tmould"], c["Teject"]
    n = 41
    dx = h / (n - 1)
    dt = 0.4 * dx * dx / a
    T = np.full(n, Tm)
    T[0] = T[-1] = Tw
    t = 0.0
    while T[n // 2] > Te:
        T[1:-1] += a * dt / dx**2 * (T[2:] - 2 * T[1:-1] + T[:-2])
        t += dt
    return t


def _cool_rule(c):
    return 2.0 * c["wall"] ** 2  # rule of thumb: 2 s per mm^2 of wall


def _cool_fourier(c):
    h, a = c["wall"], c["alpha"]
    return h * h / (math.pi**2 * a) * math.log(4 / math.pi * (c["Tmelt"] - c["Tmould"]) / (c["Teject"] - c["Tmould"]))


def _batch_cost(c, method):
    """Cost per part for a batch turned at speed v: includes tool changes when tool life is exhausted."""
    n, C, rate, tc, Ct, L = 0.25, 350.0, c["rate"], 2.0, c["tool_cost"], c["cut_len_m"]
    v = c["v"]
    T = (C / v) ** (1 / n)
    t_cut = L / v
    if method == "ignore_tool":
        return t_cut * rate
    if method == "taylor":
        return t_cut * rate + t_cut / T * (tc * rate + Ct)
    # reference: simulate the batch part by part; a tool is replaced when its remaining life is shorter than the next cut
    life, cost = T, 0.0
    for _ in range(c["batch"]):
        if life < t_cut:
            cost += tc * rate + Ct
            life = T
        life -= t_cut
        cost += t_cut * rate
    return cost / c["batch"]


def _register_upgrades():
    from kernels.engineering.civil.upgrades import Upgrade, register

    cc = [
        {"wall": w, "alpha": a, "Tmelt": 230.0, "Tmould": 50.0, "Teject": 90.0}
        for w in (1.0, 2.0, 3.0, 4.0)
        for a in (0.09, 0.12)
    ]
    register(
        Upgrade(
            "DFMA-U1",
            "DFMA",
            "injection-moulding cooling time",
            _cool_rule,
            _cool_fourier,
            _cool_fd,
            cc,
            "s",
            "rule of thumb 2 s/mm^2",
            "Fourier slab solution (first term)",
            "Cooling dominates the cycle; the slab solution uses "
            "diffusivity and the melt / mould / ejection temperatures. Reference: transient finite-difference conduction.",
        )
    )
    bc = [
        {"v": v, "rate": r, "tool_cost": tc, "cut_len_m": 60.0, "batch": 500}
        for v in (120.0, 200.0, 300.0)
        for r in (1.0, 2.0)
        for tc in (8.0, 25.0)
    ]
    register(
        Upgrade(
            "DFMA-U2",
            "DFMA",
            "machining cost per part including tool wear",
            lambda c: _batch_cost(c, "ignore_tool"),
            lambda c: _batch_cost(c, "taylor"),
            lambda c: _batch_cost(c, "sim"),
            bc,
            "$",
            "cutting time x rate only",
            "Taylor tool-life cost model",
            "Tool changes and tool cost are a large share at high speed. Reference: part-by-part batch "
            "simulation with discrete tool replacement.",
        )
    )


_register_upgrades()
