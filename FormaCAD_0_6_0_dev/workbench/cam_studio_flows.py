"""Calculations behind the machining screen, registered as workflows so that each passes the pipeline."""

from __future__ import annotations

from .cutting_choice import cutting_choice, cutting_values
from .heavy_runner import RUNNER
from .machine_model import reachable
from .wear_learning import example_series, wear_forecast
from .program import compare_program
from .shop_values import example_jobs, shop_values
from .twin_data import read_csv
from .turning_plan import plan_turning, propose_turning, turning_from_part

CAM = ("cam",)
PLAN_SECONDS, PROOF_SECONDS = 180.0, 300.0


def part_plan(
    part: dict,
    material_key: str = "aluminium",
    margin_mm: float = 2.0,
    top_mm: float = 1.0,
    grip_mm: float = 6.0,
    main_direction: list | None = None,
    largest_tool_mm: float = 16.0,
    spindle: dict | None = None,
    max_setups: int = 6,
    machine_model: dict | None = None,
) -> dict:
    """Setups, tools and operations for a whole part, read from its shape."""
    return RUNNER.run("part_plan", dict(locals()), PLAN_SECONDS)


def plan_proof(job: dict, tolerance_mm3: float = 1.0, meshes: bool = False) -> dict:
    """Remove the material of all setups exactly and compare with the part."""
    return RUNNER.run("plan_proof", dict(locals()), PROOF_SECONDS)


def add_setup(job: dict, direction: list, kind: str = "rotary", with_operations: bool = True) -> dict:
    """One more setup, by turning the rotary axes or by clamping again."""
    return RUNNER.run("add_setup", dict(locals()), PLAN_SECONDS)


def machine_simulation(job: dict, machine: dict | None = None, contacts_wanted: bool = True) -> dict:
    """Axis positions, travel, contacts and time of the open setup on a parametric machine."""
    return RUNNER.run("machine_simulation", dict(locals()), PROOF_SECONDS)


def feature_opinion(part: dict) -> dict:
    """Features of each face after the rules and after the learned model."""
    return RUNNER.run("second_opinion", dict(locals()), PLAN_SECONDS)


def rough_ranking(
    part: dict,
    stock: list,
    material_key: str = "aluminium",
    safe_gap_mm: float = 10.0,
    rapid_mm_min: float = 8000.0,
    spindle: dict | None = None,
    choices: int = 4000,
    confirm: int = 4,
    bending_limit_mm: float = 0.05,
    seed: int = 3,
) -> dict:
    """Rank thousands of roughing choices by a learned estimate and plan the best ones in full."""
    return RUNNER.run("rank_roughing", dict(locals()), PROOF_SECONDS)


def twin_compare(job: dict, samples: list, machine: dict | None = None, limits: dict | None = None) -> dict:
    """Readings of a machine laid on the plan, operation by operation."""
    return RUNNER.run("twin_compare", dict(locals()), PROOF_SECONDS)


def simulated_machine(
    job: dict, machine: dict | None = None, step_s: float = 1.0, faults: list | None = None, seed: int = 1
) -> dict:
    """Readings of an imaginary machine for trying the twin."""
    return RUNNER.run("simulated_machine", dict(locals()), PROOF_SECONDS)


def twin_file(text: str) -> dict:
    """Readings from a CSV file."""
    rows = read_csv(text)
    return {"samples": rows, "simulated": any(r.get("simulated") for r in rows)}


def example_part() -> dict:
    """A small bearing block with a pocket, a slot, a counterbored hole and threads."""
    box = lambda w, d, h, at=(0, 0, 0): {"type": "box", "width": w, "depth": d, "height": h, "at": list(at)}
    pin = lambda r, h, at: {"type": "cylinder", "radius": r, "height": h, "at": list(at)}
    cut = lambda name, shape: {"id": name, "op": "cut", "shape": shape}
    corners = [[f"Pocket/x{a}", f"Pocket/y{b}"] for a in "+-" for b in "+-"]
    return {
        "name": "Bearing block",
        "features": [
            {"id": "Body", "op": "base", "shape": box(80, 60, 20)},
            cut("Pocket", box(40, 30, 10, (12, 15, 10))),
            {"id": "PocketR", "op": "fillet", "radius": 6, "edges": corners},
            cut("Slot", box(10, 60, 6, (62, 0, 14))),
            cut("Screw", pin(4.5, 20, (32, 30, 0))),
            cut("Head", pin(7.5, 5, (32, 30, 5))),
            cut("Thread", pin(1.65, 12, (76, 8, 8))),
        ],
    }


def example_job() -> dict:
    from .program import propose_job

    return propose_job(example_part())


def example_values() -> dict:
    return {
        "material_key": "steel",
        "diameter_mm": 12.0,
        "flutes": 4,
        "flute_mm": 32.0,
        "length_mm": 38.0,
        "vc_m_min": 150.0,
        "fz_mm": 0.07,
        "ap_mm": 0.4,
        "ae_mm": 5.0,
    }


def example_choice() -> dict:
    tool = {"name": "End mill 12", "diameter_mm": 12.0, "flutes": 4, "flute_mm": 32.0, "length_mm": 38.0}
    return {
        "material_key": "steel",
        "tools": [tool],
        "ap_mm": 6.0,
        "ae_mm": 5.0,
        "volume_mm3": 60_000.0,
        "max_ap_mm": 20.0,
    }


SHAFT_OUTLINE = {
    "outer": [[0, 8], [0, 10, -1], [-18, 10], [-18, 8], [-21, 8], [-21, 15], [-45, 15, 2], [-45, 20, -0.5], [-70, 20]],
    "inner": [[0, 6], [-30, 6], [-30, 0], [-70, 0]],
}


def example_shaft() -> dict:
    """A shaft end that is turned about X in the CAD model."""
    points = [
        [6, 0],
        [9, 0],
        [10, 1],
        [10, 18],
        [8, 18],
        [8, 21],
        [15, 21],
        [15, 45],
        [20, 55],
        [20, 80],
        [0, 80],
        [0, 30],
        [6, 30],
    ]
    return {
        "name": "Shaft end",
        "features": [{"id": "Body", "op": "base", "shape": {"type": "revolve", "points": points}}],
    }


def example_program() -> dict:
    from .program import plan_program

    job = example_job()
    return {"job": job, "program": plan_program(job)["program"]}


def example_twin() -> dict:
    from .twin_compare import simulated_machine as run

    job = example_job()
    return {"job": job, "samples": run(job, step_s=5.0)["samples"]}


ROWS = [
    (
        "cam.twin_compare",
        "Digital twin: machine readings against the plan",
        CAM,
        "Verification",
        twin_compare,
        example_twin,
    ),
    (
        "cam.twin_simulated",
        "Readings of a simulated machine",
        CAM,
        "Verification",
        simulated_machine,
        lambda: {"job": example_job(), "step_s": 5.0, "faults": ["load"]},
    ),
    (
        "cam.twin_csv",
        "Machine readings from a CSV file",
        CAM,
        "Data",
        twin_file,
        lambda: {"text": "time,X,Y,Z,load,state\n0,0,0,200,5,running\n1,10,0,200,30,running\n"},
    ),
    (
        "cam.feature_opinion",
        "Learned recognition of features beside the rules",
        CAM,
        "Intelligence",
        feature_opinion,
        lambda: {"part": example_part()},
    ),
    (
        "cam.rough_ranking",
        "Roughing choices ranked by a learned estimate",
        CAM,
        "Intelligence",
        rough_ranking,
        lambda: {"part": example_part(), "stock": [[-2, -2, -6], [82, 62, 21]], "choices": 1000, "confirm": 2},
    ),
    (
        "cam.wear_forecast",
        "Tool wear from the spindle load of equal parts",
        CAM,
        "Intelligence",
        wear_forecast,
        example_series,
    ),
    (
        "cam.shop_values",
        "Cutting data of the shop from its stored jobs",
        CAM,
        "Intelligence",
        shop_values,
        lambda: {"jobs": example_jobs(), "material_key": "steel", "diameter_mm": 10.0},
    ),
    (
        "cam.program_compare",
        "Program text read back and compared with the plan",
        CAM,
        "Verification",
        compare_program,
        example_program,
    ),
    (
        "cam.add_setup",
        "Indexed setup for one more tool direction",
        CAM,
        "Planning",
        add_setup,
        lambda: {"job": {**example_job(), "machine_model": {"type": "table_ac"}}, "direction": [0, -1, 0]},
    ),
    (
        "cam.machine_simulation",
        "Machine with axes, travel, contacts and time",
        CAM,
        "Verification",
        machine_simulation,
        lambda: {"job": example_job(), "machine": {"type": "mill3"}},
    ),
    (
        "cam.reachable_directions",
        "Tool directions that a machine can reach",
        CAM,
        "Verification",
        reachable,
        lambda: {"machine": {"type": "table_ac"}, "axis": [0, -1, 1]},
    ),
    (
        "cam.turning_plan",
        "Turning motions, material check and lathe program",
        CAM,
        "Turning",
        plan_turning,
        lambda: {"job": propose_turning(SHAFT_OUTLINE)},
    ),
    (
        "cam.turning_propose",
        "Turning plan from an outline",
        CAM,
        "Turning",
        propose_turning,
        lambda: {"profile": SHAFT_OUTLINE},
    ),
    (
        "cam.turning_from_part",
        "Turning plan from a round CAD part",
        CAM,
        "Turning",
        turning_from_part,
        lambda: {"part": example_shaft()},
    ),
    (
        "cam.cutting_values",
        "Force, power, tool life and chatter of cutting values",
        CAM,
        "Planning",
        cutting_values,
        example_values,
    ),
    ("cam.cutting_choice", "Feed, speed and tool for the lowest cost", CAM, "Planning", cutting_choice, example_choice),
    (
        "cam.part_plan",
        "Plan of a whole part from its shape",
        CAM,
        "Planning",
        part_plan,
        lambda: {"part": example_part()},
    ),
    (
        "cam.plan_proof",
        "Exact proof of all setups against the part",
        CAM,
        "Verification",
        plan_proof,
        lambda: {"job": example_job()},
    ),
]
