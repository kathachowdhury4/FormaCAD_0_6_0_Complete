"""Which science does an engineering task need? (Specification pattern)

A task lists its steps. Each step names the discipline, the workflow or the stored models that do the
work, and the condition under which it is needed. Known facts decide; a missing fact keeps the step,
because leaving out a needed check is the more dangerous error.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any

from .core import number, require

DISCIPLINES = {
    "mechanics": "forces, stress, motion",
    "heat and flow": "temperature, pressure, transport",
    "mathematics": "equations, geometry, numerical error",
    "statistics": "scatter, uncertainty, decisions from samples",
    "operations research": "best choice under limits",
    "biology": "growth, reaction and regulation of living systems",
    "learning": "patterns from recorded data",
}
_TESTS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


@dataclass(frozen=True, slots=True)
class Need:
    """Condition on one known fact, for example more than 10 parts."""

    fact: str
    test: str
    limit: float
    because: str

    def decide(self, facts: dict[str, float]) -> tuple[bool, str]:
        if self.fact not in facts:
            return True, f"kept because the fact {self.fact} is not given"
        met = _TESTS[self.test](facts[self.fact], self.limit)
        text = f"{self.fact} = {facts[self.fact]:g}, limit {self.test} {self.limit:g}"
        return met, f"{self.because} ({text})" if met else f"not needed ({text})"


@dataclass(frozen=True, slots=True)
class Step:
    discipline: str
    question: str
    workflow: str = ""
    models: str = ""
    need: Need | None = None


@dataclass(frozen=True, slots=True)
class Task:
    title: str
    products: tuple[str, ...]
    steps: tuple[Step, ...]


BOTH = ("cad", "cam")
CAD = ("cad",)
CAM = ("cam",)

TASKS: dict[str, Task] = {
    "size_a_part": Task(
        "Give a loaded part its dimensions",
        BOTH,
        (
            Step("mechanics", "Is the stress below the limit?", "science.block_analysis"),
            Step("mathematics", "Is the mesh fine enough?", "science.convergence_study"),
            Step(
                "mechanics",
                "Does it survive repeated load?",
                "science.fatigue",
                need=Need("load_cycles", ">", 1e4, "many load cycles"),
            ),
            Step(
                "heat and flow",
                "Do temperature and stress act together?",
                "science.thermomechanics",
                need=Need("temperature_rise_K", ">", 30, "large temperature change"),
            ),
            Step(
                "statistics",
                "How do scatter of load and material change the result?",
                "ai.sobol_sensitivity",
                need=Need("load_scatter_percent", ">", 10, "large scatter"),
            ),
            Step(
                "operations research",
                "Which size is lightest?",
                "or.design_space",
                need=Need("free_dimensions", ">", 1, "several free dimensions"),
            ),
        ),
    ),
    "steel_frame": Task(
        "Design a steel frame",
        CAD,
        (
            Step("mechanics", "Do forces, sway and members pass?", "cad.frame_code_check"),
            Step("statistics", "Which national rule applies, and how sure is it?", "quality.country_basis"),
            Step(
                "mechanics",
                "Do natural frequencies matter?",
                "science.gyroscopic_modes",
                need=Need("machine_speed_rpm", ">", 60, "rotating machine on the frame"),
            ),
            Step(
                "operations research",
                "How are the bars cut with little waste?",
                "cad.cut_stock",
                need=Need("bars", ">", 5, "many bars"),
            ),
        ),
    ),
    "machine_a_pocket": Task(
        "Machine a pocket",
        CAM,
        (
            Step("mathematics", "Which path keeps the engagement constant?", "cam.adaptive_clearing"),
            Step("mechanics", "Which feed respects force and power?", "cam.feed_schedule"),
            Step(
                "mechanics",
                "Is the cut stable?",
                "cam.multimode_chatter",
                need=Need("tool_length_to_diameter", ">", 3, "slender tool"),
            ),
            Step("statistics", "Which force coefficients fit the own tests?", "cam.force_calibration"),
            Step(
                "heat and flow",
                "How hot do tool and part become?",
                "cam.cutting_heat_slabs",
                need=Need("cutting_speed_m_min", ">", 150, "high cutting speed"),
            ),
        ),
    ),
    "release_a_program": Task(
        "Check a program before a trial",
        CAM,
        (
            Step("mathematics", "Does the program contain the planned movements?", "cam.controller_post"),
            Step("mathematics", "Does any body of the machine collide?", "cam.machine_twin"),
            Step("mechanics", "Do the clamps hold?", "cam.setup_robustness"),
            Step("statistics", "What must the test cut show?", "quality.test_cut_plan"),
        ),
    ),
    "plan_the_shop": Task(
        "Plan orders on machines",
        CAM,
        (
            Step("operations research", "Which order comes first?", "or.job_shop"),
            Step(
                "statistics",
                "How long do parts wait?",
                models="m/m/1 service",
                need=Need("arrivals_per_hour", ">", 0, "random arrivals"),
            ),
            Step(
                "statistics",
                "When should a tool be replaced?",
                models="age-replacement",
                need=Need("failures_per_year", ">", 0, "wear or failures"),
            ),
            Step(
                "operations research",
                "How much stock is needed?",
                models="economic order quantity",
                need=Need("items_in_stock", ">", 0, "stock is kept"),
            ),
        ),
    ),
    "cool_a_device": Task(
        "Cool a device",
        BOTH,
        (
            Step("heat and flow", "How warm does the wall become?", "science.heat_wall"),
            Step("heat and flow", "Which pressure does the coolant need?", "science.pipe_flow"),
            Step("heat and flow", "Which fin or channel fits?", models="fin heat dissipation"),
            Step(
                "mathematics",
                "Does heat radiate through the gap?",
                "science.radiative_thermal",
                need=Need("surface_temperature_K", ">", 500, "hot surface"),
            ),
            Step(
                "operations research",
                "Which design is cheapest?",
                "or.design_space",
                need=Need("free_dimensions", ">", 1, "several free dimensions"),
            ),
        ),
    ),
    "bioprocess_vessel": Task(
        "Design a vessel for a living culture",
        BOTH,
        (
            Step("biology", "How fast do cells grow and use sugar?", models="Monod chemostat"),
            Step("biology", "Does oxygen or substrate limit growth?", models="oxygen kLa"),
            Step("heat and flow", "Is the heat of the reaction removed?", "science.cstr"),
            Step("mechanics", "Do pressure and temperature stress the wall?", models="pressure vessel"),
            Step(
                "statistics",
                "How uncertain are the growth values?",
                models="least-squares regression",
                need=Need("measured_batches", ">", 3, "enough batches for statistics"),
            ),
        ),
    ),
    "biomedical_part": Task(
        "Shape of a part that touches living tissue",
        BOTH,
        (
            Step("biology", "How fast does tissue grow into a scaffold?", models="tissue scaffold growth"),
            Step("mechanics", "How soft is the lattice or tissue?", "science.mixed_finite_strain"),
            Step("mathematics", "Is the scanned surface closed and smooth?", models="spline interpolation"),
            Step(
                "statistics",
                "How do people differ?",
                models="analysis of variance",
                need=Need("people", ">", 1, "more than one person"),
            ),
        ),
    ),
    "inspect_a_part": Task(
        "Decide on a measured part",
        BOTH,
        (
            Step("mathematics", "Where does the surface deviate?", "cam.deviation_map"),
            Step("statistics", "Is the position inside its tolerance?", "quality.position_tolerance"),
            Step(
                "statistics",
                "Do several tolerances add up?",
                "quality.tolerance_stack",
                need=Need("chained_dimensions", ">", 1, "a chain of dimensions"),
            ),
            Step(
                "statistics",
                "Is the process capable?",
                models="one-sample Student",
                need=Need("parts_measured", ">=", 25, "enough parts for a capability value"),
            ),
        ),
    ),
    "join_or_print": Task(
        "Weld or print a metal part",
        BOTH,
        (
            Step("heat and flow", "How big is the melt pool?", "science.heat_slab"),
            Step("mechanics", "How much does the part warp?", "science.plastic_tetrahedra"),
            Step("statistics", "Which settings gave dense samples?", models="least-squares regression"),
            Step(
                "operations research",
                "Which build plan is shortest?",
                models="traveling salesperson",
                need=Need("parts_per_build", ">", 1, "several parts in one build"),
            ),
        ),
    ),
    "use_records": Task(
        "Use recorded shop data",
        BOTH,
        (
            Step("statistics", "Are the records free of drift?", "ai.drift_check"),
            Step("statistics", "Would a simple line do?", models="least-squares regression"),
            Step(
                "learning",
                "Does a learned model beat the line on new groups?",
                "ai.governed_model",
                need=Need("records", ">=", 40, "enough records"),
            ),
            Step("learning", "Is the better model really better?", "ai.model_selector"),
        ),
    ),
    "vibrating_machine": Task(
        "Calm a vibrating machine",
        BOTH,
        (
            Step("mechanics", "Where are the natural frequencies?", "science.oscillator"),
            Step(
                "mechanics",
                "Do spinning parts shift them?",
                "science.gyroscopic_modes",
                need=Need("machine_speed_rpm", ">", 600, "fast rotation"),
            ),
            Step("mathematics", "Which control loop damps the motion?", models="pi-controlled plant"),
            Step("statistics", "How long will the bearing last?", models="weibull reliability"),
        ),
    ),
}


def guide(
    task: str = "", facts: dict[str, float] | None = None, product: str = "", models_per_step: int = 3
) -> dict[str, Any]:
    """Steps that a task needs, the steps it does not need, and the reason for each."""
    from .model_service import search

    require(product in ("", *BOTH), "product must be cad or cam")
    offered = {k: t for k, t in TASKS.items() if (product in t.products if product else t.products == BOTH)}
    if not task:
        return {
            "tasks": [{"task": k, "title": t.title, "steps": len(t.steps)} for k, t in offered.items()],
            "disciplines": DISCIPLINES,
        }
    require(task in offered, f"Unknown task. Known: {', '.join(offered)}")
    known = {k: number(v, k, -1e12, 1e12) for k, v in (facts or {}).items()}
    accepted = {s.need.fact for s in offered[task].steps if s.need}
    require(set(known) <= accepted, f"Unknown fact. Known: {', '.join(sorted(accepted)) or 'none'}")
    needed, skipped = [], []
    for step in offered[task].steps:
        use, reason = step.need.decide(known) if step.need else (True, "always needed for this task")
        row = {"discipline": step.discipline, "question": step.question, "reason": reason}
        if use:
            row["workflow"] = step.workflow or "models.run"
            if step.models:
                row["models"] = [
                    {k: m[k] for k in ("id", "title", "discipline")}
                    for m in search(step.models, limit=models_per_step)["models"]
                ]
        (needed if use else skipped).append(row)
    return {
        "task": task,
        "title": offered[task].title,
        "needed": needed,
        "not_needed": skipped,
        "disciplines_used": sorted({r["discipline"] for r in needed}),
        "facts_accepted": sorted(accepted),
        "release_authorized": False,
    }
