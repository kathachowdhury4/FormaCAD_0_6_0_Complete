"""Routes to the solver kernels of this product, and the comparison of two runs.

Each route is a fixed name for one Python function. A request can choose a route, never a module.
"""

from __future__ import annotations
from .core import require, digest, number, InputError
from .solver_gateway import Limits, SolverGateway

ROUTES = {
    "engineering.pocket_contour": "kernels.engineering.manufacturing.machining:pocket_contour",
    "engineering.pocket_zigzag": "kernels.engineering.manufacturing.machining:pocket_zigzag",
    "engineering.merchant": "kernels.engineering.manufacturing.machining:merchant",
    "engineering.milling_forces": "kernels.engineering.manufacturing.machining:milling_forces",
    "engineering.tool_life": "kernels.engineering.manufacturing.machining:taylor_life",
    "engineering.economic_speed": "kernels.engineering.manufacturing.machining:economic_speed",
    "engineering.chatter": "kernels.engineering.manufacturing.machining:stability_lobes",
    "engineering.thermal_error": "kernels.engineering.manufacturing.machining:thermal_error",
    "engineering.jobshop": "kernels.engineering.operations.planning:jobshop_dispatch",
    "engineering.eoq": "kernels.engineering.operations.planning:eoq",
    "engineering.cpm": "kernels.engineering.operations.planning:cpm",
    "engineering.fmea": "kernels.engineering.operations.planning:fmea",
    "engineering.topsis": "kernels.engineering.operations.planning:topsis",
    "engineering.forecast": "kernels.engineering.operations.planning:forecast",
    "engineering.spc": "kernels.engineering.quality.spc:capability",
    "engineering.imr": "kernels.engineering.quality.spc:imr",
    "engineering.anova": "kernels.engineering.quality.spc:anova_oneway",
    "engineering.casting": "kernels.engineering.manufacturing.casting3d:chvorinov_time",
    "engineering.springback": "kernels.engineering.manufacturing.forming:springback",
    "engineering.bend_allowance": "kernels.engineering.manufacturing.forming:bend_allowance",
    "engineering.forming_limit": "kernels.engineering.manufacturing.forming:flc_check",
    "engineering.dfma": "kernels.engineering.manufacturing.dfma_reflow_am:dfma",
    "engineering.reflow": "kernels.engineering.manufacturing.dfma_reflow_am:reflow_profile",
    "engineering.melt_pool": "kernels.engineering.manufacturing.dfma_reflow_am:rosenthal_pool",
    "engineering.additive_distortion": "kernels.engineering.manufacturing.dfma_reflow_am:inherent_strain_cantilever",
    "engineering.beam_modes": "kernels.engineering.engineering_solvers.dynamics:beam_modes",
    "engineering.rotor": "kernels.engineering.engineering_solvers.dynamics:jeffcott",
    "engineering.fatigue": "kernels.engineering.engineering_solvers.fatigue:basquin_life",
    "engineering.creep": "kernels.engineering.engineering_solvers.fatigue:norton_strain",
    "engineering.tolerance_stack": "kernels.engineering.engineering_solvers.operations:tolerance_stack",
    "engineering.wear": "kernels.engineering.engineering_solvers.reliability:archard_wear_depth",
    "engineering.corrosion": "kernels.engineering.engineering_solvers.reliability:corrosion_loss",
    "engineering.maintenance": "kernels.engineering.operations.planning:age_replacement_cost_rate",
    "engineering.inventory": "kernels.engineering.operations.planning:reorder_point",
    "engineering.kinematic_time": "kernels.engineering.robotics.arm:trapezoid_time",
    "engineering.robot_trajectory": "kernels.engineering.robotics.arm:quintic",
    "engineering.fms": "kernels.engineering.operations.planning:fms_mva",
    "engineering.mrp": "kernels.engineering.operations.planning:mrp",
    "engineering.pert": "kernels.engineering.operations.planning:pert",
    "engineering.battery_ecm": "kernels.engineering.engineering_solvers.control:battery_ecm",
    "engineering.queue": "kernels.engineering.engineering_solvers.operations:erlang_c",
    "engineering.reliability": "kernels.engineering.engineering_solvers.reliability:weibull_conditional_rul",
    "flow.conjugate_heat": "kernels.engineering.flow.fsi:cht_coupled",
    "flow.flexible_flap": "kernels.engineering.flow.fsi:flexible_flap",
    "structures.section_properties": "kernels.structures.sections:section_properties",
    "structures.polygon_properties": "kernels.structures.sections:polygon_properties",
    "structures.frame_solve": "kernels.structures.engine:solve_model",
    "structures.gaussian_calibration": "kernels.structures.science_plus:gaussian_calibration",
    "structures.reliability_index": "kernels.structures.science_plus:normal_reliability",
    "structures.polynomial_response": "kernels.structures.science_plus:polynomial_sensitivity",
}
from .route_examples import ROUTE_EXAMPLES

ROUTES.update({route: entry[0] for route, entry in ROUTE_EXAMPLES.items()})
from .structural_routes import routes as structural_routes

ROUTES.update(structural_routes())
ROUTES.update(
    {
        "structures.catalogue": "structures_catalogue",
        "structures.example": "structures_example",
        "models.solve": "model",
    }
)
RESEARCH_ONLY = frozenset()
_LONG = Limits(seconds=110)
_DEEP = Limits(seconds=110, memory_bytes=16_000_000_000)  # the network library reserves a large address space
GATEWAY = SolverGateway(
    ROUTES,
    needs_permission=RESEARCH_ONLY,
    special_limits={
        **dict.fromkeys(
            ("structures.pinn_beam", "structures.deep_predict", "structures.deep_generate", "structures.deep_rl"), _DEEP
        ),
        "flow.conjugate_heat": _LONG,
        "models.solve": _LONG,
    },
)


def invoke(route: str, params: dict, *, opt_in=False):
    """Run one route in its own process, with the limits and the resilience rules of the gateway."""
    return GATEWAY.call(route, params, opt_in=opt_in)


def compare(route, baseline, candidate, reference, metric, consent=False, assessments=None):
    b = invoke(route, baseline)
    if consent is not True:
        return {"baseline": b, "status": "conventional_default", "promoted": False}
    c = invoke(route, candidate)
    ref = number(reference, "reference", -1e12, 1e12)
    require(isinstance(metric, str) and len(metric) <= 100, "Metric key")

    def extract(r):
        v = r["result"]
        if isinstance(v, dict):
            v = v[metric]
        return number(v, "metric", -1e12, 1e12)

    be, ce = abs(extract(b) - ref), abs(extract(c) - ref)
    from .compliance import gate

    binding = digest({"route": route, "baseline": b, "candidate": c, "reference": ref, "metric": metric})
    compliance = gate(binding, assessments or {})
    return {
        "baseline": b,
        "candidate": c,
        "reference": ref,
        "reference_provenance": "user_supplied_not_independently_verified",
        "baseline_error": be,
        "candidate_error": ce,
        "candidate_improved": ce < be,
        "compliance": compliance,
        "binding": binding,
        "promoted": False,
        "status": "review_only" if compliance["all_pass"] else "blocked_country_gate",
    }


def request_promotion(route, baseline, candidate, reference, metric, consent, assessments, approval):
    """Retired promotion entry point; legacy comparisons are research-only."""
    raise InputError("Legacy promotion disabled: use the sector-bound intelligent model upgrade pipeline")
