"""Release 24 operations: benchmark, dynamic link network and selection workflows."""

from kernels.structures.examples import cantilever
from kernels.structures.link_dynamics import link_history
from kernels.structures.registration_03 import op
from kernels.structures.schema import index_hash
from kernels.structures.selection_workflow import batch_section_preview, selection_results, support_resultants
from kernels.structures.solver_benchmarks import benchmark_campaign, external_link_comparison

LINK_EXAMPLE = {
    "masses": [1000, 800],
    "links": [
        {"i": -1, "j": 0, "stiffness": 400000, "yield_force": 1500, "hardening": 10000},
        {"i": 0, "j": 1, "stiffness": 300000},
    ],
    "acceleration": [0, 0.5, 1.0, 0.5, 0, -0.5, -1, -0.5, 0] * 10,
    "dt": 0.02,
    "alpha": 0.1,
}
# A zero-excitation analytic reference is runnable without external software.
# It is a synthetic fixture, not the output of a licensed commercial solver.
EXTERNAL_SPEC = {
    "masses": [1],
    "links": [{"i": -1, "j": 0, "stiffness": 4}],
    "acceleration": [0, 0],
    "dt": 0.01,
}
EXTERNAL_REFERENCE = {
    "provider": "Synthetic analytical zero-excitation fixture",
    "solver_version": "closed-form",
    "run_id": "LOCAL-ZERO",
    "time_s": [0, 0.01],
    "displacement_m": [[0], [0]],
    "input_sha256": index_hash({**EXTERNAL_SPEC, "alpha": 0.0, "beta": 0.0, "max_iterations": 40, "tolerance": 1e-9}),
}
OPS24 = {
    "link_history": op(link_history, "Nonlinear connected mass/link seismic time history", LINK_EXAMPLE),
    "benchmark_campaign": op(benchmark_campaign, "Closed-form and differential solver benchmark", {}),
    "external_link_comparison": op(
        external_link_comparison,
        "Compare externally supplied dynamic reference",
        {"specification": EXTERNAL_SPEC, "reference": EXTERNAL_REFERENCE},
    ),
    "batch_section_preview": op(
        batch_section_preview,
        "Preview batch section assignment",
        {"model": cantilever(), "members": ["M1"], "section": "S1"},
    ),
    "selection_results": op(
        selection_results,
        "Filter full model analysis by selection",
        {"model": cantilever(), "selection": {"nodes": ["N2"], "members": ["M1"]}, "case": "TIP"},
    ),
    "support_resultants": op(
        support_resultants, "Support reaction force and moment resultants", {"model": cantilever()}
    ),
}
