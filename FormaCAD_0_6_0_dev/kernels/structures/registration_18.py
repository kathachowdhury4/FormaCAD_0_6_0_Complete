"""Release 18 command registration. Keep IDs and payload schemas stable;
solver implementations live in their domain modules and are invoked by the command service.
"""

import typing as _sl_typing

from kernels.structures.registration_03 import op
from kernels.structures.story_fuses import fuse_response, fuse_comparison
from kernels.structures.examples import cantilever
from kernels.structures.integrated_workflow import DEFAULT_LIMITS
from kernels.structures.schema import rectangle
from kernels.structures.normal_ai import ai_fit, active_learning, som, estimators, transfer_learning
from kernels.structures.deep_ai import deep_predict, deep_generate, pinn_beam, deep_rl
from kernels.structures.ai_assist import (
    engineering_retrieval,
    model_prompt,
    model_knowledge_graph,
    engineering_assistant,
    local_genai,
    assistant_task,
    generated_test_cases,
    structural_report_draft,
)
from kernels.structures.probabilistic_ai import hidden_markov, bayesian_network, reinforcement_q
from kernels.structures.physics_ml import physics_ml_surrogate
from kernels.structures.risk_optimizer import risk_section_optimizer
from kernels.structures.upgrade_control import upgrade_pipeline, operation_upgrade_catalogue
from kernels.structures.science_principles import principle_catalogue, decision_rank, linear_math_probe
from importlib.util import find_spec


def ai_catalogue() -> "dict[_sl_typing.Any, _sl_typing.Any]":
    rows = [
        {"algorithm": k, "operation": "ai_fit", "task": v[0], "dependency_available": True}
        for k, v in estimators(42).items()
    ]
    rows += [
        {"algorithm": k, "operation": "ai_fit", "dependency_available": find_spec(k) is not None}
        for k in ("xgboost", "lightgbm", "catboost")
    ]
    rows += [
        {"algorithm": k, "operation": "deep_predict", "dependency_available": find_spec("torch") is not None}
        for k in ("cnn", "gcn", "gat", "rnn", "lstm", "gru", "transformer", "neural_operator")
    ]
    rows += [
        {"algorithm": k, "operation": "deep_generate", "dependency_available": find_spec("torch") is not None}
        for k in ("autoencoder", "vae", "gan", "diffusion")
    ]
    rows += [
        {"algorithm": k, "operation": v, "dependency_available": True}
        for k, v in [
            ("bayesian_network", "bayesian_network"),
            ("hidden_markov", "hidden_markov"),
            ("q_learning", "reinforcement_q"),
            ("som", "som"),
            ("active_learning", "active_learning"),
            ("physics_constrained_gp_rom", "physics_ml_surrogate"),
        ]
    ]
    rows += [
        {"algorithm": k, "operation": v, "dependency_available": find_spec("torch") is not None}
        for k, v in [("dqn", "deep_rl"), ("ppo", "deep_rl"), ("pinn", "pinn_beam")]
    ]
    rows.append({"algorithm": "transfer_learning", "operation": "transfer_learning", "dependency_available": True})
    return {
        "algorithms": rows,
        "count": len(rows),
        "pending": [],
        "scope": "Available algorithms train on supplied data; optional dependencies must be installed. No certified pretrained models.",
    }


x = [[i / 10] for i in range(24)]
y = [2 * v[0] + 1 for v in x]
x2 = [[i / 10, (i % 5) / 10] for i in range(24)]
phys = {
    "model": cantilever(),
    "case": "TIP",
    "material_bounds": {"STEEL": [0.8, 1.2]},
    "query": {"STEEL": 1.1},
    "training_count": 12,
    "validation_count": 4,
}
m = cantilever()
m["sections"].append(rectangle("S2", 0.2, 0.3))
risk = {
    "model": m,
    "groups": [{"id": "G1", "members": ["M1"], "sections": ["S1", "S2"]}],
    "cases": ["TIP"],
    "limits": DEFAULT_LIMITS,
    "unit_metrics": {
        "S1": {"cost_per_kg": 1, "carbon_kg_per_kg": 2},
        "S2": {"cost_per_kg": 1, "carbon_kg_per_kg": 2},
    },
    "log_scale_std": [0.1],
    "correlation": [[1]],
    "target_failure_probability": 0.1,
    "samples": 200,
}
fuse = {
    "masses": [10000, 10000],
    "story_heights": [3, 3],
    "frame_stiffness": [1e6, 1e6],
    "ground_acceleration": [0, 1, 2, 0, -2, -1, 0],
    "dt": 0.05,
}
OPS18 = {
    "generated_test_cases": op(
        generated_test_cases,
        "Generate model-specific verification tests",
        {"model": cantilever(), "cases": ["TIP"], "node": "N2", "execute": True},
    ),
    "structural_report_draft": op(
        structural_report_draft, "Grounded structural analysis report draft", {"model": cantilever()}
    ),
    "assistant_task": op(
        assistant_task,
        "Human-approved engineering assistant task dispatch",
        {"task": "validation", "payload": {"model": cantilever()}, "execute": False},
    ),
    "fuse_response": op(fuse_response, "Elastic shear building with optional yielding fuses", fuse),
    "fuse_comparison": op(
        fuse_comparison,
        "Original frame versus yielding fuse candidate",
        dict(fuse, fuses=[{"stiffness": 2e5, "yield_force": 500, "hardening": 1000}, None]),
    ),
    "transfer_learning": op(
        transfer_learning,
        "Transfer learning with cold-start comparison",
        {
            "source_features": x,
            "source_targets": y,
            "target_features": [[v[0] + 0.012] for v in x],
            "target_targets": y,
            "query": [[2.5]],
        },
    ),
    "pinn_beam": op(
        pinn_beam,
        "Optional physics-informed beam neural network",
        {"length": 4, "E": 2e11, "I": 0.0001, "tip_force": 10000},
    ),
    "deep_rl": op(
        deep_rl,
        "Optional DQN or PPO finite decision training",
        {
            "algorithm": "dqn",
            "transition": [[[1, 0], [0, 1]], [[0, 1], [1, 0]]],
            "rewards": [[0, 1], [1, 0]],
            "start": 0,
        },
    ),
    "ai_catalogue": op(ai_catalogue, "AI/ML capabilities and dependency status", {}),
    "ai_fit": op(
        ai_fit,
        "Train and evaluate advisory machine learning",
        {
            "algorithm": "linear_regression",
            "features": x,
            "targets": y,
            "query": [[2.5]],
            "source": "Synthetic illustration",
        },
    ),
    "active_learning": op(
        active_learning,
        "GP uncertainty sampling for additional labels",
        {"features": x, "targets": y, "pool": [[2.5], [3], [4]], "batch": 2},
    ),
    "som": op(som, "Self-organising map clustering", {"features": x2, "epochs": 10}),
    "deep_predict": op(
        deep_predict,
        "Optional deep-learning regression",
        {
            "algorithm": "lstm",
            "features": [[[v], [v + 1]] for v in range(24)],
            "targets": y,
            "query": [[[25], [26]]],
        },
    ),
    "deep_generate": op(
        deep_generate, "Optional generative design feature research", {"algorithm": "vae", "features": x2}
    ),
    "hidden_markov": op(
        hidden_markov,
        "Hidden Markov damage-state filtering",
        {
            "initial": [0.9, 0.1],
            "transition": [[0.95, 0.05], [0.1, 0.9]],
            "emission": [[0.9, 0.1], [0.2, 0.8]],
            "observations": [0, 0, 1, 1],
        },
    ),
    "bayesian_network": op(
        bayesian_network,
        "Discrete Bayesian structural risk inference",
        {
            "nodes": [
                {"id": "damage", "parents": [], "probability_true": [0.1]},
                {"id": "alarm", "parents": ["damage"], "probability_true": [0.05, 0.9]},
            ],
            "evidence": {"alarm": True},
            "query": "damage",
        },
    ),
    "reinforcement_q": op(
        reinforcement_q,
        "Reinforcement learning for finite design decisions",
        {"transition": [[[1, 0], [0, 1]], [[0, 1], [1, 0]]], "rewards": [[0, 1], [1, 0]], "start": 0},
    ),
    "engineering_retrieval": op(
        engineering_retrieval,
        "Grounded engineering document retrieval",
        {
            "question": "beam deflection",
            "documents": [
                {
                    "id": "D1",
                    "text": "Synthetic beam deflection calculation example.",
                    "source": "Customer example",
                }
            ],
        },
    ),
    "model_prompt": op(model_prompt, "Natural language template proposal", {"prompt": "Create a cantilever"}),
    "model_knowledge_graph": op(
        model_knowledge_graph, "Structural engineering knowledge graph", {"model": cantilever()}
    ),
    "engineering_assistant": op(
        engineering_assistant,
        "Local validation and solver diagnostic assistants",
        {"model": cantilever(), "include_solver": False},
    ),
    "local_genai": op(
        local_genai,
        "Optional local generative engineering assistant",
        {"prompt": "Explain the meaning of support reactions."},
    ),
    "physics_ml_surrogate": op(physics_ml_surrogate, "Physics-gated reduced-order ML candidate", phys),
    "risk_section_optimizer": op(risk_section_optimizer, "Risk-aware mass, cost and carbon alternatives", risk),
    "upgrade_pipeline": op(
        upgrade_pipeline,
        "Opt-in baseline versus upgraded comparison",
        {
            "operation": "advanced_frame",
            "payload": {"model": cantilever()},
            "upgrade": "physics_ml_surrogate",
            "upgrade_parameters": {k: v for k, v in phys.items() if k != "model"},
            "opt_in": False,
            "country_checks": {},
            "external_assessments": {},
            "customer_approve": False,
            "approved_candidate_binding": None,
        },
    ),
    "operation_upgrade_catalogue": op(
        operation_upgrade_catalogue, "Operation-by-operation upgrade route inventory", {}
    ),
    "principle_catalogue": op(principle_catalogue, "CFD physics, maths and OR applicability", {}),
    "linear_math_probe": op(
        linear_math_probe,
        "CFD mathematics probes of a linear structural response",
        {"model": cantilever(), "cases": ["TIP", "SELF"], "node": "N2"},
    ),
    "decision_rank": op(
        decision_rank,
        "CFD 14-method OR alternatives ranking (optional)",
        {
            "benefits": [[0.9, 0.6], [0.7, 0.9], [0.6, 0.7]],
            "weights": [0.6, 0.4],
            "runtimes": [1, 2, 3],
            "criteria": ["accuracy", "efficiency"],
        },
    ),
}
