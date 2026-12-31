"""AI and machine-learning workflows. They run in the isolated solver process and need permission.

No trained model is delivered. Each method learns from the data of the request, is tested on data
it has not seen, and gives advice. It never changes a design, a program or a limit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .science import invoke

ADVICE = "Advice from the data of this request. Check it with the core solver before use."


def _ask(route: str, consent: bool, **params: Any) -> dict[str, Any]:
    if consent is not True:
        return {"status": "conventional_default", "research_executed": False, "reason": "AI runs only with permission"}
    answer = invoke("structures." + route, {k: v for k, v in params.items() if v is not None})
    result = answer["result"] if isinstance(answer["result"], dict) else {"value": answer["result"]}
    return {
        **result,
        "status": "advice",
        "source_sha256": answer["source_sha256"],
        "note": ADVICE,
        "release_authorized": False,
    }


def train_and_test(
    algorithm: str,
    features: list,
    targets: list | None = None,
    query: list | None = None,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Classic machine learning: regression, classification, clustering, detection of odd values."""
    return _ask(
        "ai_fit",
        consent,
        algorithm=algorithm,
        features=features,
        targets=targets,
        query=query,
        holdout_fraction=holdout_fraction,
        seed=seed,
    )


def deep_regression(
    algorithm: str,
    features: list,
    targets: list,
    query: list,
    epochs: int = 20,
    seed: int = 42,
    adjacency: list | None = None,
    consent: bool = False,
) -> dict:
    """Deep learning: picture, series, graph, attention and operator networks."""
    return _ask(
        "deep_predict",
        consent,
        algorithm=algorithm,
        features=features,
        targets=targets,
        query=query,
        epochs=epochs,
        seed=seed,
        adjacency=adjacency,
    )


def generate_variants(
    algorithm: str, features: list, count: int = 5, epochs: int = 30, seed: int = 42, consent: bool = False
) -> dict:
    """Generative networks that propose new parameter sets similar to known designs."""
    return _ask("deep_generate", consent, algorithm=algorithm, features=features, count=count, epochs=epochs, seed=seed)


def physics_network(
    length_m: float,
    young_Pa: float,
    inertia_m4: float,
    tip_force_N: float,
    epochs: int = 60,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Neural network that learns a beam from its differential equation instead of data."""
    return _ask(
        "pinn_beam", consent, length=length_m, E=young_Pa, I=inertia_m4, tip_force=tip_force_N, epochs=epochs, seed=seed
    )


def policy_network(
    algorithm: str,
    transition: list,
    rewards: list,
    start: int,
    epochs: int = 40,
    horizon: int = 20,
    discount: float = 0.95,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Deep reinforcement learning (DQN or PPO) for a sequence of decisions."""
    return _ask(
        "deep_rl",
        consent,
        algorithm=algorithm,
        transition=transition,
        rewards=rewards,
        start=start,
        epochs=epochs,
        horizon=horizon,
        discount=discount,
        seed=seed,
    )


def decision_learning(
    transition: list,
    rewards: list,
    start: int,
    episodes: int = 500,
    horizon: int = 20,
    discount: float = 0.95,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Q-learning for a small decision problem, with its remaining equation error."""
    return _ask(
        "reinforcement_q",
        consent,
        transition=transition,
        rewards=rewards,
        start=start,
        episodes=episodes,
        horizon=horizon,
        discount=discount,
        seed=seed,
    )


def hidden_state(initial: list, transition: list, emission: list, observations: list, consent: bool = False) -> dict:
    """Hidden Markov model: wear or damage state behind a series of signals."""
    return _ask(
        "hidden_markov", consent, initial=initial, transition=transition, emission=emission, observations=observations
    )


def risk_network(nodes: list, evidence: dict, query: str, consent: bool = False) -> dict:
    """Bayesian network: chance of a cause after an observation."""
    return _ask("bayesian_network", consent, nodes=nodes, evidence=evidence, query=query)


def cluster_map(
    features: list, rows: int = 3, cols: int = 3, epochs: int = 30, seed: int = 42, consent: bool = False
) -> dict:
    """Self-organising map: groups of similar parts or tools."""
    return _ask("som", consent, features=features, rows=rows, cols=cols, epochs=epochs, seed=seed)


def next_experiments(
    features: list, targets: list, pool: list, batch: int = 3, seed: int = 42, consent: bool = False
) -> dict:
    """Active learning: which trial teaches most?"""
    return _ask("active_learning", consent, features=features, targets=targets, pool=pool, batch=batch, seed=seed)


def transfer_knowledge(
    source_features: list,
    source_targets: list,
    target_features: list,
    target_targets: list,
    query: list,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Transfer learning: use many records of one machine for another with few records."""
    return _ask(
        "transfer_learning",
        consent,
        source_features=source_features,
        source_targets=source_targets,
        target_features=target_features,
        target_targets=target_targets,
        query=query,
        seed=seed,
    )


def frame_surrogate(
    model: dict,
    case: str,
    material_bounds: dict,
    query: dict,
    training_count: int = 24,
    validation_count: int = 8,
    rank: int = 6,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Fast stand-in for a frame solver that is accepted only if the balance of forces holds."""
    return _ask(
        "physics_ml_surrogate",
        consent,
        model=model,
        case=case,
        material_bounds=material_bounds,
        query=query,
        training_count=training_count,
        validation_count=validation_count,
        rank=rank,
        seed=seed,
    )


def risk_sizing(
    model: dict,
    groups: list,
    cases: list,
    limits: dict,
    unit_metrics: dict,
    log_scale_std: dict,
    correlation: Any,
    target_failure_probability: float,
    samples: int = 2000,
    seed: int = 42,
    consent: bool = False,
) -> dict:
    """Sizes with the best mass, cost and carbon that keep a target failure probability."""
    return _ask(
        "risk_section_optimizer",
        consent,
        model=model,
        groups=groups,
        cases=cases,
        limits=limits,
        unit_metrics=unit_metrics,
        log_scale_std=log_scale_std,
        correlation=correlation,
        target_failure_probability=target_failure_probability,
        samples=samples,
        seed=seed,
    )


def document_search(question: str, documents: list, top_k: int = 4, consent: bool = False) -> dict:
    """Answers from the user's own documents, with the passage that supports them."""
    return _ask("engineering_retrieval", consent, question=question, documents=documents, top_k=top_k)


def model_from_text(prompt: str, consent: bool = False) -> dict:
    """Analysis model proposed from a sentence."""
    return _ask("model_prompt", consent, prompt=prompt)


def model_graph(model: dict, consent: bool = False) -> dict:
    """Knowledge graph of an analysis model."""
    return _ask("model_knowledge_graph", consent, model=model)


def model_review(model: dict, include_solver: bool = False, consent: bool = False) -> dict:
    """Assistant that looks for weak points of an analysis model."""
    return _ask("engineering_assistant", consent, model=model, include_solver=include_solver)


def methods(consent: bool = False) -> dict:
    """All AI methods, and which of them can run on this computer."""
    return _ask("ai_catalogue", True)


# -- small examples from the workshop and the design office -------------------------------------------------
def _wear() -> tuple[list, list]:
    """Tool life by Taylor's law for speed (m/min) and feed (mm), with a small known scatter."""
    rows = [[v, f] for v in (80.0, 100.0, 120.0, 140.0, 160.0) for f in (0.08, 0.12, 0.16, 0.20, 0.24)]
    return rows, [
        round((280 / v) ** 4 * (0.12 / f) ** 0.8 * (1 + 0.02 * ((7 * i) % 5 - 2)), 4) for i, (v, f) in enumerate(rows)
    ]


def _beam() -> dict:
    fixed, free = [True] * 6, [False] * 6
    return {
        "name": "Bracket arm", "units": "SI",
        "nodes": [{"id": "N1", "xyz": [0, 0, 0], "fix": fixed}, {"id": "N2", "xyz": [1.5, 0, 0], "fix": free}],
        "materials": [{"id": "MAT", "E": 210e9, "G": 81e9, "rho": 7850}],
        "sections": [{"id": "S1", "A": 0.005, "Iy": 1.0e-5, "Iz": 2.0e-5, "J": 1.2e-5, "cy": 0.05, "cz": 0.06}],
        "members": [{"id": "M1", "i": "N1", "j": "N2", "material": "MAT", "section": "S1", "kind": "frame"}],
        "cases": [{"id": "TIP", "nodal": [{"node": "N2", "f": [0, 0, -5000, 0, 0, 0]}]}],
    }  # fmt: skip


def _loop() -> dict:
    return {
        "operation": "science.pipe_flow",
        "payload": {"length_m": 40, "diameter_m": 0.04, "roughness_m": 1e-5, "density_kg_m3": 1000, "viscosity_pa_s": 0.001, "flow_m3_s": 0.002},
        "variables": [{"name": "diameter", "path": "diameter_m", "low": 0.02, "high": 0.12}, {"name": "flow", "path": "flow_m3_s", "low": 0.0015, "high": 0.004}],
        "goal": [{"result": "hydraulic_power_w", "weight": 1}, {"variable": "diameter", "weight": 600}, {"variable": "flow", "weight": -8000}],
        "limits": [{"result": "pressure_drop_pa", "most": 30000}],
        "runs": 16, "consent": True,
    }  # fmt: skip


def _series() -> dict:
    """Spindle load of five moments; the load of the next moment is wanted."""
    rows = [[[round(40 + 0.5 * (i + k) + 3 * ((i + k) % 4 == 0), 2)] for k in range(5)] for i in range(24)]
    return {
        "algorithm": "gru",
        "features": rows,
        "targets": [round(40 + 0.5 * (i + 5) + 3 * ((i + 5) % 4 == 0), 2) for i in range(24)],
        "query": rows[-1:],
        "epochs": 15,
        "consent": True,
    }


def _kernel_example(name: str) -> Callable[[], dict]:
    def example() -> dict:
        from kernels.structures.industry import OPS

        return {**OPS[name][4], "consent": True}

    return example


def _examples() -> dict[str, Callable[[], dict]]:
    x, y = _wear()
    moves = [[[0.9, 0.1, 0], [1, 0, 0]], [[0, 0.8, 0.2], [1, 0, 0]], [[0, 0, 1], [1, 0, 0]]]
    gains = [[10, -4], [7, -4], [-20, -12]]
    return {
        "ai.design_loop": _loop,
        "ai.train_and_test": lambda: {"algorithm": "random_forest", "features": x, "targets": y, "query": [[110.0, 0.14]], "consent": True},
        "ai.deep_regression": _series,
        "ai.generate_variants": lambda: {"algorithm": "vae", "features": [[40 + i, 20 + 0.5 * i + (i % 3)] for i in range(24)], "count": 4, "epochs": 20, "consent": True},
        "ai.physics_network": lambda: {"length_m": 1.2, "young_Pa": 210e9, "inertia_m4": 8e-6, "tip_force_N": 3000, "epochs": 30, "consent": True},
        "ai.policy_network": lambda: {"algorithm": "dqn", "transition": moves, "rewards": gains, "start": 0, "epochs": 20, "consent": True},
        "ai.decision_learning": lambda: {"transition": moves, "rewards": gains, "start": 0, "episodes": 3000, "consent": True},
        "ai.hidden_state": lambda: {"initial": [0.95, 0.05], "transition": [[0.92, 0.08], [0, 1]], "emission": [[0.85, 0.15], [0.25, 0.75]], "observations": [0, 0, 1, 0, 1, 1, 1], "consent": True},
        "ai.risk_network": lambda: {"nodes": [{"id": "worn", "parents": [], "probability_true": [0.1]}, {"id": "loud", "parents": ["worn"], "probability_true": [0.05, 0.8]}], "evidence": {"loud": True}, "query": "worn", "consent": True},
        "ai.cluster_map": lambda: {"features": [[10 * (i % 3) + 0.1 * i, 5 * (i % 3) - 0.05 * i] for i in range(24)], "consent": True},
        "ai.next_experiments": lambda: {"features": x[::2], "targets": y[::2], "pool": x[1::2], "batch": 3, "consent": True},
        "ai.transfer_knowledge": lambda: {"source_features": x, "source_targets": y, "target_features": [[v + 5, f] for v, f in x[:18]], "target_targets": [round(0.8 * v, 4) for v in y[:18]], "query": [[110.0, 0.14]], "consent": True},
        "ai.frame_surrogate": _kernel_example("physics_ml_surrogate"),
        "ai.risk_sizing": _kernel_example("risk_section_optimizer"),
        "ai.document_search": lambda: {"question": "Which torque for the M8 screws?", "documents": [{"id": "D1", "text": "The M8 screws of the cover are tightened with 25 N m.", "source": "Assembly sheet 4"}, {"id": "D2", "text": "The cover is painted grey.", "source": "Paint sheet 1"}], "consent": True},
        "ai.model_from_text": lambda: {"prompt": "Create a cantilever", "consent": True},
        "ai.model_graph": lambda: {"model": _beam(), "consent": True},
        "ai.model_review": lambda: {"model": _beam(), "consent": True},
        "ai.methods": dict,
    }  # fmt: skip


def _titles() -> dict[str, tuple[str, Callable]]:
    from .ai_design_loop import improve_design

    return {
        "ai.design_loop": ("AI design loop checked by the core solver", improve_design),
        "ai.train_and_test": ("Machine learning with held-out test", train_and_test),
        "ai.deep_regression": ("Deep learning for series, pictures and graphs", deep_regression),
        "ai.generate_variants": ("Generative AI for design variants", generate_variants),
        "ai.physics_network": ("Physics-informed neural network of a beam", physics_network),
        "ai.policy_network": ("Deep reinforcement learning for decisions", policy_network),
        "ai.decision_learning": ("Q-learning for small decision problems", decision_learning),
        "ai.hidden_state": ("Wear or damage state from signals", hidden_state),
        "ai.risk_network": ("Bayesian network for causes and risks", risk_network),
        "ai.cluster_map": ("Self-organising map of similar parts", cluster_map),
        "ai.next_experiments": ("Active learning: the next best trial", next_experiments),
        "ai.transfer_knowledge": ("Transfer learning between machines", transfer_knowledge),
        "ai.frame_surrogate": ("Physics-checked fast model of a frame", frame_surrogate),
        "ai.risk_sizing": ("Risk-aware sizes by mass, cost and carbon", risk_sizing),
        "ai.document_search": ("Answers from the user's own documents", document_search),
        "ai.model_from_text": ("Analysis model from a sentence", model_from_text),
        "ai.model_graph": ("Knowledge graph of an analysis model", model_graph),
        "ai.model_review": ("Assistant that reviews an analysis model", model_review),
        "ai.methods": ("List of AI methods on this computer", methods),
    }


def rows() -> list[tuple[str, str, Callable, Callable[[], dict]]]:
    """Entries for the workflow register: identifier, title, function, example."""
    examples = _examples()
    return [(key, title, function, examples[key]) for key, (title, function) in _titles().items()]
