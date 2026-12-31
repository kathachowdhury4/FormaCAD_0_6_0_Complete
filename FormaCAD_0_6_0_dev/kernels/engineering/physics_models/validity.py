"""Limits of seven methods that depend on several inputs at once.

The stored inputs were drawn independently, so some of them lie beyond these limits. The solvers then
work with the limit. ``effective`` returns the inputs that are really used, so nobody sees a result
beside inputs that did not produce it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Ceiling:
    name: str
    highest: Callable[[dict[str, float]], float]
    reason: str


CEILINGS: dict[str, Ceiling] = {
    "mm1": Ceiling(
        "lam",
        lambda p: 0.8 * p["mu"],
        "the queue model is used up to a load of 80 %; near 100 % the queue has no steady state",
    ),
    "rlc": Ceiling("R", lambda p: math.sqrt(p["L"] / p["C"]), "the result belongs to a circuit that oscillates"),
    "ladder": Ceiling("g", lambda p: (3 / p["Lline"]) ** 2 / p["r"], "the line would lose nearly all of its voltage"),
    "first_rxn": Ceiling("t", lambda p: 3 / p["k"], "after three time constants the reaction is practically complete"),
    "rel_hazard": Ceiling("t", lambda p: 3 / p["lam"], "beyond three mean lives practically nothing survives"),
    "battery": Ceiling(
        "t", lambda p: 0.4 * p["soc0"] * 3600 * p["Q"] / p["I"], "the model is used for the first 40 % of the discharge"
    ),
    "logistic": Ceiling("N0", lambda p: 0.5 * p["K"], "the model starts below half of the capacity"),
}


def effective(method: str, inputs: dict[str, float]) -> dict[str, float]:
    rule = CEILINGS.get(method)
    return {**inputs, rule.name: min(inputs[rule.name], rule.highest(inputs))} if rule else dict(inputs)


def violation(method: str, inputs: dict[str, float]) -> str | None:
    """Reason why a combination of inputs is outside the method, or None."""
    rule = CEILINGS.get(method)
    if rule is None:
        return None
    highest = rule.highest(inputs)
    if inputs[rule.name] <= highest * (1 + 1e-9):
        return None
    return f"{rule.name} = {inputs[rule.name]:g} is above {highest:g}: {rule.reason}"
