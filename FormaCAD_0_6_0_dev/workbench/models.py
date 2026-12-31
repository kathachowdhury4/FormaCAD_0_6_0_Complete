"""Declarative user mathematical model pipeline. No arbitrary code execution."""

from __future__ import annotations
import ast, math
import numpy as np
from scipy.integrate import solve_ivp
from .core import require, number, integer, digest, vector

FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
}


def expression(text, names):
    require(isinstance(text, str) and len(text) <= 500, "Expression size")
    tree = ast.parse(text, mode="eval")
    require(len(list(ast.walk(tree))) <= 100, "Expression complexity")

    def ev(node, env):
        if isinstance(node, ast.Expression):
            return ev(node.body, env)
        if isinstance(node, ast.Constant):
            return number(node.value, "constant", -1e12, 1e12)
        if isinstance(node, ast.Name):
            require(node.id in names, "Unknown variable")
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return ev(node.operand, env) * (1 if isinstance(node.op, ast.UAdd) else -1)
        if isinstance(node, ast.BinOp):
            a = ev(node.left, env)
            b = ev(node.right, env)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                require(abs(b) <= 20, "Exponent budget")
                return a**b
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            return FUNCTIONS[node.func.id](*[ev(x, env) for x in node.args])
        raise ValueError("Unsupported expression node")

    # Reject prohibited syntax before any actual execution.
    allowed = (
        ast.Expression,
        ast.Constant,
        ast.Name,
        ast.UnaryOp,
        ast.UAdd,
        ast.USub,
        ast.BinOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Call,
        ast.Load,
    )
    require(all(isinstance(n, allowed) for n in ast.walk(tree)), "Unsupported expression syntax")
    return lambda env: number(ev(tree, env), "model result", -1e100, 1e100)


def run_model(model):
    kind = model["kind"]
    parameters = model.get("parameters", {})
    require(
        isinstance(parameters, dict)
        and len(parameters) <= 50
        and all(k.isidentifier() and k not in FUNCTIONS and k != "t" for k in parameters),
        "Model parameters",
    )
    pars = {k: number(v, k, -1e12, 1e12) for k, v in parameters.items()}
    provenance = model.get("provenance", "")
    require(isinstance(provenance, str) and bool(provenance.strip()), "Model provenance required")
    if kind == "algebraic":
        value = expression(model["expression"], set(pars))(pars)
        return {"value": value, "model_sha256": digest(model), "qualified": False}
    require(kind == "ode", "Unknown model kind")
    states = model["states"]
    require(
        1 <= len(states) <= 20
        and len(set(states)) == len(states)
        and all(s.isidentifier() and s not in pars and s not in FUNCTIONS and s != "t" for s in states),
        "State vector",
    )
    initial = vector(model["initial"], len(states), "initial state", -1e12, 1e12)
    expressions = model["derivatives"]
    require(len(expressions) == len(states), "Derivative count")
    f = [expression(e, set(states) | set(pars) | {"t"}) for e in expressions]
    t0, t1 = vector(model["time"], 2, "time", 0, 1e6)
    require(t1 > t0, "Time span")
    steps = integer(model.get("samples", 101), "sample count", 2, 2000)
    method = model.get("method", "RK45")
    require(method in ("RK45", "Radau", "BDF", "DOP853"), "Unsupported ODE solver")
    evaluations = 0
    budget = integer(model.get("evaluation_budget", 200000), "evaluation budget", 1, 200000)

    def rhs(t, y):
        nonlocal evaluations
        evaluations += 1
        require(evaluations <= budget, "ODE evaluation budget")
        env = {**pars, **dict(zip(states, y)), "t": float(t)}
        return [g({k: float(v) for k, v in env.items()}) for g in f]

    rtol = number(model.get("rtol", 1e-7), "relative tolerance", 1e-12, 1e-3)
    atol = number(model.get("atol", 1e-10), "absolute tolerance", 1e-14, 1e-3)
    r = solve_ivp(rhs, (t0, t1), initial, t_eval=np.linspace(t0, t1, steps), rtol=rtol, atol=atol, method=method)
    require(r.success, r.message)
    return {
        "time": r.t.tolist(),
        "states": {name: r.y[i].tolist() for i, name in enumerate(states)},
        "nfev": r.nfev,
        "evaluation_count": evaluations,
        "model_sha256": digest(model),
        "qualified": False,
    }
