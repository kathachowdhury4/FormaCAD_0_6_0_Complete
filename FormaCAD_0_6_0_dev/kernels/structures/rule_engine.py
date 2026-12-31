"""Restricted, versioned numerical design-rule execution.
Rule packs are supplied by authorized subject-matter experts; never labels
unreviewed input as compliance. No exec/eval, attributes, imports or arbitrary code."""

import typing as _sl_typing

import ast
import math
from kernels.structures.schema import require, num, items, ident, index_hash

OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}
FUN = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
}
CMP = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def evaluate(expression: "_sl_typing.Any", env: "_sl_typing.Any") -> "_sl_typing.Any":
    require(isinstance(expression, str) and len(expression) <= 500, "Expression bound")
    node = ast.parse(expression, mode="eval")
    require(sum(1 for _ in ast.walk(node)) <= 150, "Expression complexity")

    def run(n: "_sl_typing.Any", depth: "int | float" = 0) -> "_sl_typing.Any":
        require(depth < 30, "Expression nesting bound")
        f = lambda x: run(x, depth + 1)
        if isinstance(n, ast.Expression):
            return f(n.body)
        if isinstance(n, ast.Constant):
            require(type(n.value) in (int, float, bool), "Unsupported constant")
            return n.value
        if isinstance(n, ast.Name):
            require(n.id in env, "Unknown variable " + n.id)
            return env[n.id]
        if isinstance(n, ast.UnaryOp):
            a = f(n.operand)
            if isinstance(n.op, ast.Not):
                return not a
            if isinstance(n.op, ast.USub):
                return -a
            if isinstance(n.op, ast.UAdd):
                return +a
        if isinstance(n, ast.BinOp):
            require(type(n.op) in OPS, "Unsupported operator")
            a, b = f(n.left), f(n.right)
            require(type(a) is not bool and type(b) is not bool, "Boolean arithmetic")
            if isinstance(n.op, ast.Pow):
                require(abs(b) <= 12 and (a >= 0 or int(b) == b), "Power outside bound")
            result = OPS[type(n.op)](a, b)
            require(math.isfinite(result) and abs(result) <= 1e100, "Nonfinite/bounded expression")
            return result
        if isinstance(n, ast.Call):
            require(
                isinstance(n.func, ast.Name) and n.func.id in FUN and not n.keywords and 1 <= len(n.args) <= 20,
                "Unsupported call",
            )
            result = FUN[n.func.id](*[f(x) for x in n.args])
            require(math.isfinite(result) and abs(result) <= 1e100, "Nonfinite function output")
            return result
        if isinstance(n, ast.Compare):
            a = f(n.left)
            for op, b in zip(n.ops, n.comparators, strict=False):
                require(type(op) in CMP, "Unsupported comparison")
                q = f(b)
                if not CMP[type(op)](a, q):
                    return False
                a = q
            return True
        if isinstance(n, ast.BoolOp):
            require(isinstance(n.op, (ast.And, ast.Or)), "Unsupported boolean operator")
            return all(f(x) for x in n.values) if isinstance(n.op, ast.And) else any(f(x) for x in n.values)
        if isinstance(n, ast.IfExp):
            return f(n.body) if f(n.test) else f(n.orelse)
        raise ValueError("Unsupported expression syntax: " + type(n).__name__)

    return run(node)


def execute_rules(pack: "_sl_typing.Any", inputs: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(
        isinstance(pack, dict)
        and all(
            isinstance(pack.get(k), str) and pack[k].strip() for k in ("standard", "edition", "revision", "source")
        ),
        "Pack provenance required",
    )
    require(isinstance(inputs, dict) and len(inputs) <= 500, "Input map bound")
    env = {}
    units = {}
    for field in items(pack["inputs"], "input schema", 500, 1):
        k = ident(field["id"], "input")
        require(k.isidentifier() and k not in units and k not in FUN, "Invalid variable name")
        units[k] = field["unit"]
        require(k in inputs, "Missing input " + k)
        env[k] = num(inputs[k], k, field.get("min", -1e15), field.get("max", 1e15))
    require(set(inputs) == set(env), "Unknown inputs")
    out = []
    for r in items(pack["rules"], "rules", 1000, 1):
        k = ident(r["id"], "rule")
        require(k.isidentifier() and k not in env and k not in FUN, "Duplicate output")
        require(isinstance(r.get("clause"), str) and r["clause"], "Clause reference required")
        if "when" in r and not evaluate(r["when"], env):
            out.append({"id": k, "clause": r["clause"], "status": "not_applicable"})
            continue
        v = evaluate(r["expression"], env)
        require(type(v) in (int, float, bool), "Numeric or Boolean output required")
        env[k] = v
        status = "calculated"
        if "acceptance" in r:
            accepted = evaluate(r["acceptance"], env)
            require(type(accepted) is bool, "Acceptance must be boolean")
            status = "criterion_met" if accepted else "criterion_not_met"
        out.append(
            {
                "id": k,
                "clause": r["clause"],
                "expression": r["expression"],
                "value": v,
                "unit": r.get("unit", "dimensionless"),
                "status": status,
            }
        )
    return {
        "pack_sha256": index_hash(pack),
        "input_sha256": index_hash(inputs),
        "provenance": {k: pack[k] for k in ("standard", "edition", "revision", "source")},
        "input_units": units,
        "results": out,
        "qualification": "USER_SUPPLIED_RULE_PACK_NOT_CERTIFIED",
    }


def select_by_rule_pack(
    pack: "_sl_typing.Any", candidates: "_sl_typing.Any", cost_key: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    rows = []
    for c in items(candidates, "candidates", 1000, 1):
        k = ident(c["id"], "candidate")
        v = c["inputs"]
        cost = num(c[cost_key], "cost", 0, 1e15)
        r = execute_rules(pack, v)
        checks = [x for x in r["results"] if x["status"] in ("criterion_met", "criterion_not_met")]
        require(checks, "Pack has no applicable acceptance criterion")
        rows.append(
            {
                "id": k,
                "cost": cost,
                "all_applicable_criteria_met": all(x["status"] == "criterion_met" for x in checks),
                "results": r,
            }
        )
    eligible = [r for r in rows if r["all_applicable_criteria_met"]]
    return {
        "selected": min(eligible, key=lambda r: r["cost"]) if eligible else None,
        "alternatives": rows,
        "qualification": "Finite selection against supplied rules; not verified design-code compliance",
    }
