"""Typed, unit-aware dimension graph for parts and assemblies with minimal rebuilds.

Symbols are written ``part.dimension``. A row is a literal ``{"value":3,"unit":"mm"}``,
an expression ``{"expr":"2*plate.w+1*mm"}`` or a geometric measurement
``{"measure":{"part":"plate","property":"x_size"}}``. Lengths are held in mm,
angles in rad, mass in kg, time in s and temperature in K.
"""

from __future__ import annotations
import ast, math
from .core import require, number, digest, InputError
from .cad import build

# exponent vector: length, angle, mass, time, temperature
UNITS = {
    "mm": (1, (1, 0, 0, 0, 0)),
    "cm": (10, (1, 0, 0, 0, 0)),
    "m": (1000, (1, 0, 0, 0, 0)),
    "inch": (25.4, (1, 0, 0, 0, 0)),
    "ft": (304.8, (1, 0, 0, 0, 0)),
    "rad": (1, (0, 1, 0, 0, 0)),
    "deg": (math.pi / 180, (0, 1, 0, 0, 0)),
    "kg": (1, (0, 0, 1, 0, 0)),
    "g": (0.001, (0, 0, 1, 0, 0)),
    "s": (1, (0, 0, 0, 1, 0)),
    "min": (60, (0, 0, 0, 1, 0)),
    "K": (1, (0, 0, 0, 0, 1)),
    "N": (1000, (1, 0, 1, -2, 0)),
    "MPa": (1000, (-1, 0, 1, -2, 0)),
    "1": (1, (0,) * 5),
}
NONE = (0,) * 5
FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
}


def _names(node):
    out = set()

    def go(n):
        if isinstance(n, ast.Attribute):
            require(isinstance(n.value, ast.Name), "Symbols have the form part.dimension")
            out.add(f"{n.value.id}.{n.attr}")
            return
        if isinstance(n, ast.Name):
            out.add(n.id)
            return
        if isinstance(n, ast.Call):
            for a in n.args:
                go(a)
            return
        for c in ast.iter_child_nodes(n):
            go(c)

    go(node)
    return out


def _parse(text):
    require(isinstance(text, str) and 0 < len(text) <= 500, "Expression text")
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise InputError(f"Invalid expression: {text[:80]}") from exc
    require(sum(1 for _ in ast.walk(tree)) <= 200, "Expression complexity")
    return tree


def _evaluate(node, env, where):
    """Return (value, dimension exponents)."""
    if isinstance(node, ast.Constant):
        require(type(node.value) in (int, float), f"{where}: numeric constants only")
        return float(node.value), NONE
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        require(node.id in UNITS, f"{where}: unknown symbol {node.id}")
        return UNITS[node.id]
    if isinstance(node, ast.Attribute):
        k = f"{node.value.id}.{node.attr}"
        require(k in env, f"{where}: unresolved symbol {k}")
        return env[k]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v, d = _evaluate(node.operand, env, where)
        return (-v if isinstance(node.op, ast.USub) else v), d
    if isinstance(node, ast.BinOp):
        (a, p), (b, q) = _evaluate(node.left, env, where), _evaluate(node.right, env, where)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            require(p == q, f"{where}: incompatible units in addition or subtraction")
            return (a + b if isinstance(node.op, ast.Add) else a - b), p
        if isinstance(node.op, ast.Mult):
            return a * b, tuple(x + y for x, y in zip(p, q))
        if isinstance(node.op, ast.Div):
            require(b != 0, f"{where}: division by zero")
            return a / b, tuple(x - y for x, y in zip(p, q))
        if isinstance(node.op, ast.Pow):
            require(q == NONE and abs(b) <= 8, f"{where}: exponent must be a small number without unit")
            try:
                v = a**b
            except (OverflowError, ZeroDivisionError) as exc:
                raise InputError(f"{where}: invalid power") from exc
            require(isinstance(v, float) and math.isfinite(v), f"{where}: invalid power")
            return v, tuple(x * b for x in p)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCS
        and not node.keywords
        and node.args
    ):
        rows = [_evaluate(a, env, where) for a in node.args]
        k = node.func.id
        if k in ("sin", "cos", "tan"):
            require(len(rows) == 1 and rows[0][1] in (NONE, (0, 1, 0, 0, 0)), f"{where}: angle required")
            return FUNCS[k](rows[0][0]), NONE
        if k in ("min", "max"):
            require(len({d for _, d in rows}) == 1, f"{where}: incompatible units in {k}")
            return FUNCS[k](v for v, _ in rows), rows[0][1]
        require(len(rows) == 1, f"{where}: one argument required")
        v, d = rows[0]
        if k == "sqrt":
            require(v >= 0, f"{where}: root of a negative value")
            return math.sqrt(v), tuple(x / 2 for x in d)
        return float(FUNCS[k](v)), d
    raise InputError(f"{where}: unsupported expression element")


MEASURES = {
    "x_size": (lambda b, s: b.xlen, (1, 0, 0, 0, 0)),
    "y_size": (lambda b, s: b.ylen, (1, 0, 0, 0, 0)),
    "z_size": (lambda b, s: b.zlen, (1, 0, 0, 0, 0)),
    "x_max": (lambda b, s: b.xmax, (1, 0, 0, 0, 0)),
    "y_max": (lambda b, s: b.ymax, (1, 0, 0, 0, 0)),
    "z_max": (lambda b, s: b.zmax, (1, 0, 0, 0, 0)),
    "x_min": (lambda b, s: b.xmin, (1, 0, 0, 0, 0)),
    "y_min": (lambda b, s: b.ymin, (1, 0, 0, 0, 0)),
    "z_min": (lambda b, s: b.zmin, (1, 0, 0, 0, 0)),
    "volume": (lambda b, s: s.Volume(), (3, 0, 0, 0, 0)),
    "area": (lambda b, s: s.Area(), (2, 0, 0, 0, 0)),
}


def _graph(parts):
    """nodes: symbols and part bodies 'part!'; edges point from a node to what it needs."""
    need = {}
    trees = {}
    kind = {}
    for p in parts:
        name = p["id"]
        body = name + "!"
        need[body] = set()
        kind[body] = "body"
        for k, row in p.get("dimensions", {}).items():
            require(isinstance(k, str) and k.isidentifier() and k not in FUNCS and k not in UNITS, "Dimension name")
            key = f"{name}.{k}"
            kind[key] = "dimension"
            require(isinstance(row, dict), f"{key}: dimension row")
            if "expr" in row:
                t = _parse(row["expr"])
                trees[key] = t
                need[key] = {n for n in _names(t) if "." in n}
                bad = {n for n in _names(t) if "." not in n and n not in UNITS}
                require(not bad, f"{key}: unknown symbol {sorted(bad)}")
            elif "measure" in row:
                m = row["measure"]
                require(set(m) == {"part", "property"} and m["property"] in MEASURES, f"{key}: measurement")
                need[key] = {m["part"] + "!"}
            else:
                require(set(row) <= {"value", "unit"} and row.get("unit") in UNITS, f"{key}: unit required")
                number(row["value"], key, -1e9, 1e9)
                need[key] = set()
            need[body].add(key)
    return need, trees, kind


def _order(need):
    for k, v in need.items():
        miss = [q for q in v if q not in need]
        require(not miss, f"{k} refers to missing {miss[0] if miss else ''}")
    state = {}
    order = []
    path = []

    def visit(k):
        if state.get(k) == 2:
            return
        if state.get(k) == 1:
            raise InputError("Cyclic dependency: " + " -> ".join(path[path.index(k) :] + [k]))
        state[k] = 1
        path.append(k)
        for q in sorted(need[k]):
            visit(q)
        path.pop()
        state[k] = 2
        order.append(k)

    for k in sorted(need):
        visit(k)
    return order


def _suppression(p):
    """Features that use a suppressed source are suppressed as well and reported."""
    off = set()
    extra = []
    for i, f in enumerate(p["features"]):
        key = f.get("id", f"F{i + 1}")
        refs = [f[k] for k in ("source_feature", "axis_feature") if k in f]
        if f.get("suppressed"):
            off.add(key)
        elif any(r in off for r in refs):
            off.add(key)
            extra.append(key)
    return extra


def evaluate_graph(parts, previous=None, cam_artifacts=None):
    """Resolve all dimensions, rebuild only what changed and list invalid downstream work."""
    require(isinstance(parts, list) and 1 <= len(parts) <= 60, "Part list")
    ids = [p["id"] for p in parts]
    require(
        all(isinstance(i, str) and i.isidentifier() for i in ids) and len(set(ids)) == len(ids),
        "Unique part identifiers required",
    )
    need, trees, kind = _graph(parts)
    order = _order(need)
    by = {p["id"]: p for p in parts}
    env = {}
    bodies = {}
    keys = {}
    rebuilt = []
    reused = []
    cascade = {}
    old = (previous or {}).get("bodies", {})
    for k in order:
        if kind[k] == "dimension":
            name, dm = k.split(".", 1)
            row = by[name]["dimensions"][dm]
            if "expr" in row:
                v = _evaluate(trees[k], {q: env[q] for q in need[k]}, k)
                if "unit" in row:
                    require(
                        row["unit"] in UNITS and v[1] == UNITS[row["unit"]][1],
                        f"{k}: result does not have the unit {row['unit']}",
                    )
                env[k] = v
            elif "measure" in row:
                m = row["measure"]
                b = bodies[m["part"]]
                env[k] = (b["measures"][m["property"]], MEASURES[m["property"]][1])
            else:
                f, d = UNITS[row["unit"]]
                env[k] = (row["value"] * f, d)
        else:
            name = k[:-1]
            p = by[name]
            pars = {}
            for dm in p.get("dimensions", {}):
                v, d = env[f"{name}.{dm}"]
                pars[dm] = math.degrees(v) if d == (0, 1, 0, 0, 0) else v
            extra = _suppression(p)
            feats = [
                {**f, "suppressed": True} if f.get("id", f"F{i + 1}") in extra else f
                for i, f in enumerate(p["features"])
            ]
            if extra:
                cascade[name] = extra
            key = digest({"features": feats, "parameters": pars})
            keys[name] = key
            if name in old and old[name].get("key") == key:
                bodies[name] = old[name]
                reused.append(name)
            else:
                s, _ = build(feats, pars)
                b = s.BoundingBox()
                bodies[name] = {
                    "key": key,
                    "parameters": pars,
                    "measures": {q: float(fn(b, s)) for q, (fn, _) in MEASURES.items()},
                }
                rebuilt.append(name)
    changed = [n for n in ids if n in old and old[n].get("key") != keys[n]]
    invalid = []
    valid = []
    for a in cam_artifacts or []:
        require(set(a) >= {"id", "part", "body_key"}, "CAM artifact needs id, part and body_key")
        (valid if keys.get(a["part"]) == a["body_key"] else invalid).append(a["id"])
    inv = {k: sorted(q for q in need if k in need[q]) for k in need}
    return {
        "dimensions": {
            k: {
                "value": (math.degrees(v) if d == (0, 1, 0, 0, 0) else v),
                "unit": next(
                    (
                        u
                        for u in ("mm", "deg", "kg", "s", "K", "N", "MPa")
                        if UNITS[u][1] == d and UNITS[u][0] in (1, math.pi / 180)
                    ),
                    "internal",
                ),
                "exponents": list(d),
            }
            for k, (v, d) in env.items()
        },
        "bodies": bodies,
        "rebuilt": rebuilt,
        "reused": reused,
        "changed_parts": changed,
        "evaluation_order": order,
        "suppressed_by_dependency": cascade,
        "used_by": inv,
        "invalid_cam_artifacts": invalid,
        "valid_cam_artifacts": valid,
    }
