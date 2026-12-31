"""Configurable product structure: variants, purchased parts, engineering and manufacturing BOM."""

from __future__ import annotations
import csv, io
from .core import require, number, digest
from .design_rules import _rule, _eval


def _items(items):
    I = {}
    for q in items:
        k = q["id"]
        require(k not in I, "Item exists twice")
        require(q.get("source", "make") in ("make", "buy", "phantom"), "Item source")
        if q.get("source") == "buy":
            require(
                q.get("supplier") and q.get("supplier_part"),
                f"{k}: purchased part needs supplier and supplier part number",
            )
            require(not q.get("children"), f"{k}: purchased part has children")
        I[k] = q
    return I


def explode(items, root, options=None, date=None, quantity=1):
    """150 % structure -> exact BOM of one variant, with roll-up of quantity, mass, cost and lead time."""
    I = _items(items)
    opt = options or {}
    rows = []
    tot = {}
    stack = []
    require(root in I, "Root item missing")

    def ok(c):
        if c.get("when") and not _eval(_rule(c["when"]), opt, set()):
            return False
        f, t = c.get("from"), c.get("to")
        require(not ((f or t) and date is None), "A date is needed for dated structure lines")
        return (not f or date >= f) and (not t or date < t)

    def walk(k, q, level, path):
        require(k in I, f"Item {k} is missing")
        require(k not in stack, "Structure loop: " + " > ".join(stack + [k]))
        it = I[k]
        require(it.get("state", "released") in ("draft", "released", "obsolete"), "Item state")
        stack.append(k)
        ph = it.get("source") == "phantom"
        if not ph:
            rows.append({"level": level, "item": k, "quantity": q, "path": path, "source": it.get("source", "make")})
            tot[k] = tot.get(k, 0) + q
        seen = {}
        m = c_ = 0.0
        lead = 0
        for c in it.get("children", []):
            if not ok(c):
                continue
            f = c.get("find")
            if f is not None:
                require(f not in seen, f"{k}: two active lines at position {f}")
                seen[f] = 1
            n = number(c["quantity"], "quantity", 1e-9, 1e9)
            a, b, l = walk(c["id"], q * n, level if ph else level + 1, path if ph else path + [k])
            m += n * a
            c_ += n * b
            lead = max(lead, l)
        stack.pop()
        return m + it.get("mass_kg", 0.0), c_ + it.get("cost", 0.0), lead + it.get("lead_days", 0)

    m, c, l = walk(root, number(quantity, "quantity", 1e-9, 1e9), 0, [])
    bad = [k for k in tot if I[k].get("state", "released") != "released"]
    buy = [
        {
            "item": k,
            "quantity": v,
            "supplier": I[k]["supplier"],
            "supplier_part": I[k]["supplier_part"],
            "pack": I[k].get("pack", 1),
            "order_quantity": -(-v // I[k].get("pack", 1)) * I[k].get("pack", 1),
            "alternates": I[k].get("alternates", []),
        }
        for k, v in tot.items()
        if I[k].get("source") == "buy"
    ]
    return {
        "rows": rows,
        "totals": tot,
        "unit_mass_kg": m,
        "unit_cost": c,
        "critical_lead_days": l,
        "purchase_list": buy,
        "not_released": bad,
        "complete": not bad,
        "options": opt,
        "structure_sha256": digest([rows, opt, date]),
    }


def where_used(items, item):
    I = _items(items)
    out = {}
    todo = [item]
    require(item in I, "Item missing")
    while todo:
        k = todo.pop()
        for p, q in I.items():
            if any(c["id"] == k for c in q.get("children", [])):
                out.setdefault(p, set()).add(k)
                if p not in todo:
                    todo.append(p)
        require(len(todo) <= len(I) * 2, "Structure loop")
    return {"item": item, "used_in": {k: sorted(v) for k, v in out.items()}}


def reconcile(engineering, manufacturing, process_items=()):
    """Every engineering part must be consumed in the manufacturing structure in the same quantity."""
    A, B = engineering["totals"], manufacturing["totals"]
    leaf = lambda b: {k for k in b["totals"] if not any(k in r["path"] for r in b["rows"])}
    E = leaf(engineering)
    extra = set(process_items)
    out = []
    for k in sorted(E | leaf(manufacturing)):
        a, b = A.get(k, 0) if k in E else 0, B.get(k, 0)
        if abs(a - b) <= 1e-9 * max(1, a, b):
            continue
        if a == 0 and k in extra:
            continue
        out.append(
            {
                "item": k,
                "engineering": a,
                "manufacturing": b,
                "issue": "missing in manufacturing"
                if b == 0
                else "not in engineering"
                if a == 0
                else "quantity differs",
            }
        )
    return {
        "match": not out,
        "differences": out,
        "process_items": sorted(extra & set(B)),
        "engineering_sha256": engineering["structure_sha256"],
        "manufacturing_sha256": manufacturing["structure_sha256"],
    }


def erp_export(bom, items, plant, revision):
    """Two flat tables (material master and BOM lines) for an ERP import, with totals for the receiver to check."""
    I = _items(items)
    require(bom["complete"], "BOM holds items that are not released")
    a, b = io.StringIO(), io.StringIO()
    w, v = csv.writer(a, lineterminator="\n"), csv.writer(b, lineterminator="\n")
    safe = lambda s: "'" + s if isinstance(s, str) and s[:1] in "=+-@" else s
    w.writerow(["plant", "item", "description", "unit", "source", "supplier", "supplier_part"])
    v.writerow(["plant", "revision", "parent", "component", "quantity", "unit"])
    lines = {}
    for k in bom["totals"]:
        q = I[k]
        w.writerow(
            [
                safe(x)
                for x in (
                    plant,
                    k,
                    q.get("description", ""),
                    q.get("unit", "PCE"),
                    q.get("source", "make"),
                    q.get("supplier", ""),
                    q.get("supplier_part", ""),
                )
            ]
        )
    for r in bom["rows"]:
        if r["path"]:
            p = r["path"][-1]
            lines[p, r["item"]] = lines.get((p, r["item"]), 0) + r["quantity"]
    for (p, c), q in lines.items():
        v.writerow([safe(x) for x in (plant, revision, p, c, f"{q / bom['totals'][p]:.9g}", I[c].get("unit", "PCE"))])
    return {
        "material_csv": a.getvalue(),
        "bom_csv": b.getvalue(),
        "material_count": len(bom["totals"]),
        "line_count": len(lines),
        "sha256": digest([a.getvalue(), b.getvalue()]),
    }
