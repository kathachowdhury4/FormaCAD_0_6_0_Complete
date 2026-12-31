"""Bar bending schedules and reinforcement drawings (DXF and PDF) from the concrete design."""

from __future__ import annotations

import base64
import io
import math

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import _bar, bar_layout, concrete_design
from kernels.structures.pro_detailing import development_length
from kernels.structures.schema import ModelError, integer, require

STOCK = 12.0


def _hook(d: float) -> float:
    return max(10 * d, 0.075)


def _cut(shape: str, dims: list, d: float) -> float:
    """Cutting length with bend deductions of IS 2502: 1d at 45, 2d at 90 and 3d at 135 degrees."""
    n = {"00": (0, 0), "11": (1, 0), "21": (2, 0), "51": (3, 2)}[shape]
    return sum(dims) - (2 * n[0] + 3 * n[1]) * d


def _beam_marks(b: dict, model_fc: float, fy: float, cover: float, code: str) -> list:
    W, H = b["size_m"]
    L = b.get("piece_length_m", b["length_m"])
    out = []
    z = b["zones"]
    for face in ("bottom", "top"):
        g = [q[face] for q in z]
        d = max(q["diameter_mm"] for q in g)
        n0 = max(2, min(math.ceil(q["area_m2"] / _bar(d) - 1e-6) for q in g))
        Ld = development_length(d, model_fc, fy, code)["development_m"]
        leg = min(H - 2 * cover, max(Ld - 0.3, 0.0))
        leg = max(round(leg, 3), 12 * d / 1000)
        dims = [leg, L + 0.2, leg]
        out.append(
            {
                "mark": f"{'B' if face == 'bottom' else 'T'}1",
                "face": face,
                "shape": "21",
                "diameter_mm": d,
                "number": n0,
                "dims_m": dims,
                "from_m": -0.1,
                "to_m": L + 0.1,
            }
        )
        for k, (q, t) in enumerate(zip(g, ("L", "M", "R"), strict=True)):
            extra = math.ceil((q["area_m2"] - n0 * _bar(d)) / _bar(d) - 1e-6)
            if extra <= 0:
                continue
            if t == "M":
                a, c = max(0.15 * L, L / 2 - 0.2 * L - Ld), min(0.85 * L, L / 2 + 0.2 * L + Ld)
                dims, sh = [c - a], "00"
            else:
                r = min(L, max(0.3 * L, Ld))
                a, c = (-0.1, r) if t == "L" else (L - r, L + 0.1)
                dims, sh = [leg, c - a], "11"
            out.append(
                {
                    "mark": f"{'B' if face == 'bottom' else 'T'}{k + 2}",
                    "face": face,
                    "shape": sh,
                    "diameter_mm": d,
                    "number": extra,
                    "dims_m": dims,
                    "from_m": a,
                    "to_m": c,
                }
            )
    s0 = [q["stirrups"] for q in z]
    for k, (s, a, c) in enumerate(zip(s0, (0.05, L / 3, 2 * L / 3), (L / 3, 2 * L / 3, L - 0.05), strict=True)):
        d = s["stirrup_mm"]
        w, h = W - 2 * cover, H - 2 * cover
        out.append(
            {
                "mark": f"S{k + 1}",
                "face": "stirrup",
                "shape": "51",
                "diameter_mm": d,
                "number": math.ceil((c - a) / s["spacing_m"]) + int(k == 2),
                "dims_m": [w, h, w, h, 2 * _hook(d / 1000)],
                "from_m": a,
                "to_m": c,
                "spacing_m": s["spacing_m"],
                "legs": s["legs"],
            }
        )
    return out


def _column_marks(c: dict, fc: float, fy: float, cover: float, code: str) -> list:
    b, h = c["size_m"]
    L, q, t = c.get("piece_length_m", c["length_m"]), c["bars"], c["ties"]
    lap = development_length(q["diameter_mm"], fc, fy, code, compression=True)["lap_m"]
    out = [
        {
            "mark": "V1",
            "face": "main",
            "shape": "00",
            "diameter_mm": q["diameter_mm"],
            "number": q["count"],
            "dims_m": [L + lap],
            "from_m": 0,
            "to_m": L + lap,
        }
    ]
    d = t["diameter_mm"]
    w, k = b - 2 * cover, h - 2 * cover
    out.append(
        {
            "mark": "H1",
            "face": "tie",
            "shape": "51",
            "diameter_mm": int(d),
            "number": math.ceil(L / t["spacing_m"]) + 1,
            "dims_m": [w, k, w, k, 2 * _hook(d / 1000)],
            "from_m": 0,
            "to_m": L,
            "spacing_m": t["spacing_m"],
        }
    )
    if q["count"] > 4:
        out.append(
            {
                "mark": "H2",
                "face": "link",
                "shape": "51",
                "diameter_mm": int(d),
                "number": (math.ceil(L / t["spacing_m"]) + 1),
                "dims_m": [w / 2, k, w / 2, k, 2 * _hook(d / 1000)],
                "from_m": 0,
                "to_m": L,
                "spacing_m": t["spacing_m"],
            }
        )
    return out


def bar_schedule(model: dict, _result: dict | None = None) -> dict:
    """Bar bending schedule for every designed beam and column, grouped by identical element."""
    r = _result or concrete_design(model)
    d = model.get("design") or {}
    fc, fy, code = d.get("fck_Pa", 25e6), d.get("fy_Pa", 500e6), r["code"]
    cv, cc = d.get("cover_m", 0.03), d.get("cover_column_m", 0.04)
    groups: dict = {}
    skipped = []
    for kind, rows in (("beam", r["beams"]), ("column", r["columns"])):
        for q in rows:
            if q["status"] == "FAIL" or (kind == "column" and "bars" not in q):
                skipped.append(q["member"])
                continue
            mk = _beam_marks(q, fc, fy, cv, code) if kind == "beam" else _column_marks(q, fc, fy, cc, code)
            key = repr((kind, q["size_m"], round(q["piece_length_m"], 3), mk))
            g = groups.setdefault(
                key,
                {
                    "kind": kind,
                    "size_m": q["size_m"],
                    "length_m": q["piece_length_m"],
                    "members": [],
                    "marks": mk,
                },
            )
            g["members"].append(q["member"])
    out, total = [], {}
    n = {"beam": 0, "column": 0}
    for g in groups.values():
        n[g["kind"]] += 1
        g["id"] = f"{'B' if g['kind'] == 'beam' else 'C'}{n[g['kind']]}"
        for k in g["marks"]:
            dia = k["diameter_mm"] / 1000
            k["cut_length_m"] = math.ceil(_cut(k["shape"], k["dims_m"], dia) / 0.005) * 0.005
            laps = max(0, math.ceil(k["cut_length_m"] / STOCK - 1e-9) - 1)
            if laps:
                k["cut_length_m"] += laps * development_length(k["diameter_mm"], fc, fy, code)["lap_m"]
                k["laps"] = laps
            k["total_number"] = k["number"] * len(g["members"])
            k["mass_kg"] = k["total_number"] * k["cut_length_m"] * _bar(k["diameter_mm"]) * 7850
            total[k["diameter_mm"]] = total.get(k["diameter_mm"], 0) + k["mass_kg"]
        out.append(g)
    require(out, "No element passed the concrete design, so there is nothing to schedule")
    return plain(
        {
            "groups": out,
            "mass_by_diameter_kg": {str(k): v for k, v in sorted(total.items())},
            "total_mass_kg": sum(total.values()),
            "not_scheduled": skipped,
            "shape_codes": {
                "00": "straight",
                "11": "one 90 degree bend",
                "21": "two 90 degree bends",
                "51": "closed link with 135 degree hooks",
            },
            "note": "Mass excludes chairs, spacers and wastage. Check curtailment and anchorage at supports before issue",
        }
    )


class _Sheet:
    """Collects simple shapes once, then writes them to DXF or PDF."""

    def __init__(self) -> None:
        self.items: list = []

    def line(self, *p: float, layer: str = "CONCRETE") -> None:
        self.items.append(("L", p, layer))

    def rect(self, x: float, y: float, w: float, h: float, layer: str = "CONCRETE") -> None:
        for a in ((x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)):
            self.line(*a, layer=layer)

    def dot(self, x: float, y: float, r: float, layer: str = "REBAR") -> None:
        self.items.append(("C", (x, y, r), layer))

    def text(self, x: float, y: float, s: str, h: float = 0.09, layer: str = "TEXT", mid: bool = False) -> None:
        self.items.append(("T", (x, y, h, s, mid), layer))

    def dim(self, x0: float, y0: float, x1: float, y1: float, s: str) -> None:
        self.line(x0, y0, x1, y1, layer="DIM")
        for x, y in ((x0, y0), (x1, y1)):
            self.line(x - 0.04, y - 0.04, x + 0.04, y + 0.04, layer="DIM")
        if abs(x1 - x0) >= abs(y1 - y0):
            self.text((x0 + x1) / 2, y0 + 0.05, s, 0.08, "DIM", True)
        else:
            self.text(x0 + 0.06, (y0 + y1) / 2, s, 0.08, "DIM")


def _draw_beam(s: _Sheet, g: dict, x: float, y: float, cover: float) -> float:
    """Elevation and three cross-sections; returns the used height."""
    b, h = g["size_m"]
    L = g["length_m"]
    s.text(
        x,
        y + h + 0.95,
        f"BEAM {g['id']}  {b * 1000:.0f} x {h * 1000:.0f}   No. off {len(g['members'])}",
        0.14,
        "TITLE",
    )
    s.text(
        x,
        y + h + 0.74,
        "Members: " + ", ".join(g["members"][:8]) + (" ..." if len(g["members"]) > 8 else ""),
        0.08,
    )
    s.line(x, y, x + L, y)
    s.line(x, y + h, x + L, y + h)
    for q in (x, x + L):  # supports
        s.line(q - 0.15, y - 0.25, q - 0.15, y + h + 0.25)
        s.line(q + 0.15, y - 0.25, q + 0.15, y)
        s.line(q + 0.15, y + h, q + 0.15, y + h + 0.25)
    lev = {"top": 0, "bottom": 0}
    for k in g["marks"]:
        f = k["face"]
        if f in lev:
            i = lev[f]
            lev[f] += 1
            yy = y + (h - cover - 0.02 - 0.03 * min(i, 1) if f == "top" else cover + 0.02 + 0.03 * min(i, 1))
            s.line(x + k["from_m"], yy, x + k["to_m"], yy, layer="REBAR")
            if k["shape"] != "00":
                leg = min(k["dims_m"][0], h - 2 * cover) * (-1 if f == "top" else 1)
                if k["from_m"] < 0:
                    s.line(x + k["from_m"], yy, x + k["from_m"], yy + leg, layer="REBAR")
                if k["to_m"] > L:
                    s.line(x + k["to_m"], yy, x + k["to_m"], yy + leg, layer="REBAR")
            col = {"1": 0.02, "2": 0.02, "3": 0.40, "4": 0.72}[k["mark"][1]]
            row = 0.42 if k["mark"][1] == "1" else 0.28
            yt = y + h + row if f == "top" else y - row - 0.05
            s.text(
                x + col * L + (0.2 if col < 0.1 else 0),
                yt,
                f"{k['mark']}: {k['number']}-{k['diameter_mm']}",
                0.085,
            )
        elif f == "stirrup":
            m = 0
            p = k["from_m"]
            while p <= k["to_m"] + 1e-6 and m < 400:
                s.line(x + p, y + cover, x + p, y + h - cover, layer="LINKS")
                p += k["spacing_m"]
                m += 1
            s.text(
                x + (k["from_m"] + k["to_m"]) / 2,
                y - 0.62,
                f"{k['mark']}: {k['diameter_mm']} @ {k['spacing_m'] * 1000:.0f}",
                0.085,
                mid=True,
            )
    s.dim(x, y - 0.85, x + L, y - 0.85, f"{L * 1000:.0f}")
    sx = x + L + 0.9
    for i, t in enumerate(("L", "M", "R")):
        q = sx + i * (b + 0.75)
        s.rect(q, y, b, h)
        s.rect(q + cover, y + cover, b - 2 * cover, h - 2 * cover, "LINKS")
        for f, base in (("top", y + h - cover - 0.02), ("bottom", y + cover + 0.02)):
            bars = [
                (k["diameter_mm"], k["number"])
                for k in g["marks"]
                if k["face"] == f and (k["mark"][1] == "1" or k["mark"][1] == {"L": "2", "M": "3", "R": "4"}[t])
            ]
            n = sum(v for _, v in bars)
            d = bars[0][0] / 1000
            per = max(2, int((b - 2 * cover - 0.02 + 0.025) / (d + 0.025)))
            for j in range(n):
                row, c = divmod(j, per)
                cnt = min(per, n - row * per)
                xx = q + cover + 0.018 + (b - 2 * cover - 0.036) * (c / max(cnt - 1, 1) if cnt > 1 else 0.5)
                s.dot(xx, base + (-1 if f == "top" else 1) * row * (d + 0.025), d / 2)
            s.text(q + b / 2, y + h + 0.09 if f == "top" else y - 0.18, f"{n}-{bars[0][0]}", 0.08, mid=True)
        s.text(q + b / 2, y - 0.36, {"L": "LEFT", "M": "MIDDLE", "R": "RIGHT"}[t], 0.08, mid=True)
    return h + 2.3


def _draw_column(s: _Sheet, g: dict, x: float, y: float, cover: float) -> float:
    b, h = g["size_m"]
    v, t = g["marks"][0], g["marks"][1]
    s.text(
        x,
        y + max(h, b) + 0.55,
        f"COLUMN {g['id']}  {b * 1000:.0f} x {h * 1000:.0f}   No. off {len(g['members'])}",
        0.14,
        "TITLE",
    )
    s.text(
        x,
        y + max(h, b) + 0.34,
        "Members: " + ", ".join(g["members"][:8]) + (" ..." if len(g["members"]) > 8 else ""),
        0.08,
    )
    s.rect(x, y, b, h)
    s.rect(x + cover, y + cover, b - 2 * cover, h - 2 * cover, "LINKS")
    B = bar_layout(b, h, cover, v["number"], v["diameter_mm"])
    for p in B:
        s.dot(x + b / 2 + p[0], y + h / 2 + p[1], v["diameter_mm"] / 2000)
    s.dim(x, y - 0.2, x + b, y - 0.2, f"{b * 1000:.0f}")
    s.dim(x + b + 0.15, y, x + b + 0.15, y + h, f"{h * 1000:.0f}")
    tx = x + b + 0.8
    s.text(tx, y + h - 0.10, f"Main bars  {v['number']}-{v['diameter_mm']}", 0.09)
    s.text(tx, y + h - 0.26, f"Ties  {t['diameter_mm']} @ {t['spacing_m'] * 1000:.0f}", 0.09)
    s.text(
        tx,
        y + h - 0.42,
        f"Height {g['length_m'] * 1000:.0f}, lap {(v['to_m'] - g['length_m']) * 1000:.0f}",
        0.09,
    )
    return max(b, h) + 1.3


COL = {
    "CONCRETE": (7, "#20384f"),
    "REBAR": (1, "#b03a2e"),
    "LINKS": (3, "#2e7d5b"),
    "TEXT": (7, "#20384f"),
    "DIM": (8, "#7d8f9b"),
    "TITLE": (5, "#20384f"),
}


def _dxf(s: _Sheet) -> str:
    """Plain R12 DXF in millimetres; opens in AutoCAD, BricsCAD, LibreCAD and Revit."""
    o = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$ACADVER",
        "1",
        "AC1009",
        "9",
        "$INSUNITS",
        "70",
        "4",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "TABLES",
        "0",
        "TABLE",
        "2",
        "LTYPE",
        "70",
        "1",
        "0",
        "LTYPE",
        "2",
        "CONTINUOUS",
        "70",
        "0",
        "3",
        "Solid line",
        "72",
        "65",
        "73",
        "0",
        "40",
        "0.0",
        "0",
        "ENDTAB",
        "0",
        "TABLE",
        "2",
        "LAYER",
        "70",
        str(len(COL)),
    ]
    for k, (c, _) in COL.items():
        o += ["0", "LAYER", "2", k, "70", "0", "62", str(c), "6", "CONTINUOUS"]
    o += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    f = lambda v: f"{v * 1000:.3f}"
    for kind, p, lay in s.items:
        if kind == "L":
            o += ["0", "LINE", "8", lay, "10", f(p[0]), "20", f(p[1]), "11", f(p[2]), "21", f(p[3])]
        elif kind == "C":
            o += ["0", "CIRCLE", "8", lay, "10", f(p[0]), "20", f(p[1]), "40", f(p[2])]
        else:
            x, y, h, t, mid = p
            t = t.encode("ascii", "replace").decode()
            o += ["0", "TEXT", "8", lay, "10", f(x), "20", f(y), "40", f(h), "1", t]
            if mid:
                o += ["72", "1", "11", f(x), "21", f(y)]
    return "\n".join([*o, "0", "ENDSEC", "0", "EOF"]) + "\n"


def _pdf(sheets: list, sched: dict, title: str) -> tuple:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A3, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    W, H = landscape(A3)
    c = canvas.Canvas(buf, pagesize=(W, H))
    page = 0

    def frame(name: str) -> None:
        nonlocal page
        page += 1
        c.setStrokeColor(HexColor("#20384f"))
        c.setFillColor(HexColor("#20384f"))
        c.setLineWidth(0.8)
        c.rect(10 * mm, 10 * mm, W - 20 * mm, H - 20 * mm)
        c.line(10 * mm, 22 * mm, W - 10 * mm, 22 * mm)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(14 * mm, 14.5 * mm, title[:70])
        c.setFont("Helvetica", 10)
        c.drawCentredString(W / 2, 14.5 * mm, name + "  |  dimensions in mm  |  for review, not for construction")
        c.drawRightString(W - 14 * mm, 14.5 * mm, f"Sheet {page}")

    for s in sheets:
        xs = [v for k, p, _ in s.items for v in ((p[0], p[2]) if k == "L" else (p[0],))]
        ys = [v for k, p, _ in s.items for v in ((p[1], p[3]) if k == "L" else (p[1],))]
        x0, x1, y0, y1 = min(xs), max(xs) + 0.6, min(ys), max(ys) + 0.2
        k = min((W - 36 * mm) / (x1 - x0), (H - 48 * mm) / (y1 - y0), 72 / 0.0254 / 20)
        frame("Reinforcement details")
        ox, oy = 18 * mm - x0 * k, H - 18 * mm - y1 * k
        for kind, p, lay in s.items:
            col = HexColor(COL[lay][1])
            c.setStrokeColor(col)
            c.setFillColor(col)
            c.setLineWidth({"REBAR": 1.3, "LINKS": 0.5, "DIM": 0.35}.get(lay, 0.8))
            if kind == "L":
                c.line(ox + p[0] * k, oy + p[1] * k, ox + p[2] * k, oy + p[3] * k)
            elif kind == "C":
                c.circle(ox + p[0] * k, oy + p[1] * k, max(p[2] * k, 1.2), stroke=0, fill=1)
            else:
                c.setFont("Helvetica-Bold" if lay == "TITLE" else "Helvetica", max(6.5, p[2] * k))
                (c.drawCentredString if p[4] else c.drawString)(ox + p[0] * k, oy + p[1] * k, p[3])
        c.showPage()
    head = [
        "Element",
        "Mark",
        "Size",
        "Shape",
        "No. each",
        "Off",
        "Total",
        "Dimensions (mm)",
        "Cut length (mm)",
        "Mass (kg)",
    ]
    wid = [26, 20, 20, 20, 24, 18, 22, 130, 42, 34]
    rows = [
        [
            g["id"],
            k["mark"],
            str(k["diameter_mm"]),
            k["shape"],
            str(k["number"]),
            str(len(g["members"])),
            str(k["total_number"]),
            " + ".join(f"{v * 1000:.0f}" for v in k["dims_m"]),
            f"{k['cut_length_m'] * 1000:.0f}",
            f"{k['mass_kg']:.1f}",
        ]
        for g in sched["groups"]
        for k in g["marks"]
    ]
    rows += [
        ["", "", d, "", "", "", "", "Total for this bar size", "", f"{v:,.1f}"]
        for d, v in sched["mass_by_diameter_kg"].items()
    ]
    rows.append(["", "", "", "", "", "", "", "TOTAL", "", f"{sched['total_mass_kg']:,.1f}"])
    per = 34
    for a in range(0, len(rows), per):
        frame("Bar bending schedule")
        y = H - 22 * mm
        for r, row in enumerate([head, *rows[a : a + per]]):
            x = 16 * mm
            if r == 0:
                c.setFillColor(HexColor("#20384f"))
                c.rect(x - 2, y - 5, sum(wid) * mm, 16, stroke=0, fill=1)
                c.setFillColor(HexColor("#ffffff"))
                c.setFont("Helvetica-Bold", 9.5)
            else:
                if r % 2 == 0:
                    c.setFillColor(HexColor("#edf3f6"))
                    c.rect(x - 2, y - 5, sum(wid) * mm, 16, stroke=0, fill=1)
                c.setFillColor(HexColor("#20384f"))
                c.setFont("Helvetica-Bold" if row[7] == "TOTAL" else "Helvetica", 9.5)
            for v, w in zip(row, wid, strict=True):
                c.drawString(x, y, v)
                x += w * mm
            y -= 19
        c.showPage()
    c.save()
    return buf.getvalue(), page


def reinforcement_drawings(model: dict, max_groups: int = 60, beams_per_sheet: int = 3) -> dict:
    """Beam and column details with a bar bending schedule, as DXF text and an A3 PDF."""
    sched = bar_schedule(model)
    d = model.get("design") or {}
    cv, cc = d.get("cover_m", 0.03), d.get("cover_column_m", 0.04)
    integer(max_groups, "maximum groups", 1, 1000)
    integer(beams_per_sheet, "beams per sheet", 1, 6)
    use = sched["groups"][:max_groups]
    if not use:
        raise ModelError("Nothing to draw")
    full, sheets, y = _Sheet(), [], 0.0
    bm, cl = [g for g in use if g["kind"] == "beam"], [g for g in use if g["kind"] == "column"]
    for g in bm:
        y -= _draw_beam(_Sheet(), g, 0, 0, cv)
        _draw_beam(full, g, 0, y, cv)
    for i in range(0, len(bm), beams_per_sheet):
        s, yy = _Sheet(), 0.0
        for g in bm[i : i + beams_per_sheet]:
            yy -= _draw_beam(_Sheet(), g, 0, 0, cv)
            _draw_beam(s, g, 0, yy, cv)
        sheets.append(s)
    for i, g in enumerate(cl):
        if i % 4 == 0:
            y -= 3.0
        _draw_column(full, g, (i % 4) * 4.0, y, cc)
    for i in range(0, len(cl), 12):
        s = _Sheet()
        for j, g in enumerate(cl[i : i + 12]):
            _draw_column(s, g, (j % 4) * 4.0, -(j // 4) * 2.6, cc)
        sheets.append(s)
    pdf, pages = _pdf(sheets, sched, str(model.get("name", "Model")))
    return plain(
        {
            "dxf_text": _dxf(full),
            "pdf_base64": base64.b64encode(pdf).decode(),
            "pages": pages,
            "groups_drawn": len(use),
            "groups_total": len(sched["groups"]),
            "schedule": sched,
            "units": "DXF units are millimetres",
            "notice": "For review. An engineer must check curtailment, laps, joints and clashes before the drawings are issued",
        }
    )
