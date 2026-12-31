"""Printable design calculation report for a whole model."""

from __future__ import annotations

import base64
import html
import io
from collections import Counter

import numpy as np
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from kernels.structures.pro_concrete import concrete_design
from kernels.structures.pro_solver import ProModel
from kernels.structures.pro_steel import steel_design
from kernels.structures.schema import require

INK, SOFT = colors.HexColor("#20384f"), colors.HexColor("#edf3f6")


def _colour(u: float | None) -> object:
    if u is None:
        return colors.HexColor("#7d8f9b")
    return colors.HexColor("#b94538" if u > 1 else "#d08a1d" if u > 0.8 else "#27806b")


def _picture(m: ProModel, util: dict) -> Drawing:
    """Isometric line drawing coloured by utilisation."""
    W, H = 170 * mm, 88 * mm
    X = m.X if m.up == 2 else np.stack([m.X[:, 0], -m.X[:, 2], m.X[:, 1]], 1)
    a, b = np.radians(-38), np.radians(22)
    px = X[:, 0] * np.cos(a) - X[:, 1] * np.sin(a)
    q = X[:, 0] * np.sin(a) + X[:, 1] * np.cos(a)
    py = X[:, 2] * np.cos(b) + q * np.sin(b)
    s = min((W - 12) / max(np.ptp(px), 1e-9), (H - 26) / max(np.ptp(py), 1e-9))
    x, y = (px - px.min()) * s, (py - py.min()) * s + 18
    x += (W - np.ptp(x)) / 2
    d = Drawing(W, H)
    for e, (i, j) in enumerate(m.conn):
        d.add(
            Line(
                x[i],
                y[i],
                x[j],
                y[j],
                strokeColor=_colour(util.get(m.mids[e])),
                strokeWidth=1.3 if m.n < 400 else 0.5,
            )
        )
    k = 0.0
    for t, u in (("up to 0.80", 0.5), ("0.80 to 1.00", 0.9), ("above 1.00", 2.0), ("not designed", None)):
        d.add(Rect(k, 2, 8, 8, fillColor=_colour(u), strokeColor=None))
        d.add(String(k + 11, 3, t, fontName="Helvetica", fontSize=8, fillColor=INK))
        k += 85
    return d


def design_report(model: dict, kind: str = "steel", project: dict | None = None, max_rows: int = 400) -> dict:
    """Run the design and return an A4 PDF as base64 text."""
    require(kind in ("steel", "concrete"), "Report kind must be steel or concrete")
    P = project or {}
    require(
        isinstance(P, dict) and all(isinstance(v, str) and len(v) < 200 for v in P.values()),
        "Project data must be text",
    )
    m = ProModel(model)
    r = steel_design(model) if kind == "steel" else concrete_design(model)
    ss = getSampleStyleSheet()
    body = ss["Normal"].clone("B", fontSize=9.5, leading=13)
    cell = body.clone("C", fontSize=8, leading=10)
    head = cell.clone("H", textColor=colors.white, fontName="Helvetica-Bold")
    out: list = []

    def p(t: object, st: object = body) -> None:
        out.append(Paragraph(html.escape(str(t)), st))

    def tab(rows: list, w: list) -> None:
        t = Table(
            [[Paragraph(html.escape(str(v)), head if i == 0 else cell) for v in q] for i, q in enumerate(rows)],
            colWidths=[v * mm for v in w],
            repeatRows=1,
            hAlign="LEFT",
        )
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), INK),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        out.extend([t, Spacer(1, 8)])

    f = lambda v, n=3: "-" if v is None else f"{v:.{n}g}" if isinstance(v, float) else str(v)
    k = lambda v: f"{v / 1e3:,.1f}"
    p(f"{'Steel' if kind == 'steel' else 'Concrete'} design calculation", ss["Title"])
    p(m.name, ss["Heading2"])
    if P:
        tab([["Project data", ""], *[[a, b] for a, b in P.items()]], [50, 120])
    util = (
        {q["member"]: q["utilization"] for q in r["members"]}
        if kind == "steel"
        else {
            **{q["member"]: q["utilization"] for q in r["columns"]},
            **{q["member"]: 2.0 if q["status"] == "FAIL" else 0.5 for q in r["beams"]},
        }
    )
    n = len(util) + len(r.get("slabs", []))
    p(f"Design code: {r['code']}. {n} elements checked, {r['failures']} fail.")
    skipped = r.get("not_checked", [])
    if skipped:
        names = ", ".join(q["member"] for q in skipped[:30]) + (" and more" if len(skipped) > 30 else "")
        p(f"NOT CHECKED: {len(skipped)} members ({names}).")
    for q in r.get("warnings", []):
        p("Caution: " + q + ".")
    out += [Spacer(1, 4), _picture(m, util), Spacer(1, 6)]
    p("1. Model", ss["Heading2"])
    tab(
        [
            ["Item", "Quantity"],
            ["Nodes", m.n],
            ["Members", len(m.mids)],
            ["Plates", len(m.pids)],
            ["Rigid floor diaphragms", len(m.dia)],
            ["Primary load cases", len(m.cids)],
            ["Combinations", len(m.combos)],
        ],
        [80, 60],
    )
    cnt = Counter(m.msec)
    tab(
        [["Section", "Profile", "Members", "Area (cm2)", "I major (cm4)", "I minor (cm4)"]]
        + [
            [
                s,
                m.secs[s].get("name", "user values"),
                c,
                f(m.secs[s]["A"] * 1e4, 4),
                f(m.secs[s]["Iy"] * 1e8, 5),
                f(m.secs[s]["Iz"] * 1e8, 5),
            ]
            for s, c in cnt.items()
        ],
        [28, 38, 22, 26, 28, 28],
    )
    p("2. Loads", ss["Heading2"])
    T = m.F.reshape(m.n, 6, -1)[:, :3].sum(0) / 1e3
    tab(
        [["Case", "Description", "Sum X (kN)", "Sum Y (kN)", "Sum Z (kN)"]]
        + [[c, m.cases[c].get("label", ""), *(f"{v:,.1f}" for v in T[:, i])] for i, c in enumerate(m.cids)],
        [28, 60, 28, 28, 28],
    )
    if m.combos:
        tab(
            [["Combination", "Factors"]]
            + [[c, " + ".join(f"{v:g} {q}" for q, v in g.items())] for c, g in m.combos.items()],
            [35, 135],
        )
    if "modal" in r["summary"]:
        p("3. Vibration modes", ss["Heading2"])
        tab(
            [["Mode", "Period (s)", "Mass X", "Mass Y", "Mass Z"]]
            + [
                [q["mode"], f(q["period_s"], 4), *(f"{v:.1%}" for v in q["mass_fraction"])]
                for q in r["summary"]["modal"]
            ],
            [20, 35, 35, 35, 35],
        )
    p("Member results", ss["Heading2"])
    cut = 0
    if kind == "steel":
        rows = sorted(r["members"], key=lambda q: -q["utilization"])
        cut = max(0, len(rows) - max_rows)
        tab(
            [["Member", "Profile", "Ratio", "Governing check", "Combination", "Status"]]
            + [
                [
                    q["member"],
                    q["profile"],
                    f"{q['utilization']:.3f}",
                    q["clause"],
                    q["combination"],
                    q["status"],
                ]
                for q in rows[:max_rows]
            ],
            [24, 30, 16, 58, 28, 16],
        )
        p(f"Total steel mass {r['steel_mass_kg'] / 1000:,.2f} t.")
        seen: set = set()
        for q in rows:  # one worked summary per profile: its most heavily used member
            if q["profile"] in seen or len(seen) >= 8:
                continue
            seen.add(q["profile"])
            p(
                f"Critical {q['profile']}: member {q['member']}, combination {q['combination']}",
                ss["Heading3"],
            )
            c = q["capacity"]
            p(
                f"Section class {q['class']}; fy = {q['fy_Pa'] / 1e6:.0f} MPa; K major/minor = {q['k_factors'][0]:.2f}/{q['k_factors'][1]:.2f}; "
                f"slenderness = {q['slenderness'][0]:.0f}/{q['slenderness'][1]:.0f}."
            )
            tab(
                [
                    ["Design strength", "Value", "Design strength", "Value"],
                    ["Tension (kN)", k(c["Nt"]), "Major bending (kNm)", k(c["My"])],
                    ["Compression, major axis (kN)", k(c["Ncy"]), "Lateral buckling (kNm)", k(c["Mb"])],
                    ["Compression, minor axis (kN)", k(c["Ncz"]), "Minor bending (kNm)", k(c["Mz"])],
                    ["Shear along depth (kN)", k(c["Vz"]), "Shear along flanges (kN)", k(c["Vy"])],
                ],
                [52, 33, 52, 33],
            )
            tab([["Check", "Ratio"], *[[a, f"{b:.3f}"] for a, b in q["checks"].items()]], [120, 30])
            for t in q["notes"]:
                p("Note: " + t)
    else:
        bar = lambda b: f"{b['count']}-{b['diameter_mm']}" if b else "-"
        rows = [
            [
                b["member"],
                z["zone"],
                k(z["sagging_Nm"]),
                k(z["hogging_Nm"]),
                k(z["shear_N"]),
                bar(z.get("bottom")),
                bar(z.get("top")),
                (
                    f"{z['stirrups']['stirrup_mm']} @ {z['stirrups']['spacing_m'] * 1000:.0f}"
                    if "stirrups" in z
                    else z.get("reason", "-")
                ),
                z["status"],
            ]
            for b in r["beams"]
            for z in b["zones"]
        ]
        cut = max(0, len(rows) - max_rows)
        if rows:
            p("Beams: moments in kNm, shear in kN, bars as number-diameter, stirrups in mm")
            tab(
                [
                    ["Beam", "Zone", "Sag", "Hog", "Shear", "Bottom", "Top", "Stirrups", "Status"],
                    *rows[:max_rows],
                ],
                [24, 16, 18, 18, 18, 18, 18, 26, 16],
            )
        if r["columns"]:
            tab(
                [["Column", "Size (mm)", "Bars", "Ties", "Steel", "Ratio", "Status"]]
                + [
                    [
                        c["member"],
                        "x".join(f"{1000 * v:.0f}" for v in c["size_m"]),
                        bar(c.get("bars")),
                        (
                            f"{c['ties']['diameter_mm']:.0f} @ {c['ties']['spacing_m'] * 1000:.0f}"
                            if "ties" in c
                            else "-"
                        ),
                        f"{c['steel_ratio']:.2%}" if "steel_ratio" in c else "-",
                        f"{c['utilization']:.3f}",
                        c["status"],
                    ]
                    for c in r["columns"][:max_rows]
                ],
                [26, 28, 24, 28, 20, 20, 20],
            )
        if r["slabs"]:
            sp = lambda b: f"{b['diameter_mm']} @ {b['spacing_m'] * 1000:.0f}" if b.get("spacing_m") else "-"
            tab(
                [["Plate", "Thickness (mm)", "Bottom x", "Bottom y", "Top x", "Top y", "Status"]]
                + [
                    [
                        s["plate"],
                        f"{s['thickness_m'] * 1000:.0f}",
                        *(sp(s["bars"][q]) for q in ("bottom_x", "bottom_y", "top_x", "top_y")),
                        s["status"],
                    ]
                    for s in r["slabs"][:max_rows]
                ],
                [26, 26, 24, 24, 24, 24, 18],
            )
        p(
            f"Frame concrete {r['frame_concrete_m3']:,.1f} m3; estimated frame reinforcement {r['frame_steel_kg']:,.0f} kg."
        )
    if cut:
        p(f"{cut} further rows are not printed. The complete result is in the saved JSON file.")
    p("Limits of this calculation", ss["Heading2"])
    p(r["notice"])

    def foot(c: object, doc: object) -> None:
        c.setFont("Helvetica", 8)
        c.setFillColor(INK)
        c.drawString(20 * mm, 10 * mm, f"Forma | {m.name[:60]}")
        c.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"{kind} design calculation",
        author=P.get("Engineer", "Forma"),
    )
    doc.build(out, onFirstPage=foot, onLaterPages=foot)
    return {
        "pdf_base64": base64.b64encode(buf.getvalue()).decode(),
        "pages": doc.page,
        "failures": r["failures"],
        "elements": n,
        "rows_not_printed": cut,
    }
