"""Printable research analysis report with source identity and limitations."""

import typing as _sl_typing

import io
import html
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4


def make_pdf(result: "_sl_typing.Any", case: "_sl_typing.Any") -> "_sl_typing.Any":
    if case not in result["results"]:
        raise ValueError("Unknown case")
    r = result["results"][case]
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    story = []
    ss["Normal"].fontSize = 9
    ss["Normal"].leading = 13

    def p(s: "_sl_typing.Any", style: "str" = "Normal") -> "None":
        story.append(Paragraph(html.escape(str(s)), ss[style]))

    def tab(rows: "_sl_typing.Any", widths: "_sl_typing.Any") -> "None":
        # Wrap identifiers and long result strings rather than clipping.
        cs = ss["Normal"].clone("Cell")
        cs.fontSize = 8
        cs.leading = 10
        hs = cs.clone("HeaderCell")
        hs.textColor = colors.white
        hs.fontName = "Helvetica-Bold"
        r2 = [[Paragraph(html.escape(str(x)), hs if i == 0 else cs) for x in row] for i, row in enumerate(rows)]
        t = Table(r2, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#20384f")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f6")]),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 8))

    def n(v: "_sl_typing.Any") -> "_sl_typing.Any":
        return f"{v:.5g}"

    p("Forma | Research analysis report", "Title")
    p(result["model_name"], "Heading2")
    p(f"Case / combination: {case} | Formulation: {result['theory']} | Version: {result['version']}")
    p("Units: metres, newtons, pascals, radians. Tables show mm, kN or kNm as explicitly indicated.")
    p("Model SHA-256: " + result["model_sha256"])
    p("Kernel: " + result["source_kernel"])
    p(result["scope"])
    s = r["summary"]
    p("Analysis summary", "Heading2")
    tab(
        [
            ["Measure", "Result"],
            ["Peak translation (mm)", n(1000 * s["max_translation_m"])],
            ["Peak member / position (m)", s["max_member"] + " / " + n(s["max_location_m"])],
            [
                "Maximum normal stress bound (MPa)",
                (n(s["max_normal_stress_pa"] / 1e6) if s["max_normal_stress_pa"] is not None else "Unavailable"),
            ],
            ["Relative free-DOF residual", n(r["solver"]["relative_residual"])],
            [
                "Relative force / moment imbalance",
                n(s["relative_force_error"]) + " / " + n(s["relative_moment_error"]),
            ],
            ["Solver candidate", r["solver"]["retained"]],
            ["Member mass (kg)", n(result["member_mass_kg"])],
        ],
        [220, 280],
    )
    p("Nodal displacement and rotations", "Heading2")
    tab(
        [["Node", "Ux mm", "Uy mm", "Uz mm", "Rx rad", "Ry rad", "Rz rad"]]
        + [[a["node"]] + [n(v * 1000 if j < 3 else v) for j, v in enumerate(a["values"])] for a in r["displacements"]],
        [80] + [70] * 6,
    )
    p("Support reactions (global)", "Heading2")
    tab(
        [["Node", "Fx kN", "Fy kN", "Fz kN", "Mx kNm", "My kNm", "Mz kNm"]]
        + [[a["node"]] + [n(v / 1000) for v in a["values"]] for a in r["reactions"]],
        [80] + [70] * 6,
    )
    p("Member end actions (local; element nodal action convention)", "Heading2")
    rows = [["Member / end", "Fx kN", "Fy kN", "Fz kN", "Mx kNm", "My kNm", "Mz kNm"]]
    for a in r["members"]:
        for i, label in [(0, "i"), (6, "j")]:
            rows.append([a["id"] + " / " + label] + [n(v / 1000) for v in a["local_end_actions"][i : i + 6]])
    tab(rows, [80] + [70] * 6)
    if "modal" in result:
        p("Free-vibration frequencies", "Heading2")
        tab(
            [["Mode", "Frequency Hz", "Period s", "Eigen residual"]]
            + [
                [str(a["mode"]), n(a["frequency_hz"]), n(a["period_s"]), n(a["relative_residual"])]
                for a in result["modal"]["modes"]
            ],
            [80, 140, 140, 140],
        )
    if "buckling" in result:
        p("Elastic bifurcation factors", "Heading2")
        p(result["buckling"]["scope"])
        tab(
            [["Factor", "Eigen residual"]]
            + [[n(a["factor"]), n(a["relative_residual"])] for a in result["buckling"]["factors"]],
            [250, 250],
        )
    p("Limitations", "Heading2")
    p(
        "Linear elastic prismatic members, small displacement, idealized supports. Normal-stress bound is not a design-code check. No construction approval, nonlinear collapse, connection qualification, fatigue, field load verification or independently qualified structural engineering design."
    )

    def page(c: "_sl_typing.Any", d: "_sl_typing.Any") -> "None":
        c.setFont("Helvetica", 8)
        c.drawString(42, 24, "Forma | research only")
        c.drawRightString(553, 24, str(d.page))

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=38).build(
        story, onFirstPage=page, onLaterPages=page
    )
    return buf.getvalue()
