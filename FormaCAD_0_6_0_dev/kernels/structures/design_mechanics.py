"""Research design mechanics: explicit input factors, no built-in edition-specific
design rules. Never represent the output as design-code compliance."""

import typing as _sl_typing

import numpy as np
from kernels.structures.schema import require, num, vector, items
from kernels.structures.engine import plain


def steel_resistance(
    section: "_sl_typing.Any",
    material: "_sl_typing.Any",
    actions: "_sl_typing.Any",
    factors: "_sl_typing.Any",
    source: "_sl_typing.Any",
) -> "_sl_typing.Any":
    """Calculate basic gross/net section, elastic flexure, Euler and shear comparisons."""
    require(
        isinstance(source, dict)
        and all(isinstance(source.get(k), str) and source[k].strip() for k in ("edition", "clause", "review_status")),
        "Source metadata required",
    )
    A = num(section["A"], "gross area", 1e-12, 1e5)
    An = num(section["An"], "net area", 1e-12, A)
    Iy = num(section["Iy"], "Iy", 1e-15, 1e8)
    Iz = num(section["Iz"], "Iz", 1e-15, 1e8)
    Sy = num(section["Sy"], "elastic modulus y", 1e-15, 1e8)
    Sz = num(section["Sz"], "elastic modulus z", 1e-15, 1e8)
    Av = num(section["Av"], "specified shear area", 1e-12, A)
    E = num(material["E"], "E", 1e3, 1e13)
    fy = num(material["fy"], "fy", 1, 1e12)
    fu = num(material["fu"], "fu", fy, 1e12)
    L = num(actions["effective_length"], "effective length", 1e-6, 1e6)
    N = num(actions["N"], "N")
    My = num(actions["My"], "My")
    Mz = num(actions["Mz"], "Mz")
    V = num(actions["V"], "V")
    rr = {k: num(factors[k], k, 1e-6, 10) for k in ("yield", "rupture", "shear", "flexure", "compression")}
    # User chooses compression reduction independent of Euler; Euler limit included as physical ceiling.
    Pcr = np.pi**2 * E * min(Iy, Iz) / L**2
    capacity = {
        "gross_yield_N": rr["yield"] * fy * A,
        "net_rupture_N": rr["rupture"] * fu * An,
        "compression_screen_N": min(rr["compression"] * fy * A, Pcr),
        "flexure_y_Nm": rr["flexure"] * fy * Sy,
        "flexure_z_Nm": rr["flexure"] * fy * Sz,
        "shear_screen_N": rr["shear"] * fy * Av / np.sqrt(3),
    }
    axial = abs(N) / (
        min(capacity["gross_yield_N"], capacity["net_rupture_N"]) if N >= 0 else capacity["compression_screen_N"]
    )
    terms = {
        "axial": axial,
        "bending_y": abs(My) / capacity["flexure_y_Nm"],
        "bending_z": abs(Mz) / capacity["flexure_z_Nm"],
        "shear": abs(V) / capacity["shear_screen_N"],
    }
    return plain(
        {
            "resistance_screen": capacity,
            "euler_bifurcation_N": Pcr,
            "ratios": terms,
            "linear_interaction_screen": terms["axial"] + terms["bending_y"] + terms["bending_z"],
            "source_user_supplied": source,
            "scope": "Basic mechanics and explicitly supplied factors only. No lateral torsional buckling, local buckling, code interaction rule, fatigue, connection or code compliance claim.",
        }
    )


def bolt_group(
    points: "_sl_typing.Any",
    force: "_sl_typing.Any",
    moment: "_sl_typing.Any",
    stiffness: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    """Rigid plate, in-plane shear with polar distribution plus elastic bolt axial distribution."""
    P = np.array([vector(x, 2, "bolt xy") for x in items(points, "bolts", 200, 3)])
    F = np.array(vector(force, 3, "force"))
    M = np.array(vector(moment, 3, "moment about supplied origin"))
    w = np.ones(len(P)) if stiffness is None else np.array(vector(stiffness, len(P), "relative stiffness", 1e-12, 1e12))
    center = w @ P / w.sum()
    x = P - center
    M = M - np.cross(np.r_[center, 0], F)
    I = np.sum(w * np.sum(x * x, axis=1))
    require(I > 1e-15, "Coincident bolt group")
    A = np.column_stack([np.ones(len(P)), x[:, 1], -x[:, 0]])
    require(np.linalg.matrix_rank(A) == 3, "Axial group must have noncollinear bolts")
    fxy = w[:, None] * F[:2] / w.sum() + w[:, None] * M[2] / I * np.column_stack([-x[:, 1], x[:, 0]])
    z = w * (A @ np.linalg.solve(A.T @ (w[:, None] * A), np.r_[F[2], M[:2]]))
    R = np.column_stack([fxy, z])
    moment_calc = np.cross(np.column_stack([P, np.zeros(len(P))]), R).sum(0)
    return plain(
        {
            "centroid": center,
            "bolts": [
                {"xy": p, "force_N": f, "shear_N": np.linalg.norm(f[:2]), "tension_positive_N": max(0, f[2])}
                for p, f in zip(P, R, strict=False)
            ],
            "force_residual": R.sum(0) - F,
            "moment_residual": moment_calc - (M + np.cross(np.r_[center, 0], F)),
            "scope": "Elastic bolt group force distribution; compression allowed mathematically, no contact/separation, prying, fracture or code capacity check",
        }
    )


def footing_pressure(
    width: "float | int",
    length: "float | int",
    vertical_force: "float | int",
    moment_x: "float | int",
    moment_y: "float | int",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    b = num(width, "width", 1e-5, 1e4)
    l = num(length, "length", 1e-5, 1e4)
    N = num(vertical_force, "compression force", 1e-6, 1e15)
    mx = num(moment_x, "moment x")
    my = num(moment_y, "moment y")
    Iy = l * b**3 / 12
    Ix = b * l**3 / 12
    P = []
    for x in (-b / 2, b / 2):
        for y in (-l / 2, l / 2):
            P.append({"xy_m": [x, y], "pressure_pa": N / (b * l) + mx * y / Ix + my * x / Iy})
    return {
        "corners": P,
        "minimum_pa": min(x["pressure_pa"] for x in P),
        "maximum_pa": max(x["pressure_pa"] for x in P),
        "full_contact_assumption_valid": all(x["pressure_pa"] >= 0 for x in P),
        "scope": "Rigid rectangular full-contact linear pressure. If tension arises the contact model is invalid; no partial-contact, soil bearing or design-code verification.",
    }
