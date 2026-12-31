"""Original connection mechanics with explicit geometry and supplied properties."""

import typing as _sl_typing

import numpy as np
from scipy.optimize import minimize
from kernels.structures.schema import require, num, integer, vector, items
from kernels.structures.engine import plain


def panel_zone(
    column_web_thickness: "float | int",
    panel_width: "float | int",
    panel_height: "float | int",
    shear_modulus: "float | int",
    yield_shear_stress: "float | int",
    moment: "float | int" = 0.0,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    t = num(column_web_thickness, "web thickness", 1e-6, 10)
    b = num(panel_width, "panel width", 1e-5, 100)
    h = num(panel_height, "panel height", 1e-5, 100)
    G = num(shear_modulus, "G", 1e3, 1e13)
    fy = num(yield_shear_stress, "shear yield", 1, 1e12)
    M = num(moment, "panel moment")
    vol = t * b * h
    K = G * vol
    My = fy * vol
    return {
        "panel_rotational_stiffness_Nm_rad": K,
        "elastic_yield_moment_Nm": My,
        "shear_distortion_rad": M / K,
        "shear_stress_pa": M / vol,
        "elastic_screen_ratio": abs(M) / My,
        "scope": "Uniform web shear panel approximation; no flanges, doubler plate, local buckling or code panel-zone strength.",
    }


def connection_backbone(
    rotations: "_sl_typing.Any",
    moments: "_sl_typing.Any",
    rotation_history: "_sl_typing.Any",
    unloading_stiffness: "float | int",
    source: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(source, str) and 1 <= len(source) <= 300, "Experimental curve provenance required")
    require(isinstance(rotations, list) and 3 <= len(rotations) <= 2000, "Curve point count")
    x = np.array(vector(rotations, len(rotations), "rotation", 0, 1))
    y = np.array(vector(moments, len(x), "moment", 0, 1e15))
    require(
        x[0] == 0 and y[0] == 0 and np.all(np.diff(x) > 0) and np.all(np.diff(y) >= 0),
        "Monotone positive backbone required",
    )
    k = num(unloading_stiffness, "unloading stiffness", 1e-4, 1e18)
    require(k >= max(np.diff(y) / np.diff(x)), "Unloading stiffness must exceed backbone slopes")
    require(isinstance(rotation_history, list) and 1 <= len(rotation_history) <= 10000, "History required")
    last = 0.0
    M = 0.0
    plastic = 0.0
    out = []
    for r in vector(rotation_history, len(rotation_history), "rotation", float(-x[-1]), float(x[-1])):
        cap = float(np.interp(abs(r), x, y))
        trial = M + k * (r - last)
        M = float(np.clip(trial, -cap, cap))
        plastic = r - M / k
        out.append(
            {
                "rotation_rad": r,
                "moment_Nm": M,
                "secant_Nm_rad": None if abs(r) < 1e-15 else M / r,
                "plastic_offset_rad": plastic,
                "backbone_limit_Nm": cap,
            }
        )
        last = r
    return {
        "history": out,
        "source": source,
        "scope": "User-supplied monotonic symmetric envelope and clipped elastic unloading. Simplified phenomenological hysteresis, not a calibrated degradation law or connection code check.",
    }


def base_plate_contact(
    width: "float | int",
    length: "float | int",
    compression: "float | int",
    moment_x: "float | int",
    moment_y: "float | int",
    subgrade: "float | int",
    anchors: "_sl_typing.Any",
    quadrature: "int" = 32,
) -> "_sl_typing.Any":
    b = num(width, "width", 1e-4, 100)
    l = num(length, "length", 1e-4, 100)
    N = num(compression, "axial compression")
    mx = num(moment_x, "Mx")
    my = num(moment_y, "My")
    k = num(subgrade, "bearing modulus", 1e-4, 1e16)
    n = integer(quadrature, "quadrature", 8, 120)
    P = np.array([[x, y] for x in (np.arange(n) + 0.5) / n * b - b / 2 for y in (np.arange(n) + 0.5) / n * l - l / 2])
    A = np.column_stack([np.ones(len(P)), P[:, 1] / l, P[:, 0] / b])
    area = b * l / n**2
    anchor = items(anchors, "anchors", 100, 1)
    B = []
    Ks = []
    for a in anchor:
        x, y = vector(a["xy"], 2, "anchor xy")
        require(abs(x) <= b / 2 and abs(y) <= l / 2, "Anchor outside plate")
        B.append([1, y / l, x / b])
        Ks.append(num(a["stiffness"], "anchor axial stiffness", 1e-4, 1e16))
    B = np.array(B)
    Ks = np.array(Ks)
    F = np.array([N, mx / l, my / b])
    scale = max(1.0, np.linalg.norm(F))
    s = scale / (k * b * l)

    def calc(q: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        u = A @ q
        v = B @ q
        pc = k * s * np.maximum(u, 0)
        anchor = Ks * s * np.minimum(v, 0)
        R = A.T @ pc * area + B.T @ anchor
        energy = 0.5 * (pc @ np.maximum(u, 0) * area + anchor @ np.minimum(v, 0)) - q @ F
        return energy / scale, (R - F) / scale, pc, anchor, R

    q = minimize(lambda q: calc(q)[:2], np.zeros(3), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 300}).x
    _, res, pc, anchor, R = calc(q)
    require(np.linalg.norm(res) < 1e-6, "Base plate contact equilibrium did not converge (possibly mechanism)")
    return plain(
        {
            "settlement_m": s * q[0],
            "rotations_rad": [s * q[1] / l, s * q[2] / b],
            "max_bearing_pressure_pa": pc.max(),
            "contact_area_m2": area * np.count_nonzero(pc),
            "cell_pressure_pa": pc.reshape(n, n),
            "anchor_tension_N": -anchor,
            "resultant": [R[0], R[1] * l, R[2] * b],
            "relative_equilibrium": np.linalg.norm(res),
            "scope": "Rigid base plate compression-only concrete contact and tension-only elastic anchors, no plate flexibility, concrete breakout, prying or code approval.",
        }
    )
