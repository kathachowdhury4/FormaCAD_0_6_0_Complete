"""Two-layer partial-interaction Euler–Bernoulli beam finite element."""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from kernels.structures.schema import require, num, integer, items
from kernels.structures.engine import plain


def composite_slip_beam(
    length: "float | int",
    layers: "_sl_typing.Any",
    connector_stiffness: "float | int",
    uniform_load: "float | int" = 0.0,
    point_loads: "_sl_typing.Any" = None,
    elements: "int" = 40,
    boundary: "str" = "simply_supported",
) -> "_sl_typing.Any":
    L = num(length, "length", 1e-4, 1e4)
    require(isinstance(layers, list) and len(layers) == 2, "Exactly two layers")
    E = []
    A = []
    I = []
    z = []
    for r in layers:
        E.append(num(r["E"], "E", 1e3, 1e13))
        A.append(num(r["A"], "A", 1e-12, 1e4))
        I.append(num(r["I"], "I", 1e-15, 1e6))
        z.append(num(r["z"], "centroid z", -100, 100))
    dz = z[1] - z[0]
    require(abs(dz) > 1e-8, "Distinct centroids")
    ks = num(connector_stiffness, "distributed connector N/m2", 0, 1e16)
    q = num(uniform_load, "line load")
    ne = integer(elements, "elements", 2, 180)
    require(boundary in ("simply_supported", "cantilever", "fixed_fixed"), "Unknown boundary")
    le = L / ne
    n = 4 * (ne + 1)
    K = np.zeros((n, n))
    F = np.zeros(n)
    gx, gw = np.polynomial.legendre.leggauss(4)

    # Node coordinates: u1,u2,w,theta. The slip at a common interface is
    # u2-u1+(z2-z1)*theta. Rotation is derivative of transverse displacement.
    def shape(t: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        h = np.array(
            [
                1 - 3 * t * t + 2 * t**3,
                le * (t - 2 * t * t + t**3),
                3 * t * t - 2 * t**3,
                le * (-t * t + t**3),
            ]
        )
        dh = np.array([(-6 * t + 6 * t * t) / le, 1 - 4 * t + 3 * t * t, (6 * t - 6 * t * t) / le, -2 * t + 3 * t * t])
        d2 = np.array([(-6 + 12 * t) / le**2, (-4 + 6 * t) / le, (6 - 12 * t) / le**2, (-2 + 6 * t) / le])
        B = np.zeros(8)
        B[[0, 1, 4, 5]] = [-(1 - t), 1 - t, -t, t]
        B[[2, 3, 6, 7]] = dz * dh
        c = np.zeros(8)
        c[[2, 3, 6, 7]] = d2
        N = np.zeros(8)
        N[[2, 3, 6, 7]] = h
        return B, c, N

    K0 = np.zeros((8, 8))
    f0 = np.zeros(8)
    for j in range(2):
        a = np.zeros(8)
        a[[j, j + 4]] = [-1 / le, 1 / le]
        K0 += E[j] * A[j] * le * np.outer(a, a)
    for x, w in zip(gx, gw, strict=False):
        B, c, N = shape((1 + x) / 2)
        dv = w * le / 2
        K0 += (sum(E[j] * I[j] for j in range(2)) * np.outer(c, c) + ks * np.outer(B, B)) * dv
        f0 += q * N * dv
    for i in range(ne):
        ix = np.arange(4 * i, 4 * i + 8)
        K[np.ix_(ix, ix)] += K0
        F[ix] += f0
    for r in items(point_loads or [], "point loads", 1000):
        x = num(r["x"], "point x", 0, L)
        force = num(r["force"], "point force")
        e = min(ne - 1, int(x / le))
        N = shape((x - e * le) / le)[2]
        F[4 * e : 4 * e + 8] += force * N
    # Both layers allowed axial sliding. Only one common axial datum is
    # required for positive connector stiffness; zero connector needs both.
    fixed = [0, 2]
    if ks == 0 or boundary in ("cantilever", "fixed_fixed"):
        fixed.append(1)
    if boundary == "cantilever":
        fixed.append(3)
    else:
        fixed.append(n - 2)
    if boundary == "fixed_fixed":
        fixed += [3, n - 1, n - 4, n - 3]
    free = np.setdiff1d(np.arange(n), fixed)
    u = np.zeros(n)
    D = 1 / np.sqrt(K.diagonal()[free])
    S = D[:, None] * K[np.ix_(free, free)] * D
    u[free] = D * linalg.solve(S, D * F[free], assume_a="pos")
    re = K @ u - F
    x = []
    slip = []
    shear = []
    axial = []
    curv = []
    for i in range(ne):
        b = u[4 * i : 4 * i + 8]
        for t in (0, 0.5, 1):
            B, c, _ = shape(t)
            x.append((i + t) * le)
            s = B @ b
            slip.append(s)
            shear.append(ks * s)
            curv.append(c @ b)
            axial.append([E[j] * A[j] * (b[j + 4] - b[j]) / le for j in range(2)])
    EA = np.array(E) * A
    EI0 = np.dot(E, I)
    EIfull = EI0 + EA[0] * EA[1] / sum(EA) * dz**2
    return plain(
        {
            "x_m": x,
            "interface_slip_m": slip,
            "connector_shear_flow_N_m": shear,
            "layer_axial_force_N": axial,
            "curvature_per_m": curv,
            "nodal_x_m": np.linspace(0, L, ne + 1),
            "nodal_dofs": u.reshape(-1, 4),
            "reactions": re.reshape(-1, 4),
            "zero_interaction_EI": EI0,
            "full_interaction_EI": EIfull,
            "relative_equilibrium": np.linalg.norm(re[free]) / max(1, np.linalg.norm(F[free])),
            "scope": "Two layers with shared transverse displacement, independent axial strain, linear continuous shear connectors. No separation, local buckling, nonlinear connector failure or code compliance.",
        }
    )
