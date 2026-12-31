"""Linear-triangle FEM for the Helmholtz equation lap(p) + k^2 p = -s with rigid (Neumann) walls and an optional
locally reacting impedance wall. Eigenmodes are checked against the rigid rectangular room f_mn = (c/2) sqrt((m/Lx)^2
+ (n/Ly)^2) (Kinsler et al., Fundamentals of Acoustics, 4th ed., sec. 12.5)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from kernels.engineering.flow_core.errors import InputDataError


class AcousticsError(InputDataError):
    """Invalid acoustics set-up."""


def rect_mesh(lx: float, ly: float, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    if lx <= 0 or ly <= 0 or nx < 2 or ny < 2:
        raise AcousticsError("positive sizes and nx, ny >= 2 required")
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    tris = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return nodes, tris


def assemble(nodes: np.ndarray, tris: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    p = nodes[tris]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    if np.any(area <= 0):
        raise AcousticsError("degenerate triangle")
    b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
    c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
    Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area[:, None, None])
    Me = area[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))[None]
    r = np.repeat(tris, 3, axis=1).ravel()
    cc = np.tile(tris, 3).ravel()
    n = len(nodes)
    return sp.csr_matrix((Ke.ravel(), (r, cc)), (n, n)), sp.csr_matrix((Me.ravel(), (r, cc)), (n, n))


def room_modes(lx: float, ly: float, c: float = 343.0, nx: int = 60, ny: int = 40, k: int = 8) -> dict:
    nodes, tris = rect_mesh(lx, ly, nx, ny)
    K, M = assemble(nodes, tris)
    v0 = np.ones(K.shape[0])  # fixed ARPACK start vector: repeatable eigenvalues
    lam = np.sort(spla.eigsh(K, k=k, M=M, sigma=-1.0, which="LM", v0=v0, return_eigenvectors=False))
    f_fem = c * np.sqrt(np.maximum(lam, 0)) / (2 * np.pi)
    exact = sorted(0.5 * c * np.hypot(m / lx, n / ly) for m in range(10) for n in range(10))[:k]
    rel = [abs(a - b) / b if b > 0 else abs(a) for a, b in zip(f_fem, exact, strict=True)]
    return {"f_fem": f_fem.tolist(), "f_exact": exact, "max_rel_error": float(max(rel[1:]))}


def forced_response(
    lx: float,
    ly: float,
    freq: float,
    src: tuple[float, float],
    c: float = 343.0,
    rho: float = 1.21,
    impedance_x0: complex | None = None,
    nx: int = 60,
    ny: int = 40,
) -> dict:
    """Pressure field from a unit point volume-velocity source; optional impedance Z on the wall x = 0."""
    nodes, tris = rect_mesh(lx, ly, nx, ny)
    K, M = assemble(nodes, tris)
    om = 2 * np.pi * freq
    A = (K - (om / c) ** 2 * M).astype(complex)
    if impedance_x0 is not None:
        wall = np.where(np.isclose(nodes[:, 0], 0))[0]
        wall = wall[np.argsort(nodes[wall, 1])]
        hseg = np.diff(nodes[wall, 1])
        B = sp.lil_matrix(A.shape, dtype=complex)
        for i, h in enumerate(hseg):
            a, b = wall[i], wall[i + 1]
            for (r, q), w in (((a, a), h / 3), ((b, b), h / 3), ((a, b), h / 6), ((b, a), h / 6)):
                B[r, q] += w
        A = A + 1j * om * rho / impedance_x0 * B.tocsr()
    f = np.zeros(len(nodes), complex)
    f[int(np.argmin(np.hypot(nodes[:, 0] - src[0], nodes[:, 1] - src[1])))] = 1j * om * rho
    p = spla.spsolve(A.tocsc(), f)
    return {"nodes": nodes, "p": p, "spl_db_max": float(20 * np.log10(np.abs(p).max() / 2e-5 + 1e-300))}
