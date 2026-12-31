"""Conjugate heat transfer across non-conformal (non-matching) interfaces (closes G146).

Two (or more) finite-volume blocks with independent meshes meet at an interface whose faces do not line up. The
interface is cut into the common refinement (union of both sides' face edges, a 1-D mortar); every mortar segment
couples the two sides through the series thermal resistance of their half-cells, using linearly reconstructed
interface-column temperatures at the segment midpoint (second order), so the heat leaving one
block equals, segment by segment, the heat entering the other (exact conservation). Blocks may be solid or a
convecting fluid (upwind advection-diffusion), with volumetric sources.

    Block(x0, x1, ny, nx, k, u=0, rho_cp=0, q=0)    rectangular block, own mesh
    solve_cht(blocks, left_T, right_T)              monolithic sparse solve; insulated top/bottom
Verification: (1) 1-D composite wall: exact temperatures and flux with non-matching meshes; (2) 2-D cosine mode
through a two-material wall vs the exact separable solution (convergence under refinement); (3) interface heat
balance to round-off.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Block:
    def __init__(self, x0, x1, nx, ny, k, H=1.0, u=0.0, rho_cp=0.0, q=0.0):
        self.x0, self.x1, self.nx, self.ny, self.k, self.H, self.u, self.rc, self.q = x0, x1, nx, ny, k, H, u, rho_cp, q
        self.dx = (x1 - x0) / nx
        self.dy = H / ny
        self.off = 0

    def idx(self, i, j):
        return self.off + j * self.nx + i

    def yc(self):
        return (np.arange(self.ny) + 0.5) * self.dy


def solve_cht(blocks, left_T, right_T):
    n = 0
    for b in blocks:
        b.off = n
        n += b.nx * b.ny
    A = sp.lil_matrix((n, n))
    rhs = np.zeros(n)
    for b in blocks:
        ax = b.k * b.dy / b.dx
        ay = b.k * b.dx / b.dy
        F = b.rc * b.u * b.dy
        for j in range(b.ny):
            for i in range(b.nx):
                r = b.idx(i, j)
                rhs[r] += b.q * b.dx * b.dy
                for di, a_ in ((-1, ax), (1, ax)):
                    ii = i + di
                    if 0 <= ii < b.nx:
                        A[r, r] += a_
                        A[r, b.idx(ii, j)] -= a_
                for dj in (-1, 1):
                    jj = j + dj
                    if 0 <= jj < b.ny:
                        A[r, r] += ay
                        A[r, b.idx(i, jj)] -= ay
                if F > 0:  # first-order upwind advection (u > 0)
                    A[r, r] += F
                    if i > 0:
                        A[r, b.idx(i - 1, j)] -= F
    for side, b, T in (("left", blocks[0], left_T), ("right", blocks[-1], right_T)):
        i = 0 if side == "left" else b.nx - 1
        a_ = b.k * b.dy / (b.dx / 2)
        for j, y in enumerate(b.yc()):
            r = b.idx(i, j)
            Tb = T(y) if callable(T) else T
            A[r, r] += a_
            rhs[r] += a_ * Tb
            if side == "left" and b.rc * b.u > 0:
                A[r, r] += b.rc * b.u * b.dy
                rhs[r] += b.rc * b.u * b.dy * Tb
    segs = []
    for bl, br in zip(blocks[:-1], blocks[1:]):
        edges = np.unique(np.r_[np.linspace(0, bl.H, bl.ny + 1), np.linspace(0, br.H, br.ny + 1)])
        for y0, y1 in zip(edges[:-1], edges[1:]):
            if y1 - y0 < 1e-14:
                continue
            ym = 0.5 * (y0 + y1)
            jl = min(int(ym / bl.dy), bl.ny - 1)
            jr = min(int(ym / br.dy), br.ny - 1)
            G = (y1 - y0) / (bl.dx / (2 * bl.k) + br.dx / (2 * br.k))
            a, c = bl.idx(bl.nx - 1, jl), br.idx(0, jr)
            wl = [(bl.idx(bl.nx - 1, j), w) for j, w in _lin(bl, ym)]
            wr = [(br.idx(0, j), w) for j, w in _lin(br, ym)]
            for row, sgn in ((a, 1.0), (c, -1.0)):  # flux G (T_l(ym) - T_r(ym)) leaves a, enters c
                for col, w in wl:
                    A[row, col] += sgn * G * w
                for col, w in wr:
                    A[row, col] -= sgn * G * w
            segs.append((wl, wr, G))
    T = spla.spsolve(A.tocsr(), rhs)
    return T, segs


def _lin(b, y):
    """Linear interpolation weights of the interface-column cell values at height y (second-order mortar)."""
    yc = b.yc()
    j = int(np.clip(np.searchsorted(yc, y) - 1, 0, b.ny - 2))
    t = (y - yc[j]) / (yc[j + 1] - yc[j])
    return [(j, 1 - t), (j + 1, t)]


def seg_flux(T, seg):
    wl, wr, G = seg
    return G * (sum(w * T[c] for c, w in wl) - sum(w * T[c] for c, w in wr))


def field(b, T):
    return T[b.off : b.off + b.nx * b.ny].reshape(b.ny, b.nx)


def exact_cos_mode(kA, kB, a, bth, H, dT):
    """T = dT cos(pi y / H) at x = 0, T = 0 at x = a + b; exact layered solution coefficients."""
    m = math.pi / H
    # layer A: C1 cosh(m x) + D1 sinh(m x); layer B: C2 cosh(m (x - a)) + D2 sinh(m (x - a))
    M = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, math.cosh(m * bth), math.sinh(m * bth)],
            [math.cosh(m * a), math.sinh(m * a), -1, 0],
            [kA * math.sinh(m * a), kA * math.cosh(m * a), 0, -kB],
        ]
    )
    C1, D1, C2, D2 = np.linalg.solve(M, [dT, 0, 0, 0])

    def T(x, y):
        x = np.asarray(x)
        return np.where(
            x <= a, C1 * np.cosh(m * x) + D1 * np.sinh(m * x), C2 * np.cosh(m * (x - a)) + D2 * np.sinh(m * (x - a))
        ) * np.cos(m * y)

    return T


def verify() -> dict:
    out = {}
    A_ = Block(0, 0.4, 20, 7, 2.0)
    B_ = Block(0.4, 1.0, 30, 11, 0.5)
    T, segs = solve_cht([A_, B_], 100.0, 20.0)
    q_exact = (100 - 20) / (0.4 / 2.0 + 0.6 / 0.5)
    xa = A_.x0 + (np.arange(A_.nx) + 0.5) * A_.dx
    Ta_exact = 100 - q_exact * xa / 2.0
    out["1d_err"] = float(np.abs(field(A_, T) - Ta_exact[None]).max())
    q_int = sum(seg_flux(T, sg) for sg in segs)
    out["interface_flux"] = (float(q_int), q_exact * 1.0)
    errs = []
    for nA, nB, nyA, nyB in ((10, 15, 9, 13), (20, 30, 18, 26), (40, 60, 36, 52)):
        A_ = Block(0, 0.4, nA, nyA, 2.0)
        B_ = Block(0.4, 1.0, nB, nyB, 0.5)
        T, segs = solve_cht([A_, B_], lambda y: 10 * math.cos(math.pi * y), 0.0)
        ex = exact_cos_mode(2.0, 0.5, 0.4, 0.6, 1.0, 10.0)
        e = 0.0
        for bk in (A_, B_):
            X = bk.x0 + (np.arange(bk.nx) + 0.5) * bk.dx
            Y = bk.yc()
            XX, YY = np.meshgrid(X, Y)
            e = max(e, float(np.abs(field(bk, T) - ex(XX, YY)).max()))
        errs.append(e)
    out["cos_mode_errors"] = errs
    out["order"] = math.log(errs[1] / errs[2], 2)
    out["pass"] = (
        out["1d_err"] < 1e-9
        and abs(q_int / q_exact - 1) < 1e-12
        and errs[2] < errs[1] < errs[0]
        and errs[2] < 0.05
        and out["order"] > 1.5
    )
    return out
