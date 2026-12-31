"""Vectorized frame, shell and solid kernels for the coupled nonlinear solver.

Beams and shells share one element-independent co-rotational (EICR) kernel, so
both carry real nodal rotations and exchange moments directly. Solids are
linear tetrahedra in finite strain (neo-Hookean, or Hencky with J2 plasticity).
Every tangent is the exact linearization with respect to spatial spins.
"""

from __future__ import annotations

import numpy as np

from kernels.structures.schema import ModelError, require

I3 = np.eye(3)


def skew(v: np.ndarray) -> np.ndarray:
    """Cross-product matrices for an array of vectors."""
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula, accurate through zero rotation."""
    t2 = np.sum(w * w, axis=-1)
    t = np.sqrt(t2)
    small = t < 1e-4
    ts = np.where(small, 1.0, t)
    a = np.where(small, 1 - t2 / 6, np.sin(ts) / ts)
    b = np.where(small, 0.5 - t2 / 24, (1 - np.cos(ts)) / ts**2)
    S = skew(w)
    return I3 + a[..., None, None] * S + b[..., None, None] * (S @ S)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation vector through a quaternion, valid up to (not at) pi."""
    m = R.reshape(-1, 3, 3)
    d = np.einsum("nii->ni", m)
    q = np.empty((len(m), 4))
    pick = np.argmax(np.c_[d, d.sum(axis=1)], axis=1)
    s = pick == 3
    q[s, 3] = 1 + d[s].sum(axis=1)
    q[s, 0], q[s, 1], q[s, 2] = (
        m[s, 2, 1] - m[s, 1, 2],
        m[s, 0, 2] - m[s, 2, 0],
        m[s, 1, 0] - m[s, 0, 1],
    )
    for i in range(3):
        s = pick == i
        j, k = (i + 1) % 3, (i + 2) % 3
        q[s, i] = 1 + 2 * m[s, i, i] - d[s].sum(axis=1)
        q[s, j] = m[s, j, i] + m[s, i, j]
        q[s, k] = m[s, k, i] + m[s, i, k]
        q[s, 3] = m[s, k, j] - m[s, j, k]
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[q[:, 3] < 0] *= -1
    n = np.linalg.norm(q[:, :3], axis=1)
    ang = 2 * np.arctan2(n, q[:, 3])
    f = np.where(n < 1e-9, 2.0, ang / np.where(n < 1e-9, 1.0, n))
    return (f[:, None] * q[:, :3]).reshape(R.shape[:-1])


def _tinv_terms(t2: np.ndarray) -> tuple:
    small = t2 < 1e-4
    t2s = np.where(small, 1.0, t2)
    t = np.sqrt(t2s)
    h = np.sin(t / 2)
    e = np.where(small, 1 / 12 + t2 / 720, (1 - t / 2 * np.cos(t / 2) / h) / t2s)
    mu = np.where(small, 1 / 360 + t2 / 7560, (t * (t + np.sin(t)) - 8 * h * h) / (4 * t2s * t2s * h * h))
    return e, mu


def dexp_inv(w: np.ndarray) -> np.ndarray:
    """Map from spatial spin to the variation of the rotation vector."""
    e, _ = _tinv_terms(np.sum(w * w, axis=-1))
    S = skew(w)
    return I3 - 0.5 * S + e[..., None, None] * (S @ S)


def _dexp_inv_moment(w: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Derivative of dexp_inv(w)^T m with respect to w."""
    e, mu = _tinv_terms(np.sum(w * w, axis=-1))
    e, mu = e[..., None, None], mu[..., None, None]
    dot = np.sum(w * m, axis=-1)[..., None, None]
    wwm = np.cross(w, np.cross(w, m))
    return (
        -0.5 * skew(m)
        + e * (dot * I3 + w[..., :, None] * m[..., None, :] - 2 * m[..., :, None] * w[..., None, :])
        + mu * wwm[..., :, None] * w[..., None, :]
    )


# ---------------------------------------------------------------- frames


def beam_frame(x: np.ndarray, R: np.ndarray, E0: np.ndarray) -> tuple:
    """Element triad and its spin gradient for two-node beams."""
    d = x[:, 1] - x[:, 0]
    L = np.linalg.norm(d, axis=1)
    require(np.min(L) > 1e-12, "Collapsed beam element")
    e1 = d / L[:, None]
    qa = np.einsum("mnij,mj->mni", R, E0[:, :, 1])
    q = qa.mean(axis=1)
    e3 = np.cross(e1, q)
    n3 = np.linalg.norm(e3, axis=1)
    require(np.min(n3) > 1e-3, "Beam director is parallel to its axis: refine the member mesh")
    e3 /= n3[:, None]
    T = np.stack([e1, np.cross(e3, e1), e3], axis=2)
    qal = np.einsum("mji,mnj->mni", T, qa)
    ql = qal.mean(axis=1)
    G = np.zeros((len(x), 3, 12))
    G[:, 2, 1], G[:, 2, 7] = -1 / L, 1 / L
    G[:, 1, 2], G[:, 1, 8] = 1 / L, -1 / L
    ratio = ql[:, 0] / ql[:, 1]
    G[:, 0, 2], G[:, 0, 8] = ratio / L, -ratio / L
    for a in range(2):
        G[:, 0, 6 * a + 3] = 0.5 * qal[:, a, 1] / ql[:, 1]
        G[:, 0, 6 * a + 4] = -0.5 * qal[:, a, 0] / ql[:, 1]
    return T, G


def shell_frame(x: np.ndarray, Xb: np.ndarray) -> tuple:
    """Node-order-invariant triad: facet normal plus best-fit in-plane angle."""
    a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    n = np.cross(a, b)
    A2 = np.linalg.norm(n, axis=1)
    require(np.min(A2) > 1e-14, "Collapsed shell facet")
    n /= A2[:, None]
    e1 = a / np.linalg.norm(a, axis=1)[:, None]
    T0 = np.stack([e1, np.cross(n, e1), n], axis=2)
    xc = x - x.mean(axis=1, keepdims=True)
    y = np.einsum("mji,mnj->mni", T0, xc)
    s = np.sum(Xb[..., 0] * y[..., 1] - Xb[..., 1] * y[..., 0], axis=1)
    c = np.sum(Xb[..., 0] * y[..., 0] + Xb[..., 1] * y[..., 1], axis=1)
    r = np.hypot(s, c)
    require(np.min(r) > 1e-14, "Undefined shell in-plane rotation")
    s, c = s / r, c / r
    T = np.stack(
        [
            c[:, None] * T0[:, :, 0] + s[:, None] * T0[:, :, 1],
            -s[:, None] * T0[:, :, 0] + c[:, None] * T0[:, :, 1],
            n,
        ],
        axis=2,
    )
    z = np.einsum("mji,mnj->mni", T, xc)
    G = np.zeros((len(x), 3, 18))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        G[:, 0, 6 * i + 2] = (z[:, k, 0] - z[:, j, 0]) / A2
        G[:, 1, 6 * i + 2] = -(z[:, j, 1] - z[:, k, 1]) / A2
        G[:, 2, 6 * i] = -Xb[:, i, 1] / r
        G[:, 2, 6 * i + 1] = Xb[:, i, 0] / r
    return T, G


def corotational(
    kind: str,
    Xb: np.ndarray,
    E0: np.ndarray,
    Kl: np.ndarray,
    x: np.ndarray,
    R: np.ndarray,
    old: np.ndarray | None = None,
    visc: float = 0.0,
    tangent: bool = True,
    mixed: np.ndarray | None = None,
) -> tuple:
    """Internal force, spin tangent, energy, local deformation and its gradient.

    ``mixed`` supplies the linearly extrapolated local deformation of the last
    Newton step. Its stress is used only in the geometric stiffness, which
    removes the spurious membrane stress of large bending corrections
    (mixed-integration-point iteration); the residual is unaffected.

    ``visc`` scales a Kelvin-Voigt stress proportional to the change of the
    objective local deformation since ``old``; it is therefore self-equilibrated.
    """
    m, n = x.shape[:2]
    T, G = beam_frame(x, R, E0) if kind == "beam" else shell_frame(x, Xb)
    z = np.einsum("mji,mnj->mni", T, x - x.mean(axis=1, keepdims=True))
    th = log_so3(np.einsum("mji,mnjk,mkl->mnil", T, R, E0))
    require(np.max(np.sum(th * th, axis=-1)) < 2.5**2, "Element rotation too large: refine the mesh")
    db = np.concatenate([z - Xb, th], axis=2).reshape(m, 6 * n)
    de = db if old is None else db + visc * (db - old)
    fl = np.einsum("mij,mj->mi", Kl, de)
    energy = 0.5 * np.einsum("mi,mij,mj->m", db, Kl, db)
    H = dexp_inv(th)
    fn = fl.reshape(m, n, 6)[:, :, :3]
    ml = fl.reshape(m, n, 6)[:, :, 3:]
    mo = np.einsum("mnji,mnj->mni", H, ml)
    f1 = np.concatenate([fn, mo], axis=2).reshape(m, 6 * n)
    Psi = np.zeros((m, 6 * n, 3))
    Sx = skew(z)
    for a in range(n):
        Psi[:, 6 * a : 6 * a + 3] = -Sx[:, a]
        Psi[:, 6 * a + 3 : 6 * a + 6] = I3
    P = np.eye(6 * n) - Psi @ G
    fp = np.einsum("mji,mj->mi", P, f1)
    fg = np.einsum("mij,mnj->mni", T, fp.reshape(m, 2 * n, 3)).reshape(m, 6 * n)
    if not tangent:
        return fg, None, energy, db, None
    if mixed is not None:
        fl = np.einsum("mij,mj->mi", Kl, mixed)
        fn = fl.reshape(m, n, 6)[:, :, :3]
        ml = fl.reshape(m, n, 6)[:, :, 3:]
        f1 = np.concatenate([fn, np.einsum("mnji,mnj->mni", H, ml)], axis=2).reshape(m, 6 * n)
        fp = np.einsum("mji,mj->mi", P, f1)
    Ks = Kl.copy() * (1.0 if old is None else 1.0 + visc)
    Hf = np.tile(np.eye(6 * n), (m, 1, 1))
    for a in range(n):
        s = slice(6 * a + 3, 6 * a + 6)
        Hf[:, s, s] = H[:, a]
    Ks = np.swapaxes(Hf, 1, 2) @ Ks @ Hf
    KH = _dexp_inv_moment(th, ml) @ H
    Fn = np.zeros((m, 6 * n, 3))
    Fp = skew(fp.reshape(m, 2 * n, 3)).reshape(m, 6 * n, 3)
    Sn = skew(fn)
    for a in range(n):
        s = slice(6 * a + 3, 6 * a + 6)
        Ks[:, s, s] += KH[:, a]
        Fn[:, 6 * a : 6 * a + 3] = Sn[:, a]
    K = np.swapaxes(P, 1, 2) @ Ks @ P - Fp @ G - np.swapaxes(G, 1, 2) @ np.swapaxes(Fn, 1, 2) @ P
    # Remaining variation of the frame gradient acting on the local moment resultant.
    c = np.einsum("mji,mj->mi", Psi, f1)
    if kind == "shell":
        Pu = P
        g = np.stack([-G[:, 1, 2::6], G[:, 0, 2::6]], axis=2)  # current N_a,x and N_a,y
        cc = np.stack([-c[:, 1], c[:, 0]], axis=1)  # Gamma^T c, normal component = N_a,i cc_i
        gc = np.einsum("mai,mi->ma", g, cc)
        dG = np.zeros_like(K)
        for a in range(3):
            for b in range(3):
                for j in range(2):
                    dG[:, 6 * a + 2] -= (g[:, a, j] * gc[:, b])[:, None] * Pu[:, 6 * b + j]
        r = np.sum(Xb[..., :2] * z[..., :2], axis=(1, 2))
        dr = sum(Xb[:, b, j][:, None] * Pu[:, 6 * b + j] for b in range(3) for j in range(2))
        for a in range(3):
            for j in range(2):
                dG[:, 6 * a + j] -= (G[:, 2, 6 * a + j] * c[:, 2] / r)[:, None] * dr
        K -= dG
    else:
        K -= _beam_dgamma(x, R, E0, T, G, c, P)
    TT = np.zeros((m, 6 * n, 6 * n))
    for a in range(2 * n):
        s = slice(3 * a, 3 * a + 3)
        TT[:, s, s] = T
    TTt = np.swapaxes(TT, 1, 2)
    return fg, TT @ K @ TTt, energy, db, Hf @ P @ TTt


def _beam_dgamma(
    x: np.ndarray, R: np.ndarray, E0: np.ndarray, T: np.ndarray, G: np.ndarray, c: np.ndarray, P: np.ndarray
) -> np.ndarray:
    """Exact variation of the beam frame gradient contracted with a local moment."""
    L = np.linalg.norm(x[:, 1] - x[:, 0], axis=1)
    qal = np.einsum("mji,mnjk,mk->mni", T, R, E0[:, :, 1])
    ql = qal.mean(axis=1)
    out = np.zeros((len(x), 12, 12))
    dL = P[:, 6] - P[:, 0]
    base = G.copy()
    base[:, 0, 3:6] = 0
    base[:, 0, 9:12] = 0
    out -= np.einsum("mji,mj->mi", base, c)[:, :, None] * dL[:, None, :] / L[:, None, None]
    # Local director variation: relative spin crossed with the director.
    dq = [-skew(qal[:, a]) @ P[:, 6 * a + 3 : 6 * a + 6] for a in range(2)]
    dm = 0.5 * (dq[0] + dq[1])
    q1, q2 = ql[:, 0], ql[:, 1]
    dratio = (dm[:, 0] - (q1 / q2)[:, None] * dm[:, 1]) / q2[:, None]
    k = (c[:, 0] / L)[:, None]
    out[:, 2] += k * dratio
    out[:, 8] -= k * dratio
    for a in range(2):
        for col, comp, sign in ((3, 1, 0.5), (4, 0, -0.5)):
            d = (dq[a][:, comp] - (qal[:, a, comp] / q2)[:, None] * dm[:, 1]) / q2[:, None]
            out[:, 6 * a + col] += sign * c[:, 0][:, None] * d
    return out


# ---------------------------------------------------------------- local stiffness


def beam_stiffness(
    L: np.ndarray,
    E: np.ndarray,
    G: np.ndarray,
    A: np.ndarray,
    Iy: np.ndarray,
    Iz: np.ndarray,
    J: np.ndarray,
    Ay: np.ndarray,
    Az: np.ndarray,
) -> np.ndarray:
    """Two-node Timoshenko beam; infinite shear area gives Euler-Bernoulli."""
    K = np.zeros((len(L), 12, 12))

    def pair(i: int, j: int, v: np.ndarray) -> None:
        K[:, i, i] += v
        K[:, j, j] += v
        K[:, i, j] -= v
        K[:, j, i] -= v

    pair(0, 6, E * A / L)
    pair(3, 9, G * J / L)
    for I, As, w, r, s in ((Iz, Ay, 1, 5, 1.0), (Iy, Az, 2, 4, -1.0)):
        phi = 12 * E * I / (G * As * L * L)
        k = E * I / (L**3 * (1 + phi))
        b = [w, r, w + 6, r + 6]
        M = np.array([[12, 0, -12, 0], [0, 0, 0, 0], [-12, 0, 12, 0], [0, 0, 0, 0]], float)
        loc = k[:, None, None] * M
        for p, q, v in ((0, 1, 6 * L * s), (0, 3, 6 * L * s), (2, 1, -6 * L * s), (2, 3, -6 * L * s)):
            loc[:, p, q] += k * v
            loc[:, q, p] += k * v
        for p, q, v in ((1, 1, 4 + phi), (3, 3, 4 + phi), (1, 3, 2 - phi), (3, 1, 2 - phi)):
            loc[:, p, q] += k * v * L * L
        K[np.ix_(range(len(L)), b, b)] += loc
    return K


def shell_stiffness(p: np.ndarray, E: np.ndarray, nu: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Flat triangle: optimal ANDES membrane with drilling plus DKT bending.

    ``p`` holds local in-plane coordinates (m, 3, 2), counter-clockwise.
    """
    m = len(p)
    x, y = p[..., 0], p[..., 1]

    def dx(i: int, j: int) -> np.ndarray:
        return x[:, i - 1] - x[:, j - 1]

    def dy(i: int, j: int) -> np.ndarray:
        return y[:, i - 1] - y[:, j - 1]

    A = 0.5 * (dx(2, 1) * dy(3, 1) - dx(3, 1) * dy(2, 1))
    require(np.min(A) > 0, "Shell facet orientation")
    D = np.zeros((m, 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = E / (1 - nu * nu)
    D[:, 0, 1] = D[:, 1, 0] = nu * E / (1 - nu * nu)
    D[:, 2, 2] = E / (2 * (1 + nu))
    # Membrane, Felippa (2003) OPT template.
    ab = 1.5
    Lm = np.zeros((m, 9, 3))
    for a, (i, j, k) in enumerate(((1, 2, 3), (2, 3, 1), (3, 1, 2))):
        yjk, xkj = dy(j, k), dx(k, j)
        Lm[:, 3 * a, 0], Lm[:, 3 * a, 2] = yjk, xkj
        Lm[:, 3 * a + 1, 1], Lm[:, 3 * a + 1, 2] = xkj, yjk
        Lm[:, 3 * a + 2, 0] = ab / 6 * yjk * (dy(i, k) - dy(j, i))
        Lm[:, 3 * a + 2, 1] = ab / 6 * xkj * (dx(k, i) - dx(i, j))
        Lm[:, 3 * a + 2, 2] = ab / 3 * (dx(k, i) * dy(i, k) - dx(i, j) * dy(j, i))
    Lm *= (t / 2)[:, None, None]
    Km = Lm @ D @ np.swapaxes(Lm, 1, 2) / (A * t)[:, None, None]
    l21, l32, l13 = (dx(i, j) ** 2 + dy(i, j) ** 2 for i, j in ((2, 1), (3, 2), (1, 3)))
    tt = np.zeros((m, 3, 9))
    for r in range(3):
        for a, (i, j) in enumerate(((3, 2), (1, 3), (2, 1))):
            tt[:, r, 3 * a], tt[:, r, 3 * a + 1] = dx(i, j) / (4 * A), dy(i, j) / (4 * A)
        tt[:, r, 3 * r + 2] = 1.0
    b1, b2, b3, b4, b5, b6, b7, b8, b9 = 1, 2, 1, 0, 1, -1, -1, -1, -2
    s = (2 * A / 3)[:, None, None] / np.stack([l21, l32, l13], axis=1)[:, :, None]
    Q1 = s * np.array([[b1, b2, b3], [b4, b5, b6], [b7, b8, b9]], float)
    Q2 = s * np.array([[b9, b7, b8], [b3, b1, b2], [b6, b4, b5]], float)
    Q3 = s * np.array([[b5, b6, b4], [b8, b9, b7], [b2, b3, b1]], float)
    Te = (
        np.stack(
            [
                np.stack([dy(2, 3) * dy(1, 3) * l21, dy(3, 1) * dy(2, 1) * l32, dy(1, 2) * dy(3, 2) * l13], 1),
                np.stack([dx(2, 3) * dx(1, 3) * l21, dx(3, 1) * dx(2, 1) * l32, dx(1, 2) * dx(3, 2) * l13], 1),
                np.stack(
                    [
                        (dy(2, 3) * dx(3, 1) + dx(3, 2) * dy(1, 3)) * l21,
                        (dy(3, 1) * dx(1, 2) + dx(1, 3) * dy(2, 1)) * l32,
                        (dy(1, 2) * dx(2, 3) + dx(2, 1) * dy(3, 2)) * l13,
                    ],
                    1,
                ),
            ],
            axis=1,
        )
        / (4 * A * A)[:, None, None]
    )
    En = np.swapaxes(Te, 1, 2) @ D @ Te
    Kt = np.zeros((m, 3, 3))
    for Q in ((Q1 + Q2) / 2, (Q2 + Q3) / 2, (Q3 + Q1) / 2):
        Kt += np.swapaxes(Q, 1, 2) @ En @ Q
    beta0 = np.maximum(0.5 * (1 - 4 * nu * nu), 0.01)
    Km += (0.75 * beta0 * A * t)[:, None, None] * (np.swapaxes(tt, 1, 2) @ Kt @ tt)
    # Bending: discrete Kirchhoff triangle, slopes g = (w,x ; w,y) = (-ry ; rx).
    M = np.zeros((m, 12, 9))  # slopes at 3 corners then 3 midsides from (w, rx, ry) x 3
    for a in range(3):
        M[:, 2 * a, 3 * a + 2] = -1
        M[:, 2 * a + 1, 3 * a + 1] = 1
    for e, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        d = p[:, j] - p[:, i]
        le = np.linalg.norm(d, axis=1)
        tn = d / le[:, None]
        tt2 = tn[:, :, None] * tn[:, None, :]
        avg = 0.5 * np.eye(2) - 0.75 * tt2  # 1/2 nn - 1/4 tt
        r = slice(6 + 2 * e, 8 + 2 * e)
        M[:, r] += avg @ (M[:, 2 * i : 2 * i + 2] + M[:, 2 * j : 2 * j + 2])
        M[:, r, 3 * i] -= 1.5 * tn / le[:, None]
        M[:, r, 3 * j] += 1.5 * tn / le[:, None]
    dL = np.stack([np.stack([dy(2, 3), dy(3, 1), dy(1, 2)], 1), np.stack([dx(3, 2), dx(1, 3), dx(2, 1)], 1)], 2)
    dL /= (2 * A)[:, None, None]
    Kb = np.zeros((m, 9, 9))
    for g in ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
        dN = [(4 * g[a] - 1) * dL[:, a] for a in range(3)]
        dN += [4 * (g[i] * dL[:, j] + g[j] * dL[:, i]) for i, j in ((0, 1), (1, 2), (2, 0))]
        B = np.zeros((m, 3, 12))
        for a, d in enumerate(dN):
            B[:, 0, 2 * a], B[:, 1, 2 * a + 1] = d[:, 0], d[:, 1]
            B[:, 2, 2 * a], B[:, 2, 2 * a + 1] = d[:, 1], d[:, 0]
        BM = B @ M
        Kb += np.swapaxes(BM, 1, 2) @ D @ BM
    Kb *= (A * t**3 / 36)[:, None, None]
    K = np.zeros((m, 18, 18))
    im = [6 * a + c for a in range(3) for c in (0, 1, 5)]
    ib = [6 * a + c for a in range(3) for c in (2, 3, 4)]
    K[np.ix_(range(m), im, im)] = Km
    K[np.ix_(range(m), ib, ib)] = Kb
    return K


# ---------------------------------------------------------------- solids


def tet_gradients(X: np.ndarray) -> tuple:
    """Shape gradients (m,4,3) and signed volumes."""
    J = np.swapaxes(X[:, 1:] - X[:, :1], 1, 2)
    vol = np.linalg.det(J) / 6
    require(np.min(vol) > 0, "Inverted or degenerate tetrahedron")
    Ji = np.linalg.inv(J)
    return np.concatenate([-Ji.sum(axis=1)[:, None], Ji], axis=1), vol


def solid_response(
    G: np.ndarray,
    V0: np.ndarray,
    x: np.ndarray,
    Cpi: np.ndarray,
    ep: np.ndarray,
    mat: np.ndarray,
    visc: float = 0.0,
    Eold: np.ndarray | None = None,
    tangent: bool = True,
) -> tuple:
    """Finite-strain tetrahedra: force, tangent, energy and trial state.

    ``mat`` columns: mu, lambda, yield stress (inf = neo-Hookean), hardening.
    ``Cpi`` is the inverse plastic metric in the gradient reference, so
    b_e = F Cpi F^T; a remeshed element simply restarts with F = I, Cpi = b_e.
    """
    m = len(G)
    F = np.einsum("mai,maj->mij", x, G)
    J = np.linalg.det(F)
    require(np.min(J) > 1e-6, "Inverted solid element")
    Fi = np.linalg.inv(F)
    g = np.einsum("maj,mji->mai", G, Fi)
    b = F @ Cpi @ np.swapaxes(F, 1, 2)
    b = 0.5 * (b + np.swapaxes(b, 1, 2))
    mu, lam, sy, hard = mat.T
    tau = np.empty((m, 3, 3))
    c = np.zeros((m, 3, 3, 3, 3)) if tangent else None
    W = np.empty(m)
    diss = np.zeros(m)
    be = b.copy()
    epn = ep.copy()
    vm = np.empty(m)
    dd = np.einsum("ij,kl->ijkl", I3, I3)
    ds = 0.5 * (np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))
    e = ~np.isfinite(sy)
    if np.any(e):
        lj = 0.5 * np.log(np.linalg.det(b[e]))
        tau[e] = mu[e, None, None] * (b[e] - I3) + (lam[e] * lj)[:, None, None] * I3
        W[e] = 0.5 * mu[e] * (np.einsum("mii->m", b[e]) - 3 - 2 * lj) + 0.5 * lam[e] * lj**2
        if tangent:
            c[e] = lam[e, None, None, None, None] * dd + 2 * (mu[e] - lam[e] * lj)[:, None, None, None, None] * ds
    p = ~e
    if np.any(p):
        w, n = np.linalg.eigh(b[p])
        require(np.min(w) > 0, "Nonpositive elastic metric")
        mp, lp, yp, hp = mu[p], lam[p], sy[p], hard[p]
        eps = 0.5 * np.log(w)
        tr = eps.sum(axis=1)
        dev = eps - tr[:, None] / 3
        s = 2 * mp[:, None] * dev
        ns = np.linalg.norm(s, axis=1)
        q = np.sqrt(1.5) * ns
        over = q - (yp + hp * ep[p])
        dg = np.maximum(over, 0) / (3 * mp + hp)
        nh = s / np.maximum(ns, 1e-300)[:, None]
        kap = lp + 2 * mp / 3
        fac = 1 - 3 * mp * dg / np.maximum(q, 1e-300)
        tp = kap[:, None] * tr[:, None] + fac[:, None] * s
        de = fac[:, None] * dev
        epn[p] = ep[p] + dg
        be[p] = np.einsum("mia,ma,mja->mij", n, np.exp(2 * (de + tr[:, None] / 3)), n)
        W[p] = 0.5 * kap * tr**2 + mp * np.sum(de * de, axis=1) + 0.5 * hp * epn[p] ** 2
        diss[p] = yp * dg
        tau[p] = np.einsum("mia,ma,mja->mij", n, tp, n)
        if tangent:
            act = (dg > 0).astype(float)
            a = (kap - 2 * mp / 3 * fac)[:, None, None] * np.ones((3, 3)) + (2 * mp * fac)[:, None, None] * I3
            corr = 2 * mp * (3 * mp / (3 * mp + hp) - (1 - fac)) * act
            a -= corr[:, None, None] * nh[:, :, None] * nh[:, None, :]
            # Moduli in principal axes, then rotate to space.
            cp = np.zeros((len(w), 3, 3, 3, 3))
            for i in range(3):
                for j in range(3):
                    cp[:, i, i, j, j] += a[:, i, j] - (2 * tp[:, i] if i == j else 0)
                    if i != j:
                        diff = w[:, i] - w[:, j]
                        close = np.abs(diff) < 1e-6 * (w[:, i] + w[:, j])
                        sh = np.where(
                            close,
                            0.5 * (a[:, i, i] - a[:, i, j]) - tp[:, i],
                            (tp[:, i] * w[:, j] - tp[:, j] * w[:, i]) / np.where(close, 1.0, diff),
                        )
                        cp[:, i, j, i, j] += sh
                        cp[:, i, j, j, i] += sh
            c[p] = np.einsum("mia,mjb,mkc,mld,mabcd->mijkl", n, n, n, n, cp, optimize=True)
    s = tau - np.einsum("mii->m", tau)[:, None, None] / 3 * I3
    vm[:] = np.sqrt(1.5 * np.einsum("mij,mij->m", s, s)) / J
    # Kelvin-Voigt term in material strain increments.
    E = 0.5 * (np.swapaxes(F, 1, 2) @ F - I3)
    if visc and Eold is not None:
        dE = E - Eold
        lam = np.maximum(lam, 0.0)
        Sv = visc * (lam[:, None, None] * np.einsum("mii->m", dE)[:, None, None] * I3 + 2 * mu[:, None, None] * dE)
        tau = tau + F @ Sv @ np.swapaxes(F, 1, 2)
        if tangent:
            B = F @ np.swapaxes(F, 1, 2)
            c = c + visc * (
                lam[:, None, None, None, None] * np.einsum("mij,mkl->mijkl", B, B)
                + mu[:, None, None, None, None]
                * (np.einsum("mik,mjl->mijkl", B, B) + np.einsum("mil,mjk->mijkl", B, B))
            )
    f = V0[:, None, None] * np.einsum("mij,maj->mai", tau, g)
    state = {
        "be": be,
        "ep": epn,
        "Cpi": Fi @ be @ np.swapaxes(Fi, 1, 2),
        "tau": tau,
        "J": J,
        "vm": vm,
        "E": E,
        "diss": V0 * diss,
    }
    if not tangent:
        return f, None, V0 * W, state
    K = np.einsum("maj,mijkl->maikl", g, c, optimize=True)
    K = np.einsum("maikl,mbl->maibk", K, g, optimize=True)
    geo = np.einsum("maj,mjl,mbl->mab", g, tau, g, optimize=True)
    K += geo[:, :, None, :, None] * I3[None, None, :, None, :]
    return f, V0[:, None, None, None, None] * K, V0 * W, state


def check_positive(value: np.ndarray, label: str) -> None:
    """Raise a model error rather than propagate invalid geometry."""
    if not np.all(value > 0):
        raise ModelError(label)
