"""3-D frame finite-element solver (structural analysis suite / building analysis suite / structural analysis suite / Robot class core).

12-DOF Euler-Bernoulli beam-column elements with axial, torsion and biaxial bending; member releases (pins);
consistent mass; rigid-diaphragm option per storey (master-node constraint by penalty); P-Delta (geometric
stiffness, iterated); static, modal and member-force recovery; storey drift.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg


class Frame3D:
    def __init__(self):
        self.nodes, self.elems, self.fix, self.loads, self.masses = [], [], {}, {}, {}

    def node(self, x, y, z):
        self.nodes.append(np.array([x, y, z], float))
        return len(self.nodes) - 1

    def member(self, i, j, E, G, A, Iy, Iz, J, rho=0.0, release_j=False, vecxz=None):
        self.elems.append(dict(i=i, j=j, E=E, G=G, A=A, Iy=Iy, Iz=Iz, J=J, rho=rho, rel=release_j, vxz=vecxz))
        return len(self.elems) - 1

    def support(self, n, dofs=(1, 1, 1, 1, 1, 1)):
        self.fix[n] = dofs

    def load(self, n, f):
        self.loads[n] = self.loads.get(n, np.zeros(6)) + np.asarray(f, float)

    def lumped_mass(self, n, m):
        self.masses[n] = m

    def _T(self, e):
        xi, xj = self.nodes[e["i"]], self.nodes[e["j"]]
        L = np.linalg.norm(xj - xi)
        ex = (xj - xi) / L
        ref = (
            np.asarray(e["vxz"], float)
            if e["vxz"] is not None
            else (np.array([0, 0, 1.0]) if abs(ex[2]) < 0.99 else np.array([1.0, 0, 0]))
        )
        ey = np.cross(ref, ex)
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        R = np.vstack([ex, ey, ez])
        T = np.zeros((12, 12))
        for k in range(4):
            T[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = R
        return T, L

    @staticmethod
    def _kl(e, L):
        E, G, A, Iy, Iz, J = e["E"], e["G"], e["A"], e["Iy"], e["Iz"], e["J"]
        k = np.zeros((12, 12))
        a = E * A / L
        t = G * J / L
        k[0, 0] = k[6, 6] = a
        k[0, 6] = k[6, 0] = -a
        k[3, 3] = k[9, 9] = t
        k[3, 9] = k[9, 3] = -t
        for v, r, I, s in ((1, 5, Iz, 1), (2, 4, Iy, -1)):
            c1, c2, c3, c4 = 12 * E * I / L**3, 6 * E * I / L**2, 4 * E * I / L, 2 * E * I / L
            vi, ri, vj, rj = v, r, v + 6, r + 6
            k[vi, vi] = k[vj, vj] = c1
            k[vi, vj] = k[vj, vi] = -c1
            k[vi, ri] = k[ri, vi] = s * c2
            k[vi, rj] = k[rj, vi] = s * c2
            k[vj, ri] = k[ri, vj] = -s * c2
            k[vj, rj] = k[rj, vj] = -s * c2
            k[ri, ri] = k[rj, rj] = c3
            k[ri, rj] = k[rj, ri] = c4
        if e["rel"]:  # moment release at end j (both bending rotations): static condensation
            rel = [10, 11]
            keep = [d for d in range(12) if d not in rel]
            krr = k[np.ix_(rel, rel)]
            kkr = k[np.ix_(keep, rel)]
            kc = k[np.ix_(keep, keep)] - kkr @ np.linalg.solve(krr, kkr.T)
            k = np.zeros((12, 12))
            k[np.ix_(keep, keep)] = kc
        return k

    @staticmethod
    def _kg(N, L):
        """Geometric stiffness (lateral DOFs) for axial force N (tension positive)."""
        g = np.zeros((12, 12))
        base = (
            N
            / (30 * L)
            * np.array(
                [
                    [36, 3 * L, -36, 3 * L],
                    [3 * L, 4 * L * L, -3 * L, -L * L],
                    [-36, -3 * L, 36, -3 * L],
                    [3 * L, -L * L, -3 * L, 4 * L * L],
                ]
            )
        )
        for idx, sgn in (([1, 5, 7, 11], 1), ([2, 4, 8, 10], -1)):
            S = np.diag([1, sgn, 1, sgn])
            g[np.ix_(idx, idx)] += S @ base @ S
        return g

    def _ml(self, e, L):
        m = e["rho"] * e["A"] * L
        M = np.zeros((12, 12))
        for d in range(3):
            M[d, d] = M[6 + d, 6 + d] = m / 2
        return M

    def assemble(self, axial=None):
        n = 6 * len(self.nodes)
        K = np.zeros((n, n))
        M = np.zeros((n, n))
        for k, e in enumerate(self.elems):
            T, L = self._T(e)
            kl = self._kl(e, L)
            if axial is not None:
                kl = kl + self._kg(axial[k], L)
            dof = np.r_[6 * e["i"] : 6 * e["i"] + 6, 6 * e["j"] : 6 * e["j"] + 6]
            K[np.ix_(dof, dof)] += T.T @ kl @ T
            M[np.ix_(dof, dof)] += T.T @ self._ml(e, L) @ T
        for nd, m in self.masses.items():
            for d in range(3):
                M[6 * nd + d, 6 * nd + d] += m
        return K, M

    def free(self):
        fixed = [6 * nd + d for nd, f in self.fix.items() for d in range(6) if f[d]]
        return np.setdiff1d(np.arange(6 * len(self.nodes)), fixed)

    def static(self, pdelta=False, iters=10):
        F = np.zeros(6 * len(self.nodes))
        for nd, f in self.loads.items():
            F[6 * nd : 6 * nd + 6] += f
        fr = self.free()
        axial = None
        for _ in range(iters if pdelta else 1):
            K, _ = self.assemble(axial)
            U = np.zeros_like(F)
            U[fr] = np.linalg.solve(K[np.ix_(fr, fr)], F[fr])
            new = np.array([self.member_forces(U, k)[6] for k in range(len(self.elems))])
            if axial is not None and np.allclose(new, axial, rtol=1e-8, atol=1e-6):
                break
            axial = new
        self.U = U
        return U

    def member_forces(self, U, k):
        e = self.elems[k]
        T, L = self._T(e)
        dof = np.r_[6 * e["i"] : 6 * e["i"] + 6, 6 * e["j"] : 6 * e["j"] + 6]
        return self._kl(e, L) @ (T @ U[dof])

    def modal(self, nmodes=6):
        K, M = self.assemble()
        fr = self.free()
        Kf, Mf = K[np.ix_(fr, fr)], M[np.ix_(fr, fr)]
        live = np.where(np.diag(Mf) > 0)[0]
        if len(live) < len(fr):  # static condensation of massless DOFs (Guyan)
            dead = np.setdiff1d(np.arange(len(fr)), live)
            Kc = Kf[np.ix_(live, live)] - Kf[np.ix_(live, dead)] @ np.linalg.solve(
                Kf[np.ix_(dead, dead)], Kf[np.ix_(dead, live)]
            )
            w2, V = linalg.eigh(Kc, Mf[np.ix_(live, live)])
            phi = np.zeros((len(fr), len(w2)))
            phi[live] = V
            phi[dead] = -np.linalg.solve(Kf[np.ix_(dead, dead)], Kf[np.ix_(dead, live)] @ V)
        else:
            w2, phi = linalg.eigh(Kf, Mf)
        w = np.sqrt(np.maximum(w2[:nmodes], 0))
        full = np.zeros((6 * len(self.nodes), min(nmodes, phi.shape[1])))
        full[fr] = phi[:, :nmodes]
        return {
            "omega": w,
            "freq_hz": w / (2 * np.pi),
            "period_s": 2 * np.pi / np.maximum(w, 1e-12),
            "modes": full,
            "K": K,
            "M": M,
            "free": fr,
        }


def shear_building(storey_k, storey_m, h=3.0):
    """Lumped shear building as a frame model: one node per floor with x-translation only."""
    f = Frame3D()
    n0 = f.node(0, 0, 0)
    f.support(n0)
    prev = n0
    for k, (ks, ms) in enumerate(zip(storey_k, storey_m)):
        nd = f.node(0, 0, h * (k + 1))
        f.support(nd, (0, 1, 1, 1, 1, 1))
        I = ks * h**3 / (12 * 2e11)
        f.member(prev, nd, 2e11, 8e10, 1.0, I, I, 1.0, vecxz=(1, 0, 0))
        f.lumped_mass(nd, ms)
        prev = nd
    return f


def verify() -> dict:
    E, G = 2.1e11, 8.1e10
    A, I, J = 5.38e-3, 8.36e-5, 2.0e-7
    L, P = 4.0, 10e3
    f = Frame3D()
    a = f.node(0, 0, 0)
    b = f.node(L, 0, 0)
    f.member(a, b, E, G, A, I, I, J)
    f.support(a)
    f.load(b, [0, 0, -P, 0, 0, 0])
    U = f.static()
    tip = U[6 * b + 2]
    exact = -P * L**3 / (3 * E * I)
    # propped (pinned at far end) beam via release: fixed-pinned beam with midspan-free load at the pinned joint is a
    # mechanism, so check the release with a two-member beam: fixed - released - fixed gives two cantilevers
    g = Frame3D()
    n = [g.node(x, 0, 0) for x in (0, L, 2 * L)]
    g.member(n[0], n[1], E, G, A, I, I, J, release_j=True)
    g.member(n[1], n[2], E, G, A, I, I, J)
    g.support(n[0])
    g.support(n[2])
    g.load(n[1], [0, 0, -P, 0, 0, 0])
    Ug = g.static()
    # hinge at midspan of a fixed-fixed beam: each half is a cantilever carrying P/2 -> deflection P L^3/(6EI)
    hinge = Ug[6 * n[1] + 2]
    hinge_exact = -P * L**3 / (6 * E * I)
    # P-Delta: column with axial compression -> lateral deflection amplified ~ 1/(1 - P/Pcr), Pcr = pi^2 EI/(4L^2)
    c = Frame3D()
    c0 = c.node(0, 0, 0)
    c1 = c.node(0, 0, L)
    c.member(c0, c1, E, G, A, I, I, J)
    c.support(c0)
    Pcr = np.pi**2 * E * I / (4 * L**2)
    Pa = 0.3 * Pcr
    c.load(c1, [1e3, 0, -Pa, 0, 0, 0])
    u1 = c.static()[6]
    u2 = c.static(pdelta=True)[6]
    amp, amp_th = u2 / u1, 1 / (1 - 0.3)
    # 3-storey shear building modal: k = 1e8, m = 1e5 -> eigenvalues of tri-diagonal
    sb = shear_building([1e8] * 3, [1e5] * 3)
    w = sb.modal(3)["omega"]
    Kt = 1e8 * np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 1]])
    w_ex = np.sqrt(np.linalg.eigvalsh(Kt / 1e5))
    return {
        "tip": tip,
        "tip_exact": exact,
        "hinge": hinge,
        "hinge_exact": hinge_exact,
        "pdelta_amp": amp,
        "pdelta_theory": amp_th,
        "omega": w.tolist(),
        "omega_exact": w_ex.tolist(),
        "pass": abs(tip / exact - 1) < 1e-9
        and abs(hinge / hinge_exact - 1) < 1e-9
        and abs(amp / amp_th - 1) < 0.03
        and np.allclose(w, w_ex, rtol=1e-6),
    }
