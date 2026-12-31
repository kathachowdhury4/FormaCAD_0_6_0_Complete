"""Transient heat with contact, thermal stress, and large-motion dynamics on tetrahedral meshes."""

from __future__ import annotations
import math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from .core import require, number, integer, vector, InputError
from .scalable_solvers import solve_pcg


class Mesh:
    def __init__(self, nodes, elements):
        self.x = np.array(nodes, float)
        self.e = np.array(elements, int)
        require(
            self.x.ndim == 2 and self.x.shape[1] == 3 and len(self.x) <= 400000 and np.isfinite(self.x).all(), "Nodes"
        )
        require(
            self.e.ndim == 2
            and self.e.shape[1] == 4
            and 1 <= len(self.e) <= 1_500_000
            and self.e.min() >= 0
            and self.e.max() < len(self.x),
            "Tetrahedra",
        )
        J = np.moveaxis(self.x[self.e[:, 1:]] - self.x[self.e[:, :1]], 1, 2)
        self.v = np.linalg.det(J) / 6
        require(np.all(self.v > 0), "Element with zero or negative volume")
        g = np.linalg.inv(J)
        self.g = np.concatenate([-g.sum(1, keepdims=True), g], 1)
        self.n = len(self.x)

    def scalar(self, k):
        K = np.einsum("e,eai,ebi->eab", self.v * k, self.g, self.g)
        i = np.repeat(self.e, 4, 1).ravel()
        j = np.tile(self.e, (1, 4)).ravel()
        return sp.csr_matrix((K.ravel(), (i, j)), (self.n, self.n))

    def lump(self, c):
        return np.bincount(self.e.ravel(), np.repeat(self.v * c / 4, 4), self.n)

    def elastic(self, E, nu):
        la, mu = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu)
        g = self.g
        K = (
            np.einsum("e,eai,ebj->eaibj", self.v * la, g, g)
            + np.einsum("e,eaj,ebi->eaibj", self.v * mu, g, g)
            + np.einsum("e,eak,ebk,ij->eaibj", self.v * mu, g, g, np.eye(3))
        )
        d = (self.e[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
        return sp.csr_matrix(
            (K.reshape(-1), (np.repeat(d, 12, 1).ravel(), np.tile(d, (1, 12)).ravel())), (3 * self.n, 3 * self.n)
        )

    def rigid(self):
        x = self.x - self.x.mean(0)
        B = np.zeros((3 * self.n, 6))
        for i in range(3):
            B[i::3, i] = 1
        B[1::3, 3], B[2::3, 3] = -x[:, 2], x[:, 1]
        B[0::3, 4], B[2::3, 4] = x[:, 2], -x[:, 0]
        B[0::3, 5], B[1::3, 5] = -x[:, 1], x[:, 0]
        return B


def box_mesh(size, divisions):
    """Structured tetrahedral box, six elements per cell."""
    s, n = vector(size, 3, "size", 1e-9, 1e6), [integer(k, "divisions", 1, 120) for k in divisions]
    a = [np.linspace(0, l, k + 1) for l, k in zip(s, n)]
    X = np.stack(np.meshgrid(*a, indexing="ij"), -1).reshape(-1, 3)
    I = lambda i, j, k: (i * (n[1] + 1) + j) * (n[2] + 1) + k
    i, j, k = (q.ravel() for q in np.meshgrid(*map(np.arange, n), indexing="ij"))
    c = [I(i + a, j + b, k + d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]
    T = [(0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7)]
    E = np.concatenate([np.stack([c[q] for q in t], 1) for t in T])
    return {"nodes": X, "elements": E}


def _solve(K, f, free, B=None, block=1):
    A = K[free][:, free]
    r = (
        solve_pcg(A, f[free], 1e-10, 20000, "amg", None if B is None else B[free], block)
        if A.shape[0] > 12000 and block == 1
        else None
    )
    x = np.zeros(len(f))
    x[free] = r["x"] if r else splu(A.tocsc()).solve(f[free])
    return x


def thermomechanical_transient(
    nodes,
    elements,
    material,
    time_s,
    steps,
    initial_K,
    fixed_temperature=(),
    heat_source_W_m3=0,
    convection=(),
    contact_pairs=(),
    fixed_displacement=(),
    coupling_tolerance=1e-6,
):
    """Heat flow and stress solved together: contact pressure sets the contact conductance and changes the heat flow.

    SI units. contact_pairs: a, b (node numbers on both faces), area_m2, normal, h0_W_m2K, h_per_Pa, stiffness_N_m3, gap_m.
    """
    M = Mesh(nodes, elements)
    m = material
    k0 = number(m["conductivity"], "conductivity", 1e-6, 1e5)
    kT = number(m.get("conductivity_slope", 0), "conductivity slope", -10, 10)
    E, nu = number(m["young_Pa"], "Young's modulus", 1, 1e13), number(m["poisson"], "Poisson ratio", 0, 0.49)
    al = number(m["expansion"], "expansion", 0, 1e-2)
    Tref = number(m.get("reference_K", initial_K), "reference", 0, 1e4)
    C = M.lump(number(m["density"], "density", 1e-3, 1e5) * number(m["heat_capacity"], "heat capacity", 1e-3, 1e6))
    n = integer(steps, "steps", 1, 5000)
    dt = number(time_s, "time", 1e-12, 1e12) / n
    T = np.full(M.n, number(initial_K, "temperature", 0.1, 1e4))
    fT = {integer(i, "node", 0, M.n - 1): number(v, "temperature", 0.1, 1e4) for i, v in fixed_temperature}
    fu = {
        3 * integer(i, "node", 0, M.n - 1) + integer(a, "axis", 0, 2): number(v, "displacement")
        for i, a, v in fixed_displacement
    }
    freeT = np.array([i for i in range(M.n) if i not in fT])
    freeU = np.array([i for i in range(3 * M.n) if i not in fu])
    Ke = M.elastic(E, nu)
    Q = M.lump(number(heat_source_W_m3, "heat source", -1e15, 1e15))
    H = np.zeros(M.n)
    HT = np.zeros(M.n)
    for i, h, a, t in convection:
        H[i] += h * a
        HT[i] += h * a * t
    P = []
    for c in contact_pairs:
        z = np.array(vector(c["normal"], 3, "normal", -1, 1))
        P.append(
            (
                integer(c["a"], "node", 0, M.n - 1),
                integer(c["b"], "node", 0, M.n - 1),
                number(c["area_m2"], "area", 1e-15, 1e6),
                z / np.linalg.norm(z),
                number(c["h0_W_m2K"], "conductance", 0, 1e9),
                number(c.get("h_per_Pa", 0), "conductance per pressure", 0, 1e6),
                number(c["stiffness_N_m3"], "contact stiffness", 0, 1e18),
                number(c.get("gap_m", 0), "gap", 0, 1),
            )
        )
    U0 = np.array([fu.get(i, 0) for i in range(3 * M.n)])
    on = np.ones(len(P), bool)
    hist = []
    its = 0
    Ein = 0.0
    S0 = (C * T).sum()

    def stress_step(T, on):
        dT = T[M.e].mean(1) - Tref
        b = E * al / (1 - 2 * nu) * dT
        f = np.zeros(3 * M.n)
        np.add.at(f, (M.e[:, :, None] * 3 + np.arange(3)), M.g * (M.v * b)[:, None, None])
        for _ in range(30):
            I = []
            J = []
            V = []
            g = f.copy()
            for (a, c, A, z, _, _, s, gap), q in zip(P, on):
                if q:
                    d = np.concatenate([3 * a + np.arange(3), 3 * c + np.arange(3)])
                    w = np.concatenate([z, -z])
                    I.append(np.repeat(d, 6))
                    J.append(np.tile(d, 6))
                    V.append((s * A * np.outer(w, w)).ravel())
                    g[d] += s * A * gap * w
            K = (
                Ke
                if not I
                else Ke + sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), Ke.shape)
            )
            x = U0 + _solve(K, g - K @ U0, freeU)
            close = (
                np.array([(x[3 * a : 3 * a + 3] - x[3 * c : 3 * c + 3]) @ z - gap for a, c, _, z, _, _, _, gap in P])
                if P
                else np.zeros(0)
            )
            new = close >= -1e-15
            if not P or np.array_equal(new, on):
                return x, new, np.where(new, close, 0) * np.array([p[6] for p in P]) if P else close
            on = new
        raise InputError("Contact state does not settle; refine the time step")

    u, on, p = stress_step(T, on)
    for s in range(n):
        T0 = T.copy()
        ok = False
        for it in range(60):
            Kt = M.scalar(k0 + kT * (T[M.e].mean(1) - Tref))
            D = []
            I = []
            J = []
            for (a, c, A, z, h0, h1, _, _), q, x in zip(P, on, p):
                h = (h0 + h1 * max(x, 0)) * A if q else 0.0
                I += [a, a, c, c]
                J += [a, c, a, c]
                D += [h, -h, -h, h]
            if P:
                Kt = Kt + sp.csr_matrix((D, (I, J)), (M.n, M.n))
            A = Kt + sp.diags(C / dt + H)
            g = C / dt * T0 + Q + HT
            Tb = np.array([fT.get(i, 0.0) for i in range(M.n)])
            Tn = Tb + _solve(A.tocsr(), g - A @ Tb, freeT)
            e = np.abs(Tn - T).max()
            T = Tn
            u, on, p = stress_step(T, on)
            its += 1
            if e < coupling_tolerance * max(1, np.ptp(T)):
                ok = True
                break
        require(ok, "Heat and stress coupling did not converge; use smaller steps")
        flow = A @ T - g
        Ein += dt * (flow[list(fT)].sum() if fT else 0) + dt * (Q.sum() + HT.sum() - (H * T).sum())
        hist.append(
            {
                "time_s": (s + 1) * dt,
                "max_K": float(T.max()),
                "min_K": float(T.min()),
                "max_displacement_m": float(np.linalg.norm(u.reshape(-1, 3), axis=1).max()),
                "contacts_closed": int(on.sum()),
            }
        )
    G = np.einsum("eai,eaj->eij", u.reshape(-1, 3)[M.e], M.g)
    ep = (G + np.swapaxes(G, 1, 2)) / 2
    dT = T[M.e].mean(1) - Tref
    la, mu = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu)
    sg = 2 * mu * ep + (la * np.einsum("eii->e", ep) - E * al / (1 - 2 * nu) * dT)[:, None, None] * np.eye(3)
    dv = sg - np.einsum("eii->e", sg)[:, None, None] / 3 * np.eye(3)
    vm = np.sqrt(1.5 * (dv**2).sum((1, 2)))
    return {
        "temperature_K": T,
        "displacement_m": u.reshape(-1, 3),
        "von_mises_Pa": vm,
        "stress_Pa": sg,
        "contact_pressure_Pa": p,
        "history": hist,
        "coupling_iterations": its,
        "energy_balance_relative": abs((C * T).sum() - S0 - Ein) / max(abs(Ein), abs((C * T).sum() - S0), 1e-30),
        "scope": "small strain, linear elastic, backward Euler in time",
    }


def large_motion_dynamics(
    nodes,
    elements,
    young_Pa,
    poisson,
    density,
    time_s,
    steps,
    velocity=None,
    fixed_nodes=(),
    gravity=(0, 0, 0),
    dissipation=0.0,
    tolerance=1e-9,
):
    """Neo-Hookean solid with large rotation; energy-momentum discrete gradient (or damped) time stepping."""
    M = Mesh(nodes, elements)
    la, mu = young_Pa * poisson / (1 + poisson) / (1 - 2 * poisson), young_Pa / 2 / (1 + poisson)
    m = np.repeat(M.lump(density), 3)
    n = integer(steps, "steps", 1, 100000)
    h = number(time_s, "time", 1e-12, 1e6) / n
    x = M.x.copy()
    v = np.zeros_like(x) if velocity is None else np.array(velocity, float)
    fix = np.zeros(M.n, bool)
    fix[list(fixed_nodes)] = True
    v[fix] = 0
    free = np.where(~np.repeat(fix, 3))[0]
    g = np.tile(np.array(vector(gravity, 3, "gravity")), M.n)
    d = (M.e[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
    R, Cc = np.repeat(d, 12, 1).ravel(), np.tile(d, (1, 12)).ravel()
    dis = number(dissipation, "dissipation", 0, 1)

    def Fof(x):
        return np.einsum("eai,eaj->eij", x[M.e], M.g)

    def W(C):
        J2 = np.linalg.det(C)
        return mu / 2 * (np.einsum("eii->e", C) - 3) - mu / 2 * np.log(J2) + la / 8 * np.log(J2) ** 2

    def S(C):
        i = np.linalg.inv(C)
        return mu * (np.eye(3) - i) + (la / 2 * np.log(np.linalg.det(C)))[:, None, None] * i, i

    energy = lambda x, v: (
        float((M.v * W(np.einsum("eki,ekj->eij", Fof(x), Fof(x)))).sum()),
        float(0.5 * (m * v.ravel() ** 2).sum()),
        float(-(m * g * x.ravel()).sum()),
    )
    E0 = sum(energy(x, v))
    mom0 = np.cross(x, m.reshape(-1, 3) * v).sum(0)
    hist = []
    it = 0
    worst = 0.0
    for s in range(n):
        F0 = Fof(x)
        C0 = np.einsum("eki,ekj->eij", F0, F0)
        W0 = W(C0)
        y = x + h * v
        for k in range(40):
            F1 = Fof(y)
            C1 = np.einsum("eki,ekj->eij", F1, F1)
            require(np.all(np.linalg.det(F1) > 0), "Element turned inside out; use smaller steps")
            Fm = (F0 + F1) / 2
            Cm = (C0 + C1) / 2
            Sm, iC = S(Cm)
            dC = C1 - C0
            nn = (dC**2).sum((1, 2))
            corr = np.where(nn > 1e-22, (2 * (W(C1) - W0) - (Sm * dC).sum((1, 2))) / np.maximum(nn, 1e-300), 0)
            Sd = Sm + corr[:, None, None] * dC + dis * mu * dC
            P = np.einsum("eij,ejk->eik", Fm, Sd)
            f = np.zeros(3 * M.n)
            np.add.at(f, M.e[:, :, None] * 3 + np.arange(3), np.einsum("e,eij,eaj->eai", M.v, P, M.g))
            r = m * ((y - x).ravel() * 2 / h / h - 2 / h * v.ravel() - g) + f
            e = np.linalg.norm(r[free]) / max(
                np.linalg.norm(f),
                np.linalg.norm(m * g),
                np.linalg.norm(2 / h * m * v.ravel()),
                np.linalg.norm(2 / h / h * m * (y - x).ravel()),
                1e-300,
            )
            if e < tolerance:
                break
            B = lambda F: np.einsum("eki,eaj->eakij", F, M.g)
            Bm, B1 = B(Fm), B(F1)
            Bs = lambda b: (b + np.swapaxes(b, 3, 4)) / 2
            Bm, B1 = Bs(Bm), Bs(B1)
            lj = la / 2 * np.log(np.linalg.det(Cm))
            K = (
                np.einsum("e,eakij,eij,eblmn,emn->eakbl", M.v * la / 2, Bm, iC, B1, iC)
                + np.einsum("e,eakij,eim,ejn,eblmn->eakbl", M.v * (mu - lj), Bm, iC, iC, B1)
                + np.einsum("e,eai,eij,ebj,kl->eakbl", M.v / 2, M.g, Sd, M.g, np.eye(3))
                + np.einsum("e,eakij,eblij->eakbl", M.v * 2 * dis * mu, Bm, B1)
            )
            A = sp.csr_matrix((K.reshape(-1), (R, Cc)), (3 * M.n,) * 2) + sp.diags(2 * m / h / h)
            dy = np.zeros(3 * M.n)
            dy[free] = splu(A[free][:, free].tocsc()).solve(-r[free])
            y = y + dy.reshape(-1, 3)
            it += 1
        require(e < max(tolerance * 100, 1e-7), "Time step did not converge")
        v = 2 / h * (y - x) - v
        x = y
        worst = max(worst, float(e))
        q = energy(x, v)
        hist.append({"time_s": (s + 1) * h, "strain_J": q[0], "kinetic_J": q[1], "potential_J": q[2]})
    E1 = sum(energy(x, v))
    return {
        "position": x,
        "velocity": v,
        "history": hist,
        "energy_change_J": E1 - E0,
        "energy_start_J": E0,
        "angular_momentum_change": np.cross(x, m.reshape(-1, 3) * v).sum(0) - mom0,
        "newton_iterations": it,
        "largest_residual": worst,
    }


def convergence_study(young_Pa=1.0, poisson=0.3, divisions=(2, 4, 8)):
    """Manufactured solution in 3D elasticity: observed order has to approach two in the displacement."""
    la, mu = young_Pa * poisson / (1 + poisson) / (1 - 2 * poisson), young_Pa / 2 / (1 + poisson)
    pi = math.pi
    U = lambda x: np.stack([np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1]) * np.sin(pi * x[:, 2])] * 3, 1) * [1, 0.5, -0.3]
    err = []

    def body(x):
        s, c = np.sin(pi * x), np.cos(pi * x)
        a = np.array([1, 0.5, -0.3])
        b = s.prod(1)
        H = np.zeros((len(x), 3, 3))
        for i in range(3):
            for j in range(3):
                H[:, i, j] = -pi * pi * b if i == j else pi * pi * c[:, i] * c[:, j] * s[:, 3 - i - j]
        return -(mu * np.einsum("nii->n", H)[:, None] * a + (la + mu) * np.einsum("nij,j->ni", H, a))

    for n in divisions:
        g = box_mesh([1, 1, 1], [n] * 3)
        M = Mesh(g["nodes"], g["elements"])
        K = M.elastic(young_Pa, poisson)
        q = 0.58541020
        w = 0.13819660
        f = np.zeros(3 * M.n)
        for i in range(4):
            N = np.full(4, w)
            N[i] = q
            x = np.einsum("a,eai->ei", N, M.x[M.e])
            F = body(x)
            np.add.at(f, M.e[:, :, None] * 3 + np.arange(3), np.einsum("e,a,ei->eai", M.v / 4, N, F))
        ed = np.any((M.x < 1e-12) | (M.x > 1 - 1e-12), 1)
        free = np.where(~np.repeat(ed, 3))[0]
        u = _solve(K, f, free)
        e = u.reshape(-1, 3) - U(M.x)
        m = M.lump(1.0)
        err.append(math.sqrt((m[:, None] * e**2).sum()))
    return {
        "divisions": list(divisions),
        "l2_error": err,
        "observed_order": [
            math.log(a / b) / math.log(q / p) for a, b, p, q in zip(err, err[1:], divisions, divisions[1:])
        ],
    }
