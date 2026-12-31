"""Wave 3: solvers for the remaining blocked generated (800-set) families.

Quantum hydrodynamics (Madelung / Bohm)
    rho_t + div(rho u) = 0,   u_t + (u.grad) u = -grad(V + Q)/m,   Q = -(hbar^2/2m) lap(sqrt rho)/sqrt rho.
    Solved in its exactly equivalent wavefunction form psi = sqrt(rho) exp(iS) (irrotational flow, rho > 0),
    which removes the 1/sqrt(rho) singularity of Q. Verified by
      * MMS on psi (order and error), norm (mass) conservation;
      * the discrete local continuity equation rho_t + div J = 0 with an antisymmetric probability current,
        satisfied to round-off (this is the hydrodynamic mass equation at discrete level);
      * analytic Bohm potential of an eigenstate (Q = E, constant) with its convergence order.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as _spla

from kernels.engineering.field_models import variants as _V
from kernels.engineering.field_models.mesh import NETWORK_WEIGHTS, build, default_levels, observed_order
from kernels.engineering.field_models.quantum_engine import (
    Schrodinger,
    exact_psi,
    schrodinger_conservation,
    schrodinger_mms,
    stiffness,
)


def _chk(v, lim, kind="le"):
    v = float(v)
    ok = (v <= lim) if kind == "le" else (v >= lim)
    return {"value": v, "limit": lim, "kind": kind, "pass": bool(ok and np.isfinite(v))}


QHD_FAMILY = "schrodinger_potential"  # V(x) = V0 sum cos(2 pi x_k); D = hbar^2/2m follows the variant law


def _antisym_current(m, psi, w):
    """Face probability current F_f = -2 w_f Im(conj(psi_L) psi_R) (per unit time); divergence by bincount."""
    F = -2 * w * np.imag(np.conj(psi[m.L]) * psi[m.R])
    return np.bincount(m.L, F, m.n) - np.bincount(m.R, F, m.n)


def qhd_continuity(geometry, variant, p=None, n=None, T=0.1):
    """Max local residual of V (rho^{n+1} - rho^n) - dt div J(psi^{n+1/2}) over a Neumann run (no source)."""
    m = build(geometry, n or default_levels(geometry)[1])
    s = Schrodinger(QHD_FAMILY, m, variant, p, dirichlet=False)
    psi = exact_psi(geometry)(m.X, 0.0)
    dt = 0.5 * m.h
    steps = int(round(T / dt))
    worst, scale = 0.0, 0.0
    for k in range(steps):
        K, Db = s._K(psi)
        if variant == "nonlinear":
            pred = s._cn(psi, k * dt, dt, K, Db)
            K, Db = s._K(0.5 * (psi + pred))
        new = s._cn(psi, k * dt, dt, K, Db)
        mid = 0.5 * (psi + new)
        # face weights of the operator actually used (off-diagonal of K)
        w = -np.asarray(K[m.L, m.R]).ravel()
        lhs = m.V * (np.abs(new) ** 2 - np.abs(psi) ** 2)
        rhs = dt * _antisym_current(m, mid, w)
        worst = max(worst, float(np.abs(lhs - rhs).max()))
        scale = max(scale, float(np.abs(lhs).max()))
        psi = new
    return worst / max(scale, 1e-300)


def qhd_bohm_eigenstate(geometry, p=None):
    """Dirichlet eigenmode prod sin(pi x_k): Q = -D lap(sqrt rho)/sqrt rho = D d pi^2 exactly.
    Discrete Q_i = (K a)_i / (V_i a_i) with a = |psi| after time stepping; returns finest error and order."""
    D0 = (p or {}).get("D0", 0.05)
    dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    errs, hs = [], []
    for n in default_levels(geometry):
        m = build(geometry, n)
        s = Schrodinger(
            QHD_FAMILY, m, "constant", {**(p or {}), "V0": 0.0}, exact=lambda X, t: np.zeros(X.shape[0], complex)
        )
        mode = np.prod(np.sin(np.pi * m.X[:, :dim]), axis=1).astype(complex)
        r = s.run(mode, 0.2, dt=0.25 * m.h)
        a = np.abs(r["psi"])
        K = stiffness(m, np.full(m.L.size, D0), np.full(m.B.size, D0), True)
        Q = (K @ a) / (m.V * a)
        errs.append(float(np.sqrt(np.sum(m.V * (Q - D0 * dim * np.pi**2) ** 2) / m.V.sum())))
        hs.append(m.h)
    return errs[-1] / (D0 * dim * np.pi**2), observed_order(errs, hs)


def qhd_verify(geometry, variant, p=None):
    mms = schrodinger_mms(QHD_FAMILY, geometry, variant, p)
    cons = schrodinger_conservation(QHD_FAMILY, geometry, variant, p)
    out = {
        "analytic_manufactured_solution_error": _chk(mms["finest_error"], 1e-3),
        "convergence_order": _chk(mms["order"], 1.6, "ge"),
        "mass_conservation_drift": _chk(cons["relative_drift"], 1e-12),
        "local_continuity_balance_discrete_current": _chk(qhd_continuity(geometry, variant, p), 1e-11),
    }
    if geometry != "network" and variant == "constant":
        e, o = qhd_bohm_eigenstate(geometry, p)
        out["analytic_bohm_potential_eigenstate"] = _chk(e, 2e-2)
        out["bohm_potential_convergence_order"] = _chk(o, 1.6, "ge")
    return out


# ====================================================================== coupled thermoelasticity
"""Linear coupled (Biot) thermoelasticity, unknowns displacement u (d components) and temperature T:
    rho u_tt = mu lap u + (lam + mu) grad div u - gamma grad T,          gamma = (3 lam + 2 mu) alpha
    c T_t    = div(k grad T) - gamma T0 div u_t,                          k = k0 * g(variant)
Box geometries: node-based second-order central differences, Dirichlet data, RK4.
Network: longitudinal (collinear-bar) thermoelastic star, cell-centred FV on the shared mesh, Kirchhoff force and
heat-flux balance at the junction; traction-free / insulated leaves for the conservation run.
"""

TE = dict(rho=1.0, lam=1.0, mu=0.5, gamma=0.3, c=1.0, k0=0.1, T0=1.0)
_HD = 1e-3


def _dn(f, X, a, h=_HD):
    def sh(s):
        Y = X.copy()
        Y[:, a] += s * h
        return f(Y)

    return (-sh(2) + 8 * sh(1) - 8 * sh(-1) + sh(-2)) / (12 * h)


def _dt(f, t, h=1e-3):
    return (-f(t + 2 * h) + 8 * f(t + h) - 8 * f(t - h) + f(t - 2 * h)) / (12 * h)


def te_exact(dim):
    def u(X, t, i):
        s = np.ones(X.shape[0])
        for a in range(dim):
            s = s * np.sin(np.pi * X[:, a] + 0.3 * a + 0.2 * i + 0.1)
        return (0.1 + 0.05 * i) * np.cos(1.3 * t) * s

    def T(X, t):
        s = np.ones(X.shape[0])
        for a in range(dim):
            s = s * np.cos(np.pi * X[:, a] + 0.2 * a)
        return 1.0 + 0.3 * np.exp(-t) * s

    return u, T


def te_kmult(variant, T, X, dim, p=None):
    return _V.multiplier(variant, T, X, dim, True, p)


def te_sources(dim, variant, p=None):
    q = {**TE, **(p or {})}
    u, T = te_exact(dim)

    def Su(X, t, i):
        utt = _dt(lambda s: _dt(lambda r: u(X, r, i), s), t)
        lap = sum(_dn(lambda Y, a=a: _dn(lambda Z: u(Z, t, i), Y, a), X, a) for a in range(dim))
        gdiv = sum(_dn(lambda Y, j=j: _dn(lambda Z: u(Z, t, j), Y, j), X, i) for j in range(dim))
        return q["rho"] * utt - q["mu"] * lap - (q["lam"] + q["mu"]) * gdiv + q["gamma"] * _dn(lambda Z: T(Z, t), X, i)

    def ST(X, t):
        Tt = _dt(lambda s: T(X, s), t)
        div = sum(
            _dn(lambda Y, a=a: te_kmult(variant, T(Y, t), Y, dim, q) * q["k0"] * _dn(lambda Z: T(Z, t), Y, a), X, a)
            for a in range(dim)
        )
        divut = sum(_dn(lambda Z, a=a: _dt(lambda s: u(Z, s, a), t), X, a) for a in range(dim))
        return q["c"] * Tt - div + q["gamma"] * q["T0"] * divut

    return Su, ST


class ThermoelasticBox:
    def __init__(self, dim, n, variant, p=None, periodic=False, source=True):
        self.dim, self.var, self.periodic = dim, variant, periodic
        self.q = {**TE, **(p or {})}
        N = n if periodic else n + 1
        self.h = 1.0 / n
        ax = np.arange(N) * self.h
        grids = np.meshgrid(*([ax] * dim), indexing="ij")
        self.shape = grids[0].shape
        self.X = np.stack([g.ravel() for g in grids], 1)
        self.interior = np.ones(self.shape, bool)
        if not periodic:
            for a in range(dim):
                sl = [slice(None)] * dim
                sl[a] = 0
                self.interior[tuple(sl)] = False
                sl[a] = -1
                self.interior[tuple(sl)] = False
        self.ue, self.Te = te_exact(dim)
        self.src = te_sources(dim, variant, p) if source else None
        self._src_cache: dict = {}

    def _source_cached(self, t):
        """MMS source at time t (RK4 stages share times; t + h is reused by the next step)."""
        key = round(t, 13)
        if key not in self._src_cache:
            if len(self._src_cache) > 4:
                self._src_cache.clear()
            Su = [self._r(self.src[0](self.X, t, i)) for i in range(self.dim)]
            self._src_cache[key] = (Su, self._r(self.src[1](self.X, t)))
        return self._src_cache[key]

    def _r(self, f):
        return f.reshape(self.shape)

    def _D(self, f, a):
        return (np.roll(f, -1, a) - np.roll(f, 1, a)) / (2 * self.h)

    def _D2(self, f, a):
        return (np.roll(f, -1, a) - 2 * f + np.roll(f, 1, a)) / self.h**2

    def rhs(self, U, Vv, T, t):
        q, d = self.q, self.dim
        sum(self._D(U[a], a) for a in range(d))
        _dU, dV = [], []
        for i in range(d):
            lap = sum(self._D2(U[i], a) for a in range(d))
            gdiv = sum((self._D2(U[i], i) if j == i else self._D(self._D(U[j], j), i)) for j in range(d))
            acc = (q["mu"] * lap + (q["lam"] + q["mu"]) * gdiv - q["gamma"] * self._D(T, i)) / q["rho"]
            dV.append(acc)
        kn = q["k0"] * self._r(te_kmult(self.var, T.ravel(), self.X, d, q))
        heat = 0.0
        for a in range(d):
            kf = 0.5 * (kn + np.roll(kn, -1, a))
            flux = kf * (np.roll(T, -1, a) - T) / self.h
            heat = heat + (flux - np.roll(flux, 1, a)) / self.h
        divv = sum(self._D(Vv[a], a) for a in range(d))
        dT = (heat - q["gamma"] * q["T0"] * divv) / q["c"]
        if self.src is not None:
            for i in range(d):
                dV[i] = dV[i] + self._source_cached(t)[0][i] / q["rho"]
            dT = dT + self._source_cached(t)[1] / q["c"]
        return [v.copy() for v in Vv], dV, dT

    def _bc(self, U, Vv, T, t):
        if self.periodic:
            return
        b = ~self.interior
        for i in range(self.dim):
            U[i][b] = self._r(self.ue(self.X, t, i))[b]
            Vv[i][b] = self._r(_dt(lambda s: self.ue(self.X, s, i), t))[b]  # noqa: B023 -- closure is consumed within this iteration (reviewed)
        T[b] = self._r(self.Te(self.X, t))[b]

    def initial(self):
        U = [self._r(self.ue(self.X, 0.0, i)) for i in range(self.dim)]
        Vv = [self._r(_dt(lambda s, i=i: self.ue(self.X, s, i), 0.0)) for i in range(self.dim)]
        return U, Vv, self._r(self.Te(self.X, 0.0))

    def run(self, T_end, cfl=0.25, state=None):
        U, Vv, T = state or self.initial()
        dt0 = cfl * self.h / np.sqrt((self.q["lam"] + 2 * self.q["mu"]) / self.q["rho"])
        dt0 = min(dt0, 0.2 * self.h**2 * self.q["c"] / (self.q["k0"] * 2.0 * self.dim))
        n = int(np.ceil(T_end / dt0))
        h = T_end / n
        t = 0.0

        def add(S, K, c):
            return ([a + c * b for a, b in zip(S[0], K[0])], [a + c * b for a, b in zip(S[1], K[1])], S[2] + c * K[2])

        S = (U, Vv, T)
        for _ in range(n):
            k1 = self.rhs(*S, t)
            s2 = add(S, k1, h / 2)
            self._bc(*s2, t + h / 2)
            k2 = self.rhs(*s2, t + h / 2)
            s3 = add(S, k2, h / 2)
            self._bc(*s3, t + h / 2)
            k3 = self.rhs(*s3, t + h / 2)
            s4 = add(S, k3, h)
            self._bc(*s4, t + h)
            k4 = self.rhs(*s4, t + h)
            S = (
                [a + h / 6 * (b + 2 * c_ + 2 * d_ + e) for a, b, c_, d_, e in zip(S[0], k1[0], k2[0], k3[0], k4[0])],
                [a + h / 6 * (b + 2 * c_ + 2 * d_ + e) for a, b, c_, d_, e in zip(S[1], k1[1], k2[1], k3[1], k4[1])],
                S[2] + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
            )
            t += h
            self._bc(*S, t)
        return S, n


def te_box_mms(dim, variant, p=None, levels=None, T_end=0.2):
    levels = levels or {1: (16, 32, 64), 2: (8, 16, 32), 3: (6, 12, 24)}[dim]
    errs, hs = [], []
    for n in levels:
        s = ThermoelasticBox(dim, n, variant, p)
        (U, Vv, T), _ = s.run(T_end)
        e2 = sum(np.mean((U[i].ravel() - s.ue(s.X, T_end, i)) ** 2) for i in range(dim))
        e2 += np.mean((T.ravel() - s.Te(s.X, T_end)) ** 2)
        errs.append(float(np.sqrt(e2)))
        hs.append(s.h)
    return errs[-1], observed_order(errs, hs)


def te_dispersion_roots(q_wave, p=None):
    q = {**TE, **(p or {})}
    E = q["lam"] + 2 * q["mu"]
    # (rho s^2 + E q^2)(c s + k q^2) + q^2 gamma^2 T0 s = 0
    a = [
        q["rho"] * q["c"],
        q["rho"] * q["k0"] * q_wave**2,
        E * q_wave**2 * q["c"] + q_wave**2 * q["gamma"] ** 2 * q["T0"],
        E * q["k0"] * q_wave**4,
    ]
    return np.roots(a)


def te_periodic_checks(dim, p=None, n=32, T_end=1.0):
    """Periodic, source-free run: exact momentum conservation, and the 1D plane-wave mode along x compared with
    the coupled thermoelastic dispersion relation (decay rate of the slowest thermal mode, exact eigenvector)."""
    q = {**TE, **(p or {})}
    s = ThermoelasticBox(dim, n, "constant", p, periodic=True, source=False)
    rng = np.random.default_rng(0)
    U = [s._r(0.01 * rng.normal(size=s.X.shape[0])) for _ in range(dim)]
    Vv = [s._r(0.01 * rng.normal(size=s.X.shape[0])) for _ in range(dim)]
    T = s._r(1.0 + 0.01 * rng.normal(size=s.X.shape[0]))
    P0 = [float(v.sum()) for v in Vv]
    (U1, V1, T1), _ = s.run(T_end, state=(U, Vv, T))
    mom = max(abs(float(V1[i].sum()) - P0[i]) for i in range(dim)) * s.h**dim
    heat = abs(float(T1.sum()) - float(T.sum())) * s.h**dim  # heat content (div u_t term integrates to 0)
    # analytic mode: real thermal root s_th of the cubic; eigenvector (U, Theta) with u = U sin(kx), T - 1 = Th cos(kx)
    kq = 2 * np.pi
    errs = []
    for nn in (16, 32):
        sb = ThermoelasticBox(dim, nn, "constant", p, periodic=True, source=False)
        np.sin(kq * sb.h) / sb.h  # central-difference modified wavenumber
        (2 - 2 * np.cos(kq * sb.h)) / sb.h**2
        r = te_dispersion_roots(kq, p)
        sth = float(r[np.argmin(np.abs(r.imag))].real)
        E = q["lam"] + 2 * q["mu"]
        x = sb.X[:, 0]
        Uamp = q["gamma"] * kq / (q["rho"] * sth**2 + E * kq**2)  # u = Re(U e^{iqx}), U = -i q gamma/(rho s^2 + E q^2)
        Ua = [sb._r(Uamp * np.sin(kq * x))] + [sb._r(0 * x) for _ in range(dim - 1)]
        Va = [sth * a for a in Ua]
        Ta = sb._r(1.0 + np.cos(kq * x))
        (Ub, Vb, Tb), _ = sb.run(0.5, state=(Ua, Va, Ta))
        ex = 1.0 + np.exp(sth * 0.5) * np.cos(kq * x)
        errs.append(float(np.sqrt(np.mean((Tb.ravel() - ex) ** 2))))
    return mom, heat, errs[-1], float(np.log2(errs[0] / errs[1]))


# --------------------------------------------------------------- network (longitudinal bars)
def te_net_exact():
    from kernels.engineering.field_models.scalar_engine import exact_network

    fu, fT = exact_network(0), exact_network(1)
    return (lambda X, t: 0.1 * np.cos(1.3 * t) * fu(X, 0.0)), (lambda X, t: 1.0 + 0.3 * np.exp(-t) * fT(X, 0.0))


class ThermoelasticNetwork:
    def __init__(self, n, variant, p=None, source=True, free=False):
        self.m = build("network", n)
        self.var = variant
        self.free = free
        self.q = {**TE, **(p or {})}
        self.ue, self.Te = te_net_exact()
        self.src = self._sources() if source else None
        self._src_cache: dict = {}

    def _sources(self):
        q = self.q
        ue, Te = self.ue, self.Te

        def raw(X, t):
            utt = _dt(lambda s: _dt(lambda r: ue(X, r), s), t)
            E = q["lam"] + 2 * q["mu"]
            Su = q["rho"] * utt - _dn(lambda Y: E * _dn(lambda Z: ue(Z, t), Y, 0) - q["gamma"] * Te(Y, t), X, 0)
            ST = (
                q["c"] * _dt(lambda s: Te(X, s), t)
                - _dn(lambda Y: q["k0"] * te_kmult(self.var, Te(Y, t), Y, 1, q) * _dn(lambda Z: Te(Z, t), Y, 0), X, 0)
                + q["gamma"] * q["T0"] * _dn(lambda Z: _dt(lambda s: ue(Z, s), t), X, 0)
            )
            return Su, ST

        def net(X, t):
            Su, ST = raw(X, t)
            j = np.where(X[:, 2] < 0)[0]
            if j.size:
                au, aT = 0, 0
                for e in range(3):
                    Y = X[j].copy()
                    Y[:, 2] = e
                    Y[:, 1] = NETWORK_WEIGHTS[e]
                    a, b = raw(Y, t)
                    au = au + a
                    aT = aT + b
                Su[j] = au / 3
                ST[j] = aT / 3
            return Su, ST

        return net

    def rhs(self, u, v, T, t):
        m, q = self.m, self.q
        E = q["lam"] + 2 * q["mu"]

        # gradient (junction-consistent) form of the coupling terms: per face side A (phi_f - phi_i);
        # junction conditions: continuity of u, T; sum_e E u_s = 0; sum_e k T_s = 0.
        def side_grad(phi, phib=None):
            pf = 0.5 * (phi[m.L] + phi[m.R])
            g = np.bincount(m.L, m.A * (pf - phi[m.L]), m.n) - np.bincount(m.R, m.A * (pf - phi[m.R]), m.n)
            if phib is not None and m.B.size:
                g += np.bincount(m.B, m.AB * (phib - phi[m.B]), m.n)
            return g

        F = m.A * E * (u[m.R] - u[m.L]) / m.d
        acc = np.bincount(m.L, F, m.n) - np.bincount(m.R, F, m.n)
        kc = q["k0"] * te_kmult(self.var, T, m.X, 1, q)
        kf = 0.5 * (kc[m.L] + kc[m.R])
        H = m.A * kf * (T[m.R] - T[m.L]) / m.d
        heat = np.bincount(m.L, H, m.n) - np.bincount(m.R, H, m.n)
        if not self.free and m.B.size:  # Dirichlet leaves (exact data) for MMS
            ub, Tb = self.ue(m.XB, t), self.Te(m.XB, t)
            vb = _dt(lambda s: self.ue(m.XB, s), t)
            acc += np.bincount(m.B, m.AB * E * (ub - u[m.B]) / m.dB, m.n)
            heat += np.bincount(m.B, m.AB * kc[m.B] * (Tb - T[m.B]) / m.dB, m.n)
            acc -= q["gamma"] * side_grad(T, Tb)
            divv = side_grad(v, vb)
        else:  # traction-free / insulated leaves
            acc -= q["gamma"] * side_grad(T, T[m.B])
            divv = side_grad(v, v[m.B])
        acc = acc / (m.V * q["rho"])
        dT = (heat / m.V - q["gamma"] * q["T0"] * divv / m.V) / q["c"]
        if self.src is not None:
            key = round(t, 13)
            if key not in self._src_cache:
                if len(self._src_cache) > 4:
                    self._src_cache.clear()
                self._src_cache[key] = self.src(m.X, t)
            Su, ST = self._src_cache[key]
            acc += Su / q["rho"]
            dT += ST / q["c"]
        return v.copy(), acc, dT

    def run(self, T_end, state=None):
        m = self.m
        u = self.ue(m.X, 0.0)
        v = _dt(lambda s: self.ue(m.X, s), 0.0)
        T = self.Te(m.X, 0.0)
        if state is not None:
            u, v, T = state
        dt0 = min(0.25 * m.h / np.sqrt(2.0), 0.2 * m.h**2 / (self.q["k0"] * 2.0))
        n = int(np.ceil(T_end / dt0))
        h = T_end / n
        t = 0.0
        S = (u, v, T)
        for _ in range(n):
            k1 = self.rhs(*S, t)
            k2 = self.rhs(*[a + h / 2 * b for a, b in zip(S, k1)], t + h / 2)
            k3 = self.rhs(*[a + h / 2 * b for a, b in zip(S, k2)], t + h / 2)
            k4 = self.rhs(*[a + h * b for a, b in zip(S, k3)], t + h)
            S = tuple(a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(S, k1, k2, k3, k4))
            t += h
        return S


def te_network_checks(variant, p=None, T_end=0.2):
    errs, hs = [], []
    for n in (16, 32, 64):
        s = ThermoelasticNetwork(n, variant, p)
        u, v, T = s.run(T_end)
        e = np.sqrt(np.sum(s.m.V * ((u - s.ue(s.m.X, T_end)) ** 2 + (T - s.Te(s.m.X, T_end)) ** 2)) / s.m.V.sum())
        errs.append(float(e))
        hs.append(s.m.h)
    # uncoupled limit (gamma = 0), free/insulated leaves: momentum and heat content conserved exactly
    sf = ThermoelasticNetwork(32, variant, {**(p or {}), "gamma": 0.0}, source=False, free=True)
    rng = np.random.default_rng(1)
    st = (0.01 * rng.normal(size=sf.m.n), 0.01 * rng.normal(size=sf.m.n), 1 + 0.01 * rng.normal(size=sf.m.n))
    P0, H0 = float((sf.m.V * st[1]).sum()), float((sf.m.V * st[2]).sum())
    u1, v1, T1 = sf.run(0.5, state=st)
    drift = abs(float((sf.m.V * v1).sum()) - P0) / max(abs(P0), 1e-12) + abs(float((sf.m.V * T1).sum()) - H0) / H0
    return errs[-1], observed_order(errs, hs), drift


def thermoelastic_verify(geometry, variant, p=None):
    if geometry == "network":
        e, o, mom = te_network_checks(variant, p)
        return {
            "analytic_manufactured_solution_error": _chk(e, 1e-3),
            "convergence_order": _chk(o, 1.6, "ge"),
            "momentum_heat_conservation_uncoupled_limit": _chk(mom, 1e-11),
        }
    dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    e, o = te_box_mms(dim, variant, p)
    out = {"analytic_manufactured_solution_error": _chk(e, 1e-3), "convergence_order": _chk(o, 1.6, "ge")}
    if variant == "constant":
        mom, heat, de, do = te_periodic_checks(dim, p, n={1: 32, 2: 16, 3: 8}[dim])
        out["momentum_conservation_drift"] = _chk(mom, 1e-13)
        out["heat_content_conservation_drift"] = _chk(heat, 1e-13)
        out["analytic_coupled_dispersion_thermal_mode"] = _chk(de, 2e-2)
        out["dispersion_mode_convergence_order"] = _chk(do, 1.6, "ge")
    return out


# ====================================================================== quantum Boltzmann (Fermi-Dirac BGK)
"""Quantum kinetic equation for fermions on periodic x in [0,1)^d, velocity v in [-Vm, Vm)^d (hbar = m = 1):
    f_t + v . grad_x f = (F_FD[mu, u, T] - f) / tau,    F_FD = 1 / (exp((|v - u|^2/2 - mu)/T) + 1)
The Uehling-Uhlenbeck collision integral is represented by its relaxation-time (quantum BGK) form; the local
equilibrium (mu, u, T) is fitted by Newton so that the DISCRETE density, momentum and energy of F_FD equal those
of f, which makes the collision step conserve them to round-off. Strang splitting: exact spectral free streaming
and exact exponential relaxation. tau follows the variant law (linear in x, nonlinear in local density,
temperature-dependent in local T, stochastic seeded field)."""


class QuantumBGK:
    def __init__(self, dim, nx, nv, variant, p=None):
        self.dim, self.nx, self.nv, self.var = dim, nx, nv, variant
        self.p = {"Vm": 6.0, "tau0": 0.2, "beta": 0.5, "Ea": 0.5, "sigma": 0.3, "seed": 7, **(p or {})}
        Vm = self.p["Vm"]
        self.x = np.arange(nx) / nx
        self.v = (np.arange(nv) - nv // 2 + 0.5) * (2 * Vm / nv)
        self.dv = 2 * Vm / nv
        self.kx = 2 * np.pi * np.fft.fftfreq(nx, 1 / nx)
        # odd/even safety: the Nyquist mode of an even grid has no Hermitian partner, so its phase-shift is not
        # a real operation; it is removed (2/3-type filtering of a single mode) to keep streaming a group.
        self.keep = np.ones(nx)
        if nx % 2 == 0:
            self.keep[nx // 2] = 0.0
        d = dim
        self.vax = tuple(range(d, 2 * d))
        self.V = [self.v.reshape([1] * (d + k) + [nv] + [1] * (d - k - 1)) for k in range(d)]
        self.V2 = sum(Vk**2 for Vk in self.V)

    # ---- moments and equilibrium
    def moments(self, f):
        w = self.dv**self.dim
        n = f.sum(axis=self.vax) * w
        mom = [(f * Vk).sum(axis=self.vax) * w for Vk in self.V]
        E = (f * 0.5 * self.V2).sum(axis=self.vax) * w
        return n, mom, E

    def fd(self, mu, u, T):
        d = self.dim
        ex = lambda a: a.reshape(a.shape + (1,) * d)
        c2 = sum((Vk - ex(uk)) ** 2 for Vk, uk in zip(self.V, u))
        z = np.clip((0.5 * c2 - ex(mu)) / ex(T), -700, 700)
        return 1.0 / (np.exp(z) + 1.0)

    def equilibrium(self, f, guess=None, tol=1e-14, it=60):
        d = self.dim
        w = self.dv**d
        n, mom, E = self.moments(f)
        target = np.stack([n] + mom + [E], -1)
        if guess is None:
            u = [mk / n for mk in mom]
            T = np.maximum((2 * E / n - sum(uk * uk for uk in u)) / d, 0.05)
            mu = T * np.log(np.maximum(n / (2 * np.pi * T) ** (d / 2), 1e-12))
        else:
            mu, u, T = guess
        ex = lambda a: a.reshape(a.shape + (1,) * d)
        for _ in range(it):
            F = self.fd(mu, u, T)
            g = F * (1 - F)
            c = [Vk - ex(uk) for Vk, uk in zip(self.V, u)]
            eps = 0.5 * sum(ck * ck for ck in c) - ex(mu)
            dF = [g / ex(T)] + [g * ck / ex(T) for ck in c] + [g * eps / ex(T) ** 2]  # d/d(mu, u_k, T)
            phis = [1.0] + list(self.V) + [0.5 * self.V2]
            cur = np.stack([(F * ph).sum(axis=self.vax) * w for ph in phis], -1)
            J = np.stack([np.stack([(dFj * ph).sum(axis=self.vax) * w for dFj in dF], -1) for ph in phis], -2)
            r = target - cur
            if np.abs(r).max() <= tol * max(1.0, np.abs(target).max()):
                break
            step = np.linalg.solve(J, r[..., None])[..., 0]
            mu = mu + step[..., 0]
            u = [uk + step[..., 1 + k] for k, uk in enumerate(u)]
            T = np.maximum(T + step[..., -1], 1e-3)
        return self.fd(mu, u, T), (mu, u, T)

    def tau(self, f, T):
        q = self.p
        d = self.dim
        if self.var == "constant":
            t = np.full(f.shape[:d], q["tau0"])
        elif self.var == "linear":
            X = np.meshgrid(*([self.x] * d), indexing="ij")
            t = q["tau0"] * (1 + q["beta"] * sum(X) / d)
        elif self.var == "nonlinear":
            n = self.moments(f)[0]
            t = q["tau0"] * (1 + q["beta"] * n * n)
        elif self.var == "temperature_dependent":
            t = q["tau0"] * np.exp(q["Ea"] * (1 - 1 / np.maximum(T, 1e-3)))
        elif self.var == "stochastic":
            from kernels.engineering.field_models.variants import random_field

            X = np.stack([a.ravel() for a in np.meshgrid(*([self.x] * d), indexing="ij")], 1)
            t = q["tau0"] * np.exp(q["sigma"] * random_field(X, d, int(q["seed"]))).reshape(f.shape[:d])
        else:
            raise ValueError(self.var)
        return t

    def stream(self, f, dt):
        for k in range(self.dim):
            sh = [1] * (2 * self.dim)
            sh[k] = self.nx
            f = np.fft.ifft(
                np.fft.fft(f, axis=k) * self.keep.reshape(sh) * np.exp(-1j * self.kx.reshape(sh) * self.V[k] * dt),
                axis=k,
            ).real
        return f

    def collide(self, f, dt, guess=None):
        F, par = self.equilibrium(f, guess)
        t = self.tau(f, par[2]).reshape(f.shape[: self.dim] + (1,) * self.dim)
        return F + (f - F) * np.exp(-dt / t), par

    def run(self, f, T_end, dt, collide=True):
        n = max(1, int(round(T_end / dt)))
        h = T_end / n
        par = None
        for _ in range(n):
            f = self.stream(f, 0.5 * h)
            if collide:
                f, par = self.collide(f, h, par)
            f = self.stream(f, 0.5 * h)
        return f

    def initial(self):
        d = self.dim
        X = np.meshgrid(*([self.x] * d), indexing="ij")
        mu = 0.5 + 0.4 * np.prod([np.cos(2 * np.pi * Xk) for Xk in X], axis=0)
        T = np.full_like(mu, 1.0)
        a = 1.2
        u1 = [np.full_like(mu, a)] + [np.zeros_like(mu) for _ in range(d - 1)]
        u2 = [np.full_like(mu, -a)] + [np.zeros_like(mu) for _ in range(d - 1)]
        return 0.5 * (self.fd(mu, u1, T) + self.fd(mu, u2, T))  # two-stream, 0 < f < 1

    def entropy(self, f):
        g = np.clip(f, 1e-300, 1 - 1e-16)
        return float(-(g * np.log(g) + (1 - g) * np.log1p(-g)).sum())


QB_GRID = {1: (32, 48), 2: (16, 24), 3: (8, 12)}


def qboltzmann_verify(geometry, variant, p=None, T_end=0.4):
    dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    nx, nv = QB_GRID[dim]
    s = QuantumBGK(dim, nx, nv, variant, p)
    f0 = s.initial()
    n0, m0, E0 = s.moments(f0)
    fT = s.run(f0, T_end, T_end / 16)
    n1, m1, E1 = s.moments(fT)
    w = (1 / nx) ** dim
    drift = (
        abs((n1 - n0).sum()) * w / (n0.sum() * w)
        + sum(abs((a - b).sum()) * w for a, b in zip(m1, m0))
        + abs((E1 - E0).sum()) * w / (E0.sum() * w)
    )
    out = {
        "mass_momentum_energy_conservation_drift": _chk(drift, 1e-11),
        "pauli_bound_0_le_f_le_1": _chk(max(-fT.min(), fT.max() - 1.0), 1e-10),
    }
    # local conservation of the collision step and the H-theorem (quantum entropy non-decreasing)
    Fc, _ = s.collide(f0, 0.05)
    a, b, c = s.moments(f0)
    a2, b2, c2 = s.moments(Fc)
    out["collision_local_conservation"] = _chk(
        max(np.abs(a2 - a).max(), max(np.abs(x - y).max() for x, y in zip(b2, b)), np.abs(c2 - c).max()), 1e-11
    )
    S, f = [], f0
    for _ in range(6):
        f, _ = s.collide(f, 0.05)
        S.append(s.entropy(f))
    out["h_theorem_entropy_nondecreasing"] = _chk(-min(np.diff([s.entropy(f0)] + S)), 1e-9)
    # time order of the Strang splitting (self-convergence)
    ref = s.run(f0, 0.2, 0.2 / 64)
    errs = [float(np.abs(s.run(f0, 0.2, 0.2 / k) - ref).max()) for k in (4, 8, 16)]
    out["time_convergence_order"] = _chk(observed_order(errs, [1 / 4, 1 / 8, 1 / 16]), 1.8, "ge")
    if variant == "constant":
        # analytic: spatially homogeneous relaxation f = F + (f0 - F) exp(-t/tau) (moments of f are invariant)
        sh = QuantumBGK(dim, 1 if dim > 1 else 2, nv, "constant", p)
        g0 = sh.initial()[(slice(0, 1),) * dim]
        F, _ = sh.equilibrium(g0)
        t = 0.3
        gt = g0
        for _ in range(7):
            gt, _ = sh.collide(gt, t / 7)
        out["analytic_homogeneous_relaxation"] = _chk(
            np.abs(gt - (F + (g0 - F) * np.exp(-t / sh.p["tau0"]))).max(), 1e-12
        )
        # analytic free streaming (tau -> infinity): f(x, v, t) = f0(x - v t, v), spectral exact
        fs = s.run(f0, 0.25, 0.25, collide=False)
        ex = s.stream(f0, 0.25)
        k0 = s.stream(s.stream(f0, 0.125), 0.125)
        out["analytic_free_streaming_composition"] = _chk(np.abs(fs - ex).max() + np.abs(k0 - ex).max(), 1e-12)
    return out


# ====================================================================== compressible flow on a pipe network
"""Euler equations on a three-pipe star coupled through a 0D junction plenum (volume V_J, well mixed, no
momentum storage: the junction absorbs the momentum flux, as manifold/plenum codes do). Pipe s-coordinate points
away from the junction. Coupling flux at each pipe end = HLLC(ghost, first pipe cell), ghost = (rho_J, u_pipe, p_J):
pressure continuity at the pipe mouth in the limit h -> 0. Mass,
energy (and species) leaving a pipe enter the plenum exactly. Leaves are reflective walls (closed system).
EOS follows the variant (ideal, Noble-Abel, stiffened, thermally perfect, two-species mixture)."""


class EulerNetwork:
    def __init__(self, n, variant, p=None, VJ=0.05, npipe=3):
        from kernels.engineering.field_models.hyperbolic_engine import make_euler

        self.n, self.var, self.VJ, self.np_ = n, variant, VJ, npipe
        self.h = 1.0 / n
        self.s = (np.arange(n) + 0.5) * self.h
        self.eos = make_euler(build("line_1d", 8, periodic=True), variant, p)
        self.mix = variant == "stochastic"

    def _ghost(self, J, U1):
        """Pipe-mouth ghost state: plenum pressure, density (entropy) and composition, pipe velocity.
        Consistent with pressure continuity p(0) = p_J as h -> 0; the flux is subtracted from the plenum, so the
        coupling stays exactly conservative for mass, energy and species."""
        e = self.eos
        pj = e.prim(J[:, None])
        pu = e.prim(U1)
        if self.mix:
            return e.cons(pj[0], pu[1], pj[2], pj[3])
        return e.cons(pj[0], pu[1], pj[2])

    def _wall(self, U):
        G = U.copy()
        G[1] = -G[1]
        return G

    def rhs(self, pipes, J):
        e, h = self.eos, self.h
        dP, dJ = [], np.zeros_like(J)
        for U in pipes:
            Fi, _ = e.hllc(U[:, :-1], U[:, 1:], 0)
            Fj, _ = e.hllc(self._ghost(J, U[:, :1]), U[:, :1], 0)  # plenum ghost (left) | pipe first cell
            Fw, _ = e.hllc(U[:, -1:], self._wall(U[:, -1:]), 0)  # reflective leaf
            Fall = np.concatenate([Fj, Fi, Fw], axis=1)
            dP.append(-(Fall[:, 1:] - Fall[:, :-1]) / h)
            dJ -= Fj[:, 0]
        dJ[1] = 0.0  # plenum stores no momentum
        return dP, dJ / self.VJ

    def total(self, pipes, J):
        tot = sum(U.sum(axis=1) * self.h for U in pipes) + J * self.VJ
        tot = tot.copy()
        tot[1] = 0.0
        return tot

    def run(self, pipes, J, T_end, cfl=0.4, probe=None):
        t, hist = 0.0, []
        while t < T_end - 1e-14:
            smax = max(float(np.max(np.abs(self.eos.prim(U)[1][0]) + self._c(U))) for U in pipes)
            dt = min(cfl * self.h / smax, T_end - t)
            k1 = self.rhs(pipes, J)
            P1 = [U + dt * a for U, a in zip(pipes, k1[0])]
            J1 = J + dt * k1[1]
            k2 = self.rhs(P1, J1)
            pipes = [0.5 * (U + V + dt * a) for U, V, a in zip(pipes, P1, k2[0])]
            J = 0.5 * (J + J1 + dt * k2[1])
            t += dt
            if probe is not None:
                hist.append((t, probe(pipes)))
        return pipes, J, hist

    def _c(self, U):
        pr = self.eos.prim(U)
        return self.eos.sound(pr[0], pr[2], pr[3]) if self.mix else self.eos.sound(pr[0], pr[2])

    def state(self, rho, u, pr, Y=None):
        u = np.atleast_2d(u)
        return self.eos.cons(rho, u, pr, Y) if self.mix else self.eos.cons(rho, u, pr)

    def base(self):
        return (1.0, 0.0, 2.0 if self.var == "nonlinear" else 1.0)


def euler_network_verify(variant, p=None):
    out = {}
    # 1) rest state is preserved exactly (well-balanced plenum coupling)
    net = EulerNetwork(64, variant, p)
    r0, _, p0 = net.base()
    Y = (lambda s: mixture_Y_1d(s)) if net.mix else (lambda s: None)
    mk = lambda rho, u, pr, s: net.state(rho, u, pr, Y(s))
    pipes = [mk(np.full(64, r0), np.zeros(64), np.full(64, p0), net.s) for _ in range(3)]
    J = mk(np.array([r0]), np.zeros(1), np.array([p0]), np.array([0.0]))[:, 0]
    P1, J1, _ = net.run([U.copy() for U in pipes], J.copy(), 0.3)
    if net.mix:  # random composition: pressure and velocity equilibrium must persist (no spurious flow)
        out["rest_state_preserved"] = _chk(max(np.abs(net.eos.prim(a)[1]).max() for a in P1), 1e-10)
    else:
        out["rest_state_preserved"] = _chk(max(np.abs(a - b).max() for a, b in zip(P1, pipes)), 1e-12)
    # 2) closed-network conservation of mass, energy (and species) with a strong pressure disturbance
    pipes = [
        mk(
            np.full(64, r0) * (1 + 0.3 * (k == 0) * np.exp(-(((net.s - 0.5) / 0.1) ** 2))),
            np.zeros(64),
            np.full(64, p0) * (1 + 0.5 * (k == 0) * np.exp(-(((net.s - 0.5) / 0.1) ** 2))),
            net.s,
        )
        for k in range(3)
    ]
    tot0 = net.total(pipes, J)
    P1, J1, _ = net.run(pipes, J.copy(), 1.0)
    tot1 = net.total(P1, J1)
    out["mass_energy_conservation_drift"] = _chk(
        float(np.max(np.abs(tot1 - tot0) / np.maximum(np.abs(tot0), 1e-300))), 1e-12
    )
    out["stable"] = _chk(float(all(np.all(np.isfinite(U)) for U in P1)), 1.0, "ge")
    if net.mix:
        return out
    # 3) analytic small-amplitude acoustics through the plenum: (V/c^2) dpJ/dt = A (2 p_inc - 3 pJ)/c
    c = float(net.eos.sound(np.array([r0]), np.array([p0]))[0])
    eps, s0, w, sp = 1e-4, 0.5, 0.1, 0.3
    Tend = (s0 + sp + 0.4) / c
    tt = np.linspace(0, Tend, 20001)
    dtt = tt[1] - tt[0]
    pinc = lambda t: eps * p0 * np.exp(-(((c * t - s0) / w) ** 2))
    pJ = np.zeros_like(tt)
    for i in range(1, tt.size):
        f = lambda t, y: (2 * pinc(t) - 3 * y) * c / net.VJ
        y = pJ[i - 1]
        t = tt[i - 1]
        k1 = f(t, y)
        k2 = f(t + dtt / 2, y + dtt / 2 * k1)
        k3 = f(t + dtt / 2, y + dtt / 2 * k2)
        k4 = f(t + dtt, y + dtt * k3)
        pJ[i] = y + dtt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    errs, hs = [], []
    for n in (200, 400, 800):
        nt = EulerNetwork(n, variant, p)
        dp = eps * p0 * np.exp(-(((nt.s - s0) / w) ** 2))
        rho = r0 + dp / c**2
        u = -dp / (r0 * c)
        ex_rho = lambda: np.full(n, r0)  # noqa: B023 -- closure is consumed within this iteration (reviewed)
        pipes = [nt.state(rho, u, p0 + dp)] + [nt.state(ex_rho(), np.zeros(n), np.full(n, p0)) for _ in range(2)]
        Jn = nt.state(np.array([r0]), np.zeros(1), np.array([p0]))[:, 0]
        ip = int(sp / nt.h)
        _, _, hist = nt.run(pipes, Jn, Tend, probe=lambda P: float(nt.eos.prim(P[1][:, ip : ip + 1])[2][0]) - p0)  # noqa: B023 -- closure is consumed within this iteration (reviewed)
        th = np.array([a for a, _ in hist])
        ph = np.array([b for _, b in hist])
        ref = np.interp(th - nt.s[ip] / c, tt, pJ, left=0.0)
        errs.append(float(np.max(np.abs(ph - ref)) / np.max(np.abs(ref))))
        hs.append(nt.h)
    out["analytic_plenum_acoustic_transmission"] = _chk(errs[-1], 0.1)
    out["acoustic_convergence_order"] = _chk(observed_order(errs, hs), 0.7, "ge")
    return out


def mixture_Y_1d(s):
    from kernels.engineering.field_models.hyperbolic_engine import mixture_Y

    return mixture_Y(s.reshape(-1, 1), 1)


# ====================================================================== wall-bounded variable-viscosity NS (MAC)
"""Incompressible Navier-Stokes in the unit box with no-slip walls and spatially varying viscosity
    u_t + div(u u) = -grad p + div(nu(x) (grad u + grad u^T)),   div u = 0,
nu(x) = nu0 * g(variant) with the variant laws that vary in x (linear: 1 + beta xbar; temperature_dependent:
exp(Ea (1 - 1/T)), T = 1 + 0.2 xbar) -- the variants the periodic spectral solver cannot represent.
Staggered MAC grid, second-order central operators, Chorin projection (dt ~ h^2 keeps the splitting error at
O(h^2)), sparse LU of the pressure Laplacian."""


def _ns_exact(dim):
    pi = np.pi

    def vel(X, t, k):
        x, y = X[:, 0], X[:, 1]
        g = np.sin(pi * X[:, 2]) ** 2 if dim == 3 else 1.0
        # psi = sin^2(pi x) sin^2(pi y) / pi (O(1) velocity amplitude): u = psi_y, v = -psi_x
        if k == 0:
            return np.cos(t) * np.sin(pi * x) ** 2 * 2 * np.sin(pi * y) * np.cos(pi * y) * g
        if k == 1:
            return -np.cos(t) * 2 * np.sin(pi * x) * np.cos(pi * x) * np.sin(pi * y) ** 2 * g
        return np.zeros(X.shape[0])

    def pres(X, t):
        return np.sin(t) * np.cos(pi * X[:, 0]) * np.cos(pi * X[:, 1])

    return vel, pres


def _nu(X, dim, variant, nu0=0.05, p=None):
    q = {**_V.DEFAULTS, **(p or {})}
    xb = X[:, :dim].mean(axis=1)
    if variant == "linear":
        return nu0 * (1 + q["beta"] * xb)
    if variant == "temperature_dependent":
        return nu0 * np.exp(q["Ea"] * (1 - 1 / (1 + 0.2 * xb)))
    if variant == "constant":
        return np.full(X.shape[0], nu0)
    raise ValueError(variant)


class MACNS:
    def __init__(self, dim, n, variant, p=None, source=True):
        self.d, self.n, self.var, self.p = dim, n, variant, p
        self.h = 1.0 / n
        self.ve, self.pe = _ns_exact(dim)
        self.src = source
        c = (np.arange(n) + 0.5) * self.h
        f = np.arange(n + 1) * self.h
        self.fc, self.ff = c, f
        self.loc = []  # coordinates of u_k nodes
        for k in range(dim):
            axes = [f if a == k else c for a in range(dim)]
            G = np.meshgrid(*axes, indexing="ij")
            self.loc.append(np.stack([g.ravel() for g in G], 1))
        self.shape = [tuple(n + 1 if a == k else n for a in range(dim)) for k in range(dim)]
        Gc = np.meshgrid(*([c] * dim), indexing="ij")
        self.Xc = np.stack([g.ravel() for g in Gc], 1)
        self.nuc = _nu(self.Xc, dim, variant, p=p).reshape((n,) * dim)
        self.nue = {}
        for k in range(dim):
            for j in range(dim):
                if j != k:
                    axes = [f if a in (j, k) else c for a in range(dim)]
                    G = np.meshgrid(*axes, indexing="ij")
                    self.nue[(j, k)] = _nu(np.stack([g.ravel() for g in G], 1), dim, variant, p=p).reshape(G[0].shape)
        self._lap()

    def _lap(self):
        n, d, h = self.n, self.d, self.h
        N = n**d
        idx = np.arange(N).reshape((n,) * d)
        rows, cols, vals = [], [], []
        for a in range(d):
            lo = [slice(None)] * d
            hi = [slice(None)] * d
            lo[a] = slice(0, n - 1)
            hi[a] = slice(1, n)
            i, j = idx[tuple(lo)].ravel(), idx[tuple(hi)].ravel()
            w = np.full(i.size, 1 / h**2)
            rows += [i, j, i, j]
            cols += [i, j, j, i]
            vals += [-w, -w, w, w]
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tolil()
        A[0, :] = 0
        A[0, 0] = 1.0
        self.lu = _spla.splu(A.tocsc())

    def exact_fields(self, t):
        return [self.ve(self.loc[k], t, k).reshape(self.shape[k]) for k in range(self.d)]

    def _ghost_pad(self, uk, k, j, t):
        """Pad u_k along wall-normal axis j (j != k) with no-slip ghosts: u_ghost = 2 u_wall - u_adjacent."""
        n, d, _h = self.n, self.d, self.h
        locs = []
        for _side, coord in ((0, 0.0), (1, 1.0)):
            axes = [self.ff if a == k else self.fc for a in range(d)]
            axes[j] = np.array([coord])
            G = np.meshgrid(*axes, indexing="ij")
            locs.append(self.ve(np.stack([g.ravel() for g in G], 1), t, k).reshape(G[0].shape))
        sl0 = [slice(None)] * d
        sl0[j] = slice(0, 1)
        sl1 = [slice(None)] * d
        sl1[j] = slice(n - 1, n)
        g0 = 2 * locs[0] - uk[tuple(sl0)]
        g1 = 2 * locs[1] - uk[tuple(sl1)]
        return np.concatenate([g0, uk, g1], axis=j)

    def _avg(self, a, ax):
        s0 = [slice(None)] * a.ndim
        s1 = [slice(None)] * a.ndim
        s0[ax] = slice(0, -1)
        s1[ax] = slice(1, None)
        return 0.5 * (a[tuple(s0)] + a[tuple(s1)])

    def _dif(self, a, ax):
        s0 = [slice(None)] * a.ndim
        s1 = [slice(None)] * a.ndim
        s0[ax] = slice(0, -1)
        s1[ax] = slice(1, None)
        return (a[tuple(s1)] - a[tuple(s0)]) / self.h

    def rhs(self, U, t):
        d, _h = self.d, self.h
        out = []
        for k in range(d):
            uk = U[k]
            acc = np.zeros_like(uk)
            inner = [slice(None)] * d
            inner[k] = slice(1, -1)
            # j == k: d/dk (2 nu du_k/dk) - d/dk(u_k^2)
            dkk = self._dif(uk, k)  # cell centres
            uc = self._avg(uk, k)
            term = self._dif(2 * self.nuc * dkk - uc * uc, k)  # interior faces
            acc[tuple(inner)] += term
            for j in range(d):
                if j == k:
                    continue
                pad = self._ghost_pad(uk, k, j, t)  # n+2 along j
                dj_uk = self._dif(pad, j)  # edges j = 0..n (full along k)
                uj = U[j]
                dk_uj = self._dif(uj, k)  # k interior edges (n-1 along k), j full n+1
                ujk = self._avg(uj, k)  # u_j at edges, k interior
                ukj = self._avg(pad, j)  # u_k at edges, j = 0..n
                sl = [slice(None)] * d
                sl[k] = slice(1, -1)
                nu_e = self.nue[(j, k)][tuple(sl)] if self.nue[(j, k)].shape[k] == self.n + 1 else self.nue[(j, k)]
                tau = nu_e * (dj_uk[tuple(sl)] + dk_uj) - ujk * ukj[tuple(sl)]
                acc[tuple(inner)] += self._dif(tau, j)
            if self.src:
                S = self._source(k, t)
                acc[tuple(inner)] += S[tuple(inner)]
            out.append(acc)
        return out

    def _source(self, k, t):
        X = self.loc[k]
        d = self.d
        ve, pe = self.ve, self.pe
        ut = _dt(lambda s: ve(X, s, k), t)
        conv = sum(_dn(lambda Y, j=j: ve(Y, t, j) * ve(Y, t, k), X, j) for j in range(d))
        visc = sum(
            _dn(
                lambda Y, j=j: (
                    _nu(Y, d, self.var, p=self.p)
                    * (_dn(lambda Z: ve(Z, t, k), Y, j) + _dn(lambda Z: ve(Z, t, j), Y, k))
                ),
                X,
                j,
            )
            for j in range(d)
        )
        gp = _dn(lambda Y: pe(Y, t), X, k)
        return (ut + conv - visc + gp).reshape(self.shape[k])

    def project(self, U, dt, t):
        d, n = self.d, self.n
        ex = self.exact_fields(t)
        for k in range(d):  # wall-normal velocity from data
            for side in (0, -1):
                sl = [slice(None)] * d
                sl[k] = side
                U[k][tuple(sl)] = ex[k][tuple(sl)]
        div = sum(self._dif(U[k], k) for k in range(d))
        b = div.ravel() / dt
        b[0] = 0.0
        phi = self.lu.solve(b).reshape((n,) * d)
        for k in range(d):
            inner = [slice(None)] * d
            inner[k] = slice(1, -1)
            U[k][tuple(inner)] -= dt * self._dif(phi, k)
        return U

    def divergence(self, U):
        return max(np.abs(sum(self._dif(U[k], k) for k in range(self.d))).max(), 0.0)

    def run(self, T_end, U=None):
        U = U or self.exact_fields(0.0)
        numax = float(self.nuc.max())
        dt0 = min(0.15 * self.h**2 / (numax * self.d), 0.3 * self.h)
        nst = int(np.ceil(T_end / dt0))
        dt = T_end / nst
        t = 0.0
        for _ in range(nst):
            R = self.rhs(U, t)
            Us = [U[k] + dt * R[k] for k in range(self.d)]
            U = self.project(Us, dt, t + dt)
            t += dt
        return U


def ns_wall_verify(geometry, variant, p=None, T_end=0.1):
    dim = {"plane_2d": 2, "volume_3d": 3}[geometry]
    levels = {2: (16, 32, 64), 3: (8, 16, 32)}[dim]
    errs, hs, divmax = [], [], 0.0
    for n in levels:
        s = MACNS(dim, n, variant, p)
        U = s.run(T_end)
        ex = s.exact_fields(T_end)
        e = np.sqrt(sum(np.mean((U[k] - ex[k]) ** 2) for k in range(dim)))
        errs.append(float(e))
        hs.append(s.h)
        divmax = max(divmax, s.divergence(U))
    # source-free decay from the exact field: kinetic energy must decrease monotonically (no-slip walls)
    s = MACNS(dim, levels[1], variant, p, source=False)
    U = [a.copy() for a in s.exact_fields(0.0)]  # initial field (zero on the walls)
    s.ve = lambda X, t, k: np.zeros(X.shape[0])  # walls at rest afterwards
    E = []
    for _ in range(5):
        U = s.run(0.02, U)
        E.append(sum(float((U[k] ** 2).sum()) for k in range(dim)) * s.h**dim)
    return {
        "analytic_manufactured_solution_error": _chk(errs[-1], 1e-3),
        "convergence_order": _chk(observed_order(errs, hs), 1.6, "ge"),
        "divergence_free": _chk(divmax, 1e-10),
        "kinetic_energy_decay_monotone": _chk(float(np.all(np.diff(E) < 0)), 1.0, "ge"),
    }
