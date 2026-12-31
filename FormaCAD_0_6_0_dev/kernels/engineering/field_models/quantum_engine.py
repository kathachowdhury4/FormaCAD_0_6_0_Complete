"""Quantum governing-equation solvers on the shared meshes.

* Schrodinger / Gross-Pitaevskii:  i psi_t = -div(D grad psi) + V psi + g |psi|^2 psi
  Crank-Nicolson for the Hermitian part (exactly unitary in the cell-volume
  inner product), Strang splitting for the local nonlinear phase (exactly norm
  preserving), predictor-corrector for state-dependent D.
* Density matrix (Lindblad, site dephasing) for one particle hopping on the mesh graph.
* Tunnelling transport: transfer matrices (1D), transverse-mode sums (2D/3D
  waveguides), Redheffer star product with a Kirchhoff star-junction S-matrix (network).
* Wigner transport: exact split-step in phase space (1D and 2D).
Units: hbar = 1, D = hbar^2/(2m).
"""

from __future__ import annotations

import time as _time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from kernels.engineering.field_models import variants as V
from kernels.engineering.field_models.mesh import Mesh, build, default_levels, observed_order
from kernels.engineering.field_models.scalar_engine import _d, exact_for, l2

# ================================================================ Schrodinger family
SCHRODINGER = {
    "schrodinger_free": dict(V0=0.0, g=0.0, equation="i psi_t = -div(D grad psi)"),
    "schrodinger_potential": dict(
        V0=2.0,
        g=0.0,
        equation="i psi_t = -div(D grad psi) + V(x) psi, V = V0 sum_k cos(2 pi x_k) (box) / V0 cos(pi s) (network)",
    ),
    "gross_pitaevskii": dict(V0=0.0, g=1.0, equation="i psi_t = -div(D grad psi) + g |psi|^2 psi"),
}


def potential(mesh_X, dim, geometry, V0):
    if V0 == 0.0:
        return np.zeros(mesh_X.shape[0])
    if geometry == "network":
        return V0 * np.cos(np.pi * mesh_X[:, 0])
    return V0 * np.cos(2 * np.pi * mesh_X[:, :dim]).sum(axis=1)


def qcoef(variant, psi_abs, X, dim, D0, p=None):
    return D0 * V.multiplier(variant, psi_abs, X, dim, False, p)


def exact_psi(geometry):
    ue = exact_for(geometry, 1)

    net = geometry == "network"

    def psi(X, t):
        # network: phase quadratic in s so the junction satisfies Kirchhoff
        ph = 0.5 * X[:, 0] ** 2 if net else 0.5 * X[:, 0]
        return ue(X, t)[0] * np.exp(1j * (ph - 2.0 * t))

    return psi


def stiffness(mesh: Mesh, Dface, Dbound=None, dirichlet=True):
    """K such that (K psi)_i = sum_faces A D (psi_i - psi_j)/d  (+ Dirichlet diagonal)."""
    m = mesh
    w = m.A * Dface / m.d
    rows = np.concatenate([m.L, m.R, m.L, m.R])
    cols = np.concatenate([m.L, m.R, m.R, m.L])
    vals = np.concatenate([w, w, -w, -w])
    diag_b = np.zeros(m.n)
    if dirichlet and m.B.size:
        wb = m.AB * Dbound / m.dB
        diag_b = np.bincount(m.B, wb, m.n)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(m.n, m.n)) + sp.diags(diag_b)
    return K


class Schrodinger:
    def __init__(
        self,
        family,
        mesh,
        variant,
        p=None,
        *,
        source=None,
        exact=None,
        dirichlet=True,
        potential_hook=None,
        coefficient_hook=None,
    ):
        spec = SCHRODINGER[family]
        self.family, self.m, self.var = family, mesh, variant
        self.p = {"D0": 0.05, **spec, **(p or {})}
        self.dim = mesh.dim
        self.source, self.exact, self.dirichlet = source, exact, dirichlet
        self.Vx = potential(mesh.X, mesh.dim, mesh.geometry, self.p["V0"])
        if potential_hook is not None:
            self.Vx = self.Vx + potential_hook(mesh.X)
        self.coefficient_hook = coefficient_hook
        self.M = sp.diags(mesh.V)

    def _K(self, psi):
        m = self.m
        af = 0.5 * (np.abs(psi[m.L]) + np.abs(psi[m.R]))
        Df = qcoef(self.var, af, m.XF, self.dim, self.p["D0"], self.p)
        Db = qcoef(self.var, np.abs(psi[m.B]), m.XB, self.dim, self.p["D0"], self.p) if m.B.size else None
        if self.coefficient_hook is not None:
            Df = self.coefficient_hook(Df, m.XF)
            if Db is not None:
                Db = self.coefficient_hook(Db, m.XB)
        return stiffness(m, Df, Db, self.dirichlet), Db

    def _bvec(self, t, Db):
        if not (self.dirichlet and self.m.B.size):
            return 0.0
        pb = self.exact(self.m.XB, t)
        w = self.m.AB * Db / self.m.dB
        return np.bincount(self.m.B, w * pb.real, self.m.n) + 1j * np.bincount(self.m.B, w * pb.imag, self.m.n)

    def _cn(self, psi, t, dt, K, Db):
        m = self.m
        H = K + sp.diags(m.V * self.Vx)
        lhs = (self.M + 0.5j * dt * H).tocsc()
        rhs = (self.M - 0.5j * dt * H) @ psi
        rhs = rhs + 1j * dt * 0.5 * (self._bvec(t, Db) + self._bvec(t + dt, Db))
        if self.source is not None:
            rhs = rhs - 1j * dt * m.V * self.source(m.X, t + 0.5 * dt)
        return spla.spsolve(lhs, rhs)

    def _nl(self, psi, tau):
        g = self.p["g"]
        if g == 0.0:
            return psi
        return psi * np.exp(-1j * g * np.abs(psi) ** 2 * tau)

    def step(self, psi, t, dt):
        psi = self._nl(psi, 0.5 * dt)
        K, Db = self._K(psi)
        if self.var == "nonlinear":
            pred = self._cn(psi, t, dt, K, Db)
            K, Db = self._K(0.5 * (psi + pred))
        psi = self._cn(psi, t, dt, K, Db)
        return self._nl(psi, 0.5 * dt)

    def run(self, psi0, T, dt):
        psi = np.array(psi0, complex)
        n = max(1, int(np.ceil(T / dt - 1e-12)))
        h = T / n
        t0 = _time.perf_counter()
        for k in range(n):
            psi = self.step(psi, k * h, h)
        return dict(psi=psi, steps=n, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(psi))))

    def norm(self, psi):
        return float((self.m.V * np.abs(psi) ** 2).sum())


def schrodinger_mms_source(family, geometry, variant, p=None):
    spec = SCHRODINGER[family]
    pp = {"D0": 0.05, **spec, **(p or {})}
    psi_e = exact_psi(geometry)
    dim = 1 if geometry == "network" else {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]

    def raw(X, t):
        ps = psi_e(X, t)
        ht = 1e-4
        dpsi = (-psi_e(X, t + 2 * ht) + 8 * psi_e(X, t + ht) - 8 * psi_e(X, t - ht) + psi_e(X, t - 2 * ht)) / (12 * ht)
        div = np.zeros(X.shape[0], complex)
        for k in range(dim):

            def flux(Y, k=k):
                D = qcoef(variant, np.abs(psi_e(Y, t)), Y, dim, pp["D0"], pp)
                return D * _d(lambda Z: psi_e(Z, t), Y, k)

            div += _d(flux, X, k)
        Vx = potential(X, dim, geometry, pp["V0"])
        # i psi_t = -div + V psi + g|psi|^2 psi + S
        return 1j * dpsi + div - Vx * ps - pp["g"] * np.abs(ps) ** 2 * ps

    if geometry != "network":
        return raw
    from kernels.engineering.field_models.mesh import NETWORK_WEIGHTS

    def net(X, t):
        S = raw(X, t)
        j = np.where(X[:, 2] < 0)[0]
        if j.size:
            acc = 0
            for e in range(3):
                Y = X[j].copy()
                Y[:, 2] = e
                Y[:, 1] = NETWORK_WEIGHTS[e]
                acc = acc + raw(Y, t)
            S[j] = acc / 3
        return S

    return net


def schrodinger_mms(family, geometry, variant, p=None, T=0.2, levels=None):
    levels = levels or default_levels(geometry)
    src = schrodinger_mms_source(family, geometry, variant, p)
    psi_e = exact_psi(geometry)
    errs, hs, rt, stable = [], [], 0.0, True
    for n in levels:
        m = build(geometry, n)
        s = Schrodinger(family, m, variant, p, source=src, exact=psi_e)
        r = s.run(psi_e(m.X, 0.0), T, dt=0.5 * m.h)
        rt += r["runtime"]
        stable &= r["stable"]
        errs.append(l2(m, np.abs(r["psi"] - psi_e(m.X, T))))
        hs.append(m.h)
    return dict(errors=errs, h=hs, order=observed_order(errs, hs), stable=stable, runtime=rt, finest_error=errs[-1])


def schrodinger_conservation(family, geometry, variant, p=None, n=None, T=0.2):
    m = build(geometry, n or default_levels(geometry)[1])
    s = Schrodinger(family, m, variant, p, dirichlet=False)
    psi0 = exact_psi(geometry)(m.X, 0.0)
    r = s.run(psi0, T, dt=0.5 * m.h)
    n0, n1 = s.norm(psi0), s.norm(r["psi"])
    return dict(
        norm_initial=n0, norm_final=n1, relative_drift=abs(n1 - n0) / n0, stable=r["stable"], runtime=r["runtime"]
    )


def schrodinger_analytic(family, geometry, p=None):
    """Analytic checks with zero source.

    free/potential(V0=0 limit not used): Dirichlet box eigenmode prod sin(pi x_k),
    E = D d pi^2 (discrete error O(h^2)); network: uniform state under Neumann
    vertices stays uniform with phase exp(-i V t).
    GP: spatially uniform condensate, Neumann walls: psi = A exp(-i g |A|^2 t) (exact).
    """
    pp = {"D0": 0.05, **SCHRODINGER[family], **(p or {})}
    T = 0.3
    if family == "gross_pitaevskii":
        m = build(geometry, default_levels(geometry)[0])
        s = Schrodinger(family, m, "constant", p, dirichlet=False)
        A = 1.3
        r = s.run(np.full(m.n, A, complex), T, 0.01)
        ex = A * np.exp(-1j * pp["g"] * A * A * T)
        return dict(case="uniform condensate phase", error=float(np.max(np.abs(r["psi"] - ex))), order=None)
    if geometry == "network":
        m = build(geometry, 32)
        s = Schrodinger(family, m, "constant", {**(p or {}), "V0": 0.0}, dirichlet=False)
        r = s.run(np.ones(m.n, complex), T, 0.01)
        return dict(case="uniform Kirchhoff state", error=float(np.max(np.abs(r["psi"] - 1))), order=None)
    errs, hs = [], []
    dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    for n in default_levels(geometry):
        m = build(geometry, n)
        s = Schrodinger(
            family, m, "constant", {**(p or {}), "V0": 0.0}, exact=lambda X, t: np.zeros(X.shape[0], complex)
        )
        mode = np.prod(np.sin(np.pi * m.X[:, :dim]), axis=1).astype(complex)
        r = s.run(mode, T, dt=0.25 * m.h)
        ex = mode * np.exp(-1j * pp["D0"] * dim * np.pi**2 * T)
        errs.append(l2(m, np.abs(r["psi"] - ex)))
        hs.append(m.h)
    return dict(case="Dirichlet eigenmode", errors=errs, error=errs[-1], order=observed_order(errs, hs))


# ================================================================ density matrix
class Lindblad:
    """d rho/dt = -i [H, rho] + gamma (diag(rho) - rho); H = M^-1/2 K M^-1/2 (Neumann)."""

    def __init__(self, mesh, variant, p=None):
        self.m = mesh
        self.p = {"D0": 0.05, "gamma": 0.5, **(p or {})}
        self.var = variant

    def H(self, pop):
        m = self.m
        dens = pop / m.V * m.V.sum()  # probability density relative to uniform
        af = 0.5 * (np.sqrt(dens[m.L]) + np.sqrt(dens[m.R]))
        Df = qcoef(self.var, af, m.XF, m.dim, self.p["D0"], self.p)
        K = stiffness(m, Df, dirichlet=False).toarray()
        s = 1 / np.sqrt(m.V)
        return s[:, None] * K * s[None, :]

    def rhs(self, rho):
        H = self.H(np.real(np.diag(rho)).clip(0))
        return -1j * (H @ rho - rho @ H) + self.p["gamma"] * (np.diag(np.diag(rho)) - rho)

    def run(self, rho0, T, dt):
        rho = np.array(rho0, complex)
        n = max(1, int(np.ceil(T / dt - 1e-12)))
        h = T / n
        t0 = _time.perf_counter()
        for _ in range(n):
            k1 = self.rhs(rho)
            k2 = self.rhs(rho + 0.5 * h * k1)
            k3 = self.rhs(rho + 0.5 * h * k2)
            k4 = self.rhs(rho + h * k3)
            rho = rho + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return dict(rho=rho, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(rho))))


def lindblad_mesh(geometry):
    return build(geometry, {"line_1d": 24, "plane_2d": 6, "volume_3d": 4, "network": 8}[geometry])


def lindblad_initial(m):
    psi = np.exp(-(((m.X[:, 0] - 0.3) / 0.2) ** 2)) * np.exp(2j * m.X[:, 0])
    psi = psi * np.sqrt(m.V)
    psi /= np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def lindblad_verify(geometry, variant, p=None):
    m = lindblad_mesh(geometry)
    rho0 = lindblad_initial(m)
    L = Lindblad(m, variant, p)
    T = 0.5
    rad = float(np.abs(np.linalg.eigvalsh(L.H(np.real(np.diag(rho0))))).max()) + L.p["gamma"]
    dts = [1.0 / rad, 0.5 / rad, 0.25 / rad]
    refs = [L.run(rho0, T, dt)["rho"] for dt in dts]
    ref = L.run(rho0, T, 0.05 / rad)
    errs = [np.abs(r - ref["rho"]).max() for r in refs]
    order = observed_order(errs, dts)
    rho = ref["rho"]
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    out = dict(
        order=order,
        errors=errs,
        trace_drift=abs(np.trace(rho).real - 1.0),
        hermiticity=float(np.abs(rho - rho.conj().T).max()),
        min_eigenvalue=float(ev.min()),
        stable=ref["stable"],
        runtime=ref["runtime"],
    )
    # analytic: pure dephasing (H = 0) -> coherences decay exp(-gamma t)
    L0 = Lindblad(m, "constant", {**(p or {}), "D0": 0.0})
    r0 = L0.run(rho0, T, 0.01)["rho"]
    g = L0.p["gamma"]
    ex = np.diag(np.diag(rho0)) + (rho0 - np.diag(np.diag(rho0))) * np.exp(-g * T)
    out["analytic_dephasing_error"] = float(np.abs(r0 - ex).max())
    return out


# ================================================================ tunnelling
def barrier_profile(variant, x, a, V0, p=None):
    p = {**V.DEFAULTS, **(p or {})}
    if variant == "constant":
        return np.full_like(x, V0)
    if variant == "linear":  # biased (trapezoidal) barrier
        return V0 * (1 - 0.5 * x / a)
    if variant == "nonlinear":  # parabolic barrier
        return V0 * 4 * (x / a) * (1 - x / a) + 0.25 * V0
    if variant == "stochastic":
        rng = np.random.default_rng(int(p["seed"]))
        nmode = 6
        amps = rng.normal(size=nmode) * 0.1 * V0
        return V0 + sum(amps[k] * np.sin((k + 1) * np.pi * x / a) for k in range(nmode))
    if variant == "temperature_dependent":
        return np.full_like(x, V0)
    raise ValueError(variant)


def transfer_T(E, profile, a, N, D=1.0, k_out_factor=1.0, tail=0.0):
    """Transmission through V(x) on [0, a] (zero outside) with N midpoint slices.

    psi'' = (V - E)/D psi; plane-wave basis per slice; flux-normalised.
    k_out_factor rescales the outgoing wavenumber (used for an equivalent
    junction impedance). Returns (T, R, t, r).
    """
    xs = (np.arange(N) + 0.5) * a / N
    Vs = profile(xs)
    dx = a / N
    edges = np.arange(N + 1) * dx
    if tail > 0:  # field-free segment after the barrier
        Vs = np.append(Vs, 0.0)
        edges = np.append(edges, a + tail)
        N += 1
        a = a + tail
    k0 = np.sqrt(complex(E / D))
    ks = np.sqrt((E - Vs + 0j) / D)
    ks = np.where(np.abs(ks) < 1e-12, 1e-12, ks)

    # Interface matching matrices: coefficients (A, B) of exp(+ikx), exp(-ikx)
    def mat(k, x):
        return np.array(
            [[np.exp(1j * k * x), np.exp(-1j * k * x)], [1j * k * np.exp(1j * k * x), -1j * k * np.exp(-1j * k * x)]]
        )

    Mtot = np.eye(2, dtype=complex)
    kprev = k0
    for i in range(N):
        Mtot = np.linalg.solve(mat(ks[i], edges[i]), mat(kprev, edges[i])) @ Mtot
        kprev = ks[i]
    kout = k0 * k_out_factor
    Mtot = np.linalg.solve(mat(kout, a), mat(kprev, a)) @ Mtot
    # incoming (1, r) -> outgoing (t, 0): [t, 0] = Mtot [1, r]
    r = -Mtot[1, 0] / Mtot[1, 1]
    t = Mtot[0, 0] + Mtot[0, 1] * r
    return float((kout / k0).real * np.abs(t) ** 2), float(np.abs(r) ** 2), t, r


def rect_analytic(E, V0, a, D=1.0):
    if E < V0:
        kap = np.sqrt((V0 - E) / D)
        return 1.0 / (1 + V0**2 * np.sinh(kap * a) ** 2 / (4 * E * (V0 - E)))
    k = np.sqrt((E - V0) / D)
    return 1.0 / (1 + V0**2 * np.sin(k * a) ** 2 / (4 * E * (E - V0)))


def fermi_window(E, mu, kT):
    z = (E - mu) / kT
    return 1 / (4 * kT * np.cosh(np.clip(z / 2, -50, 50)) ** 2)


def tunnelling(geometry, variant, p=None, N=200):
    wave = geometry in ("plane_2d", "volume_3d")
    p = {"E": 1.5 if wave else 0.6, "V0": 1.0, "a": 1.5, "W": 6.0, "kT": 0.05, "L_junction": 1.0, **(p or {})}
    prof = lambda x: barrier_profile(variant, x, p["a"], p["V0"], p)

    def T1(E):
        if E <= 0:
            return 0.0, 1.0
        T, R, *_ = transfer_T(E, prof, p["a"], N)
        return T, R

    def thermal(fn):
        if variant != "temperature_dependent":
            return fn(p["E"])
        Es = np.linspace(max(p["E"] - 12 * p["kT"], 1e-6), p["E"] + 12 * p["kT"], 241)
        w = fermi_window(Es, p["E"], p["kT"])
        vals = np.array([fn(e) for e in Es])
        wt = w / np.trapezoid(w, Es)
        return tuple(np.trapezoid(vals[:, i] * wt, Es) for i in range(vals.shape[1]))

    if geometry == "line_1d":
        T, R = thermal(T1)
        return dict(transmission=T, reflection=R, unitarity_error=abs(T + R - 1), channels=1)
    if geometry in ("plane_2d", "volume_3d"):
        W = p["W"]

        def modes(E):
            Ts, Rs, nopen = 0.0, 0.0, 0
            rng = range(1, 40)
            idx = [(i,) for i in rng] if geometry == "plane_2d" else [(i, j) for i in rng for j in rng]
            for q in idx:
                Ep = sum((np.pi * qi / W) ** 2 for qi in q)
                if Ep >= E:
                    continue
                t, r = T1(E - Ep)
                Ts += t
                Rs += r
                nopen += 1
            return Ts, Rs, nopen

        Ts, Rs, nopen = thermal(modes)
        return dict(
            transmission=Ts, reflection=Rs, channels=nopen, unitarity_error=abs(Ts + Rs - nopen) / max(nopen, 1)
        )
    if geometry == "network":
        # Kirchhoff star vertex of degree 3 with two outgoing leads acts on the input lead as
        # psi'(J) = 2 i k psi(J): an equivalent outgoing medium with wavenumber 2k.
        def star(E):
            if E <= 0:
                return 0.0, 1.0
            T, R, *_ = transfer_T(E, prof, p["a"], N, k_out_factor=2.0, tail=p["L_junction"])
            return T, R

        Ts, Rs = thermal(star)
        return dict(transmission=Ts, reflection=Rs, unitarity_error=abs(Ts + Rs - 1), channels=2)
    raise ValueError(geometry)


def tunnelling_verify(geometry, variant, p=None):
    out = {}
    pp = {"E": 0.6, "V0": 1.0, "a": 1.5, **(p or {})}
    res = [tunnelling(geometry, variant, p, N)["transmission"] for N in (25, 50, 100, 400)]
    errs = [abs(r - res[-1]) for r in res[:3]]
    out["order"] = observed_order(errs, [1 / 25, 1 / 50, 1 / 100]) if max(errs) > 1e-11 else float("inf")
    full = tunnelling(geometry, variant, p, 400)
    out.update(full)
    T1, R1, *_ = transfer_T(pp["E"], lambda x: np.full_like(x, pp["V0"]), pp["a"], 4)
    out["analytic_rect_error"] = abs(T1 - rect_analytic(pp["E"], pp["V0"], pp["a"]))
    if geometry == "network":
        _Ts, _Rs = 0, 0
        # no barrier limit: Kirchhoff star -> T = 8/9, R = 1/9
        nb = tunnelling("network", "constant", {**(p or {}), "V0": 0.0}, 10)
        out["analytic_star_error"] = abs(nb["transmission"] - 8 / 9) + abs(nb["reflection"] - 1 / 9)
    return out


# ================================================================ Wigner
class Wigner:
    """f_t + (p/m) . grad_x f + Theta[V] f = 0 on periodic x in [0,1)^d, p in [-P, P)^d.

    Kinetic step exact in x-Fourier space, potential step exact in p-Fourier (eta) space:
        f_hat(x, eta) *= exp(-i (V(x + eta/2) - V(x - eta/2)) dt)   (hbar = 1)
    """

    def __init__(self, dim, n, variant, p=None):
        self.dim, self.n, self.var = dim, n, variant
        self.p = {"mass": 1.0, "P": 12.0, "V0": 5.0, "F": 2.0, "tau": 0.5, "kT": 1.0, **(p or {})}
        P = self.p["P"]
        self.npts = int(self.p.get("np", n))  # momentum-grid size (may differ from the x-grid size n)
        npp = self.npts
        self.x = np.arange(n) / n
        self.pv = (np.arange(npp) - npp // 2) * (2 * P / npp)
        self.kx = 2 * np.pi * np.fft.fftfreq(n, 1 / n)
        self.eta = 2 * np.pi * np.fft.fftfreq(npp, 2 * P / npp)

    def V(self, x):
        v = self.var
        V0 = self.p["V0"]
        if v in ("constant", "linear", "temperature_dependent"):
            return np.zeros_like(x)
        if v == "nonlinear":
            return V0 * np.cos(2 * np.pi * x)
        if v == "stochastic":
            rng = np.random.default_rng(int(self.p.get("seed", V.DEFAULTS["seed"])))
            a = rng.normal(size=3)
            return V0 * 0.3 * sum(a[k] * np.cos(2 * np.pi * (k + 1) * x) for k in range(3))
        raise ValueError(v)

    def _axes(self, k):
        d = self.dim
        return k, d + k  # x-axis k, p-axis k

    def step(self, f, dt):
        f = self._kin(f, 0.5 * dt)
        f = self._pot(f, dt)
        return self._kin(f, 0.5 * dt)

    def _kin(self, f, dt):
        d = self.dim
        for k in range(d):
            ax, ap = self._axes(k)
            shape = [1] * (2 * d)
            shape[ax] = self.n
            kx = self.kx.reshape(shape)
            shape = [1] * (2 * d)
            shape[ap] = self.npts
            pv = self.pv.reshape(shape)
            f = np.fft.ifft(np.fft.fft(f, axis=ax) * np.exp(-1j * kx * pv / self.p["mass"] * dt), axis=ax).real
        return f

    def _pot(self, f, dt):
        d = self.dim
        if self.var == "linear":  # uniform force F: f(x, p - F dt)
            for k in range(d):
                ax, ap = self._axes(k)
                shape = [1] * (2 * d)
                shape[ap] = self.npts
                eta = self.eta.reshape(shape)
                f = np.fft.ifft(np.fft.fft(f, axis=ap) * np.exp(-1j * eta * self.p["F"] * dt), axis=ap).real
        elif self.var in ("nonlinear", "stochastic"):
            for k in range(d):
                ax, ap = self._axes(k)
                shx = [1] * (2 * d)
                shx[ax] = self.n
                she = [1] * (2 * d)
                she[ap] = self.npts
                x = self.x.reshape(shx)
                eta = self.eta.reshape(she)
                dV = self.V(x + eta / 2) - self.V(x - eta / 2)
                # p -> eta transform convention: f(p) = sum f_hat(eta) e^{i eta p}
                fh = np.fft.fft(f, axis=ap)
                f = np.fft.ifft(fh * np.exp(1j * dV * dt), axis=ap).real
        elif self.var == "temperature_dependent":  # BGK relaxation to local Maxwellian at kT
            f = self._bgk(f, dt)
        return f

    def _bgk(self, f, dt):
        d = self.dim
        paxes = tuple(range(d, 2 * d))
        dp = 2 * self.p["P"] / self.npts
        rho = f.sum(axis=paxes, keepdims=True) * dp**d
        g = np.ones_like(f)
        for k in range(d):
            sh = [1] * (2 * d)
            sh[d + k] = self.npts
            g = g * np.exp(-(self.pv.reshape(sh) ** 2) / (2 * self.p["mass"] * self.p["kT"]))
        g = g / (g.sum(axis=paxes, keepdims=True) * dp**d)
        feq = rho * g
        return feq + (f - feq) * np.exp(-dt / self.p["tau"])

    def initial(self):
        d = self.dim
        f = np.ones([self.n] * d + [self.npts] * d)
        for k in range(d):
            shx = [1] * (2 * d)
            shx[k] = self.n
            shp = [1] * (2 * d)
            shp[d + k] = self.npts
            f = (
                f
                * (1 + 0.5 * np.cos(2 * np.pi * self.x.reshape(shx)))
                * np.exp(-((self.pv.reshape(shp) - 1.0) ** 2) / 2)
                / np.sqrt(2 * np.pi)
            )
        return f

    def run(self, f, T, dt):
        n = max(1, int(np.ceil(T / dt - 1e-12)))
        h = T / n
        t0 = _time.perf_counter()
        for _ in range(n):
            f = self.step(f, h)
        return dict(f=f, runtime=_time.perf_counter() - t0, stable=bool(np.all(np.isfinite(f))))

    def mass(self, f):
        return float(f.sum() * (1 / self.n) ** self.dim * (2 * self.p["P"] / self.npts) ** self.dim)


def wigner_ehrenfest(W, f, dt):
    """Exact per-step moment identities of the split step (kinetic half-steps leave <p> unchanged):
    potential: <p_k>_after - <p_k>_before = -dt * integral V'(x_k) n(x) dx   (Ehrenfest theorem);
    BGK (temperature_dependent): <p_k>_after = <p_k>_before * exp(-dt/tau) (relaxation to a rest Maxwellian).
    Returns the relative violation."""
    d = W.dim
    f1 = W._kin(f, 0.5 * dt)
    f2 = W._pot(f1, dt)
    paxes = tuple(range(d, 2 * d))
    tuple(range(d))
    dx = (1 / W.n) ** d
    dp = (2 * W.p["P"] / W.npts) ** d
    worst, scale = 0.0, 0.0
    for k in range(d):
        shp = [1] * (2 * d)
        shp[d + k] = W.npts
        pk = W.pv.reshape(shp)
        m1, m2 = float((f1 * pk).sum()) * dx * dp, float((f2 * pk).sum()) * dx * dp
        if W.var == "temperature_dependent":
            pred = m1 * np.exp(-dt / W.p["tau"])
            scale = max(scale, abs(m1 - pred), abs(m1))
        else:
            n = f1.sum(axis=paxes) * dp
            shx = [1] * d
            shx[k] = W.n
            xk = W.x.reshape(shx)
            hV = 1e-5
            Vp = (W.V(xk + hV) - W.V(xk - hV)) / (2 * hV)
            pred = m1 - dt * float((Vp * n).sum()) * dx
            scale = max(scale, dt * float((np.abs(Vp) * n).sum()) * dx)  # size of the force impulse
        worst = max(worst, abs(m2 - pred))
    return worst / max(scale, 1e-300)


def wigner_verify(geometry, variant, p=None):
    dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]
    n = {1: 64, 2: 32, 3: 8}[dim]
    # 3D: 6D phase space; x needs few modes (cos 2 pi x), momentum grid refined separately (np = 24, P = 6)
    W = Wigner(dim, n, variant, {"P": {1: 12.0, 2: 8.0, 3: 7.0}[dim], **({"np": 28} if dim == 3 else {}), **(p or {})})
    f0 = W.initial()
    T = 0.2
    out = {}
    if variant in ("constant", "linear"):
        # exact: f(x, p, t) = f0(x - p t - F t^2/2, p - F t)
        r = W.run(f0, T, T)
        F = W.p["F"] if variant == "linear" else 0.0
        ex = np.ones_like(f0)
        for k in range(dim):
            shx = [1] * (2 * dim)
            shx[k] = n
            shp = [1] * (2 * dim)
            shp[dim + k] = W.npts
            X = W.x.reshape(shx)
            P = W.pv.reshape(shp)
            p0 = P - F * T
            x0 = X - p0 * T - 0.5 * F * T * T
            ex = ex * (1 + 0.5 * np.cos(2 * np.pi * x0)) * np.exp(-((p0 - 1.0) ** 2) / 2) / np.sqrt(2 * np.pi)
        out["analytic_error"] = float(np.abs(r["f"] - ex).max())
        # splitting order: kinetic+force do not commute -> study with dt
    errs = []
    steps = (4, 8, 16) if dim < 3 else (2, 4, 8)  # 3D: 6D phase space, cheaper time study
    ref = W.run(f0, T, T / (256 if dim < 3 else 32))["f"]
    for nsteps in steps:
        errs.append(float(np.abs(W.run(f0, T, T / nsteps)["f"] - ref).max()))
    out["errors"] = errs
    out["order"] = observed_order(errs, [1 / k for k in steps]) if min(errs) > 1e-13 else float("inf")
    if variant in ("nonlinear", "stochastic", "temperature_dependent"):
        # drifted (asymmetric) state; identity holds to O(dt^2) on the periodic discrete momentum grid
        out["ehrenfest_error"] = wigner_ehrenfest(W, W._kin(f0, 0.25), T / 256)
    if variant == "linear":
        # momentum-grid convergence of the force step against the exact shifted solution (spectral in p)
        pe = []
        for npp in (W.npts // 2, W.npts):
            Wc = Wigner(dim, n, variant, {**W.p, "np": npp})
            fc = Wc.initial()
            rc = Wc.run(fc, T, T)["f"]
            ex = np.ones_like(fc)
            for k in range(dim):
                shx = [1] * (2 * dim)
                shx[k] = n
                shp = [1] * (2 * dim)
                shp[dim + k] = npp
                X = Wc.x.reshape(shx)
                P = Wc.pv.reshape(shp)
                p0 = P - Wc.p["F"] * T
                x0 = X - p0 * T - 0.5 * Wc.p["F"] * T * T
                ex = ex * (1 + 0.5 * np.cos(2 * np.pi * x0)) * np.exp(-((p0 - 1.0) ** 2) / 2) / np.sqrt(2 * np.pi)
            pe.append(float(np.abs(rc - ex).max()))
        out["p_grid_errors"] = pe
        out["p_grid_order"] = float(np.log2(pe[0] / max(pe[1], 1e-300)))
    rr = W.run(f0, T, T / (64 if dim < 3 else 8))
    out["mass_drift"] = abs(W.mass(rr["f"]) - W.mass(f0)) / W.mass(f0)
    out["stable"] = rr["stable"]
    out["runtime"] = rr["runtime"]
    return out
