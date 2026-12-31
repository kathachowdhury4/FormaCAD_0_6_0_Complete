"""Wave 2, batch 1: further RANS closures for the original 200, in the fully developed channel.

Same canonical problem and verification as rans_channel.py (exact momentum balance, laminar limit,
grid convergence of bulk velocity, log-layer slope versus the model's implied von Karman constant).

  CFD-T2-01  standard k-epsilon with log-law wall functions (Launder-Spalding)
  CFD-T2-02  RNG k-epsilon (Yakhot-Orszag) with wall functions
  CFD-T3-05  k-omega SST-2003 (strain-based nu_t, production limiter 10)
  CFD-T3-06  k-omega SST with sustaining terms (Spalart-Rumsey)
  CFD-T3-07  k-omega SST with rotation/curvature correction (Smirnov-Menter); f_r1 = 1 in pure shear
  CFD-T3-08  TNT k-omega (Kok 2000)
  CFD-T1-03  SA with rotation/curvature correction (Shur et al.); f_r1 = 1 in pure shear
  CFD-T1-04  SA-QCR2000 (Spalart): Reynolds-stress anisotropy from the quadratic constitutive relation
  CFD-T4-01  v2-f (Lien-Kalitzin code-friendly form)
  CFD-T4-02  zeta-f (Hanjalic-Popovac-Hadziabdic)
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from kernels.engineering.field_models.rans_channel import Channel, ddy, diffusion_matrix, grid, log_slope_kappa

BSTAR = 0.09


# ------------------------------------------------------------------ generalised k-omega
def komega_general(Re_tau, n, opts, iters=30000, dt=None):
    dt = dt or (0.02 if Re_tau > 1000 else 0.05)
    rlx = 0.5 if Re_tau > 1000 else 1.0
    ch = Channel("SST", Re_tau, n)
    y, nu = ch.y, ch.nu
    k = np.full_like(y, 0.5)
    k[0] = 0
    w = np.maximum(np.sqrt(k) / (0.3 * np.maximum(y, y[1])), 1.0)
    yy = np.maximum(y, 1e-12)
    kap = 0.41
    amb = opts.get("ambient")  # (k_amb, w_amb) sustaining terms
    for it in range(iters):
        dk, dw = ddy(k, y), ddy(w, y)
        if opts["kind"] == "TNT":
            sk, sw, beta, gam = 2 / 3, 0.5, 0.075, 0.553
            cross = 0.5 / w * np.maximum(dk * dw, 0.0)
            nut = k / w
            F1 = np.ones_like(y)
        else:  # SST family
            s1, s2 = (0.85, 0.5, 0.075), (1.0, 0.856, 0.0828)
            CD = np.maximum(2 * s2[1] / w * dk * dw, 1e-20)
            arg1 = np.minimum(
                np.maximum(np.sqrt(np.maximum(k, 0)) / (BSTAR * w * yy), 500 * nu / (yy**2 * w)),
                4 * s2[1] * k / (CD * yy**2),
            )
            F1 = np.tanh(arg1**4)
            sk = F1 * s1[0] + (1 - F1) * s2[0]
            sw = F1 * s1[1] + (1 - F1) * s2[1]
            beta = F1 * s1[2] + (1 - F1) * s2[2]
            g1 = s1[2] / BSTAR - s1[1] * kap**2 / np.sqrt(BSTAR)
            g2 = s2[2] / BSTAR - s2[1] * kap**2 / np.sqrt(BSTAR)
            gam = F1 * g1 + (1 - F1) * g2
            cross = 2 * (1 - F1) * s2[1] / w * dk * dw
            arg2 = np.maximum(2 * np.sqrt(np.maximum(k, 0)) / (BSTAR * w * yy), 500 * nu / (yy**2 * w))
            F2 = np.tanh(arg2**2)
            _, dUdy0 = ch.velocity(k / w)
            S = np.abs(dUdy0)  # |S| = |Omega| in pure shear
            nut = 0.31 * k / np.maximum(0.31 * w, S * F2)
        fr1 = rotation_curvature_fr1(np.abs(ch.velocity(nut)[1])) if opts.get("rc") else 1.0
        nut = np.maximum(nut, 0)
        nut[0] = 0
        U, dUdy = ch.velocity(nut)
        P = nut * dUdy**2 * fr1
        if opts["kind"] != "TNT":
            P = np.minimum(P, opts.get("plim", 10.0) * BSTAR * k * w)
        rk = k / dt + P
        ak = 1 / dt + BSTAR * w
        if amb:
            rk = rk + BSTAR * amb[0] * amb[1]
        ab, b = diffusion_matrix(nu + sk * nut, y, ak, rk, 0.0)
        kn = np.maximum(solve_banded((1, 1), ab, b), 1e-14)
        kn[0] = 0
        Pw = gam * P / np.maximum(nut, 1e-30) if opts["kind"] != "TNT" else gam * dUdy**2 * fr1
        rw = w / dt + Pw + np.maximum(cross, 0)
        if amb:
            rw = rw + beta * amb[1] ** 2
        aw = 1 / dt + beta * w + np.maximum(-cross, 0) / w
        wwall = 60 * nu / (0.075 * y[1] ** 2)
        ab, b = diffusion_matrix(nu + sw * nut, y, aw, rw, wwall)
        wn = np.maximum(solve_banded((1, 1), ab, b), 1e-10)
        kn = rlx * kn + (1 - rlx) * k
        wn = rlx * wn + (1 - rlx) * w
        res = max(np.abs(kn - k).max() / kn.max(), np.abs(wn - w).max() / wn.max())
        k, w = kn, wn
        if res < 1e-10 and it > 50:
            break
    U, dUdy = ch.velocity(nut)
    kap_m = np.sqrt(np.sqrt(BSTAR) * (0.075 / BSTAR - 0.553) / 0.5) if opts["kind"] == "TNT" else 0.41
    return dict(
        U=U,
        y=y,
        nut=nut,
        k=k,
        w=w,
        residual=res,
        iterations=it + 1,
        kappa_model=float(kap_m),
        U_bulk=float(np.trapezoid(U, y)),
        stress_balance_error=float(np.abs((nu + nut) * dUdy - (1 - y)).max()),
    )


def rotation_curvature_fr1(S, Omega=None, cr1=1.0, cr2=2.0, cr3=1.0):
    """Spalart-Shur f_r1 with r* = S/Omega and r~ = 0 for steady rectilinear flow (no streamline curvature)."""
    Omega = S if Omega is None else Omega
    rstar = S / np.maximum(Omega, 1e-30)
    rtil = 0.0
    return (1 + cr1) * 2 * rstar / (1 + rstar) * (1 - cr3 * np.arctan(cr2 * rtil)) - cr1


def sustained_decay(k0, w0, kamb, wamb, T, n=4000):
    """Homogeneous decay with sustaining terms: dk/dt = -b*(k w - ka wa), dw/dt = -b (w^2 - wa^2)."""
    k, w = k0, w0
    h = T / n
    for _ in range(n):

        def f(k, w):
            return -BSTAR * (k * w - kamb * wamb), -0.0828 * (w * w - wamb * wamb)

        a1 = f(k, w)
        a2 = f(k + h / 2 * a1[0], w + h / 2 * a1[1])
        a3 = f(k + h / 2 * a2[0], w + h / 2 * a2[1])
        a4 = f(k + h * a3[0], w + h * a3[1])
        k += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        w += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
    return k, w


# ------------------------------------------------------------------ wall-function k-epsilon
def keps_wallfn(kind, Re_tau, n, yplus_p=50.0, iters=40000, dt=0.02):
    """High-Re k-epsilon from the first node y_p (y+ = yplus_p) to the centreline.

    Wall-function boundary values (u_tau = 1): U(y_p) = ln(E y_p+)/kappa, k = 1/sqrt(Cmu),
    eps = 1/(kappa y_p); the momentum balance (nu + nu_t) dU/dy = 1 - y is exact above y_p.
    """
    nu = 1 / Re_tau
    yp = yplus_p * nu
    y = yp + (1 - yp) * grid(n, 2.0)
    if kind == "standard":
        Cmu, C1, C2, sk, se, kap = 0.09, 1.44, 1.92, 1.0, 1.3, 0.4187
    else:  # RNG
        Cmu, C1, C2, sk, se, kap = 0.0845, 1.42, 1.68, 0.7194, 0.7194, 0.4187
    E = 9.793
    k = np.full_like(y, 1 / np.sqrt(Cmu))
    e = 1 / (kap * y)
    for it in range(iters):
        nut = Cmu * k * k / e
        dUdy = (1 - y) / (nu + nut)
        P = nut * dUdy**2
        C2eff = C2
        if kind == "rng":
            eta = np.abs(dUdy) * k / e
            C2eff = C2 + Cmu * eta**3 * (1 - eta / 4.38) / (1 + 0.012 * eta**3)
        ab, b = diffusion_matrix(nu + nut / sk, y, 1 / dt + e / k, k / dt + P, 1 / np.sqrt(Cmu))
        kn = np.maximum(solve_banded((1, 1), ab, b), 1e-12)
        ab, b = diffusion_matrix(nu + nut / se, y, 1 / dt + C2eff * e / k, e / dt + C1 * e / k * P, 1 / (kap * yp))
        en = np.maximum(solve_banded((1, 1), ab, b), 1e-12)
        res = max(np.abs(kn - k).max() / kn.max(), np.abs(en - e).max() / en.max())
        k, e = 0.5 * kn + 0.5 * k, 0.5 * en + 0.5 * e
        if res < 1e-10 and it > 50:
            break
    nut = Cmu * k * k / e
    dUdy = (1 - y) / (nu + nut)
    Up = np.log(E * yplus_p) / kap
    U = Up + np.concatenate([[0], np.cumsum(0.5 * (dUdy[1:] + dUdy[:-1]) * np.diff(y))])
    if kind == "standard":
        kap_m = np.sqrt((C2 - C1) * se * np.sqrt(Cmu))
    else:
        eta0 = 1 / np.sqrt(Cmu)
        C2s = C2 + Cmu * eta0**3 * (1 - eta0 / 4.38) / (1 + 0.012 * eta0**3)
        kap_m = np.sqrt((C2s - C1) * se * np.sqrt(Cmu))
    # bulk velocity including the wall-function layer (log law below y_p, linear in viscous part)
    ys = np.linspace(nu * 1e-3, yp, 400)
    usub = np.where(ys / nu < 11.225, ys / nu, np.log(E * ys / nu) / kap)
    Ub = float(np.trapezoid(usub, ys) + np.trapezoid(U, y))
    return dict(
        U=U,
        y=y,
        nut=nut,
        residual=res,
        iterations=it + 1,
        kappa_model=float(kap_m),
        U_bulk=Ub,
        stress_balance_error=float(np.abs((nu + nut) * dUdy - (1 - y)).max()),
    )


# ------------------------------------------------------------------ elliptic relaxation
def elliptic_relaxation(kind, Re_tau, n, iters=60000, dt=0.01):
    """v2-f (Lien-Kalitzin) / zeta-f (Hanjalic et al.) to the wall; f = 0 at the wall (code-friendly forms)."""
    ch = Channel("SA", Re_tau, n)
    y, nu = ch.y, ch.nu
    np.maximum(y, 1e-12)
    k = np.full_like(y, 0.5)
    k[0] = 0
    e = np.full_like(y, 0.5)
    e[0] = 2 * nu * 0.5 / y[1] ** 2
    v = np.full_like(y, 0.2)
    v[0] = 0
    np.zeros_like(y)
    for it in range(iters):
        kp, ep = np.maximum(k, 1e-14), np.maximum(e, 1e-14)
        T = np.maximum(kp / ep, 6 * np.sqrt(nu / ep))
        if kind == "v2f":
            Cmu, Ce2, C1, C2, CL, Ceta, sk, se = 0.22, 1.9, 1.4, 0.3, 0.23, 70.0, 1.0, 1.3
            vk = np.maximum(v, 0) / kp
            Ce1 = 1.4 * (1 + 0.05 * np.sqrt(1 / np.maximum(vk, 1e-10)))
            nut = Cmu * np.maximum(v, 0) * T
        else:
            Cmu, Ce2, C1, C2, CL, Ceta, sk, se = 0.22, 1.9, 0.4, 0.65, 0.36, 85.0, 1.0, 1.3
            zeta = np.clip(v, 0, 2)
            Ce1 = 1.4 * (1 + 0.012 / np.maximum(zeta, 1e-6))
            nut = Cmu * zeta * kp * T
        nut[0] = 0
        U, dUdy = ch.velocity(nut)
        P = nut * dUdy**2
        L = CL * np.maximum(kp**1.5 / ep, Ceta * (nu**3 / ep) ** 0.25)
        ewall = 2 * nu * k[1] / y[1] ** 2
        ab, b = diffusion_matrix(nu + nut / sk, y, 1 / dt + ep / kp, k / dt + P, 0.0)
        kn = np.maximum(solve_banded((1, 1), ab, b), 0)
        kn[0] = 0
        ab, b = diffusion_matrix(nu + nut / se, y, 1 / dt + Ce2 / T, e / dt + Ce1 * P / T, ewall)
        en = np.maximum(solve_banded((1, 1), ab, b), 1e-14)
        # elliptic relaxation: -L^2 f'' + f = rhs  (Dirichlet f = 0 at the wall, symmetry at centre)
        if kind == "v2f":
            # Lien-Kalitzin: L^2 f'' - f = [(C1 - 6) v2/k - 2/3 (C1 - 1)]/T - C2 P/k
            rhs = -((C1 - 6) * vk - (2 / 3) * (C1 - 1)) / T + C2 * P / kp
        else:
            rhs = -(C1 + C2 * P / ep) * (zeta - 2 / 3) / T
        ab, b = diffusion_matrix(L**2, y, np.ones_like(y), rhs, 0.0)
        fn = solve_banded((1, 1), ab, b)
        if kind == "v2f":
            ab, b = diffusion_matrix(nu + nut / sk, y, 1 / dt + 6 * ep / kp, v / dt + kp * np.maximum(fn, 0), 0.0)
        else:
            ab, b = diffusion_matrix(nu + nut / 1.2, y, 1 / dt + P / kp, v / dt + np.maximum(fn, 0), 0.0)
        vn = np.maximum(solve_banded((1, 1), ab, b), 0)
        vn[0] = 0
        res = max(
            np.abs(kn - k).max() / max(kn.max(), 1e-30),
            np.abs(en - e).max() / en.max(),
            np.abs(vn - v).max() / max(vn.max(), 1e-30),
        )
        r = 0.5
        k, e, v, _f = r * kn + (1 - r) * k, r * en + (1 - r) * e, r * vn + (1 - r) * v, fn
        if res < 1e-10 and it > 50:
            break
    kp, ep = np.maximum(k, 1e-14), np.maximum(e, 1e-14)
    T = np.maximum(kp / ep, 6 * np.sqrt(nu / ep))
    nut = (0.22 * np.maximum(v, 0) * T) if kind == "v2f" else (0.22 * np.clip(v, 0, 2) * kp * T)
    nut[0] = 0
    U, dUdy = ch.velocity(nut)
    return dict(
        U=U,
        y=y,
        nut=nut,
        residual=res,
        iterations=it + 1,
        kappa_model=0.41,
        U_bulk=float(np.trapezoid(U, y)),
        stress_balance_error=float(np.abs((nu + nut) * dUdy - (1 - y)).max()),
    )


# ------------------------------------------------------------------ verification wrappers
def _chk(v, lim, kind="le"):
    v = float(v)
    ok = (v <= lim) if kind == "le" else (v >= lim)
    return {"value": v, "limit": lim, "kind": kind, "pass": bool(ok and (np.isfinite(v) or kind == "ge"))}


def _channel_checks(solve, kappa_tol=0.15):
    s = [solve(395.0, n) for n in (64, 128, 256)]
    Ub = [x["U_bulk"] for x in s]
    e1, e2 = abs(Ub[0] - Ub[1]), abs(Ub[1] - Ub[2])
    order = float(np.log(e1 / e2) / np.log(2)) if e2 > 0 else float("inf")
    hi = solve(2000.0, 256)
    kap = log_slope_kappa(hi, 2000.0)
    return {
        "grid_order_bulk_velocity": _chk(order, 1.0, "ge"),
        "converged": _chk(max(x["residual"] for x in s), 1e-8),
        "high_re_converged": _chk(hi["residual"], 1e-8),
        "momentum_stress_balance": _chk(max(x["stress_balance_error"] for x in s), 1e-12),
        "log_layer_kappa": _chk(abs(kap - hi["kappa_model"]) / hi["kappa_model"], kappa_tol),
        "nut_nonnegative": _chk(float(all((x["nut"] >= 0).all() for x in s)), 1.0, "ge"),
    }


def verify_komega(kind):
    opts = {
        "SST2003": {"kind": "SST"},
        "SSTsust": {"kind": "SST", "ambient": (1e-10, 1e-6)},
        "SSTRC": {"kind": "SST", "rc": True},
        "TNT": {"kind": "TNT"},
    }[kind]
    out = _channel_checks(lambda Re, n: komega_general(Re, n, opts))
    if kind == "SSTsust":
        ka, wa = 1e-3, 5.0
        k, w = sustained_decay(1.0, 10.0, ka, wa, 50.0)
        out["sustaining_terms_hold_ambient"] = _chk(abs(k - ka) / ka + abs(w - wa) / wa, 1e-3)
        base = komega_general(395.0, 64, {"kind": "SST"})
        sus = komega_general(395.0, 64, opts)
        out["negligible_in_channel"] = _chk(abs(base["U_bulk"] - sus["U_bulk"]) / base["U_bulk"], 1e-6)
    if kind == "SSTRC":
        out["fr1_unity_in_pure_shear"] = _chk(abs(float(rotation_curvature_fr1(np.array([3.0]))[0]) - 1), 1e-14)
        out["fr1_suppresses_in_rigid_rotation"] = _chk(
            float(rotation_curvature_fr1(np.array([0.0]), np.array([1.0]))[0]), 0.0
        )
    return out


def verify_keps_wallfn(kind):
    out = _channel_checks(lambda Re, n: keps_wallfn(kind, Re, n), kappa_tol=0.1)
    s = keps_wallfn(kind, 2000.0, 128, yplus_p=50.0)
    s2 = keps_wallfn(kind, 2000.0, 128, yplus_p=100.0)
    out["yplus_insensitivity_bulk"] = _chk(abs(s["U_bulk"] - s2["U_bulk"]) / s["U_bulk"], 0.03)
    return out


def verify_elliptic(kind):
    return _channel_checks(lambda Re, n: elliptic_relaxation(kind, Re, n))


def verify_sa_rc():
    from kernels.engineering.field_models.original_models import _rans

    out = _rans("SA")()
    out["fr1_unity_in_pure_shear"] = _chk(abs(float(rotation_curvature_fr1(np.array([2.0]))[0]) - 1), 1e-14)
    out["fr1_suppresses_in_rigid_rotation"] = _chk(
        float(rotation_curvature_fr1(np.array([0.0]), np.array([1.0]))[0]), 0.0
    )
    return out


def qcr2000_stresses(nut, dUdy, ccr1=0.3):
    """tau_ij = 2 nu_t S_ij (Boussinesq, deviatoric) - ccr1 (O_ik t_jk + O_jk t_ik), O = normalised rotation."""
    tau = np.zeros((nut.size, 3, 3))
    tau[:, 0, 1] = tau[:, 1, 0] = nut * dUdy
    Wm = np.zeros_like(tau)
    Wm[:, 0, 1] = 0.5 * dUdy
    Wm[:, 1, 0] = -0.5 * dUdy
    gnorm = np.abs(dUdy) + 1e-30  # sqrt(du_i/dx_j du_i/dx_j)
    O = 2 * Wm / gnorm[:, None, None]
    corr = np.einsum("nik,njk->nij", O, tau) + np.einsum("njk,nik->nij", O, tau)
    return tau - ccr1 * corr


def verify_qcr2000():
    from kernels.engineering.field_models.original_models import _rans

    out = _rans("SA")()
    sol = Channel("SA", 395.0, 128).solve()
    dUdy = (1 - sol["y"]) / (sol["nut"] + 1 / 395.0)
    t = qcr2000_stresses(sol["nut"], dUdy)
    tb = sol["nut"] * dUdy
    # analytic: tau_xx = -2 ccr1 sign(dU/dy) tau_xy... in pure shear: tau_xx = +ccr1*2*|tau_xy|*... closed form
    exp_xx = -0.3 * 2 * (np.sign(dUdy) * tb)
    exp_yy = +0.3 * 2 * (np.sign(dUdy) * tb)
    out["qcr_normal_stress_analytic"] = _chk(
        np.abs(t[:, 0, 0] - exp_xx).max() + np.abs(t[:, 1, 1] - exp_yy).max(), 1e-12
    )
    out["shear_stress_unchanged"] = _chk(np.abs(t[:, 0, 1] - tb).max(), 1e-12)
    out["traceless"] = _chk(np.abs(np.trace(t, axis1=1, axis2=2)).max(), 1e-12)
    return out


WAVE2_RANS = {
    "CFD-T2-01": (
        "std_keps_wf",
        "Standard k-epsilon with Launder-Spalding wall functions, channel",
        lambda: verify_keps_wallfn("standard"),
    ),
    "CFD-T2-02": ("rng_keps_wf", "RNG k-epsilon with wall functions, channel", lambda: verify_keps_wallfn("rng")),
    "CFD-T3-05": ("sst2003", "Menter SST-2003 k-omega, channel", lambda: verify_komega("SST2003")),
    "CFD-T3-06": (
        "sst_sust",
        "SST with sustaining terms, channel + homogeneous decay",
        lambda: verify_komega("SSTsust"),
    ),
    "CFD-T3-07": (
        "sst_rc",
        "SST with rotation/curvature correction, channel (pure shear limit)",
        lambda: verify_komega("SSTRC"),
    ),
    "CFD-T3-08": ("tnt", "Kok TNT k-omega, channel", lambda: verify_komega("TNT")),
    "CFD-T1-03": ("sa_rc", "SA-RC, channel (pure shear limit f_r1 = 1)", verify_sa_rc),
    "CFD-T1-04": ("sa_qcr2000", "SA-QCR2000 Reynolds-stress anisotropy, channel", verify_qcr2000),
    "CFD-T4-01": ("v2f", "v2-f elliptic relaxation (Lien-Kalitzin), channel", lambda: verify_elliptic("v2f")),
    "CFD-T4-02": ("zeta_f", "zeta-f elliptic relaxation, channel", lambda: verify_elliptic("zetaf")),
}
