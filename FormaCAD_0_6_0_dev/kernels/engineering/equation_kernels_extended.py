"""Explicit reduced-order numerical operators corresponding to the 10 previously blocked equation families.
Synthetic fixture inputs are NOT measured physical UC observations. 1D/scalar approximations are NOT full production UC solvers.
"""

import numpy as np
from scipy.linalg import expm


def solve(family, variant, p):
    if variant not in (0, 1):
        raise ValueError("one upgrade only")
    if family == "Heat transfer":
        rho, c, k, q, T0, dt = map(
            float, (p["rho"], p["heat_capacity"], p["conductivity"], p["source"], p["initial_temperature"], p["dt"])
        )
        if min(rho, c, k, dt) <= 0:
            raise ValueError("positive material constants and dt required")
        n = 12
        dx = 1 / (n - 1)
        T = np.full(n, T0)
        T[0] = p["left_temperature"]
        T[-1] = p["right_temperature"]
        if variant:
            k = k * (1 + p["temperature_coefficient"] * (T0 - 300))
        if k <= 0:
            raise ValueError("nonpositive upgraded conductivity")
        A = (
            np.diag(np.full(n - 2, rho * c / dt + 2 * k / dx**2))
            + np.diag(np.full(n - 3, -k / dx**2), 1)
            + np.diag(np.full(n - 3, -k / dx**2), -1)
        )
        rhs = np.full(n - 2, rho * c * T0 / dt + q)
        rhs[0] += k * p["left_temperature"] / dx**2
        rhs[-1] += k * p["right_temperature"] / dx**2
        return float(np.linalg.solve(A, rhs).mean())
    if family == "Electrical networks":
        C, G, I, v0, dt = map(float, (p["capacitance"], p["conductance"], p["current"], p["initial_voltage"], p["dt"]))
        if C <= 0 or G < 0 or dt <= 0:
            raise ValueError("invalid circuit")
        if not variant:
            return (C * v0 + dt * I) / (C + dt * G)
        alpha = float(p["nonlinear_coefficient"])
        a = dt * alpha
        b = C + dt * G
        c = -(C * v0 + dt * I)
        if alpha < 0:
            raise ValueError("positive nonlinear coefficient required")
        from scipy.optimize import brentq

        f = lambda v: C * (v - v0) + dt * (G * v + alpha * v * abs(v) - I)
        return float(brentq(f, -1e6, 1e6))
    if family == "Constrained optimization":
        target, limit = map(float, (p["target"], p["upper_bound"]))
        if limit < 0:
            raise ValueError("invalid bound")
        if not variant:
            return float(np.clip(target, 0, limit))
        risk = float(p["risk_penalty"])
        unc = float(p["uncertainty_margin"])
        if risk < 0 or unc < 0 or unc > limit:
            raise ValueError("invalid risk/uncertainty")
        return float(np.clip(target / (1 + risk), 0, limit - unc))
    if family == "Control systems":
        a, b, x, u, dt = map(float, (p["a"], p["b"], p["initial_state"], p["control"], p["dt"]))
        if dt <= 0:
            raise ValueError("invalid dt")
        if not variant:
            return float(x + dt * (a * x + b * u))
        w, e, q, r, target = map(
            float, (p["disturbance"], p["disturbance_gain"], p["state_weight"], p["control_weight"], p["target"])
        )
        if q <= 0 or r <= 0:
            raise ValueError("invalid weights")
        opt = -(q * dt * b * (x + dt * a * x + dt * e * w - target)) / (r + q * (dt * b) ** 2)
        return float(x + dt * (a * x + b * opt + e * w))
    if family == "Solid mechanics":
        E, area, length, force = map(float, (p["young_modulus"], p["area"], p["length"], p["force"]))
        if min(E, area, length) <= 0:
            raise ValueError("invalid elastic properties")
        damage = float(p["damage"]) if variant else 0
        if not 0 <= damage < 1:
            raise ValueError("damage must be in [0,1)")
        return float(force * length / ((1 - damage) * E * area))
    if family == "Fluid dynamics":
        rho, mu, pressure_gradient, length = map(
            float, (p["density"], p["viscosity"], p["pressure_gradient"], p["channel_width"])
        )
        if min(rho, mu, length) <= 0:
            raise ValueError("invalid flow constants")
        mu_eff = mu + (float(p["eddy_viscosity"]) if variant else 0)
        if mu_eff <= 0:
            raise ValueError("invalid eddy viscosity")
        # plane Poiseuille average velocity for fully developed laminar 1D reduced benchmark
        return float(-pressure_gradient * length**2 / (12 * mu_eff))
    if family == "Statistical learning":
        X = np.asarray(p["features"], dtype=float)
        y = np.asarray(p["targets"], dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("invalid training matrix")
        if not variant:
            theta = np.linalg.lstsq(X, y, rcond=None)[0]
        else:
            w = np.asarray(p["weights"], dtype=float)
            lam = float(p["regularization"])
            if len(w) != len(y) or min(w) < 0 or lam < 0:
                raise ValueError("invalid weights")
            theta = np.linalg.solve(X.T @ (w[:, None] * X) + lam * np.eye(X.shape[1]), X.T @ (w * y))
        return float(np.linalg.norm(y - X @ theta) / np.sqrt(len(y)))
    if family == "Energy balance":
        E, Pin, Pout, dt = map(float, (p["initial_energy"], p["power_in"], p["power_out"], p["dt"]))
        if dt <= 0:
            raise ValueError("invalid dt")
        if not variant:
            return E + dt * (Pin - Pout)
        eta, loss = map(float, (p["efficiency"], p["loss_coefficient"]))
        if not 0 <= eta <= 1 or loss < 0:
            raise ValueError("invalid efficiency/loss")
        return float((E + dt * (eta * Pin - Pout)) / (1 + dt * loss))
    if family == "Quantum mechanics":
        H = np.asarray(p["hamiltonian"], dtype=complex)
        psi = np.asarray(p["initial_wavefunction"], dtype=complex)
        dt = float(p["dt"])
        hbar = float(p["hbar"])
        if dt < 0 or hbar <= 0 or H.shape != (len(psi), len(psi)) or not np.allclose(H, H.conj().T):
            raise ValueError("invalid Hermitian Hamiltonian")
        if variant:
            V = np.asarray(p["perturbation"], dtype=complex)
            if V.shape != H.shape or not np.allclose(V, V.conj().T):
                raise ValueError("invalid Hermitian perturbation")
            H = H + V
        final = expm(-1j * H * dt / hbar) @ psi
        return float(np.real(np.vdot(final, H @ final)))
    if family == "Semiconductor transport":
        eps, rho, length, vl, vr = map(
            float, (p["permittivity"], p["charge_density"], p["length"], p["left_potential"], p["right_potential"])
        )
        if eps <= 0 or length <= 0:
            raise ValueError("invalid material")
        if variant:
            eps *= 1 + float(p["field_coefficient"]) * abs(vr - vl) / length
            if eps <= 0:
                raise ValueError("invalid field-dependent permittivity")
        n = 16
        dx = length / (n - 1)
        A = np.diag(np.full(n - 2, 2.0)) + np.diag(np.full(n - 3, -1.0), 1) + np.diag(np.full(n - 3, -1.0), -1)
        rhs = np.full(n - 2, rho * dx**2 / eps)
        rhs[0] += vl
        rhs[-1] += vr
        return float(np.linalg.solve(A, rhs).mean())
    raise NotImplementedError(family)
