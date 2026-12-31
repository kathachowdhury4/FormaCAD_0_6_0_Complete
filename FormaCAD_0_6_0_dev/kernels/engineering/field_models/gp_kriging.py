"""Gaussian-process regression (kriging, registry CFD-RO-04) and the physics-guided residual surrogate (CFD-RO-11).

Marginal-likelihood hyper-parameters; leave-one-out validation. Lives in equation_adapters so the verification
evidence of the ML registry models is bound to this exact code by the solver hash.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from kernels.engineering.flow_core.errors import InputDataError


@dataclass
class GP:
    length: np.ndarray | None = None
    signal: float = 1.0
    noise: float = 1e-2

    def _k(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d = (A[:, None, :] - B[None, :, :]) / self.length
        return self.signal**2 * np.exp(-0.5 * (d * d).sum(-1))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GP":
        if X.shape[0] < 4:
            raise InputDataError("GP needs at least 4 training points", context={"n": int(X.shape[0])})
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-12
        self.my, self.sy = float(y.mean()), float(y.std() + 1e-12)
        Xs, ys = (X - self.mx) / self.sx, (y - self.my) / self.sy
        d = X.shape[1]

        def nll(p: np.ndarray) -> float:
            self.length, self.signal, self.noise = np.exp(p[:d]), float(np.exp(p[d])), float(np.exp(p[d + 1]))
            K = self._k(Xs, Xs) + (self.noise**2 + 1e-8) * np.eye(len(ys))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e10
            a = np.linalg.solve(L.T, np.linalg.solve(L, ys))
            return float(0.5 * ys @ a + np.log(np.diag(L)).sum())

        best = min(
            (
                minimize(
                    nll,
                    np.r_[np.full(d, np.log(s)), 0.0, np.log(0.3)],
                    method="L-BFGS-B",
                    bounds=[(-3, 3)] * d + [(-3, 3), (-6, 1)],
                )
                for s in (0.5, 1.5)
            ),
            key=lambda r: r.fun,
        )
        nll(best.x)
        self.Xs, self.ys = Xs, ys
        K = self._k(Xs, Xs) + (self.noise**2 + 1e-8) * np.eye(len(ys))
        self.alpha = np.linalg.solve(K, ys)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.my + self.sy * (self._k((X - self.mx) / self.sx, self.Xs) @ self.alpha)


def loo_rmse(X: np.ndarray, y: np.ndarray, base: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Leave-one-out RMSE of GP (on y - base if base is given, i.e. physics-guided residual learning)."""
    target = y - (base if base is not None else 0.0)
    pred = np.empty_like(y)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        gp = GP().fit(X[m], target[m])
        pred[i] = gp.predict(X[i : i + 1])[0] + (base[i] if base is not None else 0.0)
    return float(np.sqrt(np.mean((pred - y) ** 2))), pred


# ---- physics-guided residual surrogate (CFD-RO-11) ---------------------------------------------------------------
def _design(X: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Scaling-law features: log(x) for strictly positive inputs (power law), x itself otherwise, plus a constant."""
    cols = [np.log(X[:, j]) if positive[j] else X[:, j] for j in range(X.shape[1])]
    return np.column_stack([np.ones(len(X))] + cols)


def power_law_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Least-squares engineering scaling law. For positive y: log y = c + sum a_j log x_j (+ b_k x_k for inputs
    that can be zero or negative). Otherwise the same features predict y linearly. Returns (coefficients,
    positive-input mask, log_target)."""
    positive = np.all(X > 0, axis=0)
    log_t = bool(np.all(y > 0))
    A = _design(X, positive)
    t = np.log(y) if log_t else y
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    return coef, positive, log_t


def power_law_predict(X: np.ndarray, coef: np.ndarray, positive: np.ndarray, log_t: bool) -> np.ndarray:
    t = _design(X, positive) @ coef
    return np.exp(t) if log_t else t


def physics_guided_loo(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Leave-one-out RMSE of the physics-guided surrogate: scaling-law baseline + GP on the residual.
    The baseline is refitted inside every fold, so the held-out point never informs its own prediction."""
    if len(y) < max(6, X.shape[1] + 3):
        raise InputDataError("physics-guided surrogate needs more points than inputs + 3", context={"n": len(y)})
    pred = np.empty_like(y, dtype=float)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        coef, pos, lt = power_law_fit(X[m], y[m])
        base_tr = power_law_predict(X[m], coef, pos, lt)
        gp = GP().fit(X[m], y[m] - base_tr)
        pred[i] = power_law_predict(X[i : i + 1], coef, pos, lt)[0] + gp.predict(X[i : i + 1])[0]
    return float(np.sqrt(np.mean((pred - y) ** 2))), pred


def verify_physics_guided() -> dict:
    """Checks for CFD-RO-11 (analytic recovery of an exact scaling law; extrapolation advantage over a plain GP)."""
    from kernels.engineering.field_models.evidence import c

    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(1, 10, 40), rng.uniform(0.5, 5, 40), rng.uniform(-1, 1, 40)])
    y_exact = 3.0 * X[:, 0] ** 1.8 * X[:, 1] ** -0.5 * np.exp(0.3 * X[:, 2])
    coef, pos, lt = power_law_fit(X, y_exact)
    expected = np.array([np.log(3.0), 1.8, -0.5, 0.3])
    _, pred_exact = physics_guided_loo(X[:20], y_exact[:20])
    # extrapolation: train on x0 < 6, test on x0 > 6 with a smooth residual on top of the scaling law
    y = y_exact * (1 + 0.05 * np.sin(X[:, 1]))
    tr, te = X[:, 0] < 6, X[:, 0] >= 6
    coef2, pos2, lt2 = power_law_fit(X[tr], y[tr])
    base = power_law_predict(X[tr], coef2, pos2, lt2)
    gp_r = GP().fit(X[tr], y[tr] - base)
    p_pg = power_law_predict(X[te], coef2, pos2, lt2) + gp_r.predict(X[te])
    p_gp = GP().fit(X[tr], y[tr]).predict(X[te])
    e_pg = float(np.sqrt(np.mean((p_pg - y[te]) ** 2)))
    e_gp = float(np.sqrt(np.mean((p_gp - y[te]) ** 2)))
    return {
        "analytic_scaling_law_exponents_recovered": c(float(np.abs(coef - expected).max()), 1e-9),
        "analytic_exact_law_loo_error": c(float(np.abs(pred_exact - y_exact[:20]).max() / y_exact[:20].max()), 1e-4),
        "extrapolation_error_ratio_vs_plain_gp": c(e_pg / e_gp, 0.33),
        "log_target_selected_for_positive_data": c(float(lt and pos[0] and pos[1] and not pos[2]), 1.0, "ge"),
    }
