"""Algorithm-selectable numerical kernels with explicit preconditions and diagnostics.

Methods are standard numerical implementations or SciPy library adapters.
No algorithm selection constitutes an independently qualified engineering result.
"""

from __future__ import annotations
import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla
from scipy import optimize
from .core import require, number, integer, vector, InputError
from .models import expression

LINEAR_METHODS = (
    "lu",
    "qr",
    "svd",
    "cholesky",
    "ldl",
    "sparse_direct",
    "cg",
    "minres",
    "gmres",
    "bicgstab",
    "cgs",
    "tfqmr",
    "lgmres",
    "gcrotmk",
    "qmr",
    "lsqr",
    "lsmr",
)
ROOT_METHODS = ("bisect", "brentq", "brenth", "ridder", "toms748", "secant", "newton", "halley")
OPT_METHODS = ("Nelder-Mead", "Powell", "BFGS", "CG", "L-BFGS-B", "SLSQP", "trust-constr")


def _matrix(raw, max_size=300):
    require(isinstance(raw, list) and 1 <= len(raw) <= max_size, "Matrix dimensions")
    n = len(raw)
    return np.array([vector(row, n, "matrix entry", -1e100, 1e100) for row in raw])


def linear_system(matrix, rhs, method="qr", rtol=1e-9, maxiter=1000):
    """Solve a square linear system, report explicit forward residual and backward error."""
    require(method in LINEAR_METHODS, "Unsupported linear algorithm")
    A = _matrix(matrix)
    n = len(A)
    b = np.array(vector(rhs, n, "right-hand side", -1e100, 1e100))
    tol = number(rtol, "relative tolerance", 1e-14, 0.1)
    limit = integer(maxiter, "iteration limit", 1, 10000)
    symmetric = np.allclose(A, A.T, rtol=1e-12, atol=1e-12 * max(1.0, float(np.max(np.abs(A)))))
    calls = 0
    info = 0
    if method in ("cholesky", "cg", "minres", "ldl"):
        require(symmetric, "Method requires a symmetric matrix")
    if method in ("cholesky", "cg"):
        try:
            linalg.cholesky(A, lower=True)
        except linalg.LinAlgError as exc:
            raise InputError("Method requires positive definite matrix") from exc
    try:
        if method == "lu":
            x = linalg.lu_solve(linalg.lu_factor(A), b)
        elif method == "qr":
            q, r = linalg.qr(A)
            x = linalg.solve_triangular(r, q.T @ b)
        elif method == "svd":
            u, s, v = linalg.svd(A)
            threshold = np.finfo(float).eps * n * s[0]
            require(s[-1] > threshold, "Rank deficient square system")
            x = v.T @ ((u.T @ b) / s)
        elif method == "cholesky":
            x = linalg.cho_solve(linalg.cho_factor(A, lower=True), b)
        elif method == "ldl":
            lu, d, perm = linalg.ldl(A, lower=True, hermitian=True)
            # A = lu D lu.T; row permutation makes L triangular.
            L = lu[perm, :]
            bp = b[perm]
            z = linalg.solve_triangular(L, bp, lower=True, unit_diagonal=True)
            y = linalg.solve(d, z, assume_a="sym")
            xp = linalg.solve_triangular(L.T, y, lower=False, unit_diagonal=True)
            x = np.empty(n)
            x[perm] = xp
        elif method == "sparse_direct":
            x = spla.spsolve(sparse.csc_matrix(A), b)
        elif method in ("lsqr", "lsmr"):
            fn = {"lsqr": spla.lsqr, "lsmr": spla.lsmr}[method]
            params = {"atol": tol, "btol": tol, ("iter_lim" if method == "lsqr" else "maxiter"): limit}
            result = fn(sparse.csr_matrix(A), b, **params)
            x, info, calls = result[:3]
            info = 0 if info in (0, 1, 2, 4, 5) else int(info)
        else:

            def cb(_):
                nonlocal calls
                calls += 1

            methods = {
                "cg": spla.cg,
                "minres": spla.minres,
                "gmres": spla.gmres,
                "bicgstab": spla.bicgstab,
                "cgs": spla.cgs,
                "tfqmr": spla.tfqmr,
                "lgmres": spla.lgmres,
                "gcrotmk": spla.gcrotmk,
                "qmr": spla.qmr,
            }
            kwargs = {"rtol": tol, "maxiter": limit, "callback": cb}
            if method != "minres":
                kwargs["atol"] = 0.0
            if method == "gmres":
                kwargs["callback_type"] = "legacy"
            x, info = methods[method](sparse.csr_matrix(A), b, **kwargs)
    except (linalg.LinAlgError, ValueError, ArithmeticError) as exc:
        raise InputError("Linear algorithm failed for the supplied system") from exc
    require(np.all(np.isfinite(x)), "Nonfinite linear solution")
    residual = float(np.linalg.norm(A @ x - b))
    bnorm = float(np.linalg.norm(b))
    backward = residual / max(np.finfo(float).tiny, float(np.linalg.norm(A, ord=2) * np.linalg.norm(x) + bnorm))
    relative = residual / max(bnorm, np.finfo(float).tiny) if bnorm else residual
    condition = float(np.linalg.cond(A))
    return {
        "method": method,
        "solution": x,
        "residual_norm": residual,
        "relative_residual": relative,
        "backward_error": backward,
        "condition_number": condition if np.isfinite(condition) else None,
        "iterations_or_callbacks": int(calls),
        "solver_info": int(info),
        "converged": bool(info == 0 and relative <= tol * 10),
        "qualified": False,
    }


def scalar_root(
    formula, method, interval, initial=None, derivative=None, second_derivative=None, xtol=1e-10, maxiter=200
):
    require(method in ROOT_METHODS, "Unsupported root method")
    a, b = vector(interval, 2, "interval", -1e10, 1e10)
    require(a < b, "Increasing interval")
    tol = number(xtol, "root tolerance", 1e-14, 0.1)
    limit = integer(maxiter, "iteration limit", 1, 10000)

    def function(text):
        f = expression(text, {"x"})
        return lambda x: f({"x": float(x)})

    f = function(formula)
    kwargs = {"method": method, "xtol": tol, "maxiter": limit}
    if method in ROOT_METHODS[:5]:
        fa, fb = f(a), f(b)
        if fa == 0 or fb == 0:
            return {
                "method": method,
                "root": a if fa == 0 else b,
                "residual": 0.0,
                "iterations": 0,
                "evaluations": 2,
                "converged": True,
                "inside_original_interval": True,
                "qualified": False,
                "scope": "Computed zero at bracket endpoint; numerical evidence only.",
            }
        require(np.sign(fa) != np.sign(fb), "Sign-changing bracket required")
        kwargs["bracket"] = (a, b)
    else:
        kwargs["x0"] = number(initial if initial is not None else (a + b) / 2, "initial root estimate", a, b)
        if method == "secant":
            kwargs["x1"] = b if kwargs["x0"] != b else a
        else:
            require(isinstance(derivative, str), "Explicit first derivative required")
            kwargs["fprime"] = function(derivative)
            if method == "halley":
                require(isinstance(second_derivative, str), "Explicit second derivative required")
                kwargs["fprime2"] = function(second_derivative)
    try:
        r = optimize.root_scalar(f, **kwargs)
    except (ValueError, ArithmeticError) as exc:
        raise InputError("Root algorithm failed") from exc
    residual = abs(f(r.root))
    return {
        "method": method,
        "root": float(r.root),
        "residual": float(residual),
        "iterations": int(r.iterations),
        "evaluations": int(r.function_calls),
        "converged": bool(r.converged),
        "inside_original_interval": bool(a <= r.root <= b),
        "qualified": False,
        "scope": "Local or bracketed scalar solve; continuity and uniqueness not proven.",
    }


def local_optimization(formula, variables, initial, method="BFGS", bounds=None, maxiter=300, consent=False):
    """Opt-in mathematical design search, never automatically promotes a result."""
    require(consent is True, "Explicit optimization consent required")
    require(method in OPT_METHODS, "Unsupported optimizer")
    require(
        isinstance(variables, list)
        and 1 <= len(variables) <= 12
        and all(isinstance(x, str) and x.isidentifier() for x in variables)
        and len(set(variables)) == len(variables),
        "Variable names",
    )
    n = len(variables)
    x0 = np.array(vector(initial, n, "initial point", -1e8, 1e8))
    limit = integer(maxiter, "iteration budget", 1, 2000)
    f = expression(formula, set(variables))
    calls = 0

    def obj(x):
        nonlocal calls
        calls += 1
        require(calls <= 100000, "Objective evaluation budget")
        return f({key: float(value) for key, value in zip(variables, x)})

    bound = None
    if bounds is not None:
        require(method in ("Nelder-Mead", "Powell", "L-BFGS-B", "SLSQP", "trust-constr"), "Method cannot honor bounds")
        require(isinstance(bounds, list) and len(bounds) == n, "Bound count")
        bound = [vector(b, 2, "bound", -1e8, 1e8) for b in bounds]
        require(all(lo <= x <= hi and lo < hi for x, (lo, hi) in zip(x0, bound)), "Initial point outside bounds")
    initial_value = obj(x0)
    result = optimize.minimize(obj, x0, method=method, bounds=bound, options={"maxiter": limit})
    inside = bound is None or all(lo - 1e-9 <= x <= hi + 1e-9 for x, (lo, hi) in zip(result.x, bound))
    return {
        "method": method,
        "baseline": initial_value,
        "candidate": float(result.fun),
        "variables": dict(zip(variables, result.x)),
        "converged": bool(result.success and inside),
        "evaluations": calls,
        "within_bounds": bool(inside),
        "improved": bool(inside and result.fun < initial_value),
        "promoted": False,
        "qualified": False,
        "scope": "Local mathematical search; no global optimality or engineering compliance claim.",
    }
