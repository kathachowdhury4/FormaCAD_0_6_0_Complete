"""UG/PG numerical mathematics: explicit operators and named family presets."""

from __future__ import annotations
import math, itertools
import numpy as np
from scipy import linalg, optimize, integrate, interpolate, special, sparse
from scipy.sparse import csgraph
from kernels.quantitative.core import add, arr, integer, positive, verify


def configs(fn):
    return [fn(i) for i in range(1, 11)]


def reg(key, title, cat, level, eq, fn, solve, upgrade=None):
    add("mathematics", "MATH-" + key, title, cat, level, eq, configs(fn), solve, upgrade)


def matrix_fixture(i):
    rng = np.random.default_rng(100 + i)
    n = i + 1
    A = rng.integers(-3, 4, size=(n, n)).astype(float)
    A = A.T @ A + np.eye(n) * (i + 1)
    return A


def matsetup(i, extra=None):
    return (f"order {i + 1}", {"A": matrix_fixture(i).tolist(), **(extra(i) if extra else {})})


def matrix(p):
    a = arr(p["A"], 2, 10000)
    if max(a.shape) > 100:
        raise ValueError("Matrix order exceeds 100")
    return a


def square(p):
    a = matrix(p)
    if a.shape[0] != a.shape[1]:
        raise ValueError("Square matrix required")
    return a


def err(x):
    return float(np.linalg.norm(x))


def solve_linear(p):
    A = square(p)
    b = arr(p["b"])
    x = linalg.solve(A, b)
    return verify({"x": x}, linear_residual=(err(A @ x - b), 1e-7))


reg(
    "001",
    "Linear system by pivoted elimination",
    "Linear algebra",
    "UG",
    "Ax=b",
    lambda i: matsetup(i, lambda j: {"b": list(range(1, j + 2))}),
    solve_linear,
)


def least_squares(p):
    A = matrix(p)
    b = arr(p["b"])
    x, res, rank, s = linalg.lstsq(A, b)
    r = A @ x - b
    return verify({"x": x, "rank": rank, "residual_norm": err(r)}, normal_equations=(err(A.T @ r), 1e-7))


reg(
    "002",
    "Overdetermined least squares",
    "Linear algebra",
    "UG",
    "min ||Ax-b||²",
    lambda i: (
        f"{i + 4} observations",
        {
            "A": np.column_stack([np.ones(i + 4), np.arange(i + 4)]).tolist(),
            "b": (2 + 3 * np.arange(i + 4) + np.sin(np.arange(i + 4))).tolist(),
        },
    ),
    least_squares,
)


def qr(p):
    A = matrix(p)
    Q, R = linalg.qr(A, mode="economic")
    return verify(
        {"Q": Q, "R": R}, reconstruction=(err(Q @ R - A), 1e-8), orthogonality=(err(Q.T @ Q - np.eye(Q.shape[1])), 1e-8)
    )


reg("003", "Householder QR factorization", "Linear algebra", "UG", "A=QR, QᵀQ=I", matsetup, qr)


def svd(p):
    A = matrix(p)
    U, s, V = linalg.svd(A, full_matrices=False)
    return verify({"U": U, "singular_values": s, "Vt": V}, reconstruction=(err((U * s) @ V - A), 1e-8))


reg("004", "Singular value decomposition", "Linear algebra", "PG", "A=UΣVᵀ", matsetup, svd)


def eig(p):
    A = square(p)
    if not np.allclose(A, A.T):
        raise ValueError("Symmetric matrix required")
    w, V = linalg.eigh(A)
    return verify({"eigenvalues": w, "eigenvectors": V}, eigen_residual=(err(A @ V - V * w), 1e-8))


reg("005", "Symmetric spectral theorem", "Linear algebra", "UG", "AV=VΛ", matsetup, eig)


def chol(p):
    A = square(p)
    if not np.allclose(A, A.T):
        raise ValueError("Symmetric matrix required")
    L = linalg.cholesky(A, lower=True)
    return verify({"L": L}, reconstruction=(err(L @ L.T - A), 1e-8), positive_diagonal=np.all(np.diag(L) > 0))


reg("006", "Cholesky positive-definite factorization", "Linear algebra", "UG", "A=LLᵀ", matsetup, chol)


def lu(p):
    A = square(p)
    P, L, U = linalg.lu(A)
    return verify({"P": P, "L": L, "U": U}, reconstruction=(err(P @ L @ U - A), 1e-8))


reg("007", "LU factorization with pivoting", "Linear algebra", "UG", "A=PLU", matsetup, lu)


def pinv(p):
    A = matrix(p)
    B = linalg.pinv(A)
    return verify({"pseudoinverse": B}, penrose_1=(err(A @ B @ A - A), 1e-7), penrose_2=(err(B @ A @ B - B), 1e-7))


reg("008", "Moore–Penrose pseudoinverse", "Linear algebra", "PG", "AA⁺A=A; A⁺AA⁺=A⁺", matsetup, pinv)


def mexp(p):
    A = square(p)
    E = linalg.expm(A)
    inv = linalg.expm(-A)
    return verify({"exponential": E}, inverse_identity=(err(E @ inv - np.eye(len(A))), 1e-8))


reg(
    "009",
    "Matrix exponential",
    "Linear algebra",
    "PG",
    "exp(A)exp(-A)=I",
    lambda i: (f"scaled generator {i}/10", {"A": [[0, i / 10], [-i / 10, 0]]}),
    mexp,
)


def gram(p):
    A = matrix(p)
    q = []
    for col in A.T:
        u = col.copy()
        for v in q:
            u -= v * np.dot(v, u)
        n = err(u)
        if n < 1e-10:
            raise ValueError("Dependent vectors")
        q.append(u / n)
    Q = np.array(q).T
    return verify({"basis": Q}, orthogonality=(err(Q.T @ Q - np.eye(len(q))), 1e-8), span=(err(Q @ Q.T @ A - A), 1e-8))


reg("010", "Modified Gram–Schmidt basis", "Linear algebra", "UG", "qᵢ=(vᵢ−Σ⟨vᵢ,qⱼ⟩qⱼ)/norm", matsetup, gram)


def determinant(p):
    A = square(p)
    s, log = np.linalg.slogdet(A)
    d = linalg.det(A)
    return verify(
        {"determinant": d, "sign": s, "log_abs": log}, lu_sign=(abs(d - s * np.exp(log)) / max(1, abs(d)), 1e-7)
    )


reg(
    "011", "Determinant and log determinant", "Linear algebra", "UG", "det(A)=sign·exp(log|det|)", matsetup, determinant
)


def power(p):
    A = square(p)
    n = integer(p["iterations"], 1, 500)
    x = np.ones(len(A))
    x /= err(x)
    for _ in range(n):
        x = A @ x
        if err(x) == 0:
            raise ValueError("Zero iteration vector")
        x /= err(x)
    w = float(x @ A @ x)
    return verify({"eigenvalue": w, "vector": x}, eigen_residual=(err(A @ x - w * x), 1e-6))


reg(
    "012",
    "Power iteration dominant eigenpair",
    "Numerical linear algebra",
    "PG",
    "xₖ₊₁=Axₖ/||Axₖ||",
    lambda i: (f"spectral separation {i + 1}", {"A": [[10 + i, 1], [1, 2]], "iterations": 40}),
    power,
    lambda p: {**p, "iterations": min(500, p["iterations"] * 2)},
)


def egcd(p):
    a = integer(p["a"], 1, 1000000)
    b = integer(p["b"], 1, 1000000)
    r, s, t = a, 1, 0
    rr, ss, tt = b, 0, 1
    while rr:
        q = r // rr
        r, rr = rr, r - q * rr
        s, ss = ss, s - q * ss
        t, tt = tt, t - q * tt
    return verify({"gcd": r, "bezout": [s, t]}, bezout=(a * s + b * t - r, 0), gcd=r == math.gcd(a, b))


reg(
    "013",
    "Extended Euclidean algorithm",
    "Number theory",
    "UG",
    "ax+by=gcd(a,b)",
    lambda i: (f"integer pair {i}", {"a": 42 * i + 14, "b": 30 * i + 10}),
    egcd,
)


def crt(p):
    m = [integer(x, 2, 10000) for x in p["moduli"]]
    r = [integer(x, 0, 10000) for x in p["residues"]]
    if len(m) != len(r) or len(m) > 8 or any(math.gcd(a, b) != 1 for a, b in itertools.combinations(m, 2)):
        raise ValueError("Pairwise coprime moduli required")
    M = math.prod(m)
    x = sum(v * (M // q) * pow(M // q, -1, q) for v, q in zip(r, m)) % M
    return verify({"solution": x, "period": M}, all_congruences=all(x % q == v % q for v, q in zip(r, m)))


reg(
    "014",
    "Chinese remainder theorem",
    "Number theory",
    "UG",
    "x≡aᵢ mod mᵢ",
    lambda i: (f"residue set {i}", {"moduli": [3, 5, 7], "residues": [i % 3, i % 5, i % 7]}),
    crt,
)


def modinv(p):
    a = integer(p["a"], 1, 100000)
    m = integer(p["modulus"], 2, 100000)
    x = pow(a, -1, m)
    return verify({"inverse": x}, congruence=(a * x) % m == 1)


reg(
    "015",
    "Modular multiplicative inverse",
    "Number theory",
    "UG",
    "ax≡1 (mod m)",
    lambda i: (f"residue {i}", {"a": i, "modulus": 101}),
    modinv,
)


def order(p):
    a = integer(p["a"], 1, 10000)
    m = integer(p["modulus"], 2, 10000)
    if math.gcd(a, m) != 1:
        raise ValueError("Unit required")
    y = a % m
    k = 1
    while y != 1:
        y = y * a % m
        k += 1
    return verify({"order": k}, identity=pow(a, k, m) == 1, minimal=all(pow(a, j, m) != 1 for j in range(1, k)))


reg(
    "016",
    "Multiplicative group order",
    "Abstract algebra",
    "UG",
    "ordₘ(a)=min{k>0:aᵏ=1}",
    lambda i: (f"unit {i}", {"a": i, "modulus": 101}),
    order,
)


def totient(p):
    n = integer(p["n"], 2, 100000)
    x = n
    phi = n
    prime = 2
    while prime * prime <= x:
        if x % prime == 0:
            phi -= phi // prime
            while x % prime == 0:
                x //= prime
        prime += 1
    if x > 1:
        phi -= phi // x
    return verify({"totient": phi}, coprime_count=(phi - sum(math.gcd(k, n) == 1 for k in range(1, n)), 0))


reg(
    "017",
    "Euler totient by prime factorization",
    "Number theory",
    "UG",
    "φ(n)=n∏(1−1/p)",
    lambda i: (f"composite {12 * i}", {"n": 12 * i}),
    totient,
)


def cyclic(p):
    n = integer(p["n"], 2, 30)
    T = (np.arange(n)[:, None] + np.arange(n)[None, :]) % n
    return verify(
        {"cayley_table": T, "generators": [k for k in range(n) if math.gcd(k, n) == 1]},
        identity=np.array_equal(T[0], np.arange(n)),
        latin=all(len(set(row)) == n for row in T),
        associative=all(T[T[i, j], k] == T[i, T[j, k]] for i, j, k in itertools.product(range(n), repeat=3)),
    )


reg(
    "018",
    "Cyclic group Cayley table",
    "Abstract algebra",
    "UG",
    "Zₙ under addition modulo n",
    lambda i: (f"Z/{i + 1}Z", {"n": i + 1}),
    cyclic,
)


def permutation(p):
    a = [integer(x, 0, len(p["p"]) - 1) for x in p["p"]]
    n = len(a)
    if n > 100 or len(set(a)) != n:
        raise ValueError("Permutation required")
    seen = set()
    cycles = []
    for i in range(n):
        if i in seen:
            continue
        c = []
        j = i
        while j not in seen:
            c.append(j)
            seen.add(j)
            j = a[j]
        cycles.append(c)
    k = math.lcm(*map(len, cycles))
    return verify(
        {"cycles": cycles, "order": k, "sign": (-1) ** (n - len(cycles))},
        partition=sum(map(len, cycles)) == n,
        cycle_links=all(a[c[j]] == c[(j + 1) % len(c)] for c in cycles for j in range(len(c))),
    )


reg(
    "019",
    "Permutation cycle decomposition",
    "Abstract algebra",
    "UG",
    "ord(σ)=lcm(cycle lengths)",
    lambda i: (f"permutation of {i + 2}", {"p": np.roll(np.arange(i + 2), i).tolist()}),
    permutation,
)


def polynomial_gcd(p):
    import sympy as s

    x = s.Symbol("x")
    a = s.Poly.from_list([integer(v, -1000000, 1000000) for v in p["a"]], x, domain=s.QQ)
    b = s.Poly.from_list([integer(v, -1000000, 1000000) for v in p["b"]], x, domain=s.QQ)
    if a.degree() > 30 or b.degree() > 30:
        raise ValueError("Polynomial degree limit")
    g = s.gcd(a, b).monic()
    return verify(
        {"gcd_coefficients": [str(c) for c in g.all_coeffs()]}, divides_a=a.rem(g).is_zero, divides_b=b.rem(g).is_zero
    )


reg(
    "020",
    "Euclidean polynomial GCD over rationals",
    "Abstract algebra",
    "UG",
    "gcd(f,g) in Q[x]",
    lambda i: (f"common factor x−{i}", {"a": [1, 1 - i, -i], "b": [1, 2 - i, -2 * i]}),
    polynomial_gcd,
)


def binomial(p):
    n = integer(p["n"], 1, 50)
    c = [math.comb(n, k) for k in range(n + 1)]
    return verify({"coefficients": c}, sum=(sum(c) - 2**n, 0), symmetry=c == c[::-1])


reg(
    "021",
    "Binomial theorem expansion",
    "Combinatorics",
    "UG",
    "(1+x)ⁿ=Σ C(n,k)xᵏ",
    lambda i: (f"degree {i + 1}", {"n": i + 1}),
    binomial,
)


def fibonacci(p):
    n = integer(p["n"], 2, 70)
    a, b = 0, 1
    seq = []
    for _ in range(n + 1):
        seq.append(a)
        a, b = b, a + b
    return verify(
        {"sequence": seq},
        recurrence=all(seq[i] == seq[i - 1] + seq[i - 2] for i in range(2, len(seq))),
        cassini=seq[-1] * seq[-3] - seq[-2] ** 2 == (-1) ** (n - 1),
    )


reg(
    "022",
    "Fibonacci linear recurrence",
    "Discrete mathematics",
    "UG",
    "Fₙ=Fₙ₋₁+Fₙ₋₂",
    lambda i: (f"term {5 * i}", {"n": 5 * i}),
    fibonacci,
)


def partition(p):
    n = integer(p["n"], 1, 100)
    dp = [1] + [0] * n
    for k in range(1, n + 1):
        for j in range(k, n + 1):
            dp[j] += dp[j - k]
    # Euler pentagonal recurrence as independent check
    seq = [1]
    for m in range(1, n + 1):
        v = 0
        for k in range(1, m + 1):
            a = k * (3 * k - 1) // 2
            b = k * (3 * k + 1) // 2
            if a > m:
                break
            v += (-1) ** (k - 1) * (seq[m - a] + (seq[m - b] if b <= m else 0))
        seq.append(v)
    return verify({"partitions": dp[n]}, pentagonal=seq == dp)


reg(
    "023",
    "Integer partition generating function",
    "Combinatorics",
    "PG",
    "∏(1−xᵏ)⁻¹",
    lambda i: (f"partition of {5 * i}", {"n": 5 * i}),
    partition,
)
# Named analytical functions, each has independently supplied derivative/integral.
FUN = {
    "sin": (np.sin, np.cos, lambda x: -np.cos(x)),
    "cos": (np.cos, lambda x: -np.sin(x), np.sin),
    "exp": (np.exp, np.exp, np.exp),
    "square": (lambda x: x * x, lambda x: 2 * x, lambda x: x**3 / 3),
    "cubic": (lambda x: x**3, lambda x: 3 * x * x, lambda x: x**4 / 4),
    "log": (np.log, lambda x: 1 / x, lambda x: x * np.log(x) - x),
    "sqrt": (np.sqrt, lambda x: 0.5 / np.sqrt(x), lambda x: 2 * x**1.5 / 3),
    "reciprocal": (lambda x: 1 / x, lambda x: -1 / x**2, np.log),
    "sinh": (np.sinh, np.cosh, np.cosh),
    "cosh": (np.cosh, np.sinh, np.sinh),
}


def fun(p):
    if p["function"] not in FUN:
        raise ValueError("Unknown named analytic function")
    return FUN[p["function"]]


def funpreset(i, keys):
    return (list(FUN)[i - 1], {"function": list(FUN)[i - 1], **keys})


def derivative(p, scheme):
    f, d, _ = fun(p)
    x = positive(p["x"], hi=10)
    h = positive(p["h"], hi=0.1)
    v = (f(x + h) - f(x)) / h if scheme == "forward" else (f(x + h) - f(x - h)) / (2 * h)
    return verify(
        {"derivative": v, "analytic": d(x)}, analytic_error=(abs(v - d(x)), 1e-3 if scheme == "forward" else 1e-5)
    )


for key, title, scheme in [
    ("024", "Forward finite difference", "forward"),
    ("025", "Central finite difference", "central"),
]:
    reg(
        key,
        title,
        "Differential calculus",
        "UG",
        "f′≈Δf/Δx",
        lambda i: funpreset(i, {"x": 1.2, "h": 0.0001}),
        lambda p, s=scheme: derivative(p, s),
        lambda p: {**p, "h": p["h"] / 2},
    )


def integral(p, method):
    f, _, F = fun(p)
    a = positive(p["a"], hi=10)
    b = positive(p["b"], hi=10)
    if a >= b:
        raise ValueError("Increasing integration bounds required")
    n = integer(p["n"], 4, 10000)
    x = np.linspace(a, b, n + 1)
    if method == "trapezoid":
        v = np.trapezoid(f(x), x)
    elif method == "simpson":
        v = integrate.simpson(f(x), x=x)
    elif method == "gauss":
        n = min(n, 100)
        nodes, w = np.polynomial.legendre.leggauss(n)
        v = (b - a) / 2 * np.dot(w, f((b + a) / 2 + (b - a) / 2 * nodes))
    else:
        v = integrate.quad(f, a, b, epsabs=1e-11)[0]
    truth = F(b) - F(a)
    return verify(
        {"integral": v, "analytic": truth}, analytic_error=(abs(v - truth), 0.001 if method == "trapezoid" else 1e-6)
    )


for key, title, method in [
    ("026", "Composite trapezoidal quadrature", "trapezoid"),
    ("027", "Composite Simpson quadrature", "simpson"),
    ("028", "Gauss–Legendre quadrature", "gauss"),
    ("029", "Adaptive Gauss–Kronrod integration", "adaptive"),
]:
    reg(
        key,
        title,
        "Integral calculus",
        "UG" if key != "029" else "PG",
        "∫ₐᵇ f(x)dx",
        lambda i: funpreset(i, {"a": 1.0, "b": 2.0, "n": 100}),
        lambda p, m=method: integral(p, m),
        (lambda p: {**p, "n": min(p["n"] * 2, 10000)}) if method != "adaptive" else None,
    )


def root(p, method):
    n = integer(p["degree"], 2, 12)
    c = positive(p["c"], hi=1000)
    f = lambda x: x**n - c
    hi = max(c, 1) + 1
    if method == "bisect":
        v = optimize.bisect(f, 0, hi, xtol=p["tol"])
    elif method == "brent":
        v = optimize.brentq(f, 0, hi, xtol=p["tol"])
    else:
        v = optimize.newton(f, c ** (1 / n) + 0.5, fprime=lambda x: n * x ** (n - 1), tol=p["tol"], maxiter=200)
    return verify({"root": v}, residual=(abs(f(v)), 1e-6), closed_form=(abs(v - c ** (1 / n)), 1e-6))


for k, t, m in [
    ("030", "Bisection root solver", "bisect"),
    ("031", "Brent bracketed root solver", "brent"),
    ("032", "Newton–Raphson root solver", "newton"),
]:
    reg(
        k,
        t,
        "Numerical analysis",
        "UG",
        "xⁿ−c=0",
        lambda i: (f"degree {i + 1}", {"degree": i + 1, "c": 3 + i, "tol": 1e-10}),
        lambda p, m=m: root(p, m),
        lambda p: {**p, "tol": max(1e-14, p["tol"] / 10)},
    )


def interp(p, method):
    x = arr(p["x"])
    y = arr(p["y"])
    t = arr(p["at"])
    if len(x) != len(y) or len(x) > 100 or len(set(x)) != len(x) or np.min(t) < np.min(x) or np.max(t) > np.max(x):
        raise ValueError("Distinct bounded interpolation nodes")
    if method == "linear":
        f = interpolate.interp1d(x, y)
    elif method == "barycentric":
        f = interpolate.BarycentricInterpolator(x, y)
    else:
        f = interpolate.CubicSpline(x, y)
    return verify({"values": f(t), "at": t}, node_interpolation=(err(f(x) - y), 1e-7))


for k, t, m in [
    ("033", "Piecewise linear interpolation", "linear"),
    ("034", "Barycentric Lagrange interpolation", "barycentric"),
    ("035", "Cubic spline interpolation", "cubic"),
]:
    reg(
        k,
        t,
        "Numerical analysis",
        "UG",
        "P(xᵢ)=yᵢ",
        lambda i: (
            f"{i + 4} nodes",
            {
                "x": np.linspace(0, 2, i + 4).tolist(),
                "y": np.sin(np.linspace(0, 2, i + 4)).tolist(),
                "at": [0.3, 0.7, 1.5],
            },
        ),
        lambda p, m=m: interp(p, m),
    )


def taylor(p):
    x = positive(p["x"], hi=2)
    n = integer(p["n"], 1, 70)
    v = sum(x**k / math.factorial(k) for k in range(n + 1))
    bound = math.exp(x) * x ** (n + 1) / math.factorial(n + 1)
    return verify(
        {"sum": v, "analytic": math.exp(x), "remainder_bound": bound},
        lagrange_remainder=(abs(v - math.exp(x)), bound + 1e-14),
    )


reg(
    "036",
    "Taylor expansion with remainder",
    "Real analysis",
    "UG",
    "eˣ=Σxᵏ/k!+Rₙ",
    lambda i: (f"order {i + 2}", {"x": 1.1, "n": i + 2}),
    taylor,
    lambda p: {**p, "n": min(70, p["n"] + 5)},
)


def scalar_min(p):
    a = p["center"]
    c = positive(p["curvature"])
    f = lambda x: c * (x - a) ** 2 + 2
    r = optimize.minimize_scalar(f, bounds=(a - 5, a + 5), method="bounded")
    return verify({"minimizer": r.x, "minimum": r.fun}, known_minimum=(abs(r.x - a), 1e-5))


reg(
    "037",
    "Convex scalar minimization",
    "Numerical optimization",
    "UG",
    "min a(x−b)²+c",
    lambda i: (f"positive curvature {i}", {"center": i / 2, "curvature": i}),
    scalar_min,
)


def richardson(p):
    f, d, _ = fun(p)
    x = p["x"]
    h = positive(p["h"], hi=0.1)
    D = lambda h: (f(x + h) - f(x - h)) / (2 * h)
    v = (4 * D(h / 2) - D(h)) / 3
    return verify({"derivative": v, "unrefined": D(h)}, analytic_error=(abs(v - d(x)), 1e-6))


reg(
    "038",
    "Richardson derivative extrapolation",
    "Numerical analysis",
    "PG",
    "D=(4D(h/2)−D(h))/3",
    lambda i: funpreset(i, {"x": 1.2, "h": 0.02}),
    richardson,
    lambda p: {**p, "h": p["h"] / 2},
)


def convergence(p):
    n = integer(p["n"], 2, 100000)
    x = np.arange(1, n + 1, dtype=float)
    a = (1 + 1 / x) ** x
    return verify(
        {"last": a[-1], "gap": math.e - a[-1]}, monotonic=np.all(np.diff(a) >= -1e-10), bounded=np.all(a < math.e)
    )


reg(
    "039",
    "Monotone sequence convergence to e",
    "Real analysis",
    "UG",
    "aₙ=(1+1/n)ⁿ ↑ e",
    lambda i: (f"{100 * i} terms", {"n": 100 * i}),
    convergence,
)


def poly_orth(p, kind):
    n = integer(p["degree"], 1, 20)
    x = np.linspace(-0.8, 0.8, 17)
    if kind == "Legendre":
        f = special.eval_legendre
        nodes, w = special.roots_legendre(n + 2)
        expected = 2 / (2 * n + 1)
    elif kind == "Chebyshev":
        f = special.eval_chebyt
        nodes, w = special.roots_chebyt(n + 2)
        expected = np.pi / 2
    elif kind == "Hermite":
        f = special.eval_hermite
        nodes, w = special.roots_hermite(n + 2)
        expected = 2**n * math.factorial(n) * np.sqrt(np.pi)
    else:
        f = special.eval_laguerre
        nodes, w = special.roots_laguerre(n + 2)
        expected = 1
    norm = np.dot(w, f(n, nodes) ** 2)
    cross = np.dot(w, f(n, nodes) * f(n - 1, nodes))
    return verify(
        {"x": x, "values": f(n, x), "squared_norm": norm},
        normalization=(abs(norm / expected - 1), 1e-7),
        orthogonal=(abs(cross) / max(1, expected), 1e-7),
    )


for k, t in [("040", "Legendre"), ("041", "Chebyshev"), ("042", "Hermite"), ("043", "Laguerre")]:
    reg(
        k,
        t + " orthogonal polynomials",
        "Special functions",
        "PG",
        "∫ w PₙPₘ=0 (n≠m)",
        lambda i: (f"degree {i}", {"degree": i}),
        lambda p, t=t: poly_orth(p, t),
    )


def bessel(p):
    n = integer(p["order"], 1, 20)
    x = positive(p["x"])
    a, b, c = [special.jv(k, x) for k in (n - 1, n, n + 1)]
    return verify({"J": b}, recurrence=(abs(a + c - 2 * n * b / x), 1e-10))


reg(
    "044",
    "Bessel function recurrence",
    "Special functions",
    "PG",
    "Jₙ₋₁+Jₙ₊₁=2nJₙ/x",
    lambda i: (f"order {i}", {"order": i, "x": 2.5}),
    bessel,
)


def gamma(p):
    x = positive(p["x"], hi=30)
    g = special.gamma(x)
    return verify({"gamma": g}, recurrence=(abs(special.gamma(x + 1) / (x * g) - 1), 1e-12))


reg(
    "045",
    "Gamma function",
    "Special functions",
    "UG",
    "Γ(x+1)=xΓ(x)",
    lambda i: (f"argument {i}/2", {"x": i / 2}),
    gamma,
)


def beta(p):
    a = positive(p["a"], hi=30)
    b = positive(p["b"], hi=30)
    v = special.beta(a, b)
    quad = integrate.quad(lambda x: x ** (a - 1) * (1 - x) ** (b - 1), 0, 1)[0]
    return verify(
        {"beta": v},
        integral_identity=(abs(v - quad), 1e-7),
        gamma_identity=(abs(v - special.gamma(a) * special.gamma(b) / special.gamma(a + b)), 1e-8),
    )


reg(
    "046",
    "Euler beta integral",
    "Special functions",
    "UG",
    "B(a,b)=Γ(a)Γ(b)/Γ(a+b)",
    lambda i: (f"shape {i}/2", {"a": i / 2, "b": 2.5}),
    beta,
)


def hyper(p):
    a = positive(p["a"], hi=20)
    z = p["z"]
    if abs(z) >= 0.75:
        raise ValueError("Series radius bound")
    h = special.hyp2f1(a, 2, 2, z)
    return verify({"hypergeometric": h}, binomial_identity=(abs(h - (1 - z) ** (-a)), 1e-8))


reg(
    "047",
    "Gauss hypergeometric identity",
    "Special functions",
    "PG",
    "₂F₁(a,b;b,z)=(1−z)⁻ᵃ",
    lambda i: (f"shape {i}/2", {"a": i / 2, "z": 0.25}),
    hyper,
)


def fourier(p):
    n = integer(p["harmonic"], 1, 24)
    N = integer(p["samples"], 64, 4096)
    if N <= 2 * n:
        raise ValueError("Insufficient sampling")
    x = np.arange(N) * 2 * np.pi / N
    y = np.sin(n * x) + 0.5 * np.cos((n + 1) * x)
    F = np.fft.fft(y) / N
    rec = np.fft.ifft(F * N).real
    return verify(
        {"coefficients": F, "energy": np.mean(y * y)},
        parseval=(abs(np.mean(y * y) - sum(abs(F) ** 2)), 1e-10),
        reconstruction=(err(rec - y), 1e-8),
    )


reg(
    "048",
    "Discrete Fourier transform and Parseval identity",
    "Harmonic analysis",
    "UG",
    "Xₖ=Σxⱼe⁻²πⁱʲᵏ/ᴺ",
    lambda i: (f"harmonic {i}", {"harmonic": i, "samples": 128}),
    fourier,
)


def laplace(p):
    a = positive(p["a"])
    s = positive(p["s"])
    v = integrate.quad(lambda t: np.exp(-(a + s) * t), 0, np.inf)[0]
    return verify({"transform": v}, analytic=(abs(v - 1 / (a + s)), 1e-8))


reg(
    "049",
    "Laplace transform of exponential",
    "Integral transforms",
    "UG",
    "L{e⁻ᵃᵗ}=1/(s+a)",
    lambda i: (f"decay {i}/2", {"a": i / 2, "s": 1.0}),
    laplace,
)


def convolution(p):
    a = arr(p["a"])
    b = arr(p["b"])
    if len(a) + len(b) > 2000:
        raise ValueError("Convolution size limit")
    v = np.convolve(a, b)
    N = len(v)
    w = np.fft.irfft(np.fft.rfft(a, N) * np.fft.rfft(b, N), N)
    return verify(
        {"convolution": v}, fft_identity=(err(v - w), 1e-7), sum_identity=(abs(v.sum() - a.sum() * b.sum()), 1e-7)
    )


reg(
    "050",
    "Discrete convolution theorem",
    "Harmonic analysis",
    "UG",
    "F(a*b)=F(a)F(b)",
    lambda i: (f"kernel length {i + 1}", {"a": list(range(i + 1)), "b": [1, 2, 1]}),
    convolution,
)


# Differential equations, numerical PDEs, geometry, topology and functional analysis.
def ode(p, kind):
    a = positive(p["a"], hi=5)
    t = positive(p["t_end"], hi=10)
    n = integer(p["points"], 10, 500)
    T = np.linspace(0, t, n)
    if kind == "linear":
        rhs = lambda t, y: -a * y
        y0 = [1.0]
        truth = np.exp(-a * T)
    elif kind == "forced":
        rhs = lambda t, y: -a * y + 1
        y0 = [0.0]
        truth = (1 - np.exp(-a * T)) / a
    elif kind == "oscillator":
        rhs = lambda t, y: [y[1], -a * a * y[0]]
        y0 = [1.0, 0.0]
        truth = np.cos(a * T)
    elif kind == "riccati":
        rhs = lambda t, y: a * (1 - y * y)
        y0 = [0.0]
        truth = np.tanh(a * T)
    elif kind == "cauchy_euler":
        T = np.linspace(1, 1 + t, n)
        rhs = lambda t, y: [y[1], (a * (a - 1) * y[0]) / t**2]
        y0 = [1.0, a]
        truth = T**a
    elif kind == "bernoulli":
        rhs = lambda t, y: -a * y * y
        y0 = [1.0]
        truth = 1 / (1 + a * T)
    r = integrate.solve_ivp(rhs, (T[0], T[-1]), y0, t_eval=T, rtol=p["rtol"], atol=p["rtol"] * 0.01)
    if not r.success:
        raise ValueError("ODE integration failed")
    return verify(
        {"t": T, "states": r.y.T, "analytic": truth},
        analytical_error=(max(abs(r.y[0] - truth)), max(1e-5, max(abs(truth)) * 1e-6)),
    )


for k, t, m, eq in [
    ("051", "Linear homogeneous first-order ODE", "linear", "y′=−ay"),
    ("052", "Linear constant-forced ODE", "forced", "y′=1−ay"),
    ("053", "Simple harmonic oscillator", "oscillator", "y″=−a²y"),
    ("054", "Riccati differential equation", "riccati", "y′=a(1−y²)"),
    ("055", "Euler–Cauchy differential equation", "cauchy_euler", "t²y″=a(a−1)y"),
    ("056", "Bernoulli-type separable equation", "bernoulli", "y′=−ay²"),
]:
    reg(
        k,
        t,
        "Ordinary differential equations",
        "UG",
        eq,
        lambda i: (f"coefficient {i}/4", {"a": i / 4, "t_end": 2.0, "points": 40, "rtol": 1e-9}),
        lambda p, m=m: ode(p, m),
        lambda p: {**p, "rtol": max(1e-12, p["rtol"] / 10)},
    )


def pendulum(p):
    a = positive(p["gravity"], hi=30)
    L = positive(p["length"])
    theta = p["angle"]
    T = np.linspace(0, 4, 101)
    r = integrate.solve_ivp(
        lambda t, y: [y[1], -a / L * np.sin(y[0])], (0, 4), [theta, 0], t_eval=T, rtol=1e-10, atol=1e-12
    )
    E = 0.5 * L * L * r.y[1] ** 2 + a * L * (1 - np.cos(r.y[0]))
    return verify(
        {"time": T, "angle": r.y[0], "angular_velocity": r.y[1]}, energy_conservation=(max(abs(E - E[0])), 1e-6)
    )


reg(
    "057",
    "Nonlinear pendulum Hamiltonian",
    "Dynamical systems",
    "UG",
    "θ″=−g sinθ/L",
    lambda i: (f"initial angle {i}/10", {"gravity": 9.81, "length": 1.0, "angle": i / 10}),
    pendulum,
)


def heat(p, kind):
    mode = integer(p["mode"], 1, 20)
    a = positive(p["coefficient"])
    t = positive(p["time"], hi=5)
    n = integer(p["points"], 10, 1000)
    x = np.linspace(0, 1, n)
    lam = mode * np.pi
    u = np.sin(lam * x) * (np.exp(-a * lam * lam * t) if kind == "heat" else np.cos(a * lam * t))
    return verify(
        {"x": x, "u": u, "time": t},
        dirichlet_boundary=(max(abs(u[[0, -1]])), 1e-10),
        energy_bound=max(abs(u)) <= 1 + 1e-12,
    )


for k, t, m, eq in [
    ("058", "Dirichlet heat equation Fourier mode", "heat", "uₜ=αuₓₓ"),
    ("059", "Fixed-end wave equation normal mode", "wave", "uₜₜ=c²uₓₓ"),
]:
    reg(
        k,
        t,
        "Partial differential equations",
        "PG",
        eq,
        lambda i: (f"mode {i}", {"mode": i, "coefficient": 0.1, "time": 0.25, "points": 201}),
        lambda p, m=m: heat(p, m),
    )


def laplace_pde(p):
    n = integer(p["n"], 5, 100)
    m = integer(p["mode"], 1, 10)
    x = np.linspace(0, 1, n)
    y = x
    X, Y = np.meshgrid(x, y)
    u = np.sin(m * np.pi * X) * np.sinh(m * np.pi * Y) / np.sinh(m * np.pi)
    return verify(
        {"solution": u},
        top_boundary=(err(u[-1] - np.sin(m * np.pi * x)), 1e-9),
        zero_sides=(max(np.max(abs(u[:, 0])), np.max(abs(u[:, -1])), np.max(abs(u[0]))), 1e-9),
    )


reg(
    "060",
    "Laplace equation on rectangle",
    "Partial differential equations",
    "PG",
    "∇²u=0, separated boundary mode",
    lambda i: (f"boundary mode {i}", {"n": 30, "mode": i}),
    laplace_pde,
)


def poisson(p):
    n = integer(p["n"], 8, 120)
    m = integer(p["mode"], 1, 10)
    h = 1 / (n + 1)
    x = np.arange(1, n + 1) * h
    f = (m * np.pi) ** 2 * np.sin(m * np.pi * x)
    A = sparse.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr") / h**2
    u = sparse.linalg.spsolve(A, f)
    truth = np.sin(m * np.pi * x)
    return verify(
        {"x": x, "u": u, "analytic": truth},
        discrete_residual=(err(A @ u - f), 1e-7),
        analytic_error=(max(abs(u - truth)), 0.1),
    )


reg(
    "061",
    "Finite-difference Poisson boundary-value problem",
    "Numerical PDE",
    "PG",
    "−u″=f, u(0)=u(1)=0",
    lambda i: (f"sine forcing mode {i}", {"n": 100, "mode": i}),
    poisson,
    lambda p: {**p, "n": min(120, p["n"] + 20)},
)


def polygon(p):
    v = arr(p["vertices"], 2)
    if v.shape[1] != 2 or len(v) < 3:
        raise ValueError("Planar polygon required")
    x, y = v.T
    cross = x * np.roll(y, -1) - y * np.roll(x, -1)
    area = abs(cross.sum()) / 2
    peri = err(v[0] - v[-1]) + np.linalg.norm(np.diff(v, axis=0), axis=1).sum()
    return verify({"area": area, "perimeter": peri}, isoperimetric=4 * np.pi * area <= peri * peri + 1e-9)


reg(
    "062",
    "Polygon shoelace area and perimeter",
    "Geometry",
    "UG",
    "A=½|Σ(xᵢyᵢ₊₁−yᵢxᵢ₊₁)|",
    lambda i: (
        f"regular {i + 2}-gon",
        {
            "vertices": np.column_stack(
                [np.cos(np.arange(i + 2) * 2 * np.pi / (i + 2)), np.sin(np.arange(i + 2) * 2 * np.pi / (i + 2))]
            ).tolist()
        },
    ),
    polygon,
)


def ellipse(p):
    a = positive(p["a"])
    b = positive(p["b"])
    area = np.pi * a * b
    v = integrate.quad(lambda x: 2 * b * np.sqrt(max(0, 1 - x * x / a**2)), -a, a)[0]
    return verify(
        {"area": area, "eccentricity": np.sqrt(1 - (min(a, b) / max(a, b)) ** 2)}, integral_area=(abs(v - area), 1e-7)
    )


reg(
    "063",
    "Ellipse geometry",
    "Analytic geometry",
    "UG",
    "x²/a²+y²/b²=1",
    lambda i: (f"semimajor {i + 1}", {"a": i + 1, "b": 1.0}),
    ellipse,
)


def sphere(p):
    r = positive(p["radius"], hi=100)
    V = 4 * np.pi * r**3 / 3
    A = 4 * np.pi * r * r
    v = integrate.quad(lambda z: np.pi * (r * r - z * z), -r, r)[0]
    return verify({"volume": V, "surface_area": A}, cross_section_integral=(abs(v - V), 1e-7))


reg(
    "064",
    "Sphere volume and surface area",
    "Solid geometry",
    "UG",
    "V=4πr³/3, A=4πr²",
    lambda i: (f"radius {i}", {"radius": i}),
    sphere,
)


def line_intersection(p):
    A = arr(p["A"], 2)
    b = arr(p["b"])
    if A.shape != (2, 2) or len(b) != 2:
        raise ValueError("Two planar line equations required")
    x = linalg.solve(A, b)
    return verify({"intersection": x}, line_residual=(err(A @ x - b), 1e-9))


reg(
    "065",
    "Intersection of two planar lines",
    "Analytic geometry",
    "UG",
    "a₁x+b₁y=c₁ and a₂x+b₂y=c₂",
    lambda i: (f"line pair {i}", {"A": [[1, i], [2, -1]], "b": [i, 2]}),
    line_intersection,
)


def plane(p):
    n = arr(p["normal"])
    x = arr(p["point"])
    d = p["offset"]
    if len(n) != 3 or len(x) != 3 or err(n) == 0:
        raise ValueError("Nonzero 3D plane normal")
    dist = (n @ x - d) / err(n)
    y = x - dist * n / err(n)
    return verify(
        {"distance": abs(dist), "projection": y},
        on_plane=(abs(n @ y - d), 1e-8),
        normal_distance=(abs(err(x - y) - abs(dist)), 1e-8),
    )


reg(
    "066",
    "Point-to-plane orthogonal projection",
    "Analytic geometry",
    "UG",
    "d=|n·x−c|/||n||",
    lambda i: (f"offset {i}", {"normal": [1, 2, 3], "point": [2, 3, 4], "offset": i}),
    plane,
)


def curvature(p):
    r = positive(p["radius"])
    theta = arr(p["theta"])
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    v = (np.abs((-r * np.sin(theta)) * (-r * np.sin(theta)) - (r * np.cos(theta)) * (-r * np.cos(theta)))) / (
        (r * np.sin(theta)) ** 2 + (r * np.cos(theta)) ** 2
    ) ** 1.5
    return verify({"curvature": v, "x": x, "y": y}, circle_curvature=(max(abs(v - 1 / r)), 1e-10))


reg(
    "067",
    "Curvature of regular plane curve",
    "Differential geometry",
    "UG",
    "κ=|x′y″−y′x″|/(x′²+y′²)³ᐟ²",
    lambda i: (f"circle radius {i}", {"radius": i, "theta": np.linspace(0, 2 * np.pi, 21).tolist()}),
    curvature,
)


def gradient(p):
    A = square(p)
    x = arr(p["x"])
    A = (A + A.T) / 2
    grad = 2 * A @ x
    h = 1e-5
    f = lambda z: z @ A @ z
    num = np.array([(f(x + h * np.eye(len(x))[i]) - f(x - h * np.eye(len(x))[i])) / (2 * h) for i in range(len(x))])
    return verify({"gradient": grad}, finite_difference=(err(grad - num), 1e-6))


reg(
    "068",
    "Gradient of quadratic form",
    "Vector calculus",
    "UG",
    "∇(xᵀAx)=(A+Aᵀ)x",
    lambda i: (f"quadratic {i}", {"A": [[i, 2], [2, 3]], "x": [1.0, 2.0]}),
    gradient,
)


def divergence(p):
    A = square(p)
    x = arr(p["x"])
    h = 1e-5
    if len(x) != len(A):
        raise ValueError("Dimension mismatch")
    approx = sum(
        ((A @ (x + h * np.eye(len(x))[i]))[i] - (A @ (x - h * np.eye(len(x))[i]))[i]) / (2 * h) for i in range(len(x))
    )
    return verify({"divergence": np.trace(A)}, finite_difference=(abs(approx - np.trace(A)), 1e-7))


reg(
    "069",
    "Divergence of affine vector field",
    "Vector calculus",
    "UG",
    "∇·(Ax)=tr(A)",
    lambda i: (f"trace coefficient {i}", {"A": [[i, 2, 1], [0, 3, 0], [1, 1, 1]], "x": [2, 3, 1]}),
    divergence,
)


def curl(p):
    A = square(p)
    if A.shape != (3, 3):
        raise ValueError("3D vector field required")
    v = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
    return verify(
        {"curl": v},
        antisymmetric_identity=(
            err(np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) - (A - A.T)),
            1e-10,
        ),
    )


reg(
    "070",
    "Curl of linear 3D vector field",
    "Vector calculus",
    "UG",
    "∇×F=(∂Fz/∂y−∂Fy/∂z,…)",
    lambda i: (f"rotation strength {i}", {"A": [[0, -i, 0], [i, 0, 0], [0, 0, 0]]}),
    curl,
)


def gauss_flux(p):
    r = positive(p["radius"])
    a = positive(p["scale"])
    flux = 4 * np.pi * a * r**3
    volume = 4 * np.pi * r**3 / 3
    return verify(
        {"flux": flux, "divergence": 3 * a, "volume": volume}, gauss_theorem=(abs(flux - 3 * a * volume), 1e-8)
    )


reg(
    "071",
    "Divergence theorem spherical flux",
    "Vector calculus",
    "UG",
    "∯F·n dS=∭∇·F dV",
    lambda i: (f"radial scale {i}", {"radius": 2.0, "scale": i}),
    gauss_flux,
)


def lp(p):
    x = arr(p["x"])
    r = positive(p["p"], hi=20)
    if r < 1:
        raise ValueError("Norm requires p≥1")
    v = np.linalg.norm(x, ord=r)
    return verify({"norm": v}, direct_sum=(abs(v - np.sum(abs(x) ** r) ** (1 / r)), 1e-8))


reg(
    "072",
    "Finite-dimensional Lp norm",
    "Functional analysis",
    "PG",
    "||x||ₚ=(Σ|xᵢ|ᵖ)¹ᐟᵖ",
    lambda i: (f"p={i}", {"x": [1, -2, 3, -4], "p": i}),
    lp,
)


def holder(p):
    x = arr(p["x"])
    y = arr(p["y"])
    r = positive(p["p"], hi=20)
    if r <= 1 or x.shape != y.shape:
        raise ValueError("p>1 and equal vector lengths")
    q = r / (r - 1)
    lhs = sum(abs(x * y))
    rhs = np.linalg.norm(x, ord=r) * np.linalg.norm(y, ord=q)
    return verify({"lhs": lhs, "rhs": rhs, "dual_exponent": q}, holder_bound=lhs <= rhs + 1e-10)


reg(
    "073",
    "Hölder inequality",
    "Functional analysis",
    "PG",
    "Σ|xᵢyᵢ|≤||x||ₚ||y||q",
    lambda i: (f"dual exponent p={1 + i / 2}", {"x": [1, -2, 3], "y": [2, 1, -1], "p": 1 + i / 2}),
    holder,
)


def minkowski(p):
    x = arr(p["x"])
    y = arr(p["y"])
    r = positive(p["p"], hi=20)
    if r < 1 or x.shape != y.shape:
        raise ValueError("p≥1 and equal dimensions")
    lhs = np.linalg.norm(x + y, ord=r)
    rhs = np.linalg.norm(x, ord=r) + np.linalg.norm(y, ord=r)
    return verify({"lhs": lhs, "rhs": rhs}, triangle_inequality=lhs <= rhs + 1e-10)


reg(
    "074",
    "Minkowski inequality",
    "Functional analysis",
    "PG",
    "||x+y||ₚ≤||x||ₚ+||y||ₚ",
    lambda i: (f"L{i}", {"x": [1, -2, 3], "y": [2, 1, -1], "p": i}),
    minkowski,
)


def contraction(p):
    a = p["a"]
    b = p["b"]
    n = integer(p["iterations"], 1, 1000)
    if abs(a) >= 1:
        raise ValueError("Contraction coefficient magnitude < 1")
    x = 0.0
    for _ in range(n):
        x = a * x + b
    truth = b / (1 - a)
    return verify({"fixed_point": x, "analytic": truth}, fixed_point_residual=(abs(a * x + b - x), 1e-8))


reg(
    "075",
    "Banach fixed-point iteration",
    "Functional analysis",
    "PG",
    "xₖ₊₁=axₖ+b, |a|<1",
    lambda i: (f"contraction {i}/20", {"a": i / 20, "b": 2.0, "iterations": 100}),
    contraction,
    lambda p: {**p, "iterations": min(1000, p["iterations"] * 2)},
)


def projection(p):
    A = matrix(p)
    x = arr(p["x"])
    q, _ = linalg.qr(A, mode="economic")
    z = q @ q.T @ x
    return verify({"projection": z, "residual": x - z}, perpendicular=(err(A.T @ (x - z)), 1e-8))


reg(
    "076",
    "Hilbert-space orthogonal projection",
    "Functional analysis",
    "PG",
    "x=P_M x+(x−P_Mx)",
    lambda i: (f"subspace slope {i}", {"A": [[1], [i], [1]], "x": [4, 2, 3]}),
    projection,
)


def cauchy_schwarz(p):
    x = arr(p["x"])
    y = arr(p["y"])
    a = abs(x @ y)
    b = err(x) * err(y)
    return verify({"inner_product_abs": a, "norm_product": b}, inequality=a <= b + 1e-10)


reg(
    "077",
    "Cauchy–Schwarz inequality",
    "Functional analysis",
    "UG",
    "|⟨x,y⟩|≤||x||||y||",
    lambda i: (f"vector pair {i}", {"x": [1, i, -2], "y": [2, 1, 3]}),
    cauchy_schwarz,
)


def interval_measure(p):
    intervals = arr(p["intervals"], 2)
    if intervals.shape[1] != 2 or (intervals[:, 0] > intervals[:, 1]).any():
        raise ValueError("Ordered intervals required")
    merged = []
    for a, b in sorted(intervals.tolist()):
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(b, merged[-1][1])
    m = sum(b - a for a, b in merged)
    return verify(
        {"measure": m, "disjoint_intervals": merged},
        subadditivity=m <= sum(b - a for a, b in intervals) + 1e-9,
        disjoint=all(merged[i][1] < merged[i + 1][0] for i in range(len(merged) - 1)),
    )


reg(
    "078",
    "Lebesgue measure of finite interval union",
    "Measure theory",
    "PG",
    "μ(∪Iᵢ)=Σ length(disjoint components)",
    lambda i: (f"overlap length {i}/10", {"intervals": [[0, 2], [2 - i / 10, 3], [4, 5]]}),
    interval_measure,
)


def inner_l2(p):
    n = integer(p["n"], 1, 30)
    m = integer(p["m"], 1, 30)
    v = integrate.quad(lambda x: np.sin(n * np.pi * x) * np.sin(m * np.pi * x), 0, 1)[0]
    expected = 0.5 if n == m else 0
    return verify({"inner_product": v}, orthogonality=(abs(v - expected), 1e-8))


reg(
    "079",
    "L2 sine-basis inner products",
    "Functional analysis",
    "PG",
    "⟨sin nπx,sin mπx⟩=δnm/2",
    lambda i: (f"mode pair {i},2", {"n": i, "m": 2}),
    inner_l2,
)


def uniform_limit(p):
    n = integer(p["n"], 1, 10000)
    x = np.linspace(0, 1, 1001)
    f = x / (1 + n * x)
    bound = 1 / (n + 1)
    return verify({"supremum": max(f), "upper_bound": bound}, sup_norm=(abs(max(f) - bound), 1e-10))


reg(
    "080",
    "Uniform convergence in sup norm",
    "Real analysis",
    "PG",
    "fₙ(x)=x/(1+nx)→0",
    lambda i: (f"n={10 * i}", {"n": 10 * i}),
    uniform_limit,
)


def adjacency(p):
    a = arr(p["adjacency"], 2)
    if a.shape[0] != a.shape[1] or len(a) > 100 or not np.allclose(a, a.T) or np.any(a < 0) or np.any(np.diag(a) != 0):
        raise ValueError("Undirected nonnegative graph required")
    return a


def graphpreset(i):
    n = i + 3
    A = np.zeros((n, n))
    for j in range(n - 1):
        A[j, j + 1] = A[j + 1, j] = 1 + j % 3
    if i % 2 == 0:
        A[0, -1] = A[-1, 0] = 2
    return (f"{n}-vertex weighted graph", {"adjacency": A.tolist()})


def components(p):
    A = adjacency(p)
    n, c = csgraph.connected_components(sparse.csr_matrix(A), directed=False)
    return verify({"components": n, "labels": c}, edge_consistency=all(c[i] == c[j] for i, j in zip(*np.nonzero(A))))


reg(
    "081",
    "Graph connected components",
    "Graph theory",
    "UG",
    "Connected components partition vertices",
    graphpreset,
    components,
)


def shortest(p):
    A = adjacency(p)
    d = csgraph.shortest_path(A, directed=False)
    mask = np.isfinite(d)
    if not mask.all():
        raise ValueError("Connected graph required")
    return verify(
        {"distances": d},
        triangle=all(np.all(d <= d[:, k, None] + d[k, None, :] + 1e-9) for k in range(len(A))),
        edge_upper_bound=np.all(d[A > 0] <= A[A > 0] + 1e-9),
    )


reg("082", "All-pairs shortest path", "Graph theory", "UG", "d(i,j)=min path weight", graphpreset, shortest)


def spanning(p):
    A = adjacency(p)
    T = csgraph.minimum_spanning_tree(A).toarray()
    S = T + T.T
    n, _ = csgraph.connected_components(S, directed=False)
    if n != 1:
        raise ValueError("Connected graph required")
    return verify({"tree": S, "cost": T.sum()}, edge_count=np.count_nonzero(T) == len(A) - 1, connected=n == 1)


reg(
    "083",
    "Minimum spanning tree",
    "Graph theory",
    "UG",
    "min Σ selected edge weights, connected acyclic",
    graphpreset,
    spanning,
)


def laplacian(p):
    A = adjacency(p)
    L = np.diag(A.sum(axis=1)) - A
    w = np.linalg.eigvalsh(L)
    return verify(
        {"laplacian": L, "spectrum": w}, zero_row_sum=(err(L.sum(1)), 1e-8), positive_semidefinite=min(w) >= -1e-8
    )


reg("084", "Spectral graph Laplacian", "Spectral graph theory", "PG", "L=D−A", graphpreset, laplacian)


def bipartite(p):
    A = adjacency(p)
    color = np.full(len(A), -1)
    valid = True
    for s in range(len(A)):
        if color[s] >= 0:
            continue
        color[s] = 0
        queue = [s]
        for i in queue:
            for j in np.flatnonzero(A[i]):
                if color[j] < 0:
                    color[j] = 1 - color[i]
                    queue.append(j)
                elif color[i] == color[j]:
                    valid = False
    return verify(
        {"bipartite": valid, "colors": color},
        edge_certificate=(all(color[i] != color[j] for i, j in zip(*np.nonzero(A))) == valid),
    )


reg(
    "085",
    "Bipartite graph two-coloring",
    "Graph theory",
    "UG",
    "Two colors, no same-color adjacent vertices",
    graphpreset,
    bipartite,
)


def euler(p):
    n = integer(p["sides"], 3, 100)
    V = 2 * n
    E = 3 * n
    F = n + 2
    return verify(
        {"vertices": V, "edges": E, "faces": F, "characteristic": V - E + F}, sphere_characteristic=V - E + F == 2
    )


reg(
    "086",
    "Euler characteristic of prism boundary",
    "Algebraic topology",
    "UG",
    "χ=V−E+F=2",
    lambda i: (f"{i + 2}-gonal prism", {"sides": i + 2}),
    euler,
)


def gf2_rank(A):
    A = np.array(A, dtype=np.uint8) % 2
    r = 0
    for j in range(A.shape[1]):
        found = np.flatnonzero(A[r:, j])
        if not len(found):
            continue
        k = r + found[0]
        A[[r, k]] = A[[k, r]]
        for q in range(A.shape[0]):
            if q != r and A[q, j]:
                A[q] ^= A[r]
        r += 1
        if r == A.shape[0]:
            break
    return r


def homology(p):
    n = integer(p["vertices"], 3, 100)
    fill = p["filled"]
    edges = [(i, (i + 1) % n) for i in range(n)]
    B = np.zeros((n, n), np.uint8)
    for j, (u, v) in enumerate(edges):
        B[u, j] = B[v, j] = 1
    C = np.ones((n, 1), np.uint8) if fill else np.zeros((n, 0), np.uint8)
    r1 = gf2_rank(B)
    r2 = gf2_rank(C)
    betti = [n - r1, n - r1 - r2, C.shape[1] - r2]
    return verify(
        {"betti_numbers": betti, "boundary1": B, "boundary2": C},
        boundary_squared_zero=np.all((B @ C) % 2 == 0),
        euler_poincare=betti[0] - betti[1] + betti[2] == n - n + C.shape[1],
    )


reg(
    "087",
    "Cellular homology over GF(2)",
    "Algebraic topology",
    "PG",
    "βₖ=dim ker∂ₖ−rank∂ₖ₊₁",
    lambda i: (f"{i + 2}-cycle" + (" with 2-cell" if i % 2 else ""), {"vertices": i + 2, "filled": bool(i % 2)}),
    homology,
)


def graph_coloring(p):
    A = adjacency(p)
    color = np.full(len(A), -1)
    for i in np.argsort(-np.count_nonzero(A, axis=1)):
        used = set(color[np.flatnonzero(A[i])])
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return verify(
        {"coloring": color, "colors_used": len(set(color))},
        proper=all(color[i] != color[j] for i, j in zip(*np.nonzero(A))),
    )


reg(
    "088", "Greedy graph coloring", "Graph theory", "UG", "c(u)≠c(v) for adjacent vertices", graphpreset, graph_coloring
)


def clique(p):
    A = adjacency(p)
    if len(A) > 20:
        raise ValueError("Exact clique search ≤20 vertices")
    best = ()

    def visit(chosen, cand):
        nonlocal best
        if len(chosen) > len(best):
            best = chosen
        while cand:
            if len(chosen) + len(cand) <= len(best):
                return
            v = cand[0]
            cand = cand[1:]
            visit(chosen + (v,), [w for w in cand if A[v, w] > 0])

    visit((), list(range(len(A))))
    return verify(
        {"clique": list(best), "size": len(best)}, complete=all(A[i, j] > 0 for i, j in itertools.combinations(best, 2))
    )


reg(
    "089",
    "Exact maximum clique branch and bound",
    "Graph theory",
    "PG",
    "max |C| with all pairs adjacent",
    graphpreset,
    clique,
)


def roots_unity(p):
    n = integer(p["n"], 2, 100)
    z = np.exp(2j * np.pi * np.arange(n) / n)
    return verify({"roots": z}, root_equation=(max(abs(z**n - 1)), 1e-10), sum=(abs(z.sum()), 1e-10))


reg(
    "090",
    "Complex roots of unity",
    "Complex analysis",
    "UG",
    "zⁿ=1",
    lambda i: (f"order {i + 1}", {"n": i + 1}),
    roots_unity,
)


def mobius(p):
    a, b, c, d = [complex(*z) for z in p["matrix"]]
    z = complex(*p["z"])
    if abs(a * d - b * c) < 1e-10 or abs(c * z + d) < 1e-10:
        raise ValueError("Nondegenerate Möbius transformation required")
    w = (a * z + b) / (c * z + d)
    zz = (d * w - b) / (-c * w + a)
    return verify({"transformed": w, "inverse": zz}, inverse_identity=(abs(zz - z), 1e-10))


reg(
    "091",
    "Möbius fractional linear transformation",
    "Complex analysis",
    "UG",
    "w=(az+b)/(cz+d)",
    lambda i: (f"complex point {i}", {"matrix": [[1, 0], [1, 0], [0, 0.1], [1, 0]], "z": [i / 10, 1]}),
    mobius,
)


def cauchy(p):
    n = integer(p["power"], 1, 20)
    r = positive(p["radius"])
    z0 = complex(*p["point"])
    if abs(z0) >= r:
        raise ValueError("Evaluation point must be inside contour")
    t = np.linspace(0, 2 * np.pi, 4097)
    z = r * np.exp(1j * t)
    v = np.trapezoid(z**n / (z - z0) * 1j * z, t) / (2j * np.pi)
    return verify({"contour_value": v, "analytic": z0**n}, cauchy_formula=(abs(v - z0**n), 1e-7))


reg(
    "092",
    "Cauchy integral formula",
    "Complex analysis",
    "PG",
    "f(a)=1/(2πi)∮f(z)/(z−a)dz",
    lambda i: (f"monomial {i}", {"power": i, "radius": 1.0, "point": [0.2, 0.1]}),
    cauchy,
)


def residue(p):
    a = complex(*p["pole"])
    r = positive(p["radius"])
    k = p["residue"]
    if abs(a) >= r:
        raise ValueError("Pole outside contour")
    t = np.linspace(0, 2 * np.pi, 4097)
    z = r * np.exp(1j * t)
    v = np.trapezoid(k / (z - a) * 1j * z, t)
    return verify({"contour_integral": v, "residue": k}, residue_theorem=(abs(v - 2j * np.pi * k), 1e-7))


reg(
    "093",
    "Residue theorem simple pole",
    "Complex analysis",
    "PG",
    "∮f(z)dz=2πi ΣRes f",
    lambda i: (f"residue {i}", {"pole": [0.2, 0.1], "radius": 1.0, "residue": i}),
    residue,
)


def complex_newton(p):
    n = integer(p["degree"], 2, 12)
    z = complex(*p["initial"])
    for _ in range(100):
        if abs(z) < 1e-12:
            raise ValueError("Derivative singular")
        step = (z**n - 1) / (n * z ** (n - 1))
        z -= step
        if abs(step) < 1e-12:
            break
    return verify({"root": z}, polynomial_residual=(abs(z**n - 1), 1e-8))


reg(
    "094",
    "Complex Newton polynomial roots",
    "Complex analysis",
    "PG",
    "zₖ₊₁=zₖ−f(zₖ)/f′(zₖ)",
    lambda i: (f"degree {i + 1}", {"degree": i + 1, "initial": [1.1, 0.01]}),
    complex_newton,
)


def laurent(p):
    n = integer(p["terms"], 1, 100)
    z = complex(*p["z"])
    if abs(z) <= 1:
        raise ValueError("Outer Laurent expansion requires |z|>1")
    total = sum(z ** (-k) for k in range(1, n + 1))
    truth = 1 / (z - 1)
    bound = abs(z) ** (-n) / (abs(z) - 1)
    return verify({"partial_sum": total, "exact": truth, "bound": bound}, remainder=(abs(total - truth), bound + 1e-12))


reg(
    "095",
    "Laurent series outside unit circle",
    "Complex analysis",
    "PG",
    "1/(z−1)=Σz⁻ᵏ for |z|>1",
    lambda i: (f"terms {i + 5}", {"terms": i + 5, "z": [2, 0.5]}),
    laurent,
    lambda p: {**p, "terms": min(100, p["terms"] + 10)},
)


def conformal(p):
    z = complex(*p["z"])
    if z.imag <= 0:
        raise ValueError("Upper half-plane required")
    w = (z - 1j) / (z + 1j)
    return verify({"disk_coordinate": w}, inside_unit_disk=abs(w) < 1, inverse=(abs(1j * (1 + w) / (1 - w) - z), 1e-10))


reg(
    "096",
    "Cayley conformal transformation",
    "Complex analysis",
    "PG",
    "w=(z−i)/(z+i)",
    lambda i: (f"half-plane point {i}", {"z": [i / 5, 2]}),
    conformal,
)


def legendre_dual(p):
    a = positive(p["curvature"])
    y = p["dual"]
    x = y / a
    v = x * y - a * x * x / 2
    return verify({"optimizer": x, "conjugate": v}, fenchel_equality=(abs(v - y * y / (2 * a)), 1e-10))


reg(
    "097",
    "Legendre–Fenchel convex conjugate",
    "Convex analysis",
    "PG",
    "f*(y)=supₓ(xy−f(x))",
    lambda i: (f"curvature {i}", {"curvature": i, "dual": 3.0}),
    legendre_dual,
)


def convex_project(p):
    x = arr(p["x"])
    r = positive(p["radius"])
    norm = err(x)
    y = x * min(1, r / norm) if norm else x
    return verify(
        {"projection": y, "distance": err(x - y)},
        feasible=err(y) <= r + 1e-8,
        kkt=(err(x - y) - max(0, norm - r), 1e-8),
    )


reg(
    "098",
    "Projection onto closed Euclidean ball",
    "Convex analysis",
    "PG",
    "argmin ||x−y|| subject ||y||≤r",
    lambda i: (f"radius {i}/2", {"x": [3.0, 4.0], "radius": i / 2}),
    convex_project,
)


def simplex(p):
    x = arr(p["x"])
    u = np.sort(x)[::-1]
    s = np.cumsum(u)
    rho = np.flatnonzero(u - (s - 1) / np.arange(1, len(u) + 1) > 0)[-1]
    theta = (s[rho] - 1) / (rho + 1)
    w = np.maximum(x - theta, 0)
    return verify(
        {"projection": w, "threshold": theta}, simplex_sum=(abs(w.sum() - 1), 1e-10), nonnegative=np.all(w >= 0)
    )


reg(
    "099",
    "Euclidean probability simplex projection",
    "Convex analysis",
    "PG",
    "min ||x−w||², w≥0, Σw=1",
    lambda i: (f"vector scale {i}/5", {"x": [i / 5, -0.2, 0.8, 1.1]}),
    simplex,
)


def vandermonde(p):
    x = arr(p["nodes"])
    if len(x) > 12 or len(set(x)) != len(x):
        raise ValueError("Distinct nodes, at most 12")
    A = np.vander(x, increasing=True)
    det = np.linalg.det(A)
    truth = math.prod(x[j] - x[i] for i, j in itertools.combinations(range(len(x)), 2))
    return verify({"matrix": A, "determinant": det}, vandermonde_identity=(abs(det - truth) / max(1, abs(truth)), 1e-6))


reg(
    "100",
    "Vandermonde determinant identity",
    "Linear algebra",
    "UG",
    "det V=∏ᵢ<ⱼ(xⱼ−xᵢ)",
    lambda i: (f"{i + 2} nodes", {"nodes": np.linspace(-1, 1, i + 2).tolist()}),
    vandermonde,
)
