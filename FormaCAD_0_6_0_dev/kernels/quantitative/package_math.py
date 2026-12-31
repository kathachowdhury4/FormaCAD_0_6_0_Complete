"""Curated SciPy/SymPy/MPMath mathematical operators with reference checks.
Each registered mathematical object is a separate named family; changing orders,
arguments or fixture parameters does not create new families.
"""

from __future__ import annotations
import math, threading
import numpy as np
import scipy.linalg as la
import scipy.special as sp
import scipy.fft as fft
from scipy import signal, interpolate
import sympy as sy
import mpmath as mp
from kernels.quantitative.core import add, arr, integer, verify


def family(i, title, category, equation, fixture, solver, level="PG"):
    add(
        "mathematics",
        f"MATH-{i:03d}",
        title,
        category,
        level,
        equation,
        [(f"reference input {j}", fixture(j)) for j in range(1, 11)],
        solver,
    )


def ref_error(value, reference, rtol=2e-9):
    v = float(value)
    r = float(reference)
    return abs(v - r), rtol * max(1.0, abs(r))


# Fixed allowlist: no user-supplied code or function names.
# scipy.special numerics evaluated against mpmath arbitrary-precision references.
_MP_LOCK = threading.RLock()


def special_model(p, fn, reference, guard):
    x = arr(p["arguments"])
    guard(x)
    with _MP_LOCK, mp.workdps(45):
        v = fn(*x)
        r = reference(*[mp.mpf(float(a)) for a in x])
        return verify({"value": float(v), "high_precision_reference": str(r)}, high_precision=ref_error(v, r))


def guard_range(n, lo, hi):
    def check(x):
        if len(x) != n or np.any(x < lo) or np.any(x > hi):
            raise ValueError("Arguments outside bounded real domain")

    return check


def unary(a, b):
    return lambda j: [a + (b - a) * j / 11]


def binarg(a, b, c, d):
    return lambda j: [a + (b - a) * j / 11, c + (d - c) * j / 11]


def tern(a, b, c):
    return lambda j: [a, b, c + j / 30]


# functions with explicit formulas/reference; not aliases of the prior families.
SPECIAL = [
    ("Error function", "erf(x)=2/√π ∫₀ˣ exp(−t²)dt", sp.erf, mp.erf, unary(-3, 3), guard_range(1, -8, 8)),
    (
        "Dawson integral",
        "D(x)=e⁻ˣ²∫₀ˣ eᵗ²dt",
        sp.dawsn,
        lambda x: mp.sqrt(mp.pi) * mp.exp(-x * x) * mp.erfi(x) / 2,
        unary(0.1, 4),
        guard_range(1, -8, 8),
    ),
    ("Exponential integral Ei", "Ei(x)=PV∫₋∞ˣ eᵗ/t dt", sp.expi, mp.ei, unary(0.2, 4), guard_range(1, 0.001, 15)),
    (
        "Generalized exponential integral Eₙ",
        "Eₙ(x)=∫₁∞ exp(−xt)t⁻ⁿdt",
        lambda n, x: sp.expn(int(n), x),
        lambda n, x: mp.expint(n, x),
        lambda j: [3, 0.2 + j / 4],
        guard_range(2, 0.001, 20),
    ),
    ("Sine integral", "Si(x)=∫₀ˣ sin(t)/t dt", lambda x: sp.sici(x)[0], mp.si, unary(0.1, 10), guard_range(1, -30, 30)),
    (
        "Cosine integral",
        "Ci(x)=−∫ₓ∞ cos(t)/t dt",
        lambda x: sp.sici(x)[1],
        mp.ci,
        unary(0.1, 10),
        guard_range(1, 0.001, 30),
    ),
    (
        "Fresnel sine integral",
        "S(x)=∫₀ˣ sin(πt²/2)dt",
        lambda x: sp.fresnel(x)[0],
        mp.fresnels,
        unary(-3, 3),
        guard_range(1, -10, 10),
    ),
    (
        "Fresnel cosine integral",
        "C(x)=∫₀ˣ cos(πt²/2)dt",
        lambda x: sp.fresnel(x)[1],
        mp.fresnelc,
        unary(-3, 3),
        guard_range(1, -10, 10),
    ),
    (
        "Airy Ai solution",
        "y″−xy=0; decaying branch",
        lambda x: sp.airy(x)[0],
        mp.airyai,
        unary(-3, 3),
        guard_range(1, -10, 10),
    ),
    (
        "Airy Bi solution",
        "y″−xy=0; growing branch",
        lambda x: sp.airy(x)[2],
        mp.airybi,
        unary(-3, 3),
        guard_range(1, -10, 10),
    ),
    (
        "Modified Bessel I",
        "x²y″+xy′−(x²+ν²)y=0; regular branch",
        sp.iv,
        mp.besseli,
        binarg(0.2, 2, 0.4, 5),
        guard_range(2, 0.001, 20),
    ),
    (
        "Modified Bessel K",
        "x²y″+xy′−(x²+ν²)y=0; decaying branch",
        sp.kv,
        mp.besselk,
        binarg(0.2, 2, 0.4, 5),
        guard_range(2, 0.001, 20),
    ),
    (
        "Bessel Y second kind",
        "x²y″+xy′+(x²−ν²)y=0; singular branch",
        sp.yv,
        mp.bessely,
        binarg(0.3, 2, 0.5, 5),
        guard_range(2, 0.001, 20),
    ),
    (
        "Struve H function",
        "inhomogeneous Bessel equation",
        sp.struve,
        mp.struveh,
        binarg(0.1, 2, 0.5, 4),
        guard_range(2, 0.001, 12),
    ),
    (
        "Modified Struve L function",
        "inhomogeneous modified Bessel equation",
        sp.modstruve,
        mp.struvel,
        binarg(0.1, 2, 0.5, 4),
        guard_range(2, 0.001, 12),
    ),
    (
        "Spherical Bessel radial solution",
        "jₙ(x)=√(π/(2x)) Jₙ₊½(x)",
        lambda n, x: sp.spherical_jn(int(n), x),
        lambda n, x: mp.sqrt(mp.pi / (2 * x)) * mp.besselj(n + 0.5, x),
        lambda j: [2, 0.5 + j / 4],
        guard_range(2, 0.001, 15),
    ),
    (
        "Complete elliptic integral first kind",
        "K(m)=∫₀^{π/2}(1−m sin²θ)⁻½ dθ",
        sp.ellipk,
        mp.ellipk,
        unary(0.01, 0.95),
        guard_range(1, 0, 0.99),
    ),
    (
        "Complete elliptic integral second kind",
        "E(m)=∫₀^{π/2}(1−m sin²θ)½ dθ",
        sp.ellipe,
        mp.ellipe,
        unary(0.01, 0.95),
        guard_range(1, 0, 0.99),
    ),
    (
        "Incomplete elliptic integral first kind",
        "F(φ,m)=∫₀^φ(1−m sin²θ)⁻½dθ",
        sp.ellipkinc,
        mp.ellipf,
        binarg(0.05, 1.5, 0.02, 0.8),
        lambda x: (
            guard_range(2, 0, 1.57)(x) if x[1] < 0.99 else (_ for _ in ()).throw(ValueError("m must be below one"))
        ),
    ),
    (
        "Incomplete elliptic integral second kind",
        "E(φ,m)=∫₀^φ(1−m sin²θ)½dθ",
        sp.ellipeinc,
        mp.ellipe,
        binarg(0.05, 1.5, 0.02, 0.8),
        lambda x: (
            guard_range(2, 0, 1.57)(x) if x[1] < 0.99 else (_ for _ in ()).throw(ValueError("m must be below one"))
        ),
    ),
    (
        "Carlson symmetric elliptic RF",
        "RF(x,y,z)=½∫₀∞[(t+x)(t+y)(t+z)]⁻½dt",
        sp.elliprf,
        mp.elliprf,
        tern(1, 2, 3),
        guard_range(3, 0.05, 20),
    ),
    (
        "Carlson symmetric elliptic RD",
        "RD(x,y,z)=RJ(x,y,z,z)",
        sp.elliprd,
        mp.elliprd,
        tern(1, 2, 3),
        guard_range(3, 0.05, 20),
    ),
    (
        "Carlson symmetric elliptic RJ",
        "RJ(x,y,z,p)=3/2∫₀∞[(t+x)(t+y)(t+z)]⁻½/(t+p)dt",
        sp.elliprj,
        mp.elliprj,
        lambda j: [1, 2, 3, 1 + j / 5],
        guard_range(4, 0.05, 20),
    ),
    (
        "Incomplete gamma lower regularized",
        "P(a,x)=γ(a,x)/Γ(a)",
        sp.gammainc,
        lambda a, x: mp.gammainc(a, 0, x) / mp.gamma(a),
        binarg(0.5, 4, 0.2, 5),
        guard_range(2, 0.01, 20),
    ),
    (
        "Incomplete beta regularized",
        "Iₓ(a,b)=Bₓ(a,b)/B(a,b)",
        sp.betainc,
        lambda a, b, x: mp.betainc(a, b, 0, x, regularized=True),
        lambda j: [2, 3, j / 11],
        lambda x: (
            guard_range(3, 0.001, 20)(x) if x[2] < 1 else (_ for _ in ()).throw(ValueError("x must be below one"))
        ),
    ),
    (
        "Digamma logarithmic derivative",
        "ψ(x)=Γ′(x)/Γ(x)",
        sp.digamma,
        mp.digamma,
        unary(0.3, 8),
        guard_range(1, 0.01, 30),
    ),
    (
        "Trigamma derivative",
        "ψ₁(x)=dψ(x)/dx",
        lambda x: sp.polygamma(1, x),
        lambda x: mp.polygamma(1, x),
        unary(0.3, 8),
        guard_range(1, 0.01, 30),
    ),
    (
        "Hurwitz zeta",
        "ζ(s,q)=Σₙ₌₀∞(n+q)⁻ˢ",
        sp.zeta,
        mp.zeta,
        binarg(1.5, 6, 0.4, 3),
        lambda x: guard_range(2, 0.1, 20)(x) if x[0] > 1 else (_ for _ in ()).throw(ValueError("s must exceed one")),
    ),
    (
        "Lambert W principal inverse",
        "W(x)e^{W(x)}=x",
        lambda x: sp.lambertw(x).real,
        mp.lambertw,
        unary(0.1, 5),
        guard_range(1, 0, 25),
    ),
    (
        "Dilogarithm",
        "Li₂(x)=Σₖ≥₁ xᵏ/k²",
        lambda x: sp.spence(1 - x),
        lambda x: mp.polylog(2, x),
        unary(0.01, 0.9),
        guard_range(1, 0, 0.99),
    ),
    (
        "Confluent hypergeometric Kummer M",
        "xy″+(b−x)y′−ay=0",
        sp.hyp1f1,
        mp.hyp1f1,
        lambda j: [1.2, 2.8, j / 10],
        guard_range(3, 0.01, 10),
    ),
    (
        "Confluent hypergeometric Tricomi U",
        "xy″+(b−x)y′−ay=0, decaying solution",
        sp.hyperu,
        mp.hyperu,
        lambda j: [1.2, 2.8, j / 5],
        guard_range(3, 0.01, 10),
    ),
    (
        "Generalized hypergeometric 0F1",
        "₀F₁(;b;x)=Σ xᵏ/((b)ₖ k!)",
        sp.hyp0f1,
        lambda b, x: mp.hyper([], [b], x),
        binarg(0.5, 3, 0.1, 5),
        guard_range(2, 0.01, 20),
    ),
    (
        "Parabolic cylinder D",
        "y″+(ν+½−x²/4)y=0",
        lambda n, x: sp.pbdv(n, x)[0],
        mp.pcfd,
        binarg(0.2, 2, 0.2, 3),
        guard_range(2, 0.001, 8),
    ),
    (
        "Mathieu characteristic eigenvalue",
        "y″+(a−2q cos 2x)y=0",
        lambda m, q: sp.mathieu_a(int(m), q),
        None,
        lambda j: [2, j / 10],
        guard_range(2, 0.01, 8),
    ),
    (
        "Owen T integral",
        "T(h,a)=1/(2π)∫₀ᵃ exp(−h²(1+t²)/2)/(1+t²)dt",
        sp.owens_t,
        lambda h, a: mp.quad(lambda t: mp.exp(-h * h * (1 + t * t) / 2) / (1 + t * t), [0, a]) / (2 * mp.pi),
        binarg(0.2, 2, 0.2, 2),
        guard_range(2, 0, 6),
    ),
    (
        "Jacobi elliptic sn",
        "sn(u,m)=sin(am(u,m))",
        lambda u, m: sp.ellipj(u, m)[0],
        lambda u, m: mp.ellipfun("sn", u, m),
        binarg(0.1, 2, 0.05, 0.8),
        lambda x: guard_range(2, 0, 4)(x) if x[1] < 0.99 else (_ for _ in ()).throw(ValueError("m must be below one")),
    ),
    (
        "Jacobi elliptic dn",
        "dn²(u,m)=1−m sn²(u,m)",
        lambda u, m: sp.ellipj(u, m)[2],
        lambda u, m: mp.ellipfun("dn", u, m),
        binarg(0.1, 2, 0.05, 0.8),
        lambda x: guard_range(2, 0, 4)(x) if x[1] < 0.99 else (_ for _ in ()).throw(ValueError("m must be below one")),
    ),
    (
        "Jacobi orthogonal polynomial",
        "Pₙ^{(α,β)}(x)",
        lambda n, a, b, x: sp.eval_jacobi(int(n), a, b, x),
        lambda n, a, b, x: mp.jacobi(n, a, b, x),
        lambda j: [3, 0.25, 0.8, j / 12],
        guard_range(4, 0.001, 8),
    ),
    (
        "Gegenbauer ultraspherical polynomial",
        "Cₙ^λ(x)",
        lambda n, a, x: sp.eval_gegenbauer(int(n), a, x),
        lambda n, a, x: mp.gegenbauer(n, a, x),
        lambda j: [3, 0.8, j / 12],
        guard_range(3, 0.001, 8),
    ),
]


# Mathieu spectral problem requires a different independent reference: truncated Fourier cosine basis.
def mathieu(p):
    x = arr(p["arguments"])
    guard_range(2, 0.01, 8)(x)
    m = integer(float(x[0]), 2, 2)
    q = x[1]
    # even cosine subspace; first off-diagonal sqrt(2)q from normalized constant.
    n = 20
    D = np.diag((2 * np.arange(n, dtype=float)) ** 2)
    off = np.full(n - 1, q)
    off[0] *= np.sqrt(2)
    D += np.diag(off, 1) + np.diag(off, -1)
    v = sp.mathieu_a(m, q)
    r = la.eigvalsh(D)[1]
    return verify({"value": v, "spectral_reference": r}, eigenvalue=ref_error(v, r))


for k, (title, eq, fn, ref, fixture, guard) in enumerate(SPECIAL, 101):
    family(
        k,
        title,
        "Special functions",
        eq,
        lambda j, f=fixture: {"arguments": f(j)},
        mathieu if ref is None else lambda p, f=fn, r=ref, g=guard: special_model(p, f, r, g),
    )


# Exact symbolic arithmetic and discrete structures: explicit integer parameters,
# no unsafe sympify/eval of supplied expressions.
def nval(p, limit=10000):
    return integer(p["n"], 1, limit)


def nt(i, title, eq, solver, fixture=lambda j: {"n": j + 5}):
    family(i, title, "Number theory and discrete mathematics", eq, fixture, solver, "UG")


def factor(p):
    n = nval(p, 10**8)
    d = sy.factorint(n)
    prod = math.prod(int(k) ** int(v) for k, v in d.items())
    return verify(
        {"prime_factors": {str(k): int(v) for k, v in d.items()}},
        reconstruction=prod == n,
        prime_values=all(sy.isprime(k) for k in d),
    )


nt(141, "Prime factorization", "n=∏pᵢ^eᵢ", factor, lambda j: {"n": (j + 10) * (j + 11)})


def mobius(p):
    n = nval(p)
    f = sy.factorint(n)
    v = int(sy.mobius(n))
    expected = 0 if max(f.values(), default=0) > 1 else (-1) ** len(f)
    return verify({"mobius": v}, squarefree_identity=v == expected)


nt(142, "Möbius arithmetic function", "μ(n)=0 for squareful n; (−1)^ω(n) otherwise", mobius)


def divisor_sum(p):
    n = nval(p)
    k = integer(p["power"], 0, 4)
    v = int(sy.divisor_sigma(n, k))
    expected = sum(d**k for d in range(1, n + 1) if n % d == 0)
    return verify({"divisor_sum": v}, enumeration=v == expected)


nt(143, "Divisor power sum", "σₖ(n)=Σ_{d|n}dᵏ", divisor_sum, lambda j: {"n": j * 6, "power": 2})


def prime_count(p):
    n = nval(p)
    v = int(sy.primepi(n))
    manual = sum(all(k % d for d in range(2, math.isqrt(k) + 1)) for k in range(2, n + 1))
    return verify({"prime_count": v}, sieve_count=v == manual)


nt(144, "Prime counting function", "π(n)=#{p≤n}", prime_count, lambda j: {"n": j * 50})


def jordan(p):
    n = nval(p)
    k = integer(p["rank"], 2, 4)
    v = int(n**k * math.prod(1 - sy.Rational(1, q**k) for q in sy.factorint(n)))
    r = sum(int(sy.mobius(d)) * (n // d) ** k for d in sy.divisors(n))
    return verify({"jordan_totient": v}, mobius_inversion=v == r)


nt(145, "Jordan totient higher rank", "Jₘ(n)=nᵐ∏_{p|n}(1−p⁻ᵐ)", jordan, lambda j: {"n": j + 4, "rank": 2})


def jacobi_symbol(p):
    a = integer(p["a"], 0, 10000)
    n = integer(p["n"], 3, 9999)
    if n % 2 == 0:
        raise ValueError("Odd denominator required")
    v = int(sy.jacobi_symbol(a, n))
    r = math.prod(int(sy.legendre_symbol(a, q)) ** int(e) for q, e in sy.factorint(n).items())
    return verify({"symbol": v}, factorization=v == r)


nt(146, "Jacobi quadratic residue symbol", "(a/n)=∏(a/p)^e", jacobi_symbol, lambda j: {"a": j + 1, "n": 45})


def catalan(p):
    n = nval(p, 40)
    v = int(sy.catalan(n))
    r = math.comb(2 * n, n) // (n + 1)
    return verify({"catalan": str(v)}, binomial_identity=v == r)


nt(147, "Catalan enumeration", "Cₙ=binom(2n,n)/(n+1)", catalan)


def bell(p):
    n = nval(p, 40)
    v = int(sy.bell(n))
    b = [1]
    for k in range(1, n + 1):
        b.append(sum(math.comb(k - 1, j) * b[j] for j in range(k)))
    return verify({"bell": str(v)}, bell_recurrence=v == b[-1])


nt(148, "Bell set partition number", "Bₙ=Σₖ binom(n−1,k) Bₖ", bell)


def stirling(p):
    from sympy.functions.combinatorial.numbers import stirling

    n = nval(p, 35)
    k = integer(p["k"], 1, n)
    v = int(stirling(n, k, kind=2))
    r = sum((-1) ** (k - j) * math.comb(k, j) * j**n for j in range(k + 1)) // math.factorial(k)
    return verify({"stirling": str(v)}, inclusion_exclusion=v == r)


nt(
    149,
    "Stirling second-kind partition count",
    "S(n,k)=1/k!Σ(−1)^{k−j}binom(k,j)jⁿ",
    stirling,
    lambda j: {"n": j + 5, "k": 3},
)


def stirling1(p):
    from sympy.functions.combinatorial.numbers import stirling

    n = nval(p, 35)
    k = integer(p["k"], 1, n)
    v = int(stirling(n, k, kind=1))
    r = [1]
    for j in range(n):
        rr = [0] * (len(r) + 1)
        for h, t in enumerate(r):
            rr[h] += j * t
            rr[h + 1] += t
        r = rr
    return verify({"unsigned_stirling": str(v)}, rising_polynomial=v == r[k])


nt(
    150,
    "Unsigned Stirling first-kind cycle count",
    "x(x+1)…(x+n−1)=Σ c(n,k)xᵏ",
    stirling1,
    lambda j: {"n": j + 5, "k": 3},
)


def derangements(p):
    n = nval(p, 50)
    v = int(sy.subfactorial(n))
    r = sum((-1) ** k * math.factorial(n) // math.factorial(k) for k in range(n + 1))
    return verify({"derangements": str(v)}, inclusion_exclusion=v == r)


nt(151, "Derangement enumeration", "!n=n!Σ(−1)ᵏ/k!", derangements)


def ramanujan(p):
    n = nval(p, 500)
    k = integer(p["k"], 1, 1000)
    v = sum(np.cos(2 * np.pi * k * j / n) for j in range(1, n + 1) if math.gcd(j, n) == 1)
    r = sum(int(d * sy.mobius(n // d)) for d in sy.divisors(math.gcd(n, k)))
    return verify({"ramanujan_sum": r}, trigonometric=(abs(v - r), 1e-7))


nt(152, "Ramanujan arithmetic sum", "cₙ(k)=Σ_{gcd(j,n)=1} exp(2πijk/n)", ramanujan, lambda j: {"n": j + 10, "k": 12})


def sqrt_mod(p):
    n = integer(p["n"], 3, 10000)
    a = integer(p["a"], 0, 10000)
    r = list(map(int, sy.sqrt_mod(a, n, all_roots=True)))
    expected = [x for x in range(n) if x * x % n == a % n]
    return verify({"roots": r}, exhaustive=r == expected)


nt(153, "Modular square-root enumeration", "x²≡a mod n", sqrt_mod, lambda j: {"n": j + 10, "a": 4})


def discrete_log(p):
    n = integer(p["n"], 3, 1000)
    g = integer(p["base"], 1, n - 1)
    a = integer(p["target"], 1, n - 1)
    x = int(sy.discrete_log(n, a, g))
    return verify({"discrete_log": x}, power_identity=pow(g, x, n) == a)


nt(
    154,
    "Discrete logarithm finite group",
    "gˣ≡a mod n",
    discrete_log,
    lambda j: {"n": 101, "base": 2, "target": pow(2, j, 101)},
)


def bernoulli(p):
    n = nval(p, 30)
    v = sy.bernoulli(n)  # SymPy uses B1=+1/2; avoid first-index convention by choosing n≥2.
    b = [sy.Integer(1)]
    for k in range(1, n + 1):
        b.append(-sum(sy.binomial(k + 1, j) * b[j] for j in range(k)) / (k + 1))
    return verify({"bernoulli": str(v)}, generating_recurrence=v == (sy.Rational(1, 2) if n == 1 else b[n]))


nt(155, "Bernoulli number sequence", "t/(eᵗ−1)=Σ Bₙtⁿ/n! (B₁ convention noted)", bernoulli, lambda j: {"n": 2 * j})


def euler_num(p):
    n = nval(p, 30)
    v = sy.euler(n)
    r = [1]
    for k in range(1, n + 1):
        r.append(-sum(math.comb(k, j) * r[j] for j in range(k) if (k - j) % 2 == 0))
    return verify({"euler_number": str(v)}, sech_recurrence=v == r[-1])


nt(156, "Euler secant number sequence", "sech(t)=ΣEₙ tⁿ/n!", euler_num, lambda j: {"n": 2 * j})


def continued(p):
    n = integer(p["numerator"], 1, 10000)
    d = integer(p["denominator"], 1, 10000)
    a = list(map(int, sy.continued_fraction(sy.Rational(n, d))))
    r = sy.continued_fraction_reduce(a)
    return verify({"continued_fraction": a, "reduced": str(r)}, reconstruction=r == sy.Rational(n, d))


nt(
    157,
    "Rational continued fraction expansion",
    "x=[a₀;a₁,…,aₙ]",
    continued,
    lambda j: {"numerator": j * 7 + 1, "denominator": j + 12},
)


def chromatic(p):
    n = integer(p["n"], 1, 10)
    k = integer(p["colors"], 2, 8)
    v = (k - 1) ** n + (-1) ** n * (k - 1)
    # independent transfer-matrix trace for cycles
    A = np.ones((k, k), dtype=np.int64) - np.eye(k, dtype=np.int64)
    r = int(np.trace(np.linalg.matrix_power(A, n)))
    return verify({"proper_cycle_colorings": v}, transfer_matrix=v == r)


nt(
    158,
    "Cycle graph chromatic polynomial",
    "P(Cₙ,k)=(k−1)ⁿ+(−1)ⁿ(k−1)",
    chromatic,
    lambda j: {"n": j % 8 + 3, "colors": j // 8 + 3},
)


# Matrix and transformation algorithms.
def matrix(p):
    a = arr(p["A"], 2, 4096)
    if a.shape[0] > 64 or a.shape[1] > 64:
        raise ValueError("Matrix order limit")
    return a


def sq(p):
    a = matrix(p)
    if a.shape[0] != a.shape[1]:
        raise ValueError("Square matrix required")
    return a


def fixture(j):
    a = np.random.default_rng(900 + j).normal(size=(4, 4))
    return {"A": (a.T @ a + np.eye(4) * (j + 1)).tolist()}


def norm(x):
    return float(np.linalg.norm(x))


def sqrtmat(p):
    a = sq(p)
    r = la.sqrtm(a)
    if np.iscomplexobj(r) and np.max(abs(r.imag)) > 1e-9:
        raise ValueError("Real square root required")
    return verify({"root": r.real}, square=(norm(r @ r - a), 1e-7))


def logmat(p):
    a = sq(p)
    if not np.allclose(a, a.T) or np.min(la.eigvalsh(a)) <= 0:
        raise ValueError("SPD required")
    r = la.logm(a)
    return verify({"log": r}, exponential=(norm(la.expm(r) - a), 1e-7))


def polar(p):
    a = matrix(p)
    u, h = la.polar(a)
    return verify(
        {"unitary": u, "positive_factor": h},
        reconstruction=(norm(u @ h - a), 1e-7),
        positive=np.min(la.eigvalsh(h)) >= -1e-8,
    )


def schur(p):
    a = sq(p)
    t, z = la.schur(a)
    return verify(
        {"T": t, "Z": z},
        reconstruction=(norm(z @ t @ z.T - a), 1e-7),
        orthogonality=(norm(z.T @ z - np.eye(len(z))), 1e-7),
    )


def hessenberg(p):
    a = sq(p)
    h, q = la.hessenberg(a, calc_q=True)
    return verify(
        {"H": h, "Q": q}, reconstruction=(norm(q @ h @ q.T - a), 1e-7), hessenberg=(norm(np.tril(h, -2)), 1e-9)
    )


def sylvester(p):
    a, b, c = map(lambda k: arr(p[k], 2, 4096), ("A", "B", "C"))
    x = la.solve_sylvester(a, b, c)
    return verify({"X": x}, residual=(norm(a @ x + x @ b - c), 1e-7))


def lyapunov(p):
    a = sq(p)
    q = arr(p["Q"], 2, 4096)
    x = la.solve_continuous_lyapunov(a, -q)
    return verify({"X": x}, equation=(norm(a @ x + x @ a.T + q), 1e-7))


def dlyap(p):
    a = sq(p)
    q = arr(p["Q"], 2, 4096)
    if max(abs(la.eigvals(a))) >= 1:
        raise ValueError("Stable discrete matrix required")
    x = la.solve_discrete_lyapunov(a, q)
    return verify({"X": x}, residual=(norm(a @ x @ a.T - x + q), 1e-7))


def riccati(p):
    a = sq(p)
    b = arr(p["B"], 2, 4096)
    q = arr(p["Q"], 2, 4096)
    r = arr(p["R"], 2, 4096)
    x = la.solve_continuous_are(a, b, q, r)
    gain = la.solve(r, b.T @ x)
    return verify(
        {"X": x, "feedback_gain": gain},
        residual=(norm(a.T @ x + x @ a - x @ b @ gain + q), 1e-6),
        stability=max(la.eigvals(a - b @ gain).real) < 0,
    )


def null(p):
    a = matrix(p)
    z = la.null_space(a)
    return verify(
        {"basis": z, "nullity": z.shape[1]},
        null_residual=(norm(a @ z), 1e-7),
        rank_nullity=np.linalg.matrix_rank(a) + z.shape[1] == a.shape[1],
    )


def kronecker(p):
    a, b = map(lambda k: arr(p[k], 2, 256), ("A", "B"))
    r = np.kron(a, b)
    ref = np.block([[t * b for t in row] for row in a])
    return verify({"product": r}, block_identity=(norm(r - ref), 1e-9))


def toeplitz(p):
    a, b = arr(p["column"]), arr(p["row"])
    t = la.toeplitz(a, b)
    return verify(
        {"matrix": t},
        constant_diagonals=all(np.allclose(np.diag(t, k), np.diag(t, k)[0]) for k in range(-len(a) + 1, len(b))),
    )


def circulant(p):
    a = arr(p["column"])
    c = la.circulant(a)
    v = fft.fft(a)
    r = la.eigvals(c)
    return verify(
        {"matrix": c, "fft_eigenvalues": v},
        spectral_trace=(abs(v.sum() - np.trace(c)), 1e-7),
        eigenvalue_set=np.allclose(np.sort_complex(np.round(v, 8)), np.sort_complex(np.round(r, 8))),
    )


def matrix_entries(j):
    return {"A": [[2 + j, 0.5], [0.5, 3]], "B": [[3, 0], [1, 4]], "C": [[1, 2], [3, 4]]}


matrix_models = [
    (161, "Principal matrix square root", "X²=A", fixture, sqrtmat),
    (162, "Principal matrix logarithm", "exp(X)=A", fixture, logmat),
    (163, "Matrix polar decomposition", "A=UH", fixture, polar),
    (164, "Real Schur decomposition", "A=ZTZᵀ", fixture, schur),
    (165, "Hessenberg similarity reduction", "A=QHQᵀ", fixture, hessenberg),
    (166, "Sylvester matrix equation", "AX+XB=C", matrix_entries, sylvester),
    (
        167,
        "Continuous Lyapunov equation",
        "AX+XAᵀ+Q=0",
        lambda j: {"A": [[-j - 1, 0], [0.2, -3]], "Q": [[1, 0], [0, 1]]},
        lyapunov,
    ),
    (
        168,
        "Discrete Lyapunov equation",
        "AXAᵀ−X+Q=0",
        lambda j: {"A": [[j / 15, 0], [0.1, 0.25]], "Q": [[1, 0], [0, 1]]},
        dlyap,
    ),
    (
        169,
        "Continuous algebraic Riccati equation",
        "AᵀX+XA−XBR⁻¹BᵀX+Q=0",
        lambda j: {"A": [[0, 1], [-j, -0.3]], "B": [[0], [1]], "Q": [[1, 0], [0, 1]], "R": [[1]]},
        riccati,
    ),
    (
        170,
        "Null-space orthonormal basis",
        "AZ=0, rank(A)+nullity(A)=n",
        lambda j: {"A": [[1, j, 2], [2, 2 * j, 4]]},
        null,
    ),
    (
        171,
        "Kronecker tensor product",
        "A⊗B=[aᵢⱼB]",
        lambda j: {"A": [[1, j], [3, 4]], "B": [[2, 3], [0, 1]]},
        kronecker,
    ),
    (172, "Toeplitz structured matrix", "Tᵢⱼ=tᵢ₋ⱼ", lambda j: {"column": [1, j, 3], "row": [1, 4, 5]}, toeplitz),
    (
        173,
        "Circulant convolution matrix",
        "eigenvalues=DFT(first column)",
        lambda j: {"column": [1, j, 3, 4]},
        circulant,
    ),
]
for i, t, eq, fix, solver in matrix_models:
    family(i, t, "Matrix analysis", eq, fix, solver)


def transform(p, forward, inverse):
    x = arr(p["signal"])
    r = forward(x)
    back = inverse(r)
    return verify(
        {"coefficients": r, "reconstructed": back},
        round_trip=(norm(back - x), 1e-8),
        parseval=(abs(np.sum(abs(r) ** 2) - np.sum(x * x)), 1e-8),
    )


for i, title, eq, f, inv in [
    (
        174,
        "Discrete cosine transform",
        "orthonormal DCT-II",
        lambda x: fft.dct(x, type=2, norm="ortho"),
        lambda y: fft.idct(y, type=2, norm="ortho"),
    ),
    (
        175,
        "Discrete sine transform",
        "orthonormal DST-II",
        lambda x: fft.dst(x, type=2, norm="ortho"),
        lambda y: fft.idst(y, type=2, norm="ortho"),
    ),
]:
    family(
        i,
        title,
        "Orthogonal transforms",
        eq,
        lambda j: {"signal": (np.sin(np.arange(16) * j / 10) + np.cos(np.arange(16) / 2)).tolist()},
        lambda p, f=f, inv=inv: transform(p, f, inv),
    )


def hilbert(p):
    x = arr(p["signal"])
    z = signal.hilbert(x)
    s = fft.fft(z)
    return verify(
        {"analytic_signal": z, "envelope": abs(z)},
        real_reconstruction=(norm(z.real - x), 1e-8),
        negative_frequency=(norm(s[len(s) // 2 + 1 :]), 1e-8),
    )


family(
    176,
    "Hilbert analytic signal transform",
    "Orthogonal transforms",
    "z=x+iH{x}, negative-frequency spectrum zero",
    lambda j: {"signal": np.cos(2 * np.pi * j * np.arange(32) / 32).tolist()},
    hilbert,
)


def correlation(p):
    x, y = arr(p["x"]), arr(p["y"])
    r = signal.correlate(x, y)
    ref = np.convolve(x, y[::-1])
    return verify(
        {"correlation": r, "lags": signal.correlation_lags(len(x), len(y))}, reversal_convolution=(norm(r - ref), 1e-7)
    )


family(
    177,
    "Discrete cross-correlation",
    "Signal analysis",
    "r[k]=Σ x[n] y[n−k]",
    lambda j: {"x": [1, j, 3, 4], "y": [2, 1, 4]},
    correlation,
)


def pchip(p):
    x, y, q = map(lambda k: arr(p[k]), ("x", "y", "query"))
    f = interpolate.PchipInterpolator(x, y)
    r = f(q)
    if np.any(np.diff(y) < 0) or np.any(np.diff(q) < 0) or min(q) < min(x) or max(q) > max(x):
        raise ValueError("Monotone data and in-range ordered queries required")
    return verify({"values": r}, interpolation=(norm(f(x) - y), 1e-8), shape_preserving=np.all(np.diff(r) >= -1e-8))


family(
    178,
    "Monotone piecewise cubic Hermite interpolation",
    "Interpolation",
    "PCHIP shape-preserving Hermite polynomial",
    lambda j: {"x": [0, 1, 2, 3], "y": [0, 1, j + 2, j + 5], "query": np.linspace(0, 3, 19).tolist()},
    pchip,
)


def akima(p):
    x, y, q = map(lambda k: arr(p[k]), ("x", "y", "query"))
    f = interpolate.Akima1DInterpolator(x, y)
    return verify({"values": f(q)}, knots=(norm(f(x) - y), 1e-8))


family(
    179,
    "Akima local cubic interpolation",
    "Interpolation",
    "slope-weighted piecewise cubic",
    lambda j: {"x": [0, 1, 2, 3, 4], "y": [0, 1, j / 2, 2, 3], "query": np.linspace(0, 4, 19).tolist()},
    akima,
)
