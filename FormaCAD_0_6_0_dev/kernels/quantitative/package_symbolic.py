"""Safe exact algebra, discrete mathematics and computational geometry.
Inputs use numeric arrays, integer bounds, or coefficient lists; never eval or
sympify user expressions. SymPy and SciPy provide closed named algorithms."""

import math, itertools
import numpy as np
import sympy as s
from scipy.spatial import ConvexHull, Delaunay, distance, KDTree
from scipy import linalg, integrate
from kernels.quantitative.core import add, arr, integer, verify

X = s.Symbol("x")
Y = s.Symbol("y")


def reg(i, t, c, e, f, solver, level="PG"):
    add("mathematics", f"MATH-{i:03d}", t, c, level, e, [(f"case {j}", f(j)) for j in range(1, 11)], solver)


def coeff(p, k="coefficients", n=15):
    a = arr(p[k])
    if len(a) > n or np.any(a % 1) or max(abs(a)) > 10000 or a[0] == 0:
        raise ValueError("Bounded nonzero-leading integer polynomial required")
    return s.Poly.from_list(list(map(int, a)), X, domain=s.QQ)


def listpoly(p):
    return [str(x) for x in p.all_coeffs()]


def polynomial_div(p):
    a, b = coeff(p, "dividend"), coeff(p, "divisor")
    q, r = s.div(a, b)
    return verify(
        {"quotient": listpoly(q), "remainder": listpoly(r)},
        identity=a == b * q + r,
        degree=r.is_zero or r.degree() < b.degree(),
    )


reg(
    180,
    "Exact polynomial long division",
    "Abstract algebra",
    "f=gq+r with deg(r)<deg(g)",
    lambda j: {"dividend": [1, j, 2, 5], "divisor": [1, 2]},
    polynomial_div,
    "UG",
)


def resultant(p):
    a, b = coeff(p, "first", 8), coeff(p, "second", 8)
    v = s.resultant(a, b)
    # Sylvester matrix determinant independent construction
    m, n = a.degree(), b.degree()
    if not 1 <= m <= 6 or not 1 <= n <= 6:
        raise ValueError("Degrees 1–6")
    rows = []
    for i in range(n):
        rows.append([0] * i + a.all_coeffs() + [0] * (n - 1 - i))
    for i in range(m):
        rows.append([0] * i + b.all_coeffs() + [0] * (m - 1 - i))
    d = s.Matrix(rows).det()
    return verify({"resultant": str(v)}, sylvester=v == d)


reg(
    181,
    "Polynomial resultant",
    "Abstract algebra",
    "Res(f,g)=det(Sylvester(f,g))",
    lambda j: {"first": [1, j, 2], "second": [1, 3, j + 1]},
    resultant,
)


def discriminant(p):
    a = coeff(p, n=9)
    n = a.degree()
    if n < 2:
        raise ValueError("Degree at least two")
    v = s.discriminant(a)
    ref = (-1) ** (n * (n - 1) // 2) * s.resultant(a, a.diff()) / a.LC()
    return verify({"discriminant": str(v)}, resultant_identity=v == ref)


reg(
    182,
    "Polynomial discriminant",
    "Abstract algebra",
    "Disc(f)=(-1)^{n(n−1)/2}Res(f,f′)/lc(f)",
    lambda j: {"coefficients": [1, j, 2, -3]},
    discriminant,
)


def squarefree(p):
    a = coeff(p)
    c, f = s.sqf_list(a)
    recon = s.Poly(c, X)
    for b, k in f:
        recon *= b**k
    return verify(
        {"content": str(c), "factors": [{"coefficients": listpoly(b), "multiplicity": k} for b, k in f]},
        reconstruction=recon == a,
        square_free=all(s.gcd(b, b.diff()).degree() == 0 for b, k in f),
    )


reg(
    183,
    "Square-free polynomial factorization",
    "Abstract algebra",
    "f=c∏ fᵢⁱ; gcd(fᵢ,fᵢ′)=1",
    lambda j: {"coefficients": [int(v) for v in s.Poly((X - j) ** 2 * (X + 1), X).all_coeffs()]},
    squarefree,
)


def factor_rational(p):
    a = coeff(p)
    c, f = s.factor_list(a)
    recon = s.Poly(c, X)
    for b, k in f:
        recon *= b**k
    return verify(
        {"content": str(c), "factors": [{"coefficients": listpoly(b), "multiplicity": k} for b, k in f]},
        reconstruction=recon == a,
        irreducible=all(bool(b.is_irreducible) for b, k in f),
    )


reg(
    184,
    "Irreducible polynomial factorization over rationals",
    "Abstract algebra",
    "f=c∏ irreducible factors",
    lambda j: {"coefficients": [int(v) for v in s.Poly((X - j) * (X**2 + 1), X).all_coeffs()]},
    factor_rational,
)


def groebner(p):
    a = integer(p["a"], 1, 30)
    b = integer(p["b"], 1, 30)
    polys = [X**2 + Y**2 - a, X * Y - b]
    g = s.groebner(polys, X, Y, domain=s.QQ)
    # Input ideal elements reduce to zero; Buchberger S-polynomial pair criterion.
    ok = True
    for f, h in itertools.combinations(g.polys, 2):
        fm = f.LM(order=g.order)
        hm = h.LM(order=g.order)
        lcm = tuple(max(i, j) for i, j in zip(fm.exponents, hm.exponents))

        def monom(exponents):
            return math.prod(v**k for v, k in zip((X, Y), exponents))

        spoly = (
            monom(tuple(i - j for i, j in zip(lcm, fm.exponents))) * f.as_expr() / f.LC()
            - monom(tuple(i - j for i, j in zip(lcm, hm.exponents))) * h.as_expr() / h.LC()
        )
        ok &= g.reduce(spoly)[1] == 0
    return verify(
        {"groebner_basis": [str(f.as_expr()) for f in g.polys]},
        input_reduction=all(g.reduce(v)[1] == 0 for v in polys),
        buchberger=ok,
    )


reg(
    185,
    "Bivariate Gröbner basis ideal reduction",
    "Abstract algebra",
    "Buchberger criterion via S-polynomial reductions",
    lambda j: {"a": j + 3, "b": 2},
    groebner,
)


def sturm(p):
    a = coeff(p, n=9)
    lo = integer(p["left"], -1000, 1000)
    hi = integer(p["right"], lo + 1, 1000)
    if a.eval(lo) == 0 or a.eval(hi) == 0:
        raise ValueError("Interval endpoints must not be roots")
    seq = s.sturm(a.as_expr(), X)

    def variations(z):
        signs = [s.sign(v.subs(X, z)) for v in seq]
        signs = [v for v in signs if v]
        return sum(x != y for x, y in zip(signs, signs[1:]))

    n = variations(lo) - variations(hi)
    ref = s.Poly(a.sqf_part()).count_roots(lo, hi)
    return verify({"root_count": n, "sturm_chain": [str(x) for x in seq]}, root_isolation=n == ref)


reg(
    186,
    "Sturm real-root counting",
    "Abstract algebra",
    "N(a,b)=V(a)−V(b)",
    lambda j: {"coefficients": [1, j, 0, -2], "left": -20, "right": 20},
    sturm,
)


def series(p):
    n = integer(p["order"], 2, 20)
    a = integer(p["power"], 1, 6)
    # Euler generating function partitions into at most a parts via finite product.
    g = s.Poly(1, X, domain=s.ZZ)
    for k in range(1, a + 1):
        g = s.Poly(s.rem(g.as_expr() * sum(X ** (k * i) for i in range(n // k + 1)), X ** (n + 1)), X)
    v = int(g.nth(n))
    dp = np.zeros(n + 1, dtype=np.int64)
    dp[0] = 1
    for k in range(1, a + 1):
        for i in range(k, n + 1):
            dp[i] += dp[i - k]
    return verify(
        {"restricted_partitions": v, "coefficients": [int(g.nth(i)) for i in range(n + 1)]}, coin_recurrence=v == dp[n]
    )


# Restricted partitions already related to existing integer partitions; don't add.
def hermite_normal(p):
    from sympy.matrices.normalforms import hermite_normal_form

    a = arr(p["A"], 2, 100)
    if a.shape[0] != a.shape[1] or np.any(a % 1) or np.max(abs(a)) > 100:
        raise ValueError("Small integer square matrix")
    A = s.Matrix(a.astype(int).tolist())
    if not A.det():
        raise ValueError("Full rank required")
    h = hermite_normal_form(A)
    u = A.inv() * h
    return verify(
        {"H": [[str(x) for x in row] for row in h.tolist()], "U": [[str(x) for x in row] for row in u.tolist()]},
        integer_unimodular=all(x.q == 1 for x in u) and abs(u.det()) == 1,
        reconstruction=A * u == h,
    )


reg(
    187,
    "Hermite normal form integer lattice",
    "Integer algebra",
    "A U=H, U unimodular",
    lambda j: {"A": [[j + 2, 1, 3], [2, 5, 0], [0, 2, 4]]},
    hermite_normal,
)


def smith(p):
    from sympy.matrices.normalforms import smith_normal_form

    a = arr(p["A"], 2, 100)
    if np.any(a % 1) or max(a.shape) > 6 or np.max(abs(a)) > 100:
        raise ValueError("Small integer matrix required")
    A = s.Matrix(a.astype(int).tolist())
    h = smith_normal_form(A, domain=s.ZZ)
    d = [abs(h[i, i]) for i in range(min(h.shape))]
    from functools import reduce

    g = reduce(math.gcd, [abs(int(t)) for t in A], 0)
    return verify(
        {"invariant_factors": [str(x) for x in d]},
        divisibility=all(b % a == 0 if a else b == 0 for a, b in zip(d, d[1:])),
        first_factor=d[0] == g,
        rank=sum(x != 0 for x in d) == A.rank(),
    )


reg(
    188,
    "Smith normal form invariant factors",
    "Integer algebra",
    "UAV=diag(dᵢ), dᵢ|dᵢ₊₁",
    lambda j: {"A": [[2 * j, 4, 6], [8, 10, 12], [2, 4, 8]]},
    smith,
)


def rref(p):
    a = arr(p["A"], 2, 100)
    if np.any(a % 1) or np.max(abs(a)) > 10000:
        raise ValueError("Integer entries required")
    A = s.Matrix(a.astype(int).tolist())
    B, piv = A.rref()
    return verify(
        {"rref": [[str(x) for x in r] for r in B.tolist()], "pivots": list(piv)},
        rank=len(piv) == A.rank(),
        row_space=s.Matrix.vstack(A, B).rank() == A.rank(),
        idempotence=B.rref()[0] == B,
    )


reg(
    189,
    "Reduced row echelon canonical form",
    "Linear algebra",
    "canonical row-equivalent RREF",
    lambda j: {"A": [[1, j, 2, 5], [2, 2 * j, 4, 10], [3, 2, 1, 7]]},
    rref,
    "UG",
)


def jordan(p):
    a = arr(p["A"], 2, 36)
    if a.shape[0] != a.shape[1] or len(a) > 5 or np.any(a % 1):
        raise ValueError("Small integer square matrix")
    A = s.Matrix(a.astype(int).tolist())
    P, J = A.jordan_form()
    return verify(
        {"J": [[str(v) for v in r] for r in J.tolist()], "P": [[str(v) for v in r] for r in P.tolist()]},
        similarity=A * P == P * J,
        invertible=P.det() != 0,
    )


reg(
    190,
    "Jordan canonical form",
    "Linear algebra",
    "AP=PJ",
    lambda j: {"A": [[j, 1, 0], [0, j, 0], [0, 0, 2 * j]]},
    jordan,
)


def characteristic(p):
    a = arr(p["A"], 2, 100)
    if a.shape[0] != a.shape[1] or np.any(a % 1):
        raise ValueError("Integer square matrix")
    A = s.Matrix(a.astype(int).tolist())
    c = A.charpoly().all_coeffs()
    z = s.zeros(len(A.tolist()))
    I = s.eye(A.rows)
    for v in c:
        z = z * A + v * I
    return verify({"coefficients": [str(v) for v in c]}, cayley_hamilton=z == s.zeros(A.rows))


reg(
    191,
    "Characteristic polynomial Cayley–Hamilton",
    "Linear algebra",
    "p_A(t)=det(tI−A), p_A(A)=0",
    lambda j: {"A": [[j, 2, 1], [0, 5, 1], [1, 0, 3]]},
    characteristic,
)


def exact_rank_nullity(p):
    # Rank-nullity already in matrix null family; intentionally not registered.
    raise ValueError("Use MATH-170")


def mobius_trans(p):
    n = integer(p["n"], 1, 50)
    a = arr(p["values"])
    if n != len(a):
        raise ValueError("n and list length mismatch")

    def zeta(a, k):
        return sum(a[int(d) - 1] for d in s.divisors(k))

    z = np.array([zeta(a, k) for k in range(1, n + 1)])
    v = np.array([sum(int(s.mobius(d)) * z[k // int(d) - 1] for d in s.divisors(k)) for k in range(1, n + 1)])
    return verify({"divisor_zeta": z, "mobius_inverse": v}, inversion=(np.max(abs(v - a)), 1e-8))


reg(
    192,
    "Divisor-poset Möbius inversion",
    "Discrete mathematics",
    "g(n)=Σ_{d|n}f(d), f(n)=Σ_{d|n}μ(d)g(n/d)",
    lambda j: {"n": 12, "values": [i + j for i in range(12)]},
    mobius_trans,
)


def matrix_tree(p):
    a = arr(p["adjacency"], 2, 100)
    if (
        a.shape[0] != a.shape[1]
        or len(a) > 7
        or not np.allclose(a, a.T)
        or not np.isin(a, [0, 1]).all()
        or np.any(np.diag(a) != 0)
    ):
        raise ValueError("Simple undirected graph required")
    n = len(a)
    L = np.diag(a.sum(1)) - a
    v = round(np.linalg.det(L[:-1, :-1]))
    edges = [(i, j) for i in range(n) for j in range(i) if a[i, j]]
    count = 0
    for subset in itertools.combinations(edges, n - 1):
        par = list(range(n))

        def find(x):
            while par[x] != x:
                x = par[x]
            return x

        for u, w in subset:
            par[find(u)] = find(w)
        count += len({find(i) for i in range(n)}) == 1
    return verify({"spanning_tree_count": int(v)}, enumeration=v == count)


def graphfix(j):
    rng = np.random.default_rng(j)
    a = np.triu((rng.random((5, 5)) < 0.5).astype(int), 1)
    return {
        "adjacency": (a + a.T).tolist(),
    }


# seed included in fixture but not used as a parameter to generate extra model copies.
reg(193, "Kirchhoff matrix-tree theorem", "Graph theory", "τ(G)=cofactor(D−A)", graphfix, matrix_tree)


def transitive(p):
    a = arr(p["adjacency"], 2, 256)
    if len(a) != a.shape[1] or not np.isin(a, [0, 1]).all():
        raise ValueError("Boolean square relation required")
    z = a.astype(bool) | np.eye(len(a), dtype=bool)
    for k in range(len(a)):
        z |= z[:, k, None] & z[k, None, :]
    ref = np.linalg.matrix_power(a + np.eye(len(a)), len(a) - 1) > 0
    return verify({"reflexive_transitive_closure": z}, powers=np.array_equal(z, ref))


reg(
    194,
    "Boolean transitive closure",
    "Graph theory",
    "R*=I∨R∨R²∨…",
    lambda j: {"adjacency": (np.random.default_rng(j).random((6, 6)) < 0.3).astype(int).tolist()},
    transitive,
)


def count_walk(p):
    a = arr(p["adjacency"], 2, 100)
    k = integer(p["length"], 1, 12)
    if len(a) != a.shape[1] or not np.isin(a, [0, 1]).all():
        raise ValueError("Simple adjacency required")
    v = np.linalg.matrix_power(a, k)
    ref = np.eye(len(a))
    for _ in range(k):
        ref = ref @ a
    return verify({"walk_counts": v}, recurrence=(np.max(abs(v - ref)), 1e-7))


reg(
    195,
    "Graph fixed-length walk enumeration",
    "Graph theory",
    "(A^k)ᵢⱼ counts k-edge walks",
    lambda j: {"adjacency": [[0, 1, j % 2], [1, 0, 1], [j % 2, 1, 0]], "length": j},
    count_walk,
)


def convex_hull(p):
    x = arr(p["points"], 2, 400)
    if x.shape[1] != 2 or len(x) < 3:
        raise ValueError("2D points")
    h = ConvexHull(x)
    v = x[h.vertices]
    shoelace = abs(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1))) / 2
    return verify(
        {"vertices": h.vertices, "area": h.volume, "perimeter": h.area},
        shoelace=(abs(h.volume - shoelace), 1e-8),
        halfspace=np.max(x @ h.equations[:, :2].T + h.equations[:, 2]) < 1e-8,
    )


def pts(j):
    return {"points": np.random.default_rng(200 + j).normal(size=(12, 2)).tolist()}


reg(196, "Planar convex hull", "Computational geometry", "smallest convex set containing points", pts, convex_hull)


def delaunay(p):
    x = arr(p["points"], 2, 400)
    if x.shape[1] != 2 or len(x) < 3:
        raise ValueError("2D points")
    tri = Delaunay(x)
    areas = []
    viol = 0.0
    for ids in tri.simplices:
        a, b, c = x[ids]
        u = linalg.solve(2 * np.vstack([b - a, c - a]), np.array([b @ b - a @ a, c @ c - a @ a]))
        r2 = np.sum((a - u) ** 2)
        viol = max(viol, max(0, r2 - np.min(np.sum((x - u) ** 2, axis=1))))
        areas.append(abs(np.linalg.det(np.vstack([b - a, c - a]))) / 2)
    return verify(
        {"simplices": tri.simplices, "area": sum(areas)},
        empty_circumcircle=(viol, 1e-7),
        hull_partition=(abs(sum(areas) - ConvexHull(x).volume), 1e-8),
    )


reg(197, "Planar Delaunay triangulation", "Computational geometry", "empty circumcircle triangulation", pts, delaunay)


def nearest(p):
    x = arr(p["points"], 2)
    q = arr(p["queries"], 2)
    if x.shape[1] != q.shape[1] or len(x) * len(q) > 1e6:
        raise ValueError("Matching bounded point dimensions")
    d, i = KDTree(x).query(q)
    ref = distance.cdist(q, x).min(1)
    return verify({"indices": i, "distances": d}, exhaustive=(np.max(abs(d - ref)), 1e-8))


reg(
    198,
    "KD-tree nearest-neighbor search",
    "Computational geometry",
    "argminᵢ ||q−xᵢ||",
    lambda j: {**pts(j), "queries": [[0, 0], [1, 1]]},
    nearest,
)


def mahalanobis(p):
    x, y = arr(p["x"]), arr(p["y"])
    A = arr(p["covariance"], 2)
    if A.shape != (len(x), len(x)) or len(y) != len(x) or not np.allclose(A, A.T) or np.min(linalg.eigvalsh(A)) <= 0:
        raise ValueError("SPD covariance")
    d = distance.mahalanobis(x, y, linalg.inv(A))
    r = linalg.solve_triangular(linalg.cholesky(A, lower=True), x - y, lower=True)
    return verify({"distance": d}, whitened_norm=(abs(d - np.linalg.norm(r)), 1e-8))


reg(
    199,
    "Mahalanobis metric",
    "Metric spaces",
    "d²=(x−y)ᵀΣ⁻¹(x−y)",
    lambda j: {"x": [j, 2], "y": [1, 3], "covariance": [[3, 0.4], [0.4, 2]]},
    mahalanobis,
)


def hausdorff(p):
    x, y = arr(p["first"], 2), arr(p["second"], 2)
    if x.shape[1] != y.shape[1] or len(x) * len(y) > 1e6:
        raise ValueError("Matching point dimensions")
    a = distance.directed_hausdorff(x, y)[0]
    b = distance.directed_hausdorff(y, x)[0]
    D = distance.cdist(x, y)
    r = max(D.min(1).max(), D.min(0).max())
    return verify({"hausdorff": max(a, b), "directed": [a, b]}, finite_reference=(abs(max(a, b) - r), 1e-8))


reg(
    200,
    "Hausdorff distance between finite sets",
    "Metric spaces",
    "max{supₐinf_b d(a,b),sup_binfₐd(a,b)}",
    lambda j: {"first": [[0, 0], [1, 2], [3, 3]], "second": [[j / 5, 1], [2, 2], [4, 4]]},
    hausdorff,
)


def polygon_clip(p):
    # Area of axis-aligned rectangle intersection is a basic geometry identity,
    # not a separate new model. Kept out of the catalogue.
    raise ValueError("Use geometry model family")


def spline_integral(p):
    from scipy.interpolate import CubicSpline

    x, y = arr(p["x"]), arr(p["y"])
    a = arr(p["bounds"])
    if len(a) != 2 or a[0] < min(x) or a[1] > max(x) or a[0] >= a[1]:
        raise ValueError("In-domain integration limits")
    f = CubicSpline(x, y)
    r = f.integrate(*a)
    ref = integrate.quad(f, a[0], a[1], points=[v for v in x if a[0] < v < a[1]])[0]
    return verify({"integral": r}, piecewise_quadrature=(abs(r - ref), 1e-8))


# Not registered: same spline family.
