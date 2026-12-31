"""Global scan alignment without a start pose, and automatic charts for curved meshes."""

from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from .core import require, number, integer, vector


def _cloud(p, l):
    P = np.array([vector(q, 3, l) for q in p]) if not isinstance(p, np.ndarray) else p
    require(30 <= len(P) <= 50000, f"{l}: 30 to 50000 points")
    return P


def _features(P, radii):
    """rotation invariant shape numbers of the neighbourhood at several sizes, and normals"""
    t = cKDTree(P)
    F = []
    N = None
    for k, r in enumerate(radii):
        out = np.zeros((len(P), 4))
        nn = np.zeros((len(P), 3))
        for i, j in enumerate(t.query_ball_point(P, r)):
            Q = P[j] - P[j].mean(0)
            if len(j) < 5:
                continue
            w, V = np.linalg.eigh(Q.T @ Q / len(j))
            w = np.maximum(w, 0)
            nn[i] = V[:, 0]
            out[i] = [
                w[0] / (w.sum() + 1e-30),
                w[1] / (w.sum() + 1e-30),
                np.linalg.norm(P[j].mean(0) - P[i]) / r,
                len(j),
            ]
        F.append(out)
        N = nn if k == 0 else N
    F = np.hstack(F)
    return F, N


def _rigid(A, B):
    a, b = A.mean(0), B.mean(0)
    U, _, V = np.linalg.svd((A - a).T @ (B - b))
    D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))])
    R = V.T @ D @ U.T
    return R, b - R @ a


def _refine(A, B, NB, tB, R, t, cut, overlap, it=60):
    for _ in range(it):
        X = A @ R.T + t
        d, j = tB.query(X)
        k = max(20, int(overlap * len(A)))
        sel = np.argsort(d)[:k]
        sel = sel[d[sel] < cut]
        if len(sel) < 12:
            return R, t, math.inf, sel, j
        x, y, n = X[sel], B[j[sel]], NB[j[sel]]
        J = np.hstack([np.cross(x, n), n])
        e = ((y - x) * n).sum(1)
        s = np.linalg.lstsq(J.T @ J + 1e-9 * np.trace(J.T @ J) * np.eye(6), J.T @ e, rcond=None)[0]
        th = np.linalg.norm(s[:3])
        from .machine_twin import _rot

        Q = _rot(s[:3] / th, th) if th > 1e-15 else np.eye(3)
        R, t = Q @ R, Q @ t + s[3:]
        if np.max(np.abs(s)) < 1e-11:
            break
    X = A @ R.T + t
    d, j = tB.query(X)
    sel = np.where(d < cut)[0]
    e = ((B[j[sel]] - X[sel]) * NB[j[sel]]).sum(1)
    return R, t, float(np.sqrt((e**2).mean())) if len(sel) else math.inf, sel, j


def register_global(observed, reference, noise_mm, min_overlap=0.5, trials=4000, seed=0):
    """Rigid alignment by feature matching, congruent triangles and point-to-plane refinement; reports ambiguity and uncertainty."""
    A, B = _cloud(observed, "observed"), _cloud(reference, "reference")
    s = number(noise_mm, "noise", 1e-9, 1e3)
    ov = number(min_overlap, "overlap", 0.1, 1)
    n = integer(trials, "trials", 100, 200000)
    rng = np.random.default_rng(integer(seed, "seed", 0, 2**31))
    tB, _tA = cKDTree(B), cKDTree(A)
    h = float(np.median(tB.query(B, k=2)[0][:, 1]))
    L = float(np.linalg.norm(np.ptp(B, axis=0)))
    radii = [max(3.5 * h, L * f) for f in (0.05, 0.1, 0.2)]
    pick = lambda P, m: rng.choice(len(P), min(m, len(P)), replace=False)
    FA, NA = _features(A, radii)
    FB, NB = _features(B, radii)
    # compare shape numbers only; density differs between scans
    use = [i for i in range(12) if i % 4 != 3]
    m, sd = FB[:, use].mean(0), FB[:, use].std(0) + 1e-9
    a, b = (FA[:, use] - m) / sd, (FB[:, use] - m) / sd
    np.linalg.norm(b - b.mean(0), axis=1)
    ia = pick(A, 1500)
    dist, jb = cKDTree(b).query(a[ia], k=5)
    w = np.linalg.norm(a[ia], axis=1) + 0.1
    w /= w.sum()
    eps = max(4 * s, 1.5 * h)
    best = []
    sub = A[pick(A, 400)]
    lim = L * 0.15
    for _ in range(n):
        c = rng.choice(len(ia), 3, replace=False, p=w)
        p = A[ia[c]]
        q = B[jb[c, rng.integers(0, 5, 3)]]
        e = [np.linalg.norm(p[i] - p[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
        f = [np.linalg.norm(q[i] - q[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
        if (
            min(e) < lim
            or max(abs(x - y) for x, y in zip(e, f)) > 2 * eps
            or np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 0.3 * e[0] * e[2]
        ):
            continue
        R, t = _rigid(p, q)
        score = float((tB.query(sub @ R.T + t, distance_upper_bound=eps)[0] < eps).mean())
        best.append((score, R, t))
    if not best:
        return {"status": "no_alignment", "accepted": False}
    best.sort(key=lambda x: -x[0])
    sol = []
    for sc, R, t in best[:40]:
        for cut in (3 * eps, eps):
            R, t, rms, sel, j = _refine(A, B, NB, tB, R, t, cut, 1.0)
        f = len(sel) / len(A)
        if rms == math.inf:
            continue
        if not any(
            math.acos(max(-1, min(1, (np.trace(R @ Q.T) - 1) / 2))) < math.radians(3)
            and np.linalg.norm(R @ A.mean(0) + t - Q @ A.mean(0) - u) < 3 * eps
            for _, _, Q, u, *_ in sol
        ):
            sol.append((f, rms, R, t, sel, j))
    sol.sort(key=lambda x: (-round(x[0], 2), x[1]))
    f, rms, R, t, sel, j = sol[0]
    rival = [x for x in sol[1:] if x[0] >= f - 0.03 and x[1] <= max(1.3 * rms, 1.3 * s)]
    c = A.mean(0) @ R.T + t
    x = A[sel] @ R.T + t - c
    N = NB[j[sel]]
    J = np.hstack([np.cross(x, N), N])
    scale = np.array([L / 2] * 3 + [1] * 3)
    H = J.T @ J
    Hs = H / np.outer(scale, scale)
    w_, V = np.linalg.eigh(Hs / len(sel))
    free = int((w_ < 1e-3 * w_[-1]).sum())
    sig = max(rms, s)
    cov = np.linalg.pinv(H, rcond=1e-10) * sig**2
    status = (
        "no_alignment"
        if f < ov or rms > 3 * s + h * 0.5
        else "free_motion_left"
        if free
        else "ambiguous_symmetry"
        if rival
        else "aligned"
    )
    return {
        "status": status,
        "accepted": status == "aligned",
        "rotation": R,
        "translation": t,
        "overlap": f,
        "rms_mm": rms,
        "alternatives": [{"rotation": q[2], "translation": q[3], "overlap": q[0], "rms_mm": q[1]} for q in rival[:7]],
        "free_directions": free,
        "position_uncertainty_k2_mm": 2 * np.sqrt(np.diag(cov))[3:],
        "angle_uncertainty_k2_deg": np.degrees(2 * np.sqrt(np.diag(cov))[:3]),
        "uncertainty_at": c,
        "candidates": len(best),
        "scope": "independent point noise assumed for the uncertainty",
    }


def _lscm(V, F):
    """least-squares conformal map of a disk chart"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    n = len(V)
    a, b, c = (V[F[:, i]] for i in range(3))
    x = b - a
    lx = np.linalg.norm(x, axis=1)
    ex = x / lx[:, None]
    y = c - a
    nx = np.cross(ex, y)
    ar = np.linalg.norm(nx, axis=1)
    ey = np.cross(nx / ar[:, None], ex)
    P = np.stack(
        [np.zeros((len(F), 2)), np.stack([lx, np.zeros(len(F))], 1), np.stack([(y * ex).sum(1), (y * ey).sum(1)], 1)], 1
    )
    w = 1 / np.sqrt(lx * np.abs(P[:, 2, 1]))
    I = []
    J = []
    D = []
    for k in range(3):
        e = P[:, (k + 2) % 3] - P[:, (k + 1) % 3]
        r = np.arange(len(F))
        for row, col, v in (
            (2 * r, 2 * F[:, k], e[:, 0]),
            (2 * r, 2 * F[:, k] + 1, -e[:, 1]),
            (2 * r + 1, 2 * F[:, k], e[:, 1]),
            (2 * r + 1, 2 * F[:, k] + 1, e[:, 0]),
        ):
            I.append(row)
            J.append(col)
            D.append(v * w)
    M = coo_matrix((np.concatenate(D), (np.concatenate(I), np.concatenate(J))), (2 * len(F), 2 * n)).tocsc()
    p = int(V[:, int(np.ptp(V, axis=0).argmax())].argmin())
    q = int(np.linalg.norm(V - V[p], axis=1).argmax())
    fix = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
    val = np.array([0, 0, np.linalg.norm(V[q] - V[p]), 0])
    free = np.setdiff1d(np.arange(2 * n), fix)
    A = M[:, free]
    u = np.zeros(2 * n)
    u[fix] = val
    u[free] = splu((A.T @ A).tocsc()).solve(-A.T @ (M[:, fix] @ val))
    return u.reshape(-1, 2)


def segment_and_flatten(vertices, faces, max_normal_angle_deg=50, max_stretch=1.5, min_faces=8):
    """Split a mesh into disk charts by growth over similar normals, flatten each and verify maps and seams."""
    V = np.array([vector(p, 3, "vertex") for p in vertices])
    F = np.array(faces, int)
    require(
        F.ndim == 2 and F.shape[1] == 3 and 1 <= len(F) <= 60000 and F.min() >= 0 and F.max() < len(V), "Triangle list"
    )
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ar = np.linalg.norm(N, axis=1)
    require(np.all(ar > 0), "Mesh has faces without area")
    N /= ar[:, None]
    cs = math.cos(math.radians(number(max_normal_angle_deg, "normal angle", 5, 80)))
    edge = {}
    for i, f in enumerate(F):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge.setdefault(tuple(sorted((f[a], f[b]))), []).append(i)
    require(all(len(v) <= 2 for v in edge.values()), "Mesh edge with more than two faces")
    adj = [[] for _ in F]
    for v in edge.values():
        if len(v) == 2:
            adj[v[0]].append(v[1])
            adj[v[1]].append(v[0])
    lab = -np.ones(len(F), int)
    n = 0

    def grow(seed, ok, limit):
        """grow a chart that always stays a disk: add a face only if its contact is one connected run"""
        mean = N[seed] * ar[seed]
        inside = {seed}
        vs = set(F[seed])
        es = {tuple(sorted((F[seed][a], F[seed][b]))) for a, b in ((0, 1), (1, 2), (2, 0))}
        import heapq as hq

        heap = []
        cnt = 0

        def push(i):
            nonlocal cnt
            for j in adj[i]:
                if ok(j) and j not in inside:
                    cnt += 1
                    hq.heappush(heap, (1 - float(N[j] @ mean) / np.linalg.norm(mean), cnt, j))

        push(seed)
        while heap:
            _, _, j = hq.heappop(heap)
            if (
                j in inside
                or float(N[j] @ mean) < limit * np.linalg.norm(mean)
                or not all(float(N[j] @ N[k]) > math.cos(math.radians(35)) for k in adj[j] if k in inside)
            ):
                continue
            E = [tuple(sorted((F[j][a], F[j][b]))) for a, b in ((0, 1), (1, 2), (2, 0))]
            shared = [e for e in E if e in es]
            opp = [v for v in F[j] if v not in {x for e in shared for x in e}]
            if len(shared) == 1 and opp and opp[0] in vs:
                continue
            inside.add(j)
            vs |= set(F[j])
            es |= set(E)
            mean = mean + N[j] * ar[j]
            push(j)
        return inside

    order = np.argsort(-ar)
    for s in order:
        if lab[s] < 0:
            for j in grow(s, lambda j: lab[j] < 0, cs):
                lab[j] = n
            n += 1
    charts = []
    todo = [np.where(lab == k)[0] for k in range(n)]
    while todo:
        f = todo.pop()
        vs, inv = np.unique(F[f], return_inverse=True)
        T = inv.reshape(-1, 3)
        U = _lscm(V[vs], T) if len(f) > 1 else None
        if U is None:
            a, b, c = V[F[f[0]]]
            x = np.linalg.norm(b - a)
            e = (b - a) / x
            y = c - a
            U = np.zeros((3, 2))
            U[T[0]] = [[0, 0], [x, 0], [y @ e, np.linalg.norm(y - e * (y @ e))]]
        d1, d2 = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]
        area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        sc = math.sqrt(ar[f].sum() / abs(area).sum())
        U *= sc
        area = area * sc * sc
        flip = bool((area <= 0).any())
        q = []
        for t, k in zip(T, f):
            a, b, c = V[F[k]]
            x = b - a
            l = np.linalg.norm(x)
            e = x / l
            y = c - a
            M = np.array([[l, y @ e], [0, np.linalg.norm(y - e * (y @ e))]])
            q.append(
                np.linalg.svd(np.stack([U[t[1]] - U[t[0]], U[t[2]] - U[t[0]]], 1) @ np.linalg.inv(M), compute_uv=False)
            )
        q = np.array(q)
        st = float(max(q.max(), 1 / max(q.min(), 1e-12)))
        if (flip or st > max_stretch) and len(f) > 1:
            # cut across the longest extent and grow again inside both halves
            C = V[F[f]].mean(1)
            d = np.linalg.svd(C - C.mean(0), full_matrices=False)[2][0]
            side = (C - C.mean(0)) @ d > 0
            if side.all() or not side.any():
                side[: len(side) // 2] = ~side[0]
            for half in (f[side], f[~side]):
                left = set(half.tolist())
                while left:
                    g = grow(next(iter(left)), lambda j: j in left, -1)
                    todo.append(np.array(sorted(g)))
                    left -= g
            continue
        charts.append(
            {"faces": f, "vertices": vs, "uv": U, "triangles": T, "max_stretch": st, "area_mm2": float(ar[f].sum() / 2)}
        )
    own = {int(j): i for i, c in enumerate(charts) for j in c["faces"]}
    seam = []
    open_ = 0
    for e, v in edge.items():
        if len(v) == 1:
            open_ += 1
        elif own[v[0]] != own[v[1]]:
            L = float(np.linalg.norm(V[e[0]] - V[e[1]]))
            r = []
            for j in v:
                c = charts[own[j]]
                i = np.searchsorted(c["vertices"], e)
                r.append(float(np.linalg.norm(c["uv"][i[0]] - c["uv"][i[1]])) / L)
            seam.append({"edge": list(e), "charts": [own[v[0]], own[v[1]]], "scale": r})
    return {
        "charts": charts,
        "chart_count": len(charts),
        "covered_faces": sum(len(c["faces"]) for c in charts),
        "max_stretch": max(c["max_stretch"] for c in charts),
        "flipped_faces": 0,
        "seam_edges": seam,
        "open_edges": open_,
        "small_charts": sum(len(c["faces"]) < min_faces for c in charts),
        "scope": "every chart is a disk without folded triangles; seams share the original vertices",
    }


def fit_charts(vertices, segmentation, controls=8, smoothing=1e-6, join=True, sharp_edge_deg=30, seam_weight=1e3):
    """Cubic B-spline surface per chart with held-out error.

    With join, all charts are solved together: they share position at every seam vertex and, where the mesh is
    smooth, also the tangent plane. Edges sharper than sharp_edge_deg stay sharp.
    """
    from scipy.interpolate import BSpline

    V = np.asarray(vertices, float)
    n = integer(controls, "controls", 4, 40)
    K = np.concatenate([[0] * 3, np.linspace(0, 1, n - 2), [1] * 3])
    out = []
    B = lambda x, d=0: np.nan_to_num(BSpline(K, np.eye(n), 3)(np.clip(x, 0, 1 - 1e-12), nu=d))
    fits = []
    keep = []
    D = np.diff(np.eye(n), 2, axis=0)
    P = np.kron(D.T @ D, np.eye(n)) + np.kron(np.eye(n), D.T @ D)
    for c in segmentation["charts"]:
        U = np.asarray(c["uv"])
        lo, sp = U.min(0), np.ptp(U, axis=0).max() + 1e-12
        q = (U - lo) / sp
        X = V[c["vertices"]]
        M = np.einsum("ij,ik->ijk", B(q[:, 0]), B(q[:, 1])).reshape(len(q), -1)
        ho = np.arange(len(q)) % 5 == 4 if len(q) >= 40 else np.zeros(len(q), bool)
        S = lambda i: np.linalg.solve(
            M[i].T @ M[i] + smoothing * max(1, i.sum() / n / n) * P + 1e-10 * np.eye(n * n), M[i].T @ X[i]
        )
        h = S(~ho)
        C = S(np.ones(len(q), bool))
        fits.append((C, lo, sp))
        e = np.linalg.norm(M @ C - X, axis=1)
        keep.append((M, X))
        out.append(
            {
                "control_points": C.reshape(n, n, 3),
                "uv_origin": lo,
                "uv_scale": sp,
                "max_error_mm": float(e.max()),
                "rms_error_mm": float(np.sqrt((e**2).mean())),
                "holdout_max_mm": float(np.linalg.norm(M[ho] @ h - X[ho], axis=1).max()) if ho.any() else None,
            }
        )

    def at(i, v):
        c = segmentation["charts"][i]
        C, lo, sp = fits[i]
        u = (np.asarray(c["uv"])[np.searchsorted(c["vertices"], v)] - lo) / sp
        f = lambda a, b: np.kron(B(u[:1], a)[0], B(u[1:], b)[0]) @ C
        nn = np.cross(f(1, 0), f(0, 1))
        return f(0, 0), nn / max(np.linalg.norm(nn), 1e-300)

    F = np.concatenate([np.asarray(c["vertices"])[np.asarray(c["triangles"])] for c in segmentation["charts"]])
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]
    fu = fn / np.linalg.norm(fn, axis=1)[:, None]
    worst = np.ones(len(V))
    for k in range(3):
        np.minimum.at(worst, F[:, k], (fu * vn[F[:, k]]).sum(1))
    smooth = worst > math.cos(math.radians(number(sharp_edge_deg, "sharp edge angle", 1, 89)))
    own = {}
    for s in segmentation["seam_edges"]:
        for v in s["edge"]:
            own.setdefault(int(v), set()).update(s["charts"])
    if join and own:
        from scipy.sparse import coo_matrix, block_diag, csr_array, kron, eye
        from scipy.sparse.linalg import splu

        N = n * n
        count = len(fits)
        A = block_diag(
            [
                kron(csr_array(M.T @ M + smoothing * max(1, len(M) / N) * P + 1e-10 * np.eye(N)), csr_array(np.eye(3)))
                for M, _ in keep
            ]
        ).tocsr()
        rhs = np.concatenate([(M.T @ X).ravel() for M, X in keep])
        I = []
        J = []
        D = []
        row = 0

        def base(i, v, a, b):
            c = segmentation["charts"][i]
            _, lo, sp = fits[i]
            u = (np.asarray(c["uv"])[np.searchsorted(c["vertices"], v)] - lo) / sp
            return np.kron(B(u[:1], a)[0], B(u[1:], b)[0])

        for v, cs in own.items():
            cs = sorted(cs)
            for i, j in zip(cs, cs[1:]):
                p, q = base(i, v, 0, 0), base(j, v, 0, 0)
                for d in range(3):
                    for t, g, sg in ((i, p, 1.0), (j, q, -1.0)):
                        k = np.nonzero(g)[0]
                        I += [row] * len(k)
                        J += list(3 * (t * N + k) + d)
                        D += list(sg * g[k])
                    row += 1
            if smooth[v]:
                for t in cs:
                    for a, b in ((1, 0), (0, 1)):
                        g = base(t, v, a, b)
                        sz = max(np.linalg.norm(g @ fits[t][0]), 1e-9)
                        k = np.nonzero(g)[0]
                        for d in range(3):
                            I += [row] * len(k)
                            J += list(3 * (t * N + k) + d)
                            D += list(g[k] * vn[v, d] / sz * float(np.sqrt(np.median(np.linalg.norm(fn, axis=1)))))
                        row += 1
        G = coo_matrix((D, (I, J)), (row, 3 * N * count)).tocsr()
        w = number(seam_weight, "seam weight", 1, 1e9)
        x = splu((A + w * G.T @ G + 1e-12 * eye(3 * N * count)).tocsc()).solve(rhs).reshape(count, N, 3)
        fits = [(c, lo, sp) for c, (_, lo, sp) in zip(x, fits)]
        for q, (c, _, _), (M, X) in zip(out, fits, keep):
            e = np.linalg.norm(M @ c - X, axis=1)
            q.update(
                control_points=c.reshape(n, n, 3),
                max_error_mm=float(e.max()),
                rms_error_mm=float(np.sqrt((e**2).mean())),
            )
    gap = ang = 0.0
    sharp = 0
    for s in segmentation["seam_edges"]:
        for v in s["edge"]:
            (p, a), (q, b) = at(s["charts"][0], v), at(s["charts"][1], v)
            gap = max(gap, float(np.linalg.norm(p - q)))
            sharp += not smooth[v]
            ang = max(ang, 0.0 if not smooth[v] else math.degrees(math.acos(max(-1, min(1, float(a @ b))))))
    return {
        "surfaces": out,
        "max_seam_gap_mm": gap,
        "max_seam_normal_angle_deg": ang,
        "sharp_seam_points": int(sharp),
        "tangent_seams": bool(ang < 1),
        "max_error_mm": max(q["max_error_mm"] for q in out),
        "scope": "seams are joined in position and tangent plane at the mesh vertices; curvature across seams is not matched",
    }
