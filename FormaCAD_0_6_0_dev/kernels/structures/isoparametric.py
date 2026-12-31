"""Isoparametric small-strain continuum and scalar diffusion kernels.
SI, explicit node order and positive Jacobian; no commercial design approval."""

import typing as _sl_typing

import copy
import itertools
import numpy as np
from kernels.structures.schema import obj, require, num, vector, items, indexed, integer, index_hash
from kernels.structures.sparse_core import Assembler, SparseSystem
from kernels.structures.continuum import elasticity, stress_tensor
from kernels.structures.engine import plain

Q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
H = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def shape(kind: "_sl_typing.Any", xi: "_sl_typing.Any") -> "_sl_typing.Any":
    if kind == "Q4":
        return np.prod(1 + Q * xi, axis=1) / 4
    if kind == "H8":
        return np.prod(1 + H * xi, axis=1) / 8
    if kind == "Q8":
        r, s = xi
        return np.r_[
            np.prod(1 + Q * xi, axis=1) * (Q @ xi - 1) / 4,
            (1 - r * r) * (1 - s) / 2,
            (1 + r) * (1 - s * s) / 2,
            (1 - r * r) * (1 + s) / 2,
            (1 - r) * (1 - s * s) / 2,
        ]
    if kind in ("T3", "T4", "T10"):
        L = np.r_[1 - np.sum(xi), xi]
        return L if kind != "T10" else np.r_[L * (2 * L - 1), [4 * L[i] * L[j] for i, j in TET_EDGES]]
    raise ValueError("Unsupported element type")


def derivatives(kind: "_sl_typing.Any", xi: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    xi = np.asarray(xi, float)
    N = shape(kind, xi)
    G = []
    for j in range(len(xi)):
        z = xi.astype(complex)
        z[j] += 1e-25j
        G.append(shape(kind, z).imag / 1e-25)
    return N, np.array(G).T


def quadrature(kind: "_sl_typing.Any") -> "_sl_typing.Iterator[_sl_typing.Any]":
    if kind in ("Q4", "Q8", "H8"):
        d = 3 if kind == "H8" else 2
        n = 3 if kind == "Q8" else 2
        x, w = np.polynomial.legendre.leggauss(n)
        for idx in itertools.product(range(n), repeat=d):
            yield np.array([x[i] for i in idx]), float(np.prod([w[i] for i in idx]))
    elif kind == "T3":
        for q in ([1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]):
            yield np.array(q), 1 / 6
    elif kind in ("T4", "T10"):
        n = 2 if kind == "T4" else 5
        x, w = np.polynomial.legendre.leggauss(n)
        x = (x + 1) / 2
        w = w / 2
        for i, j, k in itertools.product(range(n), repeat=3):
            a, b, c = x[i], x[j], x[k]
            yield np.array([a, (1 - a) * b, (1 - a) * (1 - b) * c]), float(w[i] * w[j] * w[k] * (1 - a) ** 2 * (1 - b))


def dimensions(kind: "_sl_typing.Any") -> "_sl_typing.Any":
    return {"Q4": (2, 4), "Q8": (2, 8), "T3": (2, 3), "H8": (3, 8), "T4": (3, 4), "T10": (3, 10)}[kind]


def point_data(kind: "_sl_typing.Any", X: "_sl_typing.Any", xi: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    N, G = derivatives(kind, xi)
    J = X.T @ G
    det = np.linalg.det(J)
    L = max(np.linalg.norm(X - X[0], axis=1))
    require(det > 1e-12 * L ** len(xi) and L > 1e-9, "Nonpositive or tiny isoparametric Jacobian")
    return N, G @ np.linalg.inv(J), det, N @ X


def Bmatrix(
    G: "_sl_typing.Any", N: "_sl_typing.Any", pos: "_sl_typing.Any", mode: "_sl_typing.Any"
) -> "_sl_typing.Any":
    n, d = G.shape
    if mode == "axisymmetric":
        require(pos[0] > 1e-9, "Axisymmetric integration radius must be positive")
        B = np.zeros((4, 2 * n))
        for i, (r, z) in enumerate(G):
            B[:, 2 * i : 2 * i + 2] = [[r, 0], [0, z], [N[i] / pos[0], 0], [z, r]]
    elif d == 2:
        B = np.zeros((3, 2 * n))
        for i, (x, y) in enumerate(G):
            B[:, 2 * i : 2 * i + 2] = [[x, 0], [0, y], [y, x]]
    else:
        B = np.zeros((6, 3 * n))
        for i, (x, y, z) in enumerate(G):
            B[:, 3 * i : 3 * i + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return B


def axis_D(E: "_sl_typing.Any", nu: "_sl_typing.Any") -> "_sl_typing.Any":
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((4, 4))
    D[:3, :3] = lam
    D[:3, :3] += 2 * mu * np.eye(3)
    D[3, 3] = mu
    return D


def element_faces(kind: "_sl_typing.Any") -> "list[_sl_typing.Any]":
    if kind == "Q4":
        return [(0, 1), (1, 2), (2, 3), (3, 0)]
    if kind == "T3":
        return [(0, 1), (1, 2), (2, 0)]
    if kind == "H8":
        return [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    if kind == "T4":
        return [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    return []


def boundary_quad(X: "_sl_typing.Any") -> "_sl_typing.Iterator[_sl_typing.Any]":
    """Boundary weights, shape and consistent outward normal. Faces oriented by element."""
    d = X.shape[1]
    n = len(X)
    if d == 2:
        a = X[1] - X[0]
        length = np.linalg.norm(a)
        require(length > 0, "Empty boundary edge")
        normal = np.array([a[1], -a[0]]) / length
        for t, w in zip(*np.polynomial.legendre.leggauss(3), strict=False):
            N = np.array([(1 - t) / 2, (1 + t) / 2])
            yield N, N @ X, length * w / 2, normal
    elif n == 3:
        a = np.cross(X[1] - X[0], X[2] - X[0])
        area = np.linalg.norm(a) / 2
        require(area > 0, "Empty triangle")
        normal = a / (2 * area)
        for t in ([2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]):
            N = np.array(t)
            yield N, N @ X, area / 3, normal
    else:
        require(n == 4, "Unsupported boundary")
        for xi, w in quadrature("Q4"):
            N, G = derivatives("Q4", xi)
            J = X.T @ G
            a = np.cross(J[:, 0], J[:, 1])
            s = np.linalg.norm(a)
            require(s > 0, "Bad face Jacobian")
            yield N, N @ X, s * w, a / s


def solve_iso(project: "_sl_typing.Any") -> "_sl_typing.Any":
    p = copy.deepcopy(project)
    obj(
        p,
        (
            "mode",
            "nodes",
            "elements",
            "materials",
            "loads",
            "body_acceleration",
            "pressures",
            "prescribed",
            "temperatures",
            "reference_temperature",
        ),
        ("mode", "nodes", "elements", "materials"),
        "isoparametric model",
    )
    mode = p["mode"]
    require(mode in ("plane_stress", "plane_strain", "solid", "axisymmetric"), "Unsupported mode")
    d = 3 if mode == "solid" else 2
    ns = items(p["nodes"], "nodes", 5000, d + 1)
    nd = indexed(ns, "node")
    ix = {k: i for i, k in enumerate(nd)}
    coords = []
    fixed = []
    for i, n in enumerate(ns):
        obj(n, ("id", "xyz", "fix"), ("id", "xyz"), "node")
        x = vector(n["xyz"], d, "coords", -1e5, 1e5)
        coords.append(x)
        f = n.get("fix", [False] * d)
        require(isinstance(f, list) and len(f) == d and all(type(x) is bool for x in f), "Invalid fixity")
        if mode == "axisymmetric":
            require(x[0] >= 0 and (x[0] > 1e-12 or f[0]), "Axis node needs radial restraint")
        fixed.extend(d * i + j for j, b in enumerate(f) if b)
    X = np.array(coords)
    mats = indexed(items(p["materials"], "mat", 100, 1), "material")
    es = indexed(items(p["elements"], "elements", 20000, 1), "element")
    for m in mats.values():
        obj(m, ("id", "E", "nu", "rho", "alpha"), ("id", "E", "nu"), "material")
        m["E"] = num(m["E"], "E", 1e4, 1e13)
        m["nu"] = num(m["nu"], "nu", -0.95, 0.499)
        m["rho"] = num(m.get("rho", 0), "rho", 0, 1e5)
        m["alpha"] = num(m.get("alpha", 0), "alpha", -1e-2, 1e-2)
    temp = np.zeros(len(X))
    ref = num(p.get("reference_temperature", 0), "reference temp", -1e5, 1e5)
    T = p.get("temperatures", {})
    require(isinstance(T, dict) and set(T) <= set(nd), "Unknown temperature node")
    temp[:] = ref
    for k, v in T.items():
        temp[ix[k]] = num(v, "temperature", -1e5, 1e5)
    A = Assembler(d * len(X))
    F = np.zeros(d * len(X))
    g = np.array(vector(p.get("body_acceleration", [0] * d), d, "acceleration", -1e3, 1e3))
    record = {}
    faces = {}
    used = set()
    seen = set()
    for eid, e in es.items():
        obj(
            e,
            ("id", "type", "nodes", "material", "thickness"),
            ("id", "type", "nodes", "material"),
            "element",
        )
        kind = e["type"]
        require(kind in ("Q4", "Q8", "H8", "T3", "T4", "T10"), "Bad element type")
        ed, n = dimensions(kind)
        require(ed == d, "Dimension mismatch")
        ids = e["nodes"]
        require(
            isinstance(ids, list) and len(ids) == n and len(set(ids)) == n and set(ids) <= set(nd),
            "Invalid connectivity",
        )
        key = tuple(sorted(ids))
        require(key not in seen, "Duplicate element")
        seen.add(key)
        used.update(ids)
        require(e["material"] in mats, "Unknown material")
        m = mats[e["material"]]
        a = [ix[k] for k in ids]
        P = X[a]
        t = num(e.get("thickness", 1), "thickness", 1e-8, 1e4) if d == 2 and mode != "axisymmetric" else 1.0
        require(mode not in ("axisymmetric", "solid") or "thickness" not in e, "Thickness invalid in this mode")
        D = axis_D(m["E"], m["nu"]) if mode == "axisymmetric" else elasticity(m["E"], m["nu"], mode)
        K = np.zeros((d * n, d * n))
        f = np.zeros(d * n)
        qpts = []
        vol = 0.0
        for xi, w in quadrature(kind):
            N, G, j, pos = point_data(kind, P, xi)
            B = Bmatrix(G, N, pos, mode)
            dv = j * w * t * (2 * np.pi * pos[0] if mode == "axisymmetric" else 1)
            require(dv > 0, "Invalid integration volume")
            dt = N @ temp[a] - ref
            eth = (
                m["alpha"]
                * dt
                * np.array(
                    [1, 1, 0]
                    if mode == "plane_stress"
                    else (
                        [1 + m["nu"], 1 + m["nu"], 0]
                        if mode == "plane_strain"
                        else [1, 1, 1, 0]
                        if mode == "axisymmetric"
                        else [1, 1, 1, 0, 0, 0]
                    )
                )
            )
            K += B.T @ D @ B * dv
            f += B.T @ D @ eth * dv + np.outer(N, m["rho"] * g).ravel() * dv
            vol += dv
            qpts.append((B, eth, D, pos, dv, dt, m))
        dof = np.array([d * i + j for i in a for j in range(d)])
        A.add(dof, K)
        F[dof] += f
        record[eid] = (ids, dof, qpts, vol)
        for face in element_faces(kind):
            ordered = tuple(ids[i] for i in face)
            faces.setdefault(tuple(sorted(ordered)), []).append((ordered, t))
    require(used == set(nd) and all(len(v) <= 2 for v in faces.values()), "Isolated node or non-manifold face")
    for r in items(p.get("loads", []), "loads", 20000):
        obj(r, ("node", "f"), ("node", "f"), "force")
        require(r["node"] in ix, "Unknown force node")
        i = ix[r["node"]]
        F[d * i : d * i + d] += vector(r["f"], d, "force", -1e12, 1e12)
    for r in items(p.get("pressures", []), "pressure", 20000):
        obj(r, ("nodes", "pressure_pa", "head"), ("nodes", "pressure_pa"), "face pressure")
        key = tuple(sorted(r["nodes"]))
        require(key in faces and len(faces[key]) == 1, "Pressure needs exterior linear face")
        ids, t = faces[key][0]
        a = [ix[k] for k in ids]
        v = num(r["pressure_pa"], "pressure", 0, 1e12)
        # optional linear hydrostatic increment (rho*g in Pa/m, depth from plane)
        head = r.get("head")
        _normal_load = None
        if head is not None:
            obj(head, ("axis", "surface", "rho_g"), ("axis", "surface", "rho_g"), "head")
            ax = integer(head["axis"], "axis", 0, d - 1)
            surface = num(head["surface"], "surface", -1e5, 1e5)
            rho_g = num(head["rho_g"], "rho_g", 0, 1e8)
            require(all(X[i, ax] <= surface + 1e-10 for i in a), "Clip partially wet faces before integration")
        for N, pos, w, normal in boundary_quad(X[a]):
            pressure = v if head is None else v + rho_g * max(0, surface - pos[ax])
            weight = w * t * (2 * np.pi * pos[0] if mode == "axisymmetric" else 1)
            for i, Ni in zip(a, N, strict=False):
                F[d * i : d * i + d] -= Ni * pressure * normal * weight
    pre = np.zeros_like(F)
    seen = set()
    for r in items(p.get("prescribed", []), "prescribed", 5000):
        obj(r, ("node", "u"), ("node", "u"), "prescribed")
        k = r["node"]
        require(k in ix and k not in seen, "Unknown/repeated prescribed")
        seen.add(k)
        i = ix[k]
        pre[d * i : d * i + d] = vector(r["u"], d, "u", -0.5, 0.5)
    K = A.matrix()
    sy = SparseSystem(K, fixed)
    u, r, diag = sy.solve(F, pre)
    result = []
    for k, (ids, dof, qpts, vol) in record.items():
        q = []
        for B, eth, D, pos, dv, dt, m in qpts:
            strain = B @ u[dof]
            stress = D @ (strain - eth)
            if mode == "axisymmetric":
                rr, zz, tt, rz = stress
                S = np.array([[rr, rz, 0], [rz, zz, 0], [0, 0, tt]])
            else:
                S = stress_tensor(stress, mode, m["nu"])
                if mode == "plane_strain":
                    S[2, 2] -= m["E"] * m["alpha"] * dt
            ps = np.linalg.eigvalsh(S)
            vm = np.sqrt(0.5 * ((ps[0] - ps[1]) ** 2 + (ps[1] - ps[2]) ** 2 + (ps[2] - ps[0]) ** 2))
            q.append(
                {
                    "xyz_m": pos,
                    "strain": strain,
                    "stress_pa": stress,
                    "stress_tensor_pa": S,
                    "principal_stress_pa": ps[::-1],
                    "von_mises_pa": vm,
                }
            )
        result.append({"id": k, "nodes": ids, "volume_m3": vol, "gauss": q})
    return plain(
        {
            "mode": mode,
            "model_sha256": index_hash(p),
            "nodes": [
                {
                    "id": n["id"],
                    "xyz_m": X[i],
                    "u_m": u[d * i : d * i + d],
                    "reaction_N": r[d * i : d * i + d],
                }
                for i, n in enumerate(ns)
            ],
            "elements": result,
            "solver": diag,
            "total_applied_N": F.reshape(-1, d).sum(0),
            "scope": "Isoparametric small-strain continuum; explicit positive Jacobians; thermal expansion linear; not shell or code design",
        }
    )


def box_iso(
    mode: "str" = "plane_stress", kind: "str" = "Q4", distort: "int | float" = 0.0
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    d, n = dimensions(kind)
    require((mode == "solid") == (d == 3), "Mode mismatch")
    if kind in ("Q4", "Q8"):
        X = (Q + 1) / 2
        X[2, 0] += distort
        if kind == "Q8":
            X = np.vstack((X, [(X[i] + X[(i + 1) % 4]) / 2 for i in range(4)]))
    elif kind == "H8":
        X = (H + 1) / 2
        X[6, 0] += distort
    elif kind in ("T4", "T10"):
        X = np.vstack((np.zeros(3), np.eye(3)))
        if kind == "T10":
            X = np.vstack((X, [(X[i] + X[j]) / 2 for i, j in TET_EDGES]))
            X[4, 1] += distort
    else:
        X = np.array([[0, 0], [1, 0], [0, 1]])
    if mode == "axisymmetric":
        X[:, 0] += 1
    return {
        "mode": mode,
        "nodes": [{"id": f"N{i}", "xyz": x.tolist(), "fix": [True] * d} for i, x in enumerate(X)],
        "elements": [{"id": "E1", "type": kind, "nodes": [f"N{i}" for i in range(n)], "material": "M"}],
        "materials": [{"id": "M", "E": 2e11, "nu": 0.25, "alpha": 1e-5}],
        "prescribed": [{"node": f"N{i}", "u": (1e-4 * x).tolist()} for i, x in enumerate(X)],
    }


def diffusion(project: "_sl_typing.Any") -> "_sl_typing.Any":
    """Scalar isotropic heat/mass diffusion on supported FE geometries. Backward Euler."""
    p = copy.deepcopy(project)
    obj(
        p,
        (
            "nodes",
            "elements",
            "conductivity",
            "capacity",
            "dirichlet",
            "source",
            "flux",
            "initial",
            "dt",
            "steps",
        ),
        ("nodes", "elements", "conductivity", "dirichlet"),
        "diffusion",
    )
    ns = items(p["nodes"], "nodes", 5000, 2)
    nd = indexed(ns, "node")
    ix = {k: i for i, k in enumerate(nd)}
    d = len(ns[0]["xyz"])
    require(d in (2, 3), "2D or 3D")
    X = np.array([vector(n["xyz"], d, "xyz", -1e5, 1e5) for n in ns])
    k = num(p["conductivity"], "conductivity", 1e-15, 1e12)
    cap = num(p.get("capacity", 1), "volumetric capacity", 1e-15, 1e15)
    source = num(p.get("source", 0), "volumetric source", -1e12, 1e12)
    A = Assembler(len(ns))
    M = Assembler(len(ns))
    F = np.zeros(len(ns))
    faces = {}
    rec = {}
    used = set()
    for e in items(p["elements"], "elements", 20000, 1):
        obj(e, ("id", "type", "nodes", "thickness"), ("id", "type", "nodes"), "diffusion element")
        require(e["type"] in ("T3", "Q4", "Q8", "T4", "H8", "T10"), "Bad diffusion element")
        ed, n = dimensions(e["type"])
        require(
            ed == d and len(e["nodes"]) == n and len(set(e["nodes"])) == n and set(e["nodes"]) <= set(ix),
            "Bad element connectivity",
        )
        a = [ix[x] for x in e["nodes"]]
        used.update(a)
        t = num(e.get("thickness", 1), "thickness", 1e-9, 1e4) if d == 2 else 1.0
        ke = np.zeros((n, n))
        me = ke.copy()
        fe = np.zeros(n)
        pts = []
        for xi, w in quadrature(e["type"]):
            N, G, J, pos = point_data(e["type"], X[a], xi)
            dv = J * w * t
            ke += k * G @ G.T * dv
            me += cap * np.outer(N, N) * dv
            fe += source * N * dv
            pts.append((G, pos))
        A.add(a, ke)
        M.add(a, me)
        F[a] += fe
        rec[e["id"]] = (a, pts)
        for f in element_faces(e["type"]):
            ids = tuple(a[i] for i in f)
            faces.setdefault(tuple(sorted(ids)), []).append((ids, t))
    require(used == set(range(len(ns))), "Isolated diffusion node")
    for r in p.get("flux", []):
        ids = tuple(sorted(ix[i] for i in r["nodes"]))
        require(ids in faces and len(faces[ids]) == 1, "Flux requires exterior linear face")
        a, t = faces[ids][0]
        v = num(r["inward_flux"], "inward flux", -1e12, 1e12)
        for N, _, w, _ in boundary_quad(X[list(a)]):
            for i, z in zip(a, N, strict=False):
                F[i] += v * z * w * t
    dbc = p["dirichlet"]
    require(isinstance(dbc, dict) and set(dbc) <= set(ix), "Invalid prescribed scalar boundary")
    K = A.matrix()
    C = M.matrix()
    fix = np.array([ix[k] for k in dbc], int)
    pre = np.zeros(len(ns))
    for key, v in dbc.items():
        pre[ix[key]] = num(v, "boundary value", -1e8, 1e8)
    steps = integer(p.get("steps", 0), "steps", 0, 1000)
    history = []
    balance = []
    if not steps:
        sy = SparseSystem(K, fix)
        u, r, diag = sy.solve(F, pre)
        history = [u.tolist()]
    else:
        dt = num(p.get("dt"), "time step", 1e-9, 1e9)
        start = p.get("initial", 0)
        u = (
            np.array(vector(start, len(ns), "initial", -1e8, 1e8))
            if isinstance(start, list)
            else np.full(len(ns), num(start, "initial", -1e8, 1e8))
        )
        u[fix] = pre[fix]
        sy = SparseSystem(K + C / dt, fix)
        history = [u.tolist()]
        for _j in range(steps):
            un, r, diag = sy.solve(F + C @ u / dt, pre)
            balance.append(float(np.sum(C @ (un - u)) / dt - np.sum(F) - np.sum(r[fix])))
            u = un
            history.append(u.tolist())
    q = []
    for eid, (a, pts) in rec.items():
        q.append({"id": eid, "flux": [{"xyz": pos, "vector": -k * G.T @ u[a]} for G, pos in pts]})
    return plain(
        {
            "nodes": [{"id": n["id"], "value": u[i], "boundary_residual": r[i]} for i, n in enumerate(ns)],
            "history": history,
            "flux": q,
            "balance": balance,
            "solver": diag,
            "scope": "Linear scalar diffusion; backward Euler transient; supplied transport coefficients; no chemistry calibration",
        }
    )
