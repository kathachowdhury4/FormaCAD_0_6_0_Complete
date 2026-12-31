"""Independent extended static frame workflow; original baseline solver retained.
Prismatic EB elements, exact consistent load integration, releases, linear
springs and imposed support translations/rotations. SI, small displacement."""

import typing as _sl_typing

from dataclasses import dataclass
import copy
import numpy as np
from scipy import linalg
from kernels.structures.schema import validate, obj, require, num, vector, items, ident, index_hash
from kernels.structures.engine import local_stiffness, plain
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import Assembler, SparseSystem

MAX_ADV_NODES = 2000
MAX_ADV_MEMBERS = 4000
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(3)


def extended_model(model: "_sl_typing.Any") -> "_sl_typing.Any":
    raw = copy.deepcopy(model)
    obj(
        raw,
        ("name", "units", "nodes", "materials", "sections", "members", "cases", "combinations"),
        ("name", "units", "nodes", "materials", "sections", "members", "cases"),
        "advanced frame project",
    )
    springs = {}
    releases = {}
    extras = {}
    for n in items(raw["nodes"], "nodes", MAX_ADV_NODES, 2):
        require(isinstance(n, dict), "node object required")
        identifier = ident(n.get("id"), "node")
        springs[identifier] = vector(n.pop("spring", [0] * 6), 6, "ground stiffness N/m or Nm/rad", 0, 1e15)
    for e in items(raw["members"], "members", MAX_ADV_MEMBERS, 1):
        require(isinstance(e, dict), "member object required")
        identifier = ident(e.get("id"), "member")
        release = e.pop("release", [])
        require(
            isinstance(release, list)
            and all(type(d) is int and 0 <= d < 12 for d in release)
            and len(set(release)) == len(release),
            "release indexes must be distinct local end coordinates (0-11)",
        )
        require(not release or e.get("kind", "frame") == "frame", "Releases supported for frame members only")
        releases[identifier] = sorted(release)
    for c in items(raw["cases"], "cases", 20, 1):
        require(isinstance(c, dict), "case object required")
        cid = ident(c.get("id"), "case")
        extras[cid] = {
            k: items(c.pop(k, []), k, MAX_ADV_MEMBERS * 2 if k != "settlement" else MAX_ADV_NODES)
            for k in ("line", "point", "settlement")
        }
    m = validate(raw, max_nodes=MAX_ADV_NODES, max_members=MAX_ADV_MEMBERS)
    nd = {n["id"]: n for n in m["nodes"]}
    mb = {e["id"]: e for e in m["members"]}
    for n in m["nodes"]:
        v = springs[n["id"]]
        require(
            not any(x > 0 and y for x, y in zip(v, n["fix"], strict=False)),
            "Do not assign a spring and rigid restraint to the same coordinate",
        )
        n["spring"] = v
    for e in m["members"]:
        e["release"] = releases[e["id"]]
    for c in m["cases"]:
        ex = extras[c["id"]]
        seen = set()
        for r in ex["settlement"]:
            obj(r, ("node", "u"), ("node", "u"), "settlement")
            ident(r["node"], "settlement node")
            require(r["node"] in nd and r["node"] not in seen, "Unknown or repeated settlement node")
            seen.add(r["node"])
            r["u"] = vector(r["u"], 6, "prescribed motion", -0.5, 0.5)
            require(
                all(not x or f for x, f in zip(r["u"], nd[r["node"]]["fix"], strict=False)),
                "Settlement requires restrained coordinate",
            )
        for key in ("line", "point"):
            for r in ex[key]:
                allowed = (
                    ("member", "system", "a", "b", "qa", "qb") if key == "line" else ("member", "system", "t", "f")
                )
                obj(r, allowed, set(allowed) - {"system"}, key)
                ident(r["member"], "loaded member")
                require(
                    r["member"] in mb and mb[r["member"]]["kind"] == "frame",
                    "Advanced member loads require frame",
                )
                r["system"] = r.get("system", "global")
                require(r["system"] in ("global", "local"), "Invalid load coordinate system")
                if key == "line":
                    r["a"] = num(r["a"], "start fraction", 0, 1)
                    r["b"] = num(r["b"], "end fraction", 0, 1)
                    require(r["b"] - r["a"] > 1e-8, "Line load interval must have positive length")
                    r["qa"] = vector(r["qa"], 3, "line start N/m", -1e12, 1e12)
                    r["qb"] = vector(r["qb"], 3, "line end N/m", -1e12, 1e12)
                else:
                    r["t"] = num(r["t"], "point fraction", 0, 1)
                    r["f"] = vector(r["f"], 6, "point N and Nm", -1e12, 1e12)
        c.update(ex)
    return m


def has_extensions(m: "_sl_typing.Any") -> "_sl_typing.Any":
    return (
        any(any(n.get("spring", [])) for n in m["nodes"])
        or any(e.get("release") for e in m["members"])
        or any(c.get(k) for c in m["cases"] for k in ("line", "point", "settlement"))
    )


def editor_model(model: "_sl_typing.Any") -> "_sl_typing.Any":
    """Return a validated extended model, or a legacy-compatible base model."""
    m = extended_model(model)
    if not has_extensions(m):
        for n in m["nodes"]:
            n.pop("spring")
        for e in m["members"]:
            e.pop("release")
        for c in m["cases"]:
            for k in ("line", "point", "settlement"):
                c.pop(k)
    return m


def shapes(t: "_sl_typing.Any", L: "_sl_typing.Any") -> "_sl_typing.Any":
    """Rows: local translations and physical rotations; DOF order ux uy uz rx ry rz."""
    N = np.zeros((6, 12))
    h = np.array([1 - 3 * t * t + 2 * t**3, L * (t - 2 * t * t + t**3), 3 * t * t - 2 * t**3, L * (-t * t + t**3)])
    dh = np.array([(-6 * t + 6 * t * t) / L, 1 - 4 * t + 3 * t * t, (6 * t - 6 * t * t) / L, -2 * t + 3 * t * t])
    N[0, [0, 6]] = [1 - t, t]
    N[3, [3, 9]] = [1 - t, t]
    N[1, [1, 5, 7, 11]] = h
    N[5, [1, 5, 7, 11]] = dh
    N[2, [2, 4, 8, 10]] = h * [1, -1, 1, -1]
    N[4, [2, 4, 8, 10]] = -dh * [1, -1, 1, -1]
    return N


def line_equivalent(
    a: "_sl_typing.Any", b: "_sl_typing.Any", qa: "_sl_typing.Any", qb: "_sl_typing.Any", L: "_sl_typing.Any"
) -> "_sl_typing.Any":
    f = np.zeros(12)
    for x, w in zip(GAUSS_X, GAUSS_W, strict=False):
        s = (x + 1) / 2
        t = a + s * (b - a)
        q = (1 - s) * qa + s * qb
        f += w * (b - a) * L / 2 * (shapes(t, L)[:3].T @ q)
    return f


@dataclass
class AElement:
    data: dict
    dof: np.ndarray
    T: np.ndarray
    L: float
    k: np.ndarray
    condensed: np.ndarray
    active: np.ndarray
    release: np.ndarray
    recovery: np.ndarray
    invrr: np.ndarray
    mat: dict
    sec: dict

    def reduce(self, f: "_sl_typing.Any") -> "_sl_typing.Any":
        g = f.copy()
        if len(self.release):
            g[self.active] -= self.k[np.ix_(self.active, self.release)] @ self.invrr @ f[self.release]
            g[self.release] = 0
        return g

    def recover(self, U: "_sl_typing.Any", f: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        u = self.T @ U[self.dof]
        if len(self.release):
            u[self.release] = self.invrr @ f[self.release] + self.recovery @ u[self.active]
        return u, self.k @ u - f


def make_element(
    b: "_sl_typing.Any",
    nd: "_sl_typing.Any",
    xyz: "_sl_typing.Any",
    mats: "_sl_typing.Any",
    secs: "_sl_typing.Any",
    kernel: "_sl_typing.Any",
) -> "_sl_typing.Any":
    i, j = nd[b["i"]], nd[b["j"]]
    m = mats[b["material"]]
    s = secs[b["section"]]
    idx = kernel.member(i, j, m["E"], m["G"], s["A"], s["Iy"], s["Iz"], s["J"], rho=m["rho"], vecxz=b.get("ref"))
    T, L = kernel._T(kernel.elems[idx])
    k = local_stiffness({**m, **s, "rel": False}, L, b["kind"], "euler", s)
    r = np.array(b["release"], int)
    a = np.setdiff1d(np.arange(12), r)
    kc = k.copy()
    H = np.zeros((len(r), len(a)))
    inv = np.zeros((0, 0))
    if len(r):
        rr = k[np.ix_(r, r)]
        require(np.all(np.diag(rr) > 0), "Zero stiffness release coordinate")
        scale = 1 / np.sqrt(np.diag(rr))
        ev = linalg.eigvalsh(scale[:, None] * rr * scale[None, :])
        require(ev[0] > 1e-10 * ev[-1], "Dependent or ill-conditioned member release set")
        try:
            inv = linalg.solve(rr, np.eye(len(r)), assume_a="pos")
        except linalg.LinAlgError as ex:
            raise ValueError("Dependent or unsupported member release set") from ex
        H = -inv @ k[np.ix_(r, a)]
        kc = np.zeros_like(k)
        kc[np.ix_(a, a)] = k[np.ix_(a, a)] + k[np.ix_(a, r)] @ H
        kc = (kc + kc.T) / 2
    return AElement(
        b,
        np.r_[np.arange(6 * i, 6 * i + 6), np.arange(6 * j, 6 * j + 6)],
        T,
        float(L),
        k,
        kc,
        a,
        r,
        H,
        inv,
        m,
        s,
    )


from kernels.structures.observability import observed


@observed("solve_advanced")
def solve_advanced(model: "_sl_typing.Any") -> "_sl_typing.Any":
    """Assemble and solve the validated sparse extended frame system; check equilibrium before returning results."""
    m = extended_model(model)
    n = len(m["nodes"])
    nd = {a["id"]: i for i, a in enumerate(m["nodes"])}
    xyz = np.array([a["xyz"] for a in m["nodes"]])
    mats = {a["id"]: a for a in m["materials"]}
    secs = {a["id"]: a for a in m["sections"]}
    kernel = Frame3D()
    for p in xyz:
        kernel.node(*p)
    elements = [make_element(b, nd, xyz, mats, secs, kernel) for b in m["members"]]
    ei = {e.data["id"]: i for i, e in enumerate(elements)}
    asm = Assembler(6 * n)
    for e in elements:
        asm.add(e.dof, e.T.T @ e.condensed @ e.T)
    K0 = asm.matrix()
    spring = np.array([a["spring"] for a in m["nodes"]]).ravel()
    from scipy.sparse import diags

    K = K0 + diags(spring)
    fixed = [6 * i + d for i, a in enumerate(m["nodes"]) for d, f in enumerate(a["fix"]) if f]
    sys = SparseSystem(K, fixed, allow_inactive=[6 * i + d for i in range(n) for d in (3, 4, 5)])

    def load(c: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        F = np.zeros(6 * n)
        u = np.zeros(6 * n)
        fe = [np.zeros(12) for _ in elements]
        g = np.array(c["gravity"])
        for r in c["nodal"]:
            F[6 * nd[r["node"]] : 6 * nd[r["node"]] + 6] += r["f"]
        for r in c["settlement"]:
            u[6 * nd[r["node"]] : 6 * nd[r["node"]] + 6] = r["u"]
        for i, e in enumerate(elements):
            q = e.mat["rho"] * e.sec["A"] * g
            if e.data["kind"] == "frame":
                fe[i] += line_equivalent(0, 1, e.T[:3, :3] @ q, e.T[:3, :3] @ q, e.L)
            else:
                F[e.dof[:3]] += q * e.L / 2
                F[e.dof[6:9]] += q * e.L / 2
        for i, a in enumerate(m["nodes"]):
            F[6 * i : 6 * i + 3] += g * a["mass_kg"]
        for r in c["uniform"]:
            i = ei[r["member"]]
            e = elements[i]
            q = np.array(r["q"])
            if r["system"] == "global":
                q = e.T[:3, :3] @ q
            fe[i] += line_equivalent(0, 1, q, q, e.L)
        for r in c["line"]:
            i = ei[r["member"]]
            e = elements[i]
            qa = np.array(r["qa"])
            qb = np.array(r["qb"])
            if r["system"] == "global":
                qa = e.T[:3, :3] @ qa
                qb = e.T[:3, :3] @ qb
            fe[i] += line_equivalent(r["a"], r["b"], qa, qb, e.L)
        for r in c["point"]:
            i = ei[r["member"]]
            e = elements[i]
            f = np.array(r["f"])
            if r["system"] == "global":
                f = np.r_[e.T[:3, :3] @ f[:3], e.T[:3, :3] @ f[3:]]
            fe[i] += shapes(r["t"], e.L).T @ f
        for r in c["thermal"]:
            i = ei[r["member"]]
            e = elements[i]
            q = e.mat["E"] * e.sec["A"] * e.mat["alpha"] * r["delta_k"]
            fe[i][[0, 6]] += np.array([-q, q])
        for e, f in zip(elements, fe, strict=False):
            F[e.dof] += e.T.T @ e.reduce(f)
        return F, u, fe

    loads = {c["id"]: load(c) for c in m["cases"]}
    for co in m["combinations"]:
        f = np.zeros(6 * n)
        pre = f.copy()
        ef = [np.zeros(12) for _ in elements]
        for k, a in co["factors"].items():
            F, U, E = loads[k]
            f += a * F
            pre += a * U
            for i, x in enumerate(E):
                ef[i] += a * x
        loads[co["id"]] = (f, pre, ef)
    result = {}
    for case, (F, pre, fe) in loads.items():
        u, r, diag = sys.solve(F, pre)
        rigid = np.zeros(6 * n)
        rigid[sys.fixed] = r[sys.fixed]
        elastic = -spring * u
        total = rigid + elastic
        combined = (total + F).reshape(-1, 6)
        force = combined[:, :3].sum(0)
        moment = (combined[:, 3:] + np.cross(xyz, combined[:, :3])).sum(0)
        scale = max(1.0, np.linalg.norm(F), np.linalg.norm(total))
        ms = max(1.0, np.linalg.norm(F), np.linalg.norm(total)) * (1 + np.max(np.linalg.norm(xyz, axis=1)))
        require(
            np.linalg.norm(force) / scale < 1e-7 and np.linalg.norm(moment) / ms < 1e-7,
            "Extended-frame global equilibrium failed",
        )
        members = []
        for e, f in zip(elements, fe, strict=False):
            v, end = e.recover(u, f)
            require(
                not len(e.release)
                or np.linalg.norm(end[e.release]) < 1e-7 * max(1.0, np.linalg.norm(end), np.linalg.norm(f)),
                "Released end resultant not zero",
            )
            members.append(
                {
                    "id": e.data["id"],
                    "local_end_actions": end,
                    "local_end_displacement": v,
                    "release": e.release,
                    "length_m": e.L,
                }
            )
        result[case] = {
            "nodal": [
                {
                    "id": a["id"],
                    "displacement": u[6 * i : 6 * i + 6],
                    "rigid_reaction": rigid[6 * i : 6 * i + 6],
                    "spring_reaction": elastic[6 * i : 6 * i + 6],
                    "total_reaction": total[6 * i : 6 * i + 6],
                }
                for i, a in enumerate(m["nodes"])
            ],
            "members": members,
            "solver": diag,
            "force_balance_N": force,
            "moment_balance_Nm": moment,
            "relative_force_error": np.linalg.norm(force) / scale,
            "relative_moment_error": np.linalg.norm(moment) / ms,
            "max_nodal_translation_m": max(np.linalg.norm(u.reshape(-1, 6)[:, :3], axis=1)),
            "elastic_support_energy_J": 0.5 * np.dot(spring, u * u),
        }
    return plain(
        {
            "model_sha256": index_hash(m),
            "nodes": n,
            "members": len(elements),
            "scope": "Extended sparse linear EB frame/truss statics; node and member-end results only; no code design, second-order or load-field extrema",
            "results": result,
        }
    )
