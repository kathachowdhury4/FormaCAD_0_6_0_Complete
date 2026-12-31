"""Pushover with plastic hinges and cable analysis for production models."""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import bar_layout, interaction_surface, surface_capacity
from kernels.structures.pro_mesh import _Editor
from kernels.structures.pro_sections import section
from kernels.structures.pro_solver import ProAnalysis, ProModel
from kernels.structures.pro_steel import strength
from kernels.structures.schema import ModelError, integer, items, num, obj, require

PUSH = (
    "gravity",
    "lateral",
    "control_node",
    "direction",
    "target_drift",
    "hardening",
    "capacities",
    "grade",
    "columns_rc",
    "spectrum",
    "max_events",
)


def _hinge(K: np.ndarray, d: int, h: float) -> np.ndarray:
    """Element stiffness with a rotational spring ``h`` in series at coordinate ``d``."""
    c = K[:, d].copy()
    f = 1 / (c[d] + h)
    out = K - np.outer(c, c) * f
    out[:, d] = out[d, :] = c * h * f
    out[d, d] = h * c[d] * f
    return out


def pushover(model: dict, push: dict) -> dict:
    """Event-to-event pushover under constant gravity, with P-Delta and hinge unloading.

    Hinges form in major and minor bending at member ends and in axial force for truss members.
    Steel strengths come from the profile; concrete strengths are supplied per section.
    """
    p = obj(push, PUSH, ("gravity", "lateral", "direction"), "pushover data")
    A = ProAnalysis(model)
    m = A.m
    require(not np.any(m.kind > 1), "Change tension-only members to truss members for pushover")
    up = m.up
    ax = "XYZ".find(p["direction"])
    require(ax >= 0 and ax != up, "Direction must be a horizontal axis")
    for k in p["gravity"]:
        require(k in m.cases, f"Unknown gravity case {k}")
    require(p["lateral"] in m.cases, "Unknown lateral case")
    cg = {m.cids.index(k): num(v, "gravity factor", -10, 10) for k, v in p["gravity"].items()}
    cl = m.cids.index(p["lateral"])
    _Fg, Fl = sum(v * m.F[:, c] for c, v in cg.items()), m.F[:, cl]
    top = m.ix.get(p.get("control_node", ""), int(np.argmax(m.X[:, up])))
    base = float(m.X[m.fix[:, ax], up].min())
    H = float(m.X[top, up] - base)
    require(H > 0, "Control node must be above the base")
    target = num(p.get("target_drift", 0.04), "target drift ratio", 1e-4, 0.5) * H
    hard = num(p.get("hardening", 0.01), "hardening ratio", 1e-5, 0.2)
    # Gravity stage: second-order elastic, members must stay below yield.
    comb = "__G"
    m.combos[comb] = {m.cids[c]: v for c, v in cg.items()}
    g = A.combine(comb, True)[0]
    n = len(m.mids)
    N = -g["S"][:, 5, 0]  # compression positive
    cap = np.full((n, 3), np.inf)  # My, Mz, axial
    given = p.get("capacities", {})
    for e in range(n):
        s, sid = m.secs[m.msec[e]], m.msec[e]
        if sid in given:
            q = obj(given[sid], ("My_Nm", "Mz_Nm", "N_N"), (), "hinge capacity")
            cap[e] = [num(q.get(k, 1e30), k, 1, 1e30) for k in ("My_Nm", "Mz_Nm", "N_N")]
            continue
        if s.get("shape") == "RECT" and sid in p.get("columns_rc", {}):
            q = obj(
                p["columns_rc"][sid],
                ("count", "diameter_mm", "cover_m", "fck_Pa", "fy_Pa"),
                ("count", "diameter_mm", "fck_Pa", "fy_Pa"),
                "column bars",
            )
            B = bar_layout(s["b"], s["h"], q.get("cover_m", 0.04), q["count"], q["diameter_mm"])
            sf = interaction_surface(s["b"], s["h"], B, q["fck_Pa"], q["fy_Pa"], "IS456")
            cap[e, :2] = [max(surface_capacity(sf, float(N[e]), a, b), 1.0) for a, b in ((1.0, 0.0), (0.0, 1.0))]
            continue
        require(
            s.get("shape") not in (None, "RECT", "CIRC"),
            f"Section {sid}: give hinge capacities for concrete or user sections",
        )
        fy, _ = strength(s, {"grade": p["grade"]} if p.get("grade") else {}, m.mats[m.mmat[e]])
        P = s["A"] * fy
        r = max(0.0, abs(N[e]) / P)
        cap[e, :2] = max(min(1.0, 1.18 * (1 - r)), 0.01) * s["Zy"] * fy, max(1 - r * r, 0.01) * s["Zz"] * fy
        if m.kind[e]:
            lam = m.L[e] / math.sqrt(min(s["Iy"], s["Iz"]) / s["A"]) / math.pi * math.sqrt(fy / m.prop[e, 0])
            Pc = P * (0.658 ** (lam * lam) if lam <= 1.5 else 0.877 / lam**2)
            cap[e] = Pc, np.inf, P  # a brace keeps its compression strength in the unused bending slot
    dof = np.array([4, 5, 10, 11])
    fr = m.kind == 0
    f0 = np.zeros((n, 12))
    st = g["S"]
    f0[:, 4], f0[:, 5], f0[:, 10], f0[:, 11] = -st[:, 0, 4], -st[:, 0, 5], st[:, -1, 4], st[:, -1, 5]
    f0[:, 6] = st[:, -1, 0]
    M = f0[:, dof].copy()
    lim = cap[:, [0, 1, 0, 1]]
    if fr.any():
        over = np.abs(M[fr]) / lim[fr]
        if over.max() >= 1:
            e = np.flatnonzero(fr)[int(over.max(1).argmax())]
            raise ModelError(f"Member {m.mids[e]} already yields under gravity")
    act = np.zeros((n, 4), bool)
    brk = np.zeros(n, bool)
    Nb = f0[:, 6].copy()
    Kg = m.geometric(-N)
    Kbase, _ = m.release(m.Kl, np.zeros((1, n, 12)))
    Kr, _ = m.release(m.Kl + Kg, np.zeros((1, n, 12)))
    lam, u = 0.0, np.zeros(6 * m.n)
    rows, events = [[0.0, 0.0]], []
    Vunit = float(Fl.reshape(-1, 6)[:, ax].sum())
    require(abs(Vunit) > 0, "Lateral case has no force in the push direction")
    status = "target reached"
    seen = 0
    for _ in range(integer(p.get("max_events", 600), "events", 1, 5000)):
        K = Kr.copy()
        for e in np.flatnonzero(act.any(1)):
            k = m.Kl[e] + Kg[e]
            for d in np.flatnonzero(m.rel[e]):
                k = _hinge(k, d, 0.0) if k[d, d] > 0 else k
            for j in np.flatnonzero(act[e]):
                I = m.prop[e, 3 if j in (0, 2) else 4]
                k = _hinge(k, int(dof[j]), hard * 6 * m.prop[e, 0] * I / m.L[e])
            K[e] = k
        K[brk] = Kbase[brk] * hard
        G = m.assemble(K)
        try:
            fac = A._factor(G)
        except ModelError:
            status = "mechanism"
            break
        if fac[3]:
            status = "loss of stability"
            break
        du = A._solve(fac, G, Fl[:, None], np.zeros((6 * m.n, 1)))[:, 0]
        rate = du[6 * top + ax]
        if rate * Vunit <= 0:
            status = "loss of stability"
            break
        d = np.einsum("mij,mj->mi", m.T, du[m.mdof])
        df = np.einsum("mij,mj->mi", K, d)
        dM, dN = df[:, dof], df[:, 6]
        back = act & (dM * M < -1e-9 * np.abs(dM).max())
        if back.any() and seen < 3:  # hinges that unload become elastic again
            act &= ~back
            seen += 1
            continue
        seen = 0
        room = np.full((n, 4), np.inf)
        ok = fr[:, None] & ~act & (np.abs(dM) > 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (np.sign(dM) * lim - M) / dM
        room[ok] = np.maximum(r[ok], 0)
        rb = np.full(n, np.inf)
        q = ~fr & ~brk & (np.abs(dN) > 1e-12)
        bound = np.where(dN > 0, cap[:, 2], -cap[:, 0])
        rb[q] = np.maximum((bound[q] - Nb[q]) / dN[q], 0)
        cut = (np.sign(rate) * target - u[6 * top + ax]) / rate
        step = min(room.min() if n else np.inf, rb.min() if n else np.inf, cut)
        lam += step
        u += step * du
        M += step * dM
        Nb += step * dN
        rows.append([float(u[6 * top + ax]), lam * Vunit])
        if step >= cut - 1e-12 * abs(cut):
            break
        new = room <= step * (1 + 1e-9) + 1e-12
        for e, j in zip(*np.nonzero(new), strict=True):
            act[e, j] = True
            events.append(
                {
                    "member": m.mids[e],
                    "end": "i" if j < 2 else "j",
                    "type": "major bending" if j in (0, 2) else "minor bending",
                    "base_shear_N": lam * Vunit,
                    "displacement_m": float(u[6 * top + ax]),
                }
            )
        for e in np.flatnonzero(rb <= step * (1 + 1e-9) + 1e-12):
            brk[e] = True
            events.append(
                {
                    "member": m.mids[e],
                    "end": "-",
                    "type": "axial yield" if dN[e] > 0 else "axial buckling",
                    "base_shear_N": lam * Vunit,
                    "displacement_m": float(u[6 * top + ax]),
                }
            )
    else:
        status = "event limit reached"
    c = np.abs(np.array(rows))
    out = {
        "curve": [{"displacement_m": a, "base_shear_N": b} for a, b in c.tolist()],
        "hinges": events,
        "hinge_count": len(events),
        "status_text": status,
        "max_base_shear_N": c[:, 1].max(),
        "height_m": H,
        "control_node": m.ids[top],
    }
    if len(c) > 2:
        out |= _performance(c, A, m, ax, top, p.get("spectrum"))
    return plain(
        {
            **out,
            "scope": "Elastic members with concentrated hinges, small displacements with P-Delta from gravity loads, no strength "
            "loss after yield. Hinge strengths use the gravity axial force",
        }
    )


def _performance(c: np.ndarray, A: ProAnalysis, m: ProModel, ax: int, top: int, sp: dict | None) -> dict:
    """Bilinear idealisation and N2-type displacement demand."""
    d, V = c[:, 0], c[:, 1]
    Vy = V.max()
    Ki = V[1] / d[1]
    area = np.trapezoid(V, d)
    dy = max(2 * (d[-1] - area / Vy), Vy / Ki)
    dy = min(dy, d[-1])
    out = {
        "initial_stiffness_N_m": Ki,
        "yield_strength_N": Vy,
        "yield_displacement_m": dy,
        "ductility_at_end": d[-1] / dy,
        "overstrength": Vy / V[1],
    }
    if sp:
        obj(sp, ("periods", "acceleration", "mass_source"), ("periods", "acceleration"), "spectrum")
        M = A.mass(sp.get("mass_source"))
        q = A.modal(12, sp.get("mass_source"))
        k = int(np.argmax(q["effective"][ax]))
        phi = q["P"][:, k].reshape(-1, 6)[:, ax]
        phi = phi / phi[top]
        ms = float(M @ phi)
        gam = ms / float(M @ phi**2)
        T = 2 * math.pi * math.sqrt(ms * dy / Vy)
        P, S = np.array(sp["periods"], float), np.array(sp["acceleration"], float)
        Se = float(np.interp(T, P, S))
        pl = P[S >= 0.999 * S.max()]
        Tc = float(pl[-1])
        Say = Vy / (ms * gam)
        De = Se * (T / (2 * math.pi)) ** 2
        R = Se / Say
        Di = De if T >= Tc or R <= 1 else De / R * (1 + (R - 1) * Tc / T)
        demand = gam * max(Di, De)
        out |= {
            "performance": {
                "equivalent_period_s": T,
                "elastic_acceleration_m_s2": Se,
                "strength_ratio": R,
                "target_displacement_m": demand,
                "capacity_displacement_m": d[-1],
                "status": "PASS" if demand <= d[-1] else "FAIL",
                "base_shear_at_target_N": float(np.interp(demand, d, V)),
            }
        }
    return out


def cable_analysis(model: dict, cable: dict) -> dict:
    """Large-displacement cables with pretension, together with a linear elastic frame.

    Each cable is a member; ``segments`` splits it so that it can sag under its own weight.
    """
    p = obj(
        cable,
        ("cables", "combination", "segments", "steps", "tolerance"),
        ("cables", "combination"),
        "cable data",
    )
    seg = integer(p.get("segments", 8), "segments", 1, 60)
    ed = _Editor(model)
    ed.m["members"] = [
        {**e, "kind": "frame"} if e["id"] in {c.get("member") for c in p["cables"]} else e for e in ed.m["members"]
    ]
    parts, pre = {}, {}
    for c in items(p["cables"], "cables", 2000, 1):
        obj(c, ("member", "pretension_N", "unstressed_length_m"), ("member",), "cable")
        e = next((e for e in ed.m["members"] if e["id"] == c["member"]), None)
        require(e is not None, f"Unknown cable member {c['member']}")
        a, b = ed.pos[e["i"]], ed.pos[e["j"]]
        L = float(np.linalg.norm(b - a))
        if seg > 1:
            for q in ed.m["members"]:
                q.pop("release", None) if q is e else None
            ids = [ed.node(a + (b - a) * (k + 1) / seg, f"{c['member']}c") for k in range(seg - 1)]
            keep = ed.m["members"]
            ed.m["members"] = [e]
            ed.split_members(ids)
            new = ed.m["members"]
            ed.m["members"] = [q for q in keep if q is not e] + new
            parts[c["member"]] = [q["id"] for q in new]
        else:
            parts[c["member"]] = [c["member"]]
        if "unstressed_length_m" in c:
            pre[c["member"]] = num(c["unstressed_length_m"], "unstressed length", 0.5 * L, 2 * L) / L
        else:
            sec = next(q for q in model["sections"] if q["id"] == e["section"])
            area = sec["A"] if "A" in sec else section(sec["profile"])["A"]
            E = next(q for q in model["materials"] if q["id"] == e["material"])["E"]
            pre[c["member"]] = 1 / (1 + num(c.get("pretension_N", 0.0), "pretension", 0, 1e12) / (E * area))
    names = {k: c for c, v in parts.items() for k in v}
    ed.m["members"] = [{**e, "kind": "tension"} if e["id"] in names else e for e in ed.m["members"]]
    # A unit spring lets the set-up accept nodes that only cables hold; it is removed before solving.
    cn = {n for e in ed.m["members"] if e["id"] in names for n in (e["i"], e["j"])}
    ed.m["nodes"] = [
        (
            {
                **n,
                "spring": [
                    max(s, 0.0 if f or i > 2 else 1.0)
                    for i, (s, f) in enumerate(zip(n.get("spring", [0.0] * 6), n.get("fix", [False] * 6), strict=True))
                ],
            }
            if n["id"] in cn
            else n
        )
        for n in ed.m["nodes"]
    ]
    m = ProModel(ed.m)
    old = {n["id"]: n.get("spring", [0.0] * 6) for n in model["nodes"]}
    m.spring = np.array([old.get(k, [0.0] * 6) for k in m.ids], float)
    A = ProAnalysis(m)
    com = p["combination"]
    require(com in m.cases or com in m.combos, "Unknown combination")
    fac = m.combos.get(com) or {com: 1.0}
    F = sum(v * m.F[:, m.cids.index(k)] for k, v in fac.items())
    U0 = sum(v * m.U0[:, m.cids.index(k)] for k, v in fac.items())
    idx = np.array([m.mix[k] for k in names])
    other = np.ones(len(m.mids))
    other[idx] = 0
    Kf = m.assemble(m.Kc, other)
    L0 = m.L[idx] * np.array([pre[names[m.mids[i]]] for i in idx])
    EA = m.prop[idx, 0] * m.prop[idx, 2]
    dofs = np.concatenate([6 * m.conn[idx, 0][:, None] + np.arange(3), 6 * m.conn[idx, 1][:, None] + np.arange(3)], 1)
    u = np.zeros(6 * m.n)
    C = m.C
    from scipy import sparse
    from scipy.sparse.linalg import splu

    def internal(u: np.ndarray) -> tuple:
        X = m.X[m.conn[idx]] + u.reshape(-1, 6)[m.conn[idx], :3]
        v = X[:, 1] - X[:, 0]
        ln = np.linalg.norm(v, axis=1)
        T = np.maximum(EA * (ln - L0) / L0, 0)
        t = v / ln[:, None]
        r = Kf @ u
        np.add.at(r, dofs, np.concatenate([-T[:, None] * t, T[:, None] * t], 1))
        return r, T, t, ln

    steps, tol = (
        integer(p.get("steps", 5), "load steps", 1, 200),
        num(p.get("tolerance", 1e-8), "tolerance", 1e-12, 1e-3),
    )
    ref = max(np.abs(C.T @ F).max(), float((EA * np.maximum(m.L[idx] / L0 - 1, 0)).max()), 1.0)
    total = 0
    for s in range(1, steps + 1):
        lam = s / steps
        u = u + (U0 * lam - np.where(m.fix.ravel(), u, 0) if np.any(U0) else 0)
        reg = 1e-3
        for it in range(200):
            r, T, t, ln = internal(u)
            g = C.T @ (F * lam - r)
            err = np.abs(g).max() / ref
            if err < tol and it:
                break
            I = np.eye(3)
            nn = t[:, :, None] * t[:, None, :]
            on = T > 0
            k = (np.where(on, EA / L0, 1e-6 * EA / L0))[:, None, None] * nn + (
                np.maximum(T / ln, reg * EA / L0 * min(err, 1.0))
            )[:, None, None] * (I - nn)
            B = np.block([[k, -k], [-k, k]])
            G = (
                Kf
                + sparse.coo_matrix(
                    (B.ravel(), (np.repeat(dofs, 6, 1).ravel(), np.tile(dofs, (1, 6)).ravel())),
                    shape=Kf.shape,
                ).tocsc()
            )
            Kc = (C.T @ G @ C).tocsc()
            z = np.flatnonzero(np.abs(Kc.diagonal()) < 1e-9)
            if len(z):
                Kc = Kc + sparse.coo_matrix((np.ones(len(z)), (z, z)), shape=Kc.shape).tocsc()
            du = C @ splu(Kc).solve(g)
            a, e0 = 1.0, float(g @ g)
            for _ in range(12):  # backtrack while the residual grows
                g1 = C.T @ (F * lam - internal(u + a * du)[0])
                if float(g1 @ g1) < 4.0 * e0 or a < 1e-3:
                    break
                a /= 2
            u = u + a * du
            total += 1
        else:
            raise ModelError("Cable analysis did not converge: add pretension or more load steps")
    r, T, t, ln = internal(u)
    R = (r - F).reshape(-1, 6)
    ten: dict = {}
    for k, v in zip(names.values(), T, strict=True):
        ten.setdefault(k, []).append(float(v))
    d = u.reshape(-1, 6)
    fe = A.end_forces(u, sum(v * m.fec[m.cids.index(k)] for k, v in fac.items()))
    fx = m.fix[:, :3]
    return plain(
        {
            "combination": com,
            "iterations": total,
            "cables": [
                {
                    "member": k,
                    "max_tension_N": max(v),
                    "min_tension_N": min(v),
                    "slack": min(v) <= 0,
                    "stressed_length_m": float(sum(ln[[names[m.mids[i]] == k for i in idx]])),
                }
                for k, v in ten.items()
            ],
            "max_displacement_m": float(np.linalg.norm(d[:, :3], axis=1).max()),
            "nodal": [{"id": k, "displacement": d[i]} for i, k in enumerate(m.ids)],
            "reaction_sum_N": np.where(fx, R[:, :3], 0).sum(0),
            "members": [{"id": k, "local_end_actions": fe[e]} for e, k in enumerate(m.mids) if other[e]],
            "scope": "Cables carry tension only and move with large displacements. Frames stay linear: check them with P-Delta as well",
        }
    )
