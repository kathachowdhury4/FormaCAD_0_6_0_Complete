"""Shear wall and core design from meshed wall panels.

Wall forces are recovered from plate nodal forces, so they satisfy equilibrium
with the finite-element model. Codes: IS 456 with IS 13920:2016, ACI 318-19 and
EN 1992-1-1 for strength.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_concrete import NOTICE, _bar, interaction_surface, surface_ratio, tau_c
from kernels.structures.pro_solver import ProAnalysis, run_analysis
from kernels.structures.schema import integer, num, obj, require


def wall_sections(A: ProAnalysis, U: np.ndarray, F: np.ndarray | None = None) -> list:
    """Cut forces at the bottom and top of every plate row of each wall panel, per pier between openings."""
    m = A.m
    meta = {k: v for k, v in m.raw.get("mesh", {}).items() if v.get("kind") == "wall"}
    if not meta:
        return []
    f = np.einsum("mij,mj->mi", m.Kp, U[m.tdof]).reshape(-1, 3, 6)
    out = []
    for name, info in meta.items():
        nu, nv = info["divisions"]
        for j in range(nv):
            i = 0
            while i < nu:
                run = []
                while i < nu and f"{name}-{i}-{j}" in m.pix:
                    run.append(m.pix[f"{name}-{i}-{j}"])
                    i += 1
                if not run:
                    i += 1
                    continue
                tr = np.flatnonzero(np.isin(m.town, run))
                low = np.array([m.pnodes[e][:2] for e in run])
                a, b = m.X[low[0, 0]], m.X[low[-1, 1]]
                ax = (b - a) / np.linalg.norm(b - a)
                top = np.array([m.pnodes[e][2:] for e in run])
                for side, nodes in (
                    ("bottom", set(low.ravel().tolist())),
                    ("top", set(top.ravel().tolist())),
                ):
                    pts = np.array([[int(n) in nodes for n in t] for t in m.tri[tr]])
                    G = f[tr][pts]
                    X = m.X[m.tri[tr]][pts]
                    c = m.X[sorted(nodes)].mean(0)
                    Q = G[:, :3].sum(0)
                    M = (G[:, 3:] + np.cross(X - c, G[:, :3])).sum(0)
                    up = np.cross(ax, np.cross(m.X[top[0, 0]] - m.X[low[0, 0]], ax))
                    up /= np.linalg.norm(up)
                    n = np.cross(ax, up)
                    s = 1.0 if side == "bottom" else -1.0
                    out.append(
                        {
                            "wall": name,
                            "row": j,
                            "pier": len(run) and int(m.pids[run[0]].split("-")[-2]),
                            "side": side,
                            "length_m": float(np.linalg.norm(b - a)),
                            "thickness_m": float(m.pthk[run[0]]),
                            "level_m": float(c[m.up]),
                            "N": s * float(Q @ up),
                            "V": s * float(Q @ ax),
                            "M": s * float(M @ n),
                            "Mout": s * float(M @ ax),
                            "Vout": s * float(Q @ n),
                        }
                    )
    return out


def _wall_bars(L: float, t: float, cover: float, dv: float, sv: float, nb: int, db: float, be: float) -> np.ndarray:
    """Two curtains of distributed bars plus boundary bars at both ends; columns y, z, area."""
    y = t / 2 - cover - 0.010 - dv / 2000
    inner = (
        np.arange(-L / 2 + be + sv / 2, L / 2 - be, sv) if be else np.arange(-L / 2 + cover + 0.01, L / 2 - cover, sv)
    )
    P = [(s * y, z, _bar(dv)) for z in inner for s in (-1, 1)]
    if nb:
        z = np.linspace(cover + 0.02, be - 0.03, nb // 2) if nb > 2 else np.array([be / 2])
        P += [(s * y, e * (L / 2 - q), _bar(db)) for q in z for s in (-1, 1) for e in (-1, 1)]
    return np.array(P)


def wall_design(
    length_m: float,
    thickness_m: float,
    height_m: float,
    loads: list,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    cover_m: float = 0.03,
    ductile: bool = True,
    effective_height: float = 1.0,
) -> dict:
    """Design one wall pier for ``[N, V, M]`` sets; compression positive, M in the plane of the wall.

    ``effective_height`` is the out-of-plane factor: 1.0 for floors that only hold the wall in place,
    0.75 where they also hold its ends against rotation.
    """
    require(code in ("IS456", "ACI318", "EC2"), "Concrete code must be IS456, ACI318 or EC2")
    L, t, H = (
        num(length_m, "wall length", 0.3, 100),
        num(thickness_m, "wall thickness", 0.1, 3),
        num(height_m, "clear height", 0.5, 50),
    )
    fc, fy, cv = num(fck_Pa, "fck", 1e7, 1e8), num(fy_Pa, "fy", 2e8, 7e8), num(cover_m, "cover", 0.015, 0.1)
    Q = np.array([[num(v, "wall action") for v in r] for r in loads], float)
    require(Q.ndim == 2 and Q.shape[1] == 3, "Loads are [N, V, M]")
    f = fc / 1e6
    note = []
    tmin = 0.15 if code == "IS456" else 0.10
    if ductile and code == "IS456":
        tmin = max(0.15, H / 20)
    slim = t < tmin - 1e-9
    if slim:
        note.append(f"wall is thinner than the {tmin * 1000:.0f} mm minimum")
    # Out-of-plane stability of the more compressed half: IS 456 32.2, ACI 318 11.5.3, EN 1992-1-1 12.6.5.2
    he = num(effective_height, "effective height factor", 0.5, 2) * H
    sl, smax = he / t, {"IS456": 30.0, "ACI318": 25.0, "EC2": 25.0}[code]
    q = float(np.maximum(Q[:, 0] / L + 3 * np.abs(Q[:, 2]) / L**2, 0).max())
    if code == "IS456":
        qr = 0.3 * max(t - 1.2 * max(0.05 * t, 0.0) - 2 * he * he / (2500 * t), 0.0) * fc
    elif code == "ACI318":
        qr = 0.55 * 0.65 * fc * t * max(1 - (he / (32 * t)) ** 2, 0.0)
    else:
        e = 0.05 * t + he / 400
        qr = 0.8 * fc / 1.5 * t * max(min(1.14 * (1 - 2 * e / t) - 0.02 * sl, 1 - 2 * e / t), 0.0)
    stab = max(sl / smax, q / max(qr, 1e-9) if q > 0 else 0.0)
    if stab > 1:
        note.append(f"wall is too slender out of plane: height/thickness {sl:.0f}, limit {smax:.0f}")
    V = np.abs(Q[:, 1]).max()
    sig = (Q[:, 0] / (L * t) + 6 * np.abs(Q[:, 2]) / (t * L * L)).max()
    two = t > 0.2 or V / (0.8 * L * t) > 0.25e6 * math.sqrt(f) or ductile
    rmin = 0.0025 if ductile or code == "ACI318" else {"IS456": 0.0020, "EC2": 0.0020}[code]
    dw = 0.8 * L
    if code == "IS456":  # IS 13920 cl. 10.2
        lim = 1e6 * float(np.interp(f, [15, 20, 25, 30, 35, 40], [2.5, 2.8, 3.1, 3.5, 3.7, 4.0]))
        Vc = tau_c(0.25, fc) * t * dw
        rh, vcap = max(rmin, (V - Vc) / (0.87 * min(fy, 500e6) * dw * t)), lim * t * dw
        clause = "IS 13920 cl. 10"
    elif code == "ACI318":  # 18.10.4
        hw = H / L
        al = float(np.interp(hw, [1.5, 2.0], [0.25, 0.17]))
        phi = 0.6 if ductile else 0.75
        Ac = L * t
        rh = max(rmin, (V / (phi * Ac) - al * 1e6 * math.sqrt(f)) / min(fy, 550e6))
        vcap, clause = phi * 0.66e6 * math.sqrt(f) * Ac, "ACI 318 18.10.4"
    else:
        z = 0.8 * L
        rh = max(rmin / 2, V / (t * z * fy / 1.15 * 1.0))
        vcap, clause = t * z * 0.6 * (1 - f / 250) * fc / 1.5 / 2.0, "EN 1992-1-1 6.2.3"
    n = 2 if two else 1
    hb = None
    for q in (8, 10, 12, 16, 20, 25):
        s = math.floor(min(n * _bar(q) / (rh * t), L / 5, 3 * t, 0.45 if not ductile else 0.3) / 0.025 + 1e-9) * 0.025
        if s >= 0.1:
            hb = q, s
            break
    need_be = ductile and sig > 0.2 * fc
    best = None
    tried = 0
    for be in ((0.0,) if not need_be else ()) + tuple(
        max(0.15 * L if ductile else 0.1 * L, 0.3) * k for k in (1, 1.5, 2)
    ):
        if 2 * be > 0.9 * L:
            continue
        for db, nb in (
            ((0, 0),)
            if not be
            else ((12, 4), (16, 4), (16, 6), (20, 6), (20, 8), (25, 8), (25, 10), (32, 10), (32, 14))
        ):
            for dv, sv in (
                ((10, 0.3), (10, 0.2), (12, 0.2), (12, 0.15), (16, 0.15), (16, 0.1)) if not be else ((10, 0.2),)
            ):
                if 2 * _bar(dv) / sv / t < rmin or sv > 3 * t:
                    continue
                if be and nb * _bar(db) / (be * t) > 0.04:
                    continue
                tried += 1
                B = _wall_bars(L, t, cv, dv, sv, nb, db, be)
                sf = interaction_surface(t, L, B, fc, fy, code, na=3, nx=41, nf=40)
                u = max(surface_ratio(sf, r[0], r[2], 0.0) for r in Q)
                g = B[:, 2].sum()
                if u <= 1 and (best is None or g < best[0]):
                    best = g, be, db, nb, dv, sv, u
            if best and best[1] == be:
                break
        if best:
            break
    out = {
        "code": code,
        "clause": clause,
        "length_m": L,
        "thickness_m": t,
        "extreme_stress_Pa": sig,
        "shear_N": V,
        "shear_utilization": V / vcap,
        "horizontal": {"diameter_mm": hb[0], "spacing_m": hb[1], "faces": n} if hb else None,
        "boundary_required": bool(need_be),
        "notes": note,
    }
    if best:
        _, be, db, nb, dv, sv, u = best
        out |= {
            "vertical": {"diameter_mm": dv, "spacing_m": sv, "faces": 2},
            "bending_utilization": u,
            "boundary": {"length_m": be, "bars_each_end": 2 * (nb // 2), "diameter_mm": db} if be else None,
        }
        if be and ductile:
            sp = min(t / 3, 6 * db / 1000, 0.1)
            sp = max(0.05, math.floor(sp / 0.025) * 0.025)
            Ash = 0.05 * sp * min(be, 0.3) * fc / fy if code == "IS456" else 0.09 * sp * min(be, 0.35) * fc / fy
            hoop = next((q for q in (8, 10, 12, 16) if _bar(q) >= Ash), 16)
            out["boundary"]["hoops"] = {"diameter_mm": hoop, "spacing_m": sp}
    ok = best is not None and V <= vcap and hb is not None and not slim and stab <= 1
    out |= {
        "slenderness": sl,
        "stability_utilization": min(stab, 99.0),
        "utilization": max(out.get("bending_utilization", 9.99), V / vcap, min(stab, 99.0)),
        "status": "PASS" if ok else "FAIL",
    }
    if best is None:
        out["reason"] = "No permitted reinforcement carries the bending; thicken or lengthen the wall"
    return plain({**out, "arrangements_tried": tried, "notice": NOTICE})


def _free_height(m: object, wall: str, rows: list, size: float) -> float:
    """Largest height between levels where floors, beams or supports hold the wall sideways."""
    own, level = set(), {}
    for q, k in enumerate(m.pids):
        if k.rsplit("-", 2)[0] == wall:
            own.add(q)
            j = int(k.rsplit("-", 1)[1])
            level.setdefault(j, set()).update(m.pnodes[q][:2])
            level.setdefault(j + 1, set()).update(m.pnodes[q][2:])
    held = {int(n) for n in m.conn.ravel()} | {int(n) for _, a in m.dia for n in a}
    held |= {int(n) for q, a in enumerate(m.pnodes) if q not in own for n in a}
    held |= {int(n) for n in np.flatnonzero(m.fix[:, :3].all(1))}
    side = m.tE[np.flatnonzero(np.isin(m.town, list(own)))[0], 2]
    held |= {int(n) for n in np.flatnonzero((m.fix[:, :3] * np.abs(side)).sum(1) > 0.99)}
    at = [j for j in range(rows[0], rows[-1] + 2) if level.get(j, set()) & held]
    at = sorted({rows[0], rows[-1] + 1, *at})
    return max(b - a for a, b in zip(at, at[1:], strict=False)) * size


def shear_wall_design(model: dict, wall: dict) -> dict:
    """Design every pier of every meshed wall panel for the strength combinations."""
    p = obj(
        wall,
        ("code", "fck_Pa", "fy_Pa", "strength", "ductile", "cover_m", "analysis", "effective_height"),
        ("fck_Pa", "fy_Pa"),
        "wall data",
    )
    A, res, _, _ = run_analysis(model, p.get("analysis"))
    m = A.m
    base = lambda n: n[:-3] if n.endswith(("(+)", "(-)")) else n
    names = p.get("strength") or (m.raw.get("design") or {}).get("strength") or list(m.combos or m.cases)
    use = [r for r in res if base(r["id"]) in names]
    require(use, "No strength combinations")
    piers: dict = {}
    keys = ("N", "V", "M", "Mout", "Vout")

    def forces(U: np.ndarray) -> np.ndarray:
        return np.array([[s[k] for k in keys] for s in wall_sections(A, U)]).reshape(-1, len(keys))

    done = set()
    for r in use:
        if r.get("spectrum"):
            if base(r["id"]) in done:  # both senses are handled together
                continue
            done.add(base(r["id"]))
        Q, dQ = A.respond(r, forces)
        for s, q, d in zip(wall_sections(A, np.zeros(6 * m.n)), Q, dQ, strict=True):
            # Spectral N and M peak at different times, so every sign pair is checked.
            signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)] if r.get("spectrum") else [(1, 1)]
            for a, b in signs:
                v = q + d * np.array([a, 1 if q[1] >= 0 else -1, b, b, 1 if q[4] >= 0 else -1])
                piers.setdefault((s["wall"], s["pier"], round(s["length_m"], 3)), []).append(
                    {**s, **dict(zip(keys, v.tolist(), strict=True)), "case": base(r["id"])}
                )
    require(piers, "No wall panels. Mesh them with kind 'wall' first")
    rows = []
    for (w, k, L), v in piers.items():
        rows_ = sorted({s["row"] for s in v})
        size = m.raw["mesh"][w]["size_m"][1] / m.raw["mesh"][w]["divisions"][1]
        H = _free_height(m, w, rows_, size)
        loads = [[s["N"], s["V"], s["M"]] for s in v]
        r = wall_design(
            L,
            v[0]["thickness_m"],
            H,
            loads,
            p["fck_Pa"],
            p["fy_Pa"],
            p.get("code", "IS456"),
            p.get("cover_m", 0.03),
            bool(p.get("ductile", True)),
            p.get("effective_height", 1.0),
        )
        r.pop("notice")
        out = max(abs(s["Mout"]) / s["length_m"] for s in v)
        t = v[0]["thickness_m"]
        if out > 0.1 * t * max(s["N"] / s["length_m"] for s in v) + 1e3 * t * 10:
            r["notes"].append(f"out-of-plane moment up to {out / 1e3:.1f} kNm/m: check as a slab strip")
        rows.append(
            {
                "wall": w,
                "pier": k,
                "clear_height_m": H,
                "max_N": max(q[0] for q in loads),
                "min_N": min(q[0] for q in loads),
                "max_M_Nm": max(abs(q[2]) for q in loads),
                **r,
            }
        )
    return plain(
        {
            "walls": rows,
            "failures": sum(r["status"] == "FAIL" for r in rows),
            "scope": "Each straight pier is designed on its own. Columns framed into the wall are not counted as part of it",
            "notice": NOTICE,
        }
    )


def coupling_beam(
    length_m: float,
    depth_m: float,
    width_m: float,
    V_N: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
) -> dict:
    """Diagonal reinforcement of a short coupling beam, IS 13920 cl. 10.5 or ACI 318 18.10.7."""
    L, D, b, V = (num(v, "coupling beam", 1e-3, 1e9) for v in (length_m, depth_m, width_m, abs(V_N) or 1.0))
    fc, fy = num(fck_Pa, "fck", 1e7, 1e8), num(fy_Pa, "fy", 2e8, 7e8)
    a = math.atan2(D - 0.15, L)
    diag = L / D <= 3 and V / (b * D) > 0.1e6 * math.sqrt(fc / 1e6) * L / D
    if not diag:
        return plain({"diagonal_needed": False, "note": "Design as an ordinary ductile beam", "status": "PASS"})
    As = V / ((1.74 if code == "IS456" else 2 * 0.85) * fy * math.sin(a))
    q, n = next(((q, n) for n in (4, 6, 8) for q in (12, 16, 20, 25, 32) if n * _bar(q) >= As), (32, 0))
    lim = (0.83 * 0.85e6 if code == "ACI318" else 0.8e6) * math.sqrt(fc / 1e6) * b * D
    return plain(
        {
            "diagonal_needed": True,
            "angle_deg": math.degrees(a),
            "area_each_diagonal_m2": As,
            "bars": {"count": integer(n, "bars", 0, 100), "diameter_mm": q},
            "shear_utilization": V / lim,
            "hoops": {"diameter_mm": 8, "spacing_m": 0.1},
            "status": "PASS" if n and V <= lim else "FAIL",
            "notice": NOTICE,
        }
    )
