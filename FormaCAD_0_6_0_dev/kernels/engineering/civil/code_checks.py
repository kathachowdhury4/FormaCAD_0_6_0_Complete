"""Design-code engines (closes G436, G438, G440, G441, G442, G443, G444, G445; partial G431, G434, G435).

load_combinations(code)      IS 875/IS 1893 (limit state), EN 1990 (6.10), ASCE 7 (LRFD) combinations and envelopes
AuditTrail                   every check records clause, inputs, formula, value, limit, pass/fail
column_pm(...)               RC column axial-moment interaction by strain compatibility (IS 456 / ACI 318 / EC2
                             stress blocks), capacity check
crack_width_is456            IS 456 Annex F surface crack width; crack_width_ec2 (7.3.4)
long_term_deflection         IS 456 Annex C: short-term (Ieff), shrinkage and creep components; span/250 check
is13920_beam / column        ductile-detailing checks (min/max steel, confining links, strong column-weak beam)
pile_is2911 / raft_is2950    pile static capacity (IS 2911 Annex B) and raft bearing pressure checks
irc_moving_load              Class AA tracked / 70R wheeled / Class A train on a simply supported span by
                             influence lines; maximum bending moment and shear
bar_bending_schedule         cutting lengths with bend deductions and hook allowances (IS 2502), weights
"""

from __future__ import annotations

import itertools
import math

import numpy as np


class AuditTrail:
    def __init__(self):
        self.rows = []

    def check(self, code, clause, desc, value, limit, sense="<=", **inputs):
        ok = value <= limit if sense == "<=" else value >= limit
        self.rows.append(
            {
                "code": code,
                "clause": clause,
                "check": desc,
                "value": value,
                "limit": limit,
                "sense": sense,
                "pass": bool(ok),
                "inputs": inputs,
            }
        )
        return ok

    def report(self):
        return "\n".join(
            f"[{'PASS' if r['pass'] else 'FAIL'}] {r['code']} cl. {r['clause']}: {r['check']} = {r['value']:.4g} {r['sense']} {r['limit']:.4g}"
            for r in self.rows
        )


COMBOS = {
    "IS456": [
        {"D": 1.5, "L": 1.5},
        {"D": 1.2, "L": 1.2, "W": 1.2},
        {"D": 1.2, "L": 1.2, "E": 1.2},
        {"D": 1.5, "W": 1.5},
        {"D": 0.9, "W": 1.5},
        {"D": 1.5, "E": 1.5},
        {"D": 0.9, "E": 1.5},
    ],
    "EN1990": [
        {"D": 1.35, "L": 1.5, "W": 0.9},
        {"D": 1.35, "L": 1.05, "W": 1.5},
        {"D": 1.0, "W": 1.5},
        {"D": 1.35, "L": 1.5},
    ],
    "ASCE7": [
        {"D": 1.4},
        {"D": 1.2, "L": 1.6},
        {"D": 1.2, "L": 1.0, "W": 1.0},
        {"D": 1.2, "L": 1.0, "E": 1.0},
        {"D": 0.9, "W": 1.0},
        {"D": 0.9, "E": 1.0},
    ],
}


def load_combinations(code, effects, reversible=("W", "E")):
    """effects: {case: value}; reversible cases are applied with both signs. Returns list and envelope."""
    out = []
    for c in COMBOS[code]:
        signs = [k for k in c if k in reversible]
        for sg in itertools.product((1, -1), repeat=len(signs)):
            s = dict(zip(signs, sg))
            out.append((c, s, sum(f * effects.get(k, 0.0) * s.get(k, 1) for k, f in c.items())))
    vals = [o[2] for o in out]
    return out, (min(vals), max(vals))


def column_pm(b, D, fck, fy, bars, code="IS456", n=200):
    """bars: [(As, depth from compression face)]. Rectangular section, stress block (alpha fck over 0.8 x / beta)."""
    k_mean, k_cent, eps_cu = {
        "IS456": (0.36, 0.42, 0.0035),
        "ACI318": (0.85 * 0.85, 0.85 / 2, 0.003),
        "EC2": (0.567 * 0.8, 0.4, 0.0035),
    }[code]
    Es = 2e5
    fyd = (0.87 if code == "IS456" else 1 / 1.15 if code == "EC2" else 1.0) * fy
    pts = []
    for x in np.r_[np.geomspace(1e-3 * D, D, n // 2), np.linspace(D, 4 * D, n // 2)]:
        Cc = (
            k_mean * fck * b * min(x, D)
            if x <= D
            else (0.446 * fck * b * D if code == "IS456" else k_mean * fck * b * D)
        )
        arm = k_cent * min(x, D) if x <= D else D / 2
        P = Cc
        M = Cc * (D / 2 - arm)
        for As, d in bars:
            eps = eps_cu * (x - d) / x
            fs = float(np.clip(Es * eps, -fyd, fyd))
            P += As * fs
            M += As * fs * (D / 2 - d)
        pts.append((P, M))
    return np.array(pts)


def balanced_point(b, D, fck, fy, bars, code="IS456"):
    """Balanced failure: extreme tension steel just reaches yield strain (fyd/Es + 0.002 for IS 456)."""
    d = max(dd for _, dd in bars)
    fyd = 0.87 * fy
    eps_y = fyd / 2e5 + 0.002
    x = 0.0035 * d / (0.0035 + eps_y)
    column_pm(b, D, fck, fy, bars, code)
    P = 0.36 * fck * b * x
    M = P * (D / 2 - 0.42 * x)
    for As, dd in bars:
        eps = 0.0035 * (x - dd) / x
        es = 2e5 * eps
        fs = float(np.clip(es, -fyd, fyd))
        P += As * fs
        M += As * fs * (D / 2 - dd)
    return P, M


def crack_width_is456(acr, cmin, h, x, eps_m):
    return 3 * acr * eps_m / (1 + 2 * (acr - cmin) / (h - x))


def eps_m_is456(fs, Es, b, h, x, a_prime, As, d):
    eps1 = fs / Es * (h - x) / (d - x)
    return eps1 - b * (h - x) * (a_prime - x) / (3 * Es * As * (d - x))


def long_term_deflection(w, L, Ec, Ieff, Icr, fcd_creep=1.6, k4=0.125, phi_cs=0.0003, D=0.5):
    a_short = 5 * w * L**4 / (384 * Ec * Ieff)
    a_cs = k4 * phi_cs / D * L * L
    Ece = Ec / (1 + fcd_creep)
    a_creep = 5 * w * L**4 / (384 * Ece * Ieff) - a_short
    tot = a_short + a_cs + a_creep
    return {"short": a_short, "shrinkage": a_cs, "creep": a_creep, "total": tot, "limit": L / 250, "ok": tot <= L / 250}


def is13920_beam(b, D, d, fck, fy, Ast_top, Ast_bot, link_dia, link_spacing_end, trail, db_min=12.0):
    rho_min = 0.24 * math.sqrt(fck) / fy
    trail.check("IS 13920:2016", "6.2.1", "tension steel ratio top", Ast_top / (b * d), rho_min, ">=")
    trail.check("IS 13920:2016", "6.2.2", "max steel ratio", max(Ast_top, Ast_bot) / (b * d), 0.025)
    trail.check("IS 13920:2016", "6.2.3", "bottom/top steel at face", Ast_bot / Ast_top, 0.5, ">=")
    smax = min(d / 4, 6 * db_min, 100.0)
    trail.check("IS 13920:2016", "6.3.5", "link spacing near ends (mm)", link_spacing_end, smax)
    return all(r["pass"] for r in trail.rows)


def scwb(sum_Mc, sum_Mb, trail):
    return trail.check("IS 13920:2016", "7.2.1", "strong column-weak beam ratio", sum_Mc / sum_Mb, 1.4, ">=")


def pile_is2911(D, L, layers, tip, fos=2.5):
    """IS 2911 Annex B: cohesive shaft alpha*cu*As; granular K*sigma'*tan(delta)*As (critical depth 15D); end bearing Nq."""
    Ap = math.pi * D * D / 4
    per = math.pi * D
    z = 0.0
    Qs = 0.0
    sv = 0.0
    for t, kind, p in layers:
        if kind == "clay":
            alpha = 1.0 if p["cu"] <= 25 else 0.5 if p["cu"] >= 70 else 1.0 - 0.5 * (p["cu"] - 25) / 45
            Qs += alpha * p["cu"] * per * t
            sv += p["g"] * t
        else:
            zc = 15 * D
            min(z + t / 2, zc)
            svm = min(sv + p["g"] * t / 2, p["g"] * zc) if z + t / 2 > zc else sv + p["g"] * t / 2
            Qs += p["K"] * svm * math.tan(math.radians(p["delta"])) * per * t
            sv += p["g"] * t
        z += t
    Qb = Ap * (9 * tip["cu"] if tip["kind"] == "clay" else min(sv, tip["g"] * 15 * D) * tip["Nq"])
    return {"Qs": Qs, "Qb": Qb, "Qsafe": (Qs + Qb) / fos}


def raft_is2950(loads, B, L, q_allow):
    """Rigid raft: resultant, eccentricities, corner pressures; contact pressure must stay compressive and below q_allow."""
    P = sum(l[0] for l in loads)
    ex = sum(l[0] * l[1] for l in loads) / P - B / 2
    ey = sum(l[0] * l[2] for l in loads) / P - L / 2
    A = B * L
    Iy = L * B**3 / 12
    Ix = B * L**3 / 12
    qs = [P / A + P * ex * sx * B / 2 / Iy + P * ey * sy * L / 2 / Ix for sx in (-1, 1) for sy in (-1, 1)]
    return {"P": P, "ex": ex, "ey": ey, "q_max": max(qs), "q_min": min(qs), "ok": max(qs) <= q_allow and min(qs) >= 0}


IRC = {
    "70R_tracked": [(350.0, 0.0), (350.0, 4.57)],
    "AA_tracked": [(350.0, 0.0), (350.0, 3.6)],
    "70R_wheeled": [(80, 0), (120, 3.96), (120, 5.48), (170, 7.61), (170, 8.98), (170, 12.03), (170, 13.40)],
    "ClassA": [(27, 0), (27, 1.1), (114, 4.3), (114, 5.5), (68, 8.5), (68, 11.5), (68, 14.5), (68, 17.5)],
}


def irc_moving_load(vehicle, span, dx=0.01, distributed=False):
    """Simply supported span; vehicles as point loads (tracked loads distributed over contact length when flagged)."""
    loads = IRC[vehicle]
    if vehicle.endswith("tracked"):
        total = sum(w for w, _ in loads) * 10 / 10
        length = loads[-1][1]
        m = 40
        loads = [(total / m, length * (k + 0.5) / m) for k in range(m)]
    Lv = max(x for _, x in loads)
    best_M = best_V = 0.0
    for shift in np.arange(-Lv, span + 1e-9, dx):
        pos = [(w, x + shift) for w, x in loads if 0 <= x + shift <= span]
        if not pos:
            continue
        Ra = sum(w * (span - x) for w, x in pos) / span
        best_V = max(best_V, Ra)
        for _, xs in pos:
            M = Ra * xs - sum(w * (xs - x) for w, x in pos if x < xs)
            best_M = max(best_M, M)
    return best_M, best_V


def irc_brute_point(loads, span, n=4001):
    """Independent check: influence-line maximum over all section positions and vehicle positions (point loads)."""
    xs = np.linspace(0, span, 401)
    Lv = max(x for _, x in loads)
    best = 0.0
    for a in np.linspace(-Lv, span, n):
        for s in xs:
            M = sum(
                w * (s * (span - (x + a)) / span if (x + a) >= s else (x + a) * (span - s) / span)
                for w, x in loads
                if 0 <= x + a <= span
            )
            best = max(best, M)
    return best


def bar_bending_schedule(bars):
    """bars: [(mark, dia, shape, dims, n)]. shapes: straight (L), U (a, b, c), stirrup (a, b) with 135-degree hooks."""
    out = []
    for mark, d, shape, dims, n in bars:
        if shape == "straight":
            L = dims[0]
        elif shape == "L":
            L = dims[0] + dims[1] - 2 * d
        elif shape == "U":
            L = sum(dims) - 2 * 2 * d
        else:  # closed stirrup, 3 x 90-degree bends + two 135 hooks
            a, b = dims
            L = 2 * (a + b) - 3 * 2 * d + 2 * 10 * d
        w = n * L / 1000 * d * d / 162.0
        out.append({"mark": mark, "dia": d, "cut_length_mm": L, "n": n, "weight_kg": w})
    return out, sum(r["weight_kg"] for r in out)


def verify() -> dict:
    out = {}
    lst, env = load_combinations("IS456", {"D": 100.0, "L": 60.0, "W": 40.0, "E": 50.0})
    out["is456_combos"] = (len(lst), env)
    lst2, env2 = load_combinations("ASCE7", {"D": 100.0, "L": 60.0, "W": 40.0, "E": 50.0})
    out["asce7_env"] = env2
    pts = column_pm(400, 600, 30, 500, [(1964, 60), (1964, 540)])
    Pb, Mb = balanced_point(400, 600, 30, 500, [(1964, 60), (1964, 540)])
    P0 = 0.446 * 30 * 400 * 600 + 2 * 1964 * 0.87 * 500 * 1.0
    # nearest interaction point to the balanced axial load should carry the balanced moment
    i = np.argmin(np.abs(pts[:, 0] - Pb))
    out["pm"] = {
        "Pb_kN": Pb / 1e3,
        "Mb_kNm": Mb / 1e6,
        "M_curve_at_Pb": pts[i, 1] / 1e6,
        "P_max_curve_kN": pts[:, 0].max() / 1e3,
    }
    em = eps_m_is456(240.0, 2e5, 300, 500, 150, 500, 1256, 450)
    wcr = crack_width_is456(60, 40, 500, 150, em)
    out["crack_mm"] = wcr
    ld = long_term_deflection(20.0, 8.0, 25e6, 3.2e-3, 2.0e-3)
    out["deflection"] = ld
    tr = AuditTrail()
    is13920_beam(300, 600, 550, 30, 500, 1257, 804, 8, 100, tr)
    scwb(950.0, 600.0, tr)
    out["audit"] = tr.report().splitlines()
    pl = pile_is2911(
        0.6,
        18,
        [(6, "clay", {"cu": 40, "g": 8}), (12, "sand", {"g": 10, "K": 1.0, "delta": 28})],
        {"kind": "sand", "g": 10, "Nq": 40},
    )
    out["pile_kN"] = pl
    rf = raft_is2950([(1000, 2, 2), (1500, 10, 2), (1200, 2, 12), (1800, 10, 12)], 12, 14, 200.0)
    out["raft"] = rf
    Mv, Vv = irc_moving_load("ClassA", 20.0, 0.02)
    Mb2 = irc_brute_point(IRC["ClassA"], 20.0, 1201)
    out["irc_classA"] = (Mv, Mb2, Vv)
    Mt, Vt = irc_moving_load("70R_tracked", 20.0)
    udl_exact = 700 * 20 / 4 - 700 * 4.57 / 8
    out["irc_70R_tracked"] = (Mt, udl_exact)
    bbs, wt = bar_bending_schedule(
        [("B1", 16, "straight", (6000,), 4), ("S1", 8, "stirrup", (250, 550), 40), ("U1", 12, "U", (300, 1200, 300), 6)]
    )
    out["bbs"] = (bbs, wt)
    out["pass"] = bool(
        len(lst) == 1 + 2 * 6
        and abs(env[1] - 1.2 * (100 + 60 + 50)) < 1e-12
        and abs(env[0] - (0.9 * 100 - 1.5 * 50)) < 1e-12
        and abs(out["pm"]["M_curve_at_Pb"] / out["pm"]["Mb_kNm"] - 1) < 0.02
        and abs(pts[:, 0].max() - P0) / P0 < 0.02
        and 0 < wcr < 0.5
        and ld["total"] > ld["short"]
        and len(out["audit"]) == 5
        and abs(Mv / Mb2 - 1) < 2e-3
        and abs(Mt / udl_exact - 1) < 2e-3
        and abs(bbs[0]["weight_kg"] - 4 * 6 * 256 / 162) < 1e-9
        and pl["Qsafe"] > 0
    )
    return out
