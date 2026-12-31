"""Reinforced concrete design to IS 456:2000, ACI 318-19 and EN 1992-1-1.

Beams: flexure, shear, torsion, bar selection and span/depth control.
Columns: biaxial strain-compatibility strength with slenderness effects.
Slabs: Wood-Armer moments. Footings: bearing, flexure, one- and two-way shear.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_solver import run_analysis
from kernels.structures.schema import ModelError, integer, items, num, obj, require

RC_CODES = ("IS456", "ACI318", "EC2")
BARS = (8, 10, 12, 16, 20, 25, 32)
ES = 2.0e11
NOTICE = (
    "Clause equations come from published design literature, not a licensed copy of the standard. Anchorage, laps, "
    "crack width, joint shear and ductile detailing need separate verification by a qualified engineer."
)


def _bar(d: float) -> float:
    return math.pi * (d / 1000) ** 2 / 4


def _code(code: str) -> str:
    require(code in RC_CODES, "Concrete code must be IS456, ACI318 or EC2")
    return code


# --------------------------------------------------------------- material laws


def _hysd(fy: float) -> tuple:
    """IS 456 Fig. 23A design curve for cold-worked bars as strain/stress points."""
    f = np.array([0, 0.8, 0.85, 0.9, 0.95, 0.975, 1.0]) * 0.87 * fy
    plastic = np.array([0, 0, 1e-4, 3e-4, 7e-4, 1e-3, 2e-3])
    return f / ES + plastic, f


def steel_stress(eps: np.ndarray, fy: float, code: str) -> np.ndarray:
    """Design steel stress for strain, compression positive in and out."""
    a = np.abs(eps)
    if code == "IS456" and fy > 2.6e8:
        x, f = _hysd(fy)
        return np.sign(eps) * np.interp(a, x, f)
    fd = {"IS456": 0.87 * fy, "ACI318": fy, "EC2": fy / 1.15}[code]
    return np.sign(eps) * np.minimum(ES * a, fd)


def beta1(fc: float) -> float:
    """ACI 318-19 Table 22.2.2.4.3."""
    return min(0.85, max(0.65, 0.85 - 0.05 * (fc / 1e6 - 28) / 7))


# --------------------------------------------------------------- flexure


def flexure(b: float, h: float, d: float, dc: float, M: float, fc: float, fy: float, code: str) -> dict:
    """Required tension and compression steel for a rectangular section."""
    M = abs(M)
    if code == "IS456":  # Annex G
        xm = 0.0035 / (0.0055 + 0.87 * fy / ES) * d
        Ml = 0.36 * fc * b * xm * (d - 0.42 * xm)
        fyd = 0.87 * fy
        if M <= Ml:
            x = d / 0.84 * (1 - math.sqrt(max(0.0, 1 - 4 * 0.42 * M / (0.36 * fc * b * d * d))))
            As, Asc = 0.36 * fc * b * x / fyd, 0.0
        else:
            x = xm
            fs = float(steel_stress(np.array([0.0035 * (1 - dc / xm)]), fy, code)[0])
            require(fs > 0.446 * fc, "Compression steel is ineffective; increase the depth")
            Asc = (M - Ml) / ((fs - 0.446 * fc) * (d - dc))
            As = 0.36 * fc * b * xm / fyd + Asc * (fs - 0.446 * fc) / fyd
        lo, hi = 0.85 * b * d / (fy / 1e6), 0.04 * b * h
    elif code == "ACI318":
        phi, b1 = 0.9, beta1(fc)
        c = 0.003 / (0.003 + fy / ES + 0.003) * d  # tension-controlled limit
        a = b1 * c
        Ml = phi * 0.85 * fc * a * b * (d - a / 2)
        if M <= Ml:
            a = d * (1 - math.sqrt(max(0.0, 1 - 2 * M / (phi * 0.85 * fc * b * d * d))))
            As, Asc, x = 0.85 * fc * a * b / fy, 0.0, a / b1
        else:
            fs = min(fy, ES * 0.003 * (1 - dc / c)) - 0.85 * fc
            require(fs > 0, "Compression steel is ineffective; increase the depth")
            Asc = (M - Ml) / (phi * fs * (d - dc))
            As, x = 0.85 * fc * a * b / fy + Asc * fs / fy, c
        lo, hi = max(0.25 * math.sqrt(fc / 1e6), 1.4) / (fy / 1e6) * b * d, 0.04 * b * h
    else:
        fcd, fyd = fc / 1.5, fy / 1.15
        x = 0.45 * d
        Ml = 0.8 * x * b * fcd * (d - 0.4 * x)
        if M <= Ml:
            x = d / 0.8 * (1 - math.sqrt(max(0.0, 1 - 2 * M / (fcd * b * d * d))))
            As, Asc = 0.8 * x * b * fcd / fyd, 0.0
        else:
            fs = min(fyd, ES * 0.0035 * (1 - dc / x))
            require(fs > 0, "Compression steel is ineffective; increase the depth")
            Asc = (M - Ml) / (fs * (d - dc))
            As = 0.8 * x * b * fcd / fyd + Asc * fs / fyd
        fctm = 0.3e6 * (fc / 1e6) ** (2 / 3) if fc <= 50e6 else 2.12e6 * math.log(1 + (fc + 8e6) / 1e7)
        lo, hi = max(0.26 * fctm / fy, 0.0013) * b * d, 0.04 * b * h
    return {
        "As": max(As, lo if M > 0 else 0.0),
        "Asc": Asc,
        "As_required_m2": As,
        "As_min_m2": lo,
        "As_max_m2": hi,
        "neutral_axis_m": x,
        "doubly": Asc > 0,
        "ok": max(As, lo) <= hi and Asc <= hi,
    }


# --------------------------------------------------------------- shear and torsion


def tau_c(pt: float, fck: float) -> float:
    """IS 456 Table 19 in Pa from the SP 16 expression; ``pt`` in percent."""
    pt = min(max(pt, 0.15), 3.0)
    f = min(fck / 1e6, 40.0)
    b = max(1.0, 0.8 * f / (6.89 * pt))
    return 0.85 * math.sqrt(0.8 * f) * (math.sqrt(1 + 5 * b) - 1) / (6 * b) * 1e6


def shear(
    b: float,
    h: float,
    d: float,
    V: float,
    T: float,
    As: float,
    fc: float,
    fyv: float,
    code: str,
    cover: float = 0.04,
    legs: int = 2,
    factor: float = 1.0,
) -> dict:
    """Stirrup demand for shear with torsion; returns area per length and limits."""
    V, T = abs(V), abs(T)
    Al = 0.0
    if code == "IS456":
        fyv = min(fyv, 415e6)
        Ve = V + 1.6 * T / b
        tv = Ve / (b * d)
        tc = tau_c(100 * As / (b * d), fc) * factor
        lim = 1e6 * float(np.interp(fc / 1e6, [15, 20, 25, 30, 35, 40], [2.5, 2.8, 3.1, 3.5, 3.7, 4.0]))
        lo = 0.4e6 * b / (0.87 * fyv)
        need = max(0.0, (Ve - tc * b * d) / (0.87 * fyv * d))
        if T > 0:
            b1, d1 = b - 2 * cover, h - 2 * cover
            need = max(need, T / (b1 * d1 * 0.87 * fyv) + V / (2.5 * d1 * 0.87 * fyv), (tv - tc) * b / (0.87 * fyv))
        smax = min(0.75 * d, 0.3)
        ok, cap, clause = tv <= lim, lim * b * d, "40, 41"
    elif code == "ACI318":
        phi, rt = 0.75, math.sqrt(min(fc / 1e6, 69.0)) * 1e6
        fyv = min(fyv, 420e6)
        Vc = 0.17 * rt * b * d * factor  # with at least minimum stirrups
        Vs = max(0.0, V / phi - Vc)
        lo = max(0.062 * rt, 0.35e6) * b / fyv
        need = Vs / (fyv * d)
        smax = min(d / 2, 0.6) if Vs <= 0.33 * rt * b * d else min(d / 4, 0.3)
        cap = phi * (Vc + 0.66 * rt * b * d)
        ok = V <= cap
        Acp, pcp = b * h, 2 * (b + h)
        if T > phi * 0.083 * rt * Acp**2 / pcp:
            x1, y1 = b - 2 * cover, h - 2 * cover
            Aoh, ph = x1 * y1, 2 * (x1 + y1)
            At = T / phi / (2 * 0.85 * Aoh * fyv)
            need += 2 * At
            Al = At * ph
            smax = min(smax, ph / 8, 0.3)
            ok = ok and math.hypot(V / (b * d), T * ph / (1.7 * Aoh**2)) <= phi * (Vc / (b * d) + 0.66 * rt)
        clause = "22.5, 22.7"
    else:
        fck = fc / 1e6
        k = min(2.0, 1 + math.sqrt(0.2 / d))
        r = min(0.02, As / (b * d))
        Vc = max(0.12 * k * (100 * r * fck) ** (1 / 3), 0.035 * k**1.5 * math.sqrt(fck)) * 1e6 * b * d * factor
        z, nu, fcd, fyd = 0.9 * d, 0.6 * (1 - fck / 250), fc / 1.5, fyv / 1.15
        A, u = b * h, 2 * (b + h)
        tef = max(A / u, 2 * cover)
        Ak, uk = (b - tef) * (h - tef), 2 * (b + h - 2 * tef)
        ok = False
        for cot in np.linspace(2.5, 1.0, 31):
            f = cot + 1 / cot
            Vm, Tm = b * z * nu * fcd / f, 2 * nu * fcd * Ak * tef / f
            if V / Vm + T / Tm <= 1:
                ok = True
                break
        cap = b * z * nu * fcd / 2
        need = 0.0 if V <= Vc and T <= 0 else V / (z * fyd * cot)
        need += 2 * T / (2 * Ak * fyd * cot)
        Al = T * cot * uk / (2 * Ak * fyd)
        lo, smax, clause = 0.08 * math.sqrt(fck) / (fyv / 1e6) * b, 0.75 * d, "6.2, 6.3"
    asv = max(need, lo)
    for dia in (8, 10, 12, 16):
        s = min(legs * _bar(dia) / asv, smax)
        if s >= 0.1:
            break
    s = max(math.floor(s / 0.025 + 1e-9) * 0.025, 0.05)
    return {
        "asv_required_m2_per_m": need,
        "asv_min_m2_per_m": lo,
        "stirrup_mm": dia,
        "legs": legs,
        "spacing_m": s,
        "provided_m2_per_m": legs * _bar(dia) / s,
        "max_strength_N": cap,
        "torsion_long_m2": Al,
        "ok": bool(ok and legs * _bar(dia) / s >= asv * 0.999),
        "clause": clause,
    }


def pick_bars(area: float, b: float, cover: float, minimum: int = 2, sizes: tuple = BARS[2:]) -> dict:
    """Fewest-waste bar group that fits in up to two layers."""
    best = None
    for q in sizes:
        n = max(minimum, math.ceil(area / _bar(q) - 1e-9))
        gap = max(q, 25) / 1000
        fit = int((b - 2 * cover + gap) / (q / 1000 + gap))
        if n > 2 * fit or fit < minimum:
            continue
        lay = 1 if n <= fit else 2
        score = n * _bar(q) * (1 + 0.05 * (lay - 1)) + 2e-6 * n
        if best is None or score < best[0]:
            best = score, {"count": n, "diameter_mm": q, "layers": lay, "area_m2": n * _bar(q)}
    if best is None:
        raise ModelError("Reinforcement does not fit; enlarge the section")
    return best[1]


def beam_section(
    b_m: float,
    h_m: float,
    cover_m: float,
    moments: dict,
    V_N: float,
    T_Nm: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    fyv_Pa: float | None = None,
) -> dict:
    """Design one rectangular beam zone for sagging and hogging moment, shear and torsion."""
    _code(code)
    b, h, c = num(b_m, "width", 0.1, 5), num(h_m, "depth", 0.15, 10), num(cover_m, "cover", 0.015, 0.15)
    fc, fy = num(fck_Pa, "concrete strength", 1e7, 1e8), num(fy_Pa, "bar yield", 2e8, 7e8)
    obj(moments, ("sagging_Nm", "hogging_Nm"), (), "moments")
    dc = c + 0.008 + 0.010
    d = h - dc
    out: dict = {}
    Mt = abs(T_Nm) * (1 + h / b) / 1.7 if code == "IS456" else 0.0
    ms, mh = abs(moments.get("sagging_Nm", 0.0)), abs(moments.get("hogging_Nm", 0.0))
    ms_, mh_ = ms, mh
    if Mt:  # cl. 41.4.2: equivalent moment, and reversed steel when torsion dominates
        ms_, mh_ = max(ms + Mt, Mt - mh), max(mh + Mt, Mt - ms)
    for tries in range(3):  # allow for a second layer
        s, g = flexure(b, h, d, dc, ms_, fc, fy, code), flexure(b, h, d, dc, mh_, fc, fy, code)
        bot, top = max(s["As"], g["Asc"]), max(g["As"], s["Asc"])
        rb, rt = pick_bars(max(bot, 1e-9), b, c + 0.008), pick_bars(max(top, 1e-9), b, c + 0.008)
        q = max(rb, rt, key=lambda r: (r["layers"], r["diameter_mm"]))
        dn = h - (c + 0.008 + q["diameter_mm"] / 2000 + (q["layers"] - 1) * (q["diameter_mm"] + 25) / 2000)
        if dn >= d - 1e-6 or tries == 2:
            break
        d = dn
    v = shear(
        b,
        h,
        d,
        num(V_N, "shear"),
        num(T_Nm, "torsion"),
        min(rb["area_m2"], rt["area_m2"]),
        fc,
        fyv_Pa or fy,
        code,
        c,
    )
    if v["torsion_long_m2"]:
        half = v["torsion_long_m2"] / 2
        rb, rt = pick_bars(bot + half, b, c + 0.008), pick_bars(top + half, b, c + 0.008)
    need = max(bot / rb["area_m2"], top / rt["area_m2"])
    out |= {
        "effective_depth_m": d,
        "bottom": rb,
        "top": rt,
        "bottom_required_m2": bot,
        "top_required_m2": top,
        "stirrups": v,
        "sagging": s,
        "hogging": g,
        "bar_utilization": need,
        "status": "PASS" if s["ok"] and g["ok"] and v["ok"] else "FAIL",
    }
    return plain({"code": code, **out, "notice": NOTICE})


# --------------------------------------------------------------- columns


def bar_layout(b: float, h: float, cover: float, count: int, dia: float) -> np.ndarray:
    """Perimeter bars as (y, z, area); equal counts on opposite faces."""
    require(count >= 4 and count % 2 == 0, "Column bar count must be even and at least 4")
    e = cover + 0.008 + dia / 2000
    w, t = b - 2 * e, h - 2 * e
    require(w > 0 and t > 0, "Cover too large for the column")
    P = [(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (-w / 2, t / 2)]
    rest = (count - 4) // 2
    nz = min(rest, round(rest * t / (w + t)))
    ny = rest - nz
    for k in range(ny):
        y = -w / 2 + w * (k + 1) / (ny + 1)
        P += [(y, -t / 2), (y, t / 2)]
    for k in range(nz):
        z = -t / 2 + t * (k + 1) / (nz + 1)
        P += [(-w / 2, z), (w / 2, z)]
    return np.array([(y, z, _bar(dia)) for y, z in P])


def interaction_surface(
    b: float,
    h: float,
    bars: np.ndarray,
    fc: float,
    fy: float,
    code: str,
    na: int = 13,
    nx: int = 41,
    nf: int = 24,
) -> dict:
    """Design (N, My, Mz) points for neutral-axis angles 0..90 degrees, compression positive."""
    y = (np.arange(nf) + 0.5) / nf * b - b / 2
    z = (np.arange(nf) + 0.5) / nf * h - h / 2
    Y, Z = (q.ravel() for q in np.meshgrid(y, z))
    dA = b * h / nf**2
    out = np.zeros((na, nx + 2, 3))
    By, Bz, As = bars.T
    Ast = As.sum()
    for i, th in enumerate(np.linspace(0, math.pi / 2, na)):
        c, s = math.cos(th), math.sin(th)
        D = b * s + h * c
        t, tb = D / 2 - (Y * s + Z * c), D / 2 - (By * s + Bz * c)  # depth from the compressed corner
        tb.max()
        xs = np.concatenate([np.linspace(0.02, 1.0, nx - 12) * D, np.geomspace(1.05, 6, 12) * D])
        for j, x in enumerate(xs):
            if code == "ACI318":
                eb = 0.003 * (1 - tb / x)
                a = beta1(fc) * x
                sc = np.clip((a - t) / (D / nf) + 0.5, 0, 1) * 0.85 * fc
                fs = steel_stress(eb, fy, code) - np.where(tb < a, 0.85 * fc, 0)
                et = -eb.min()
                ty = fy / ES
                phi = min(0.9, max(0.65, 0.65 + 0.25 * (et - ty) / 0.003))
            else:
                eu, e2 = 0.0035, 0.002
                top = eu if x <= D else e2 * x / (x - 3 * D / 7)  # pivot at 3/7 depth, strain 0.002
                ec, eb = top * (1 - t / x), top * (1 - tb / x)
                fcd = 0.446 * fc if code == "IS456" else 0.85 * fc / 1.5
                r = np.clip(ec / e2, 0, 1)
                sc = fcd * (2 * r - r * r)
                rb = np.clip(eb / e2, 0, 1)
                fs = steel_stress(eb, fy, code) - fcd * (2 * rb - rb * rb)
                phi = 1.0
            F, G = sc * dA, fs * As
            out[i, j + 1] = phi * (F.sum() + G.sum()), phi * (F @ Z + G @ Bz), phi * (F @ Y + G @ By)
        ten = {"IS456": 0.87 * fy, "ACI318": 0.9 * fy, "EC2": fy / 1.15}[code]
        out[i, 0] = -ten * Ast, 0, 0
        g = b * h - Ast
        P0 = {
            "IS456": 0.446 * fc * g + 0.75 * fy * Ast,
            "ACI318": 0.65 * (0.85 * fc * g + fy * Ast),
            "EC2": 0.85 * fc / 1.5 * g + min(fy / 1.15, ES * 0.002) * Ast,
        }[code]
        out[i, -1] = max(P0, out[i, -2, 0]), 0, 0
    cap = {"ACI318": 0.8 * out[0, -1, 0]}.get(code, out[0, -1, 0])
    return {"points": out, "N_max": float(cap), "N_min": float(out[0, 0, 0])}


def surface_capacity(sf: dict, N: float, My: float, Mz: float) -> float:
    """Moment strength at axial force ``N`` along the direction of ``(My, Mz)``."""
    P = sf["points"]
    if N >= sf["N_max"] or N <= sf["N_min"]:
        return 0.0
    M = math.hypot(My, Mz)
    u = np.array([abs(My), abs(Mz)]) / M if M > 0 else np.array([1.0, 0.0])
    ring = np.zeros((len(P), 2))
    for i, q in enumerate(P):
        best = np.zeros(2)
        for j in np.flatnonzero((q[:-1, 0] - N) * (q[1:, 0] - N) <= 0):
            dN = q[j + 1, 0] - q[j, 0]
            f = (N - q[j, 0]) / dN if abs(dN) > 1e-9 else 0.0
            v = q[j, 1:] + f * (q[j + 1, 1:] - q[j, 1:])
            if v @ v > best @ best:
                best = v
        ring[i] = best
    cr = ring[:, 0] * u[1] - ring[:, 1] * u[0]  # sign change where the ray crosses the ring
    cap = 0.0
    for i in range(len(ring) - 1):
        if cr[i] * cr[i + 1] <= 0:
            f = cr[i] / (cr[i] - cr[i + 1]) if cr[i] != cr[i + 1] else 0.0
            cap = max(cap, float((ring[i] + f * (ring[i + 1] - ring[i])) @ u))
    if cap == 0.0:  # round-off can leave the ray just outside the first or last neutral-axis angle
        th = math.atan2(u[1], u[0])
        end = [math.atan2(abs(q[1]), abs(q[0])) for q in (ring[0], ring[-1])]
        cap = float(np.linalg.norm(ring[0 if abs(th - end[0]) < abs(th - end[1]) else -1]))
    return cap


def surface_ratio(sf: dict, N: float, My: float, Mz: float) -> float:
    """Moment utilisation at constant axial force along the applied direction."""
    base = N / sf["N_max"] if N > 0 else N / sf["N_min"]
    if N >= sf["N_max"] or N <= sf["N_min"]:
        return float(base) + 1e-9
    M = math.hypot(My, Mz)
    return float(max(M / max(surface_capacity(sf, N, My, Mz), 1e-9) if M >= 1e-6 else 0.0, base))


def slender_moments(
    N: float,
    M: np.ndarray,
    b: float,
    h: float,
    le: tuple,
    L: float,
    bars: np.ndarray,
    fc: float,
    fy: float,
    code: str,
    sf: dict,
) -> tuple:
    """Design moments (My, Mz) including minimum eccentricity and second-order effects."""
    out, info = [], []
    for ax, (D, lx) in enumerate(((h, le[0]), (b, le[1]))):
        m = abs(M[ax])
        r = lx / D
        add = 0.0
        if N > 0:
            if code == "IS456":  # cl. 25.4, 39.7
                em = max(L / 500 + D / 30, 0.02)
                if r > 12:
                    Pb = sf["points"][0 if ax == 0 else -1]
                    nb = Pb[np.argmax(Pb[:, 1 + ax]), 0]
                    k = min(1.0, max(0.0, (sf["N_max"] - N) / max(sf["N_max"] - nb, 1.0)))
                    add = N * D / 2000 * r * r * k
                m = max(m, N * em) + add
            elif code == "ACI318":  # 6.6.4.5, non-sway magnifier
                m = max(m, N * (0.0152 + 0.03 * D))
                if lx / (0.3 * D) > 22:
                    I = (b * h**3 if ax == 0 else h * b**3) / 12
                    EI = 0.4 * 4700e6 * math.sqrt(fc / 1e6) * I / 1.6
                    Pc = math.pi**2 * EI / lx**2
                    require(N < 0.75 * Pc, "Column buckles: enlarge the section or reduce its effective length")
                    add = m * (1 / (1 - N / (0.75 * Pc)) - 1)
                    m += add
            else:  # EN 1992-1-1 6.1(4), 5.2, 5.8.8 nominal curvature
                m = max(m + N * lx / 400, N * max(D / 30, 0.02))
                fcd, fyd = fc / 1.5, fy / 1.15
                As, Ac = bars[:, 2].sum(), b * h
                n, w = N / (Ac * fcd), As * fyd / (Ac * fcd)
                lam = lx / (D / math.sqrt(12))
                if lam > 20 * 0.7 * math.sqrt(1 + 2 * w) * 0.7 / math.sqrt(max(n, 1e-6)):
                    ph = max(1.0, 1 + (0.35 + fc / 200e6 - lam / 150) * 1.5)
                    kr = min(1.0, max(0.0, (1 + w - n) / (1 + w - 0.4)))
                    d = float(bars[:, 1 - ax].max() + D / 2)
                    add = N * kr * ph * fyd / ES / (0.45 * d) * lx**2 / 10
                    m += add
        out.append(m)
        info.append({"slenderness": r, "added_moment_Nm": add})
    return out, info


def column_section(
    b_m: float,
    h_m: float,
    cover_m: float,
    count: int,
    diameter_mm: float,
    fck_Pa: float,
    fy_Pa: float,
    loads: list,
    length_m: float = 3.0,
    ky: float = 1.0,
    kz: float = 1.0,
    code: str = "IS456",
) -> dict:
    """Check a rectangular column for [N, My, Mz] sets, compression positive."""
    _code(code)
    b, h = num(b_m, "width", 0.15, 5), num(h_m, "depth", 0.15, 5)
    c, fc, fy = (
        num(cover_m, "cover", 0.02, 0.15),
        num(fck_Pa, "concrete strength", 1e7, 1e8),
        num(fy_Pa, "fy", 2e8, 7e8),
    )
    L = num(length_m, "length", 0.3, 60)
    bars = bar_layout(b, h, c, integer(count, "bar count", 4, 100), num(diameter_mm, "bar size", 8, 50))
    sf = interaction_surface(b, h, bars, fc, fy, code)
    rows = []
    for q in items(loads, "loads", 5000, 1):
        N, My, Mz = (num(v, "column action") for v in q)
        M, info = slender_moments(N, np.array([My, Mz]), b, h, (ky * L, kz * L), L, bars, fc, fy, code, sf)
        if code == "IS456" and N > 0 and My == 0 and Mz == 0:
            M[1 if N * max(L / 500 + b / 30, 0.02) / b < N * max(L / 500 + h / 30, 0.02) / h else 0] = 0.0
        rows.append(
            {
                "N_N": N,
                "My_design_Nm": M[0],
                "Mz_design_Nm": M[1],
                "utilization": surface_ratio(sf, N, *M),
                "second_order": info,
            }
        )
    pt = float(bars[:, 2].sum() / (b * h))
    lim = {"IS456": (0.008, 0.06), "ACI318": (0.01, 0.08), "EC2": (0.002, 0.04)}[code]
    u = max(r["utilization"] for r in rows)
    link = max(6.0, math.ceil(diameter_mm / 4 / 2) * 2) if code != "ACI318" else (10.0 if diameter_mm <= 32 else 12.0)
    sp = (
        min(b, h, 16 * diameter_mm / 1000, 0.3)
        if code == "IS456"
        else (
            min(16 * diameter_mm / 1000, 48 * link / 1000, b, h)
            if code == "ACI318"
            else min(20 * diameter_mm / 1000, b, h, 0.4)
        )
    )
    return plain(
        {
            "code": code,
            "steel_ratio": pt,
            "steel_ratio_ok": lim[0] <= pt <= lim[1],
            "utilization": u,
            "loads": rows,
            "N_max_N": sf["N_max"],
            "M0_y_Nm": _at(sf, 0, 1),
            "M0_z_Nm": _at(sf, -1, 2),
            "ties": {"diameter_mm": link, "spacing_m": math.floor(sp / 0.025) * 0.025},
            "interaction_y": sf["points"][0][:, [0, 1]],
            "interaction_z": sf["points"][-1][:, [0, 2]],
            "status": "PASS" if u <= 1 and lim[0] <= pt <= lim[1] else "FAIL",
            "notice": NOTICE,
        }
    )


def _at(sf: dict, row: int, comp: int) -> float:
    q = sf["points"][row]
    for j in range(len(q) - 1):
        if q[j, 0] <= 0 <= q[j + 1, 0]:
            f = -q[j, 0] / (q[j + 1, 0] - q[j, 0])
            return float(q[j, comp] + f * (q[j + 1, comp] - q[j, comp]))
    return 0.0


def design_column(
    b: float,
    h: float,
    cover: float,
    fc: float,
    fy: float,
    loads: list,
    L: float,
    ky: float,
    kz: float,
    code: str,
) -> dict:
    """Lightest perimeter bar arrangement satisfying every load set."""
    opts = sorted({(n, q) for q in (12, 16, 20, 25, 32) for n in range(4, 33, 2)}, key=lambda r: r[0] * _bar(r[1]))
    lo = {"IS456": 0.008, "ACI318": 0.01, "EC2": 0.002}[code]
    hi = 0.04
    # Only the extreme load sets are worth checking at every trial.
    A = np.array(loads, float)
    keep = set()
    for k in range(3):
        keep |= {int(A[:, k].argmin()), int(A[:, k].argmax())}
    keep |= set(np.argsort(-(np.abs(A[:, 1]) / h + np.abs(A[:, 2]) / b))[:6].tolist())
    keep |= set(np.argsort(-(np.abs(A[:, 1]) / h + np.abs(A[:, 2]) / b - 0.2 * A[:, 0]))[:4].tolist())
    few = [loads[i] for i in sorted(keep)]
    last = None
    for n, q in opts:
        r = n * _bar(q) / (b * h)
        if not lo <= r <= hi:
            continue
        e = 2 * (cover + 0.008) + q / 1000
        per = 2 * (b + h - 2 * e)
        if per / n > 0.3 or per / n < 2.2 * q / 1000 + 0.02:
            continue
        try:
            last = column_section(b, h, cover, n, q, fc, fy, few, L, ky, kz, code)
            if last["utilization"] <= 1:
                last = column_section(b, h, cover, n, q, fc, fy, loads, L, ky, kz, code)
        except ModelError:
            continue
        if last["status"] == "PASS":
            return {**last, "bars": {"count": n, "diameter_mm": q}}
    if last is None:
        return {
            "status": "FAIL",
            "utilization": 9.99,
            "reason": "No permitted bar arrangement fits this section",
        }
    return {**last, "bars": {"count": n, "diameter_mm": q}, "status": "FAIL"}


def column_shear(
    b: float,
    h: float,
    cover: float,
    bars: dict,
    actions: np.ndarray,
    fc: float,
    fyv: float,
    ties: dict,
    code: str,
) -> dict:
    """Shear and torsion of a rectangular column for rows ``[N, Vy, Vz, T]`` (compression positive); updates the ties."""
    dia, s = float(ties["diameter_mm"]), float(ties["spacing_m"])
    lay = bar_layout(b, h, cover, bars["count"], bars["diameter_mm"])
    worst, ok, need, clause = 0.0, True, 0.0, ""
    Ag = b * h
    for N, Vy, Vz, T in np.unique(np.round(np.asarray(actions, float), -1), axis=0):
        part = []
        for V, w, D, col in ((Vz, b, h, 1), (Vy, h, b, 0)):
            e = cover + 0.008 + bars["diameter_mm"] / 2000
            d = D - e
            As = float(lay[lay[:, col] > D / 2 - e - 1e-6, 2].sum())
            # Compression helps (IS 456 40.2.2); net tension removes concrete strength.
            k = min(1 + 3 * max(N, 0) / (Ag * fc), 1.5) if code == "IS456" else 1.0
            if N < 0:
                k = max(0.0, 1 + N / (3.5e6 * Ag))
            r = shear(w, D, d, abs(V), abs(T), As, fc, fyv, code, cover, factor=k)
            ok = ok and r["ok"]
            part.append(abs(V) / r["max_strength_N"])
            clause = r["clause"]
            if r["asv_required_m2_per_m"] > 0:
                need = max(need, r["asv_required_m2_per_m"], r["asv_min_m2_per_m"])
        both = math.hypot(*part) if code != "ACI318" else max(max(part), sum(part) / 1.5)
        worst = max(worst, both)
    if need > 0:
        for q in sorted({dia, 8.0, 10.0, 12.0, 16.0}):
            if q >= dia:
                t = min(s, math.floor(2 * _bar(q) / need / 0.01) * 0.01)
                if t >= 0.075 or q == 16.0:
                    dia, s = q, t
                    break
    ok = ok and worst <= 1 and s >= 0.05
    return {
        "maximum_strength_utilization": worst,
        "ties_required_m2_per_m": need,
        "ties": {"diameter_mm": dia, "spacing_m": max(s, 0.05)},
        "clause": clause,
        "status": "PASS" if ok else "FAIL",
    }


# --------------------------------------------------------------- slabs and footings


def wood_armer(Mx: float, My: float, Mxy: float) -> dict:
    """Design moments per unit width for orthogonal bottom and top bars."""
    t = abs(Mxy)
    bx, by = Mx + t, My + t
    if bx < 0 and by < 0:
        bx = by = 0.0
    elif bx < 0:
        bx, by = 0.0, My + (Mxy * Mxy / abs(Mx) if Mx else 0.0)
    elif by < 0:
        by, bx = 0.0, Mx + (Mxy * Mxy / abs(My) if My else 0.0)
    tx, ty = Mx - t, My - t
    if tx > 0 and ty > 0:
        tx = ty = 0.0
    elif tx > 0:
        tx, ty = 0.0, My - (Mxy * Mxy / abs(Mx) if Mx else 0.0)
    elif ty > 0:
        ty, tx = 0.0, Mx - (Mxy * Mxy / abs(My) if My else 0.0)
    return {
        "bottom_x": max(bx, 0.0),
        "bottom_y": max(by, 0.0),
        "top_x": max(-tx, 0.0),
        "top_y": max(-ty, 0.0),
    }


def slab_strip(t: float, cover: float, m: float, fc: float, fy: float, code: str) -> dict:
    """Bars for moment ``m`` per metre width."""
    d = t - cover - 0.006
    try:
        r = flexure(1.0, t, d, cover + 0.006, m, fc, fy, code)
    except (ModelError, ValueError):
        return {"status": "FAIL", "required_m2_per_m": None}
    mn = {"IS456": 0.0012, "ACI318": 0.0018, "EC2": 0.0013}[code] * t
    need = max(r["As_required_m2"], mn)
    best = None
    for q in (8, 10, 12, 16, 20):
        s = math.floor(min(_bar(q) / need, 3 * d, 0.3) / 0.025 + 1e-9) * 0.025
        if s >= 0.1:
            best = q, s
            break
    return {
        "required_m2_per_m": need,
        "diameter_mm": best[0] if best else None,
        "spacing_m": best[1] if best else None,
        "status": "PASS" if best and not r["doubly"] else "FAIL",
    }


def isolated_footing(
    column_b_m: float,
    column_h_m: float,
    loads: list,
    bearing_Pa: float,
    fck_Pa: float,
    fy_Pa: float,
    code: str = "IS456",
    load_factor: float = 1.5,
    cover_m: float = 0.05,
    depth_m: float | None = None,
    unit_weight: float = 25000.0,
    aspect: float = 1.0,
    soil_cover_Pa: float = 0.0,
    friction: float = 0.45,
    allow_uplift: bool = False,
) -> dict:
    """Size a pad footing for service [N, Mx, My, Hx, Hy] and design it for factored pressure."""
    _code(code)
    cb, ch = num(column_b_m, "column width", 0.1, 5), num(column_h_m, "column depth", 0.1, 5)
    q0, fc, fy = (
        num(bearing_Pa, "bearing", 1e4, 1e7),
        num(fck_Pa, "fck", 1e7, 1e8),
        num(fy_Pa, "fy", 2e8, 7e8),
    )
    LF, asp = num(load_factor, "load factor", 1, 2), num(aspect, "aspect", 0.4, 2.5)
    P = np.array([[num(v, "footing load") for v in r] for r in items(loads, "loads", 500, 1)])
    require(P.shape[1] == 5 and np.all(P[:, 0] > 0), "Each load is [N, Mx, My, Hx, Hy] with N in compression")
    D = depth_m or max(0.3, 0.25 * math.sqrt(P[:, 0].max() / q0))
    D = math.ceil(D / 0.05) * 0.05

    def pressures(B: float, L: float, D: float) -> tuple:
        W = B * L * (D * unit_weight + soil_cover_Pa)
        N = P[:, 0] + W
        ex, ey = (np.abs(P[:, 2]) + np.abs(P[:, 3]) * D) / N, (np.abs(P[:, 1]) + np.abs(P[:, 4]) * D) / N
        mid = N / (B * L)
        hi, lo = mid * (1 + 6 * ex / B + 6 * ey / L), mid * (1 - 6 * ex / B - 6 * ey / L)
        # With partial contact the straight-line peak is too low: use the effective area instead.
        area = np.maximum(B - 2 * ex, 1e-6) * np.maximum(L - 2 * ey, 1e-6)
        return np.where(lo < 0, np.maximum(hi, N / area), hi), lo, N, ex, ey

    def stability(B: float, L: float, N: np.ndarray, ex: np.ndarray, ey: np.ndarray) -> tuple:
        H = np.hypot(P[:, 3], P[:, 4])
        s = np.min(np.where(H > 0, friction * N / np.maximum(H, 1e-9), 99.0))
        t = min(np.min(B / 2 / np.maximum(ex, 1e-9)), np.min(L / 2 / np.maximum(ey, 1e-9)), 99.0)
        return min(float(s), 99.0), float(t)

    B = math.ceil(max(cb + 0.3, math.sqrt(P[:, 0].max() / q0 / asp)) / 0.05) * 0.05
    for _ in range(4000):
        L = math.ceil(max(B * asp, ch + 0.3) / 0.05) * 0.05
        hi, lo, N, ex, ey = pressures(B, L, D)
        slide, over = stability(B, L, N, ex, ey)
        if hi.max() <= q0 and (allow_uplift or lo.min() >= 0) and slide >= 1.5 and over >= 1.5:
            ok, checks = _footing_strength(P, B, L, D, cb, ch, cover_m, fc, fy, code, LF)
            if ok:
                break
            if depth_m:
                raise ModelError("The given footing depth fails in shear")
            D = round(D + 0.05, 3)
            require(D <= 5, "Footing deeper than 5 m")
            continue
        B = round(B + 0.05, 3)
        require(B <= 40, "Footing larger than 40 m; use a raft or piles")
    return plain(
        {
            "code": code,
            "B_m": B,
            "L_m": L,
            "depth_m": D,
            "max_pressure_Pa": hi.max(),
            "min_pressure_Pa": lo.min(),
            "bearing_utilization": hi.max() / q0,
            "sliding_factor": slide,
            "overturning_factor": over,
            **checks,
            "concrete_m3": B * L * D,
            "full_contact": bool(lo.min() >= 0),
            "status": "PASS",
            "notice": NOTICE,
        }
    )


def _footing_strength(
    P: np.ndarray,
    B: float,
    L: float,
    D: float,
    cb: float,
    ch: float,
    cover: float,
    fc: float,
    fy: float,
    code: str,
    LF: float,
) -> tuple:
    d = D - cover - 0.016
    if d <= 0.1:
        return False, {}
    N = P[:, 0]
    # Net upward pressure at the most loaded edge, uniform over the strip: conservative.
    ex, ey = (np.abs(P[:, 2]) + np.abs(P[:, 3]) * D) / N, (np.abs(P[:, 1]) + np.abs(P[:, 4]) * D) / N
    part = ex / B + ey / L > 1 / 6
    eff = N / (np.maximum(B - 2 * ex, 0.2 * B) * np.maximum(L - 2 * ey, 0.2 * L))
    q = LF * np.maximum(
        np.where(part, eff, 0.0),
        N / (B * L)
        + 6 * (np.abs(P[:, 2]) + np.abs(P[:, 3]) * D) / (L * B * B)
        + 6 * (np.abs(P[:, 1]) + np.abs(P[:, 4]) * D) / (B * L * L),
    )
    qu = float(q.max())
    ax, ay = (B - cb) / 2, (L - ch) / 2
    mx, my = qu * ax * ax / 2, qu * ay * ay / 2
    sx, sy = slab_strip(D, cover, mx, fc, fy, code), slab_strip(D, cover + 0.012, my, fc, fy, code)
    if "FAIL" in (sx["status"], sy["status"]):
        return False, {}
    pt = 100 * min(_bar(s["diameter_mm"]) / s["spacing_m"] for s in (sx, sy)) / d
    v1 = qu * max(ax - d, ay - d, 0) / d
    u = 2 * (cb + ch + 2 * d)
    Vp = LF * N.max() - LF * N.max() / (B * L) * (cb + d) * (ch + d)
    f = fc / 1e6
    bc = min(cb, ch) / max(cb, ch)
    if code == "IS456":
        r1 = v1 / tau_c(pt, fc)
        r2 = Vp / (u * d) / (min(1.0, 0.5 + bc) * 0.25e6 * math.sqrt(f))
    elif code == "ACI318":
        ls = min(1.0, math.sqrt(2 / (1 + d / 0.254)))
        r1 = v1 / (0.75e6 * 0.66 * ls * (pt / 100) ** (1 / 3) * math.sqrt(f))
        vc = min(0.33, 0.17 * (1 + 2 * bc), 0.083 * (2 + 40 * d / u)) * ls * math.sqrt(f)
        r2 = Vp / (u * d) / (0.75e6 * vc)
    else:
        k = min(2.0, 1 + math.sqrt(0.2 / d))
        vr = max(0.12 * k * (pt * f) ** (1 / 3), 0.035 * k**1.5 * math.sqrt(f)) * 1e6
        r1 = v1 / vr
        r2 = 0.0
        for a in np.linspace(0.5, 2.0, 7) * d:  # 6.4.4(2): perimeters inside 2d
            ua = 2 * (cb + ch) + 2 * math.pi * a
            Aa = cb * ch + 2 * a * (cb + ch) + math.pi * a * a
            if a < min(ax, ay):
                r2 = max(r2, 1.15 * (LF * N.max()) * max(0, 1 - Aa / (B * L)) / (ua * d) / (vr * 2 * d / a))
    return max(r1, r2) <= 1, {
        "factored_edge_pressure_Pa": qu,
        "one_way_shear_utilization": r1,
        "punching_utilization": r2,
        "bars_x": sx,
        "bars_y": sy,
        "effective_depth_m": d,
    }


# --------------------------------------------------------------- whole model

CD = (
    "code",
    "strength",
    "cover_m",
    "cover_column_m",
    "fck_Pa",
    "fy_Pa",
    "fyv_Pa",
    "ky",
    "kz",
    "analysis",
    "beams",
    "columns",
    "slabs",
    "footings",
)


def physical_lengths(m: object) -> np.ndarray:
    """Full length of the beam or column to which every member piece belongs."""
    L = m.L.astype(float).copy()
    for seg in m.raw.get("physical", {}).values():
        es = [m.mix[k] for k in seg if k in m.mix]
        if es:
            L[es] = float(m.L[es].sum())
    return L


def concrete_design(model: dict) -> dict:
    """Design all rectangular concrete beams and columns and the plates of a model."""
    d = obj(model.get("design") or {}, CD, (), "design")
    code = _code(d.get("code", "IS456"))
    A, res, summary, _ = run_analysis(model, d.get("analysis"))
    m = A.m
    base = lambda n: n[:-3] if n.endswith(("(+)", "(-)")) else n
    names = d.get("strength") or list(m.combos or m.cases)
    use = [r for r in res if base(r["id"]) in names]
    require(use, "No strength combinations")
    fc, fy = num(d.get("fck_Pa", 25e6), "fck", 1e7, 1e8), num(d.get("fy_Pa", 500e6), "fy", 2e8, 7e8)
    fyv = num(d.get("fyv_Pa", fy), "stirrup yield", 2e8, 7e8)
    cv, cc = num(d.get("cover_m", 0.03), "cover", 0.015, 0.1), num(d.get("cover_column_m", 0.04), "cover", 0.02, 0.1)
    beams, cols, vol, steel, skipped = [], [], 0.0, 0.0, []
    cache: dict = {}
    whole = physical_lengths(m)
    for e, k in enumerate(m.mids):
        s = m.secs[m.msec[e]]
        if s.get("shape") != "RECT":
            why = (
                "circular concrete section is not covered"
                if s.get("shape") == "CIRC"
                else "no rectangular concrete profile"
                if s.get("shape") is None
                else "steel profile"
            )
            skipped.append({"member": k, "reason": why})
            continue
        b, h, L = s["b"], s["h"], float(m.L[e])
        S = np.stack([r["S"][e] for r in use]).astype(float)
        vol += b * h * L
        if abs(m.E[e, 0, m.up]) > 0.7:
            loads = [
                [float(-S[i, q, 0]), float(S[i, q, 4]), float(S[i, q, 5])]
                for i in range(len(S))
                for q in sorted(
                    {
                        0,
                        NSM,
                        S.shape[1] - 1,
                        int(np.abs(S[i, :, 4]).argmax()),
                        int(np.abs(S[i, :, 5]).argmax()),
                        int(np.hypot(S[i, :, 4] / h, S[i, :, 5] / b).argmax()),
                    }
                )
            ]
            r = design_column(b, h, cc, fc, fy, loads, float(whole[e]), d.get("ky", 1.0), d.get("kz", 1.0), code)
            if "bars" in r:
                act = [[-S[i, :, 0].max(), *np.abs(S[i, :, 1:4]).max(0)] for i in range(len(S))]
                v = column_shear(b, h, cc, r["bars"], act, fc, fyv, r["ties"], code)
                r["ties"] = v.pop("ties")
                r["shear"] = v
                if v["status"] == "FAIL":
                    r["status"] = "FAIL"
                w = (
                    r["bars"]["count"]
                    * _bar(r["bars"]["diameter_mm"])
                    * (L + 50 * r["bars"]["diameter_mm"] / 1000)
                    * 7850
                )
                t = r["ties"]
                w += (L / t["spacing_m"] + 1) * 2 * (b + h - 4 * cc + 0.1) * _bar(t["diameter_mm"]) * 7850
                steel += w
                r["steel_kg"] = w
            cols.append(
                {
                    "member": k,
                    "size_m": [b, h],
                    "length_m": float(whole[e]),
                    "piece_length_m": L,
                    **{q: v for q, v in r.items() if q not in ("loads", "notice", "interaction_y", "interaction_z")},
                }
            )
            continue
        sg = 1.0 if m.E[e, 2, m.up] >= 0 else -1.0
        sag = -sg * S[:, :, 4]
        zones = []
        ns = S.shape[1]
        for z, q in (
            ("left", range(0, ns // 3 + 1)),
            ("middle", range(ns // 3, ns - ns // 3)),
            ("right", range(ns - ns // 3 - 1, ns)),
        ):
            q = list(q)
            raw = (
                max(sag[:, q].max(), 0),
                max(-sag[:, q].min(), 0),
                np.abs(S[:, q, 2]).max(),
                np.abs(S[:, q, 3]).max(),
            )
            a = tuple(math.ceil(float(v) / 10) * 10.0 for v in raw)
            key = (b, h, a)
            if key not in cache:
                try:
                    cache[key] = beam_section(
                        b, h, cv, {"sagging_Nm": a[0], "hogging_Nm": a[1]}, a[2], a[3], fc, fy, code, fyv
                    )
                except (ModelError, ValueError) as ex:
                    cache[key] = {"status": "FAIL", "reason": str(ex)}
            r = cache[key]
            zones.append(
                {
                    "zone": z,
                    "sagging_Nm": a[0],
                    "hogging_Nm": a[1],
                    "shear_N": a[2],
                    "torsion_Nm": a[3],
                    **{q: r[q] for q in ("status", "bottom", "top", "stirrups", "reason") if q in r},
                }
            )
            if "bottom" in r:
                w = (r["bottom"]["area_m2"] + r["top"]["area_m2"]) * (L / 3 + 0.3) * 7850
                w += (
                    L
                    / 3
                    / r["stirrups"]["spacing_m"]
                    * 2
                    * (b + h - 4 * cv + 0.1)
                    * _bar(r["stirrups"]["stirrup_mm"])
                    * 7850
                )
                steel += w
        side = np.abs(S[:, :, 5]).max()
        note = []
        if side > 0.05 * max(np.abs(S[:, :, 4]).max(), 1.0):
            note.append("lateral bending present and not designed; check separately")
        if np.abs(S[:, :, 0]).max() > 0.1 * fc * b * h:
            note.append("axial force exceeds 0.1 fck A; design as a beam-column")
        de = h - cv - 0.018
        pinned = [bool(m.rel[e, 6 * q + 4]) for q in (0, 1)]
        basic = 20.0 if all(pinned) else 26.0
        beams.append(
            {
                "member": k,
                "size_m": [b, h],
                "length_m": float(whole[e]),
                "piece_length_m": L,
                "zones": zones,
                "notes": note,
                "span_depth": float(whole[e]) / de,
                "span_depth_basic_limit": basic,
                "span_depth_flag": "within basic limit" if whole[e] / de <= basic else "calculate deflection",
                "status": ("FAIL" if any(z["status"] == "FAIL" for z in zones) else "REVIEW" if note else "PASS"),
            }
        )
    slabs = _slabs(A, use, d, fc, fy, code, cv) if len(m.pids) else []
    require(beams or cols or slabs, "No RECT concrete sections or plates to design")
    al = [*beams, *cols, *slabs]
    return plain(
        {
            "code": code,
            "beams": beams,
            "columns": cols,
            "slabs": slabs,
            "failures": sum(r["status"] == "FAIL" for r in al),
            "frame_concrete_m3": vol,
            "frame_steel_kg": steel,
            "summary": summary,
            "not_checked": skipped,
            "warnings": [
                *([f"{len(skipped)} members were not checked; see not_checked"] if skipped else []),
                *(
                    [
                        "Column effective length factors are 1.0. Set ky and kz, or use second_order, for frames that sway"
                    ]
                    if cols and not summary["second_order"] and "ky" not in d and "kz" not in d
                    else []
                ),
            ],
            "notice": NOTICE,
        }
    )


NSM = 5


def _slabs(A: object, use: list, d: dict, fc: float, fy: float, code: str, cover: float) -> list:
    m = A.m
    P = []
    for r in use:
        q, a = A.respond(r, A.plate_actions)
        if not r.get("spectrum"):
            P.append(q)
        elif not r["id"].endswith("(-)"):  # both senses are covered by the sign sets
            # Spectral moments carry no common sign, so every combination of signs is designed.
            for sx in (1, -1):
                for sy in (1, -1):
                    for st in (1, -1):
                        P.append(q + a * np.array([1, 1, 1, sx, sy, st]))
    P = np.stack(P)
    out = []
    for e, k in enumerate(m.pids):
        w = [wood_armer(*P[c, e, 3:6]) for c in range(len(P))]
        big = {q: max(x[q] for x in w) for q in w[0]}
        bars = {q: slab_strip(float(m.pthk[e]), cover, v, fc, fy, code) for q, v in big.items()}
        out.append(
            {
                "plate": k,
                "thickness_m": m.pthk[e],
                "design_moments_Nm_per_m": big,
                "bars": bars,
                "status": "FAIL" if any(b["status"] == "FAIL" for b in bars.values()) else "PASS",
            }
        )
    return out
