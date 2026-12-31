"""Rolled and built-up steel section library with computed design properties.

Only outline dimensions and nominal mass are stored; every design property is
calculated. The nominal mass is used as an independent check of the geometry.
Axis convention: local x along the member, y-y is the major bending axis
(section depth along local z), z-z is the minor axis. SI units.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

from kernels.structures.schema import ModelError, num, require

RHO = 7850.0

# name: depth, flange width, web, flange (mm), nominal mass (kg/m)
ISMB = {
    100: (75, 4.0, 7.2, 11.5),
    125: (75, 4.4, 7.6, 13.0),
    150: (80, 4.8, 7.6, 14.9),
    175: (90, 5.5, 8.6, 19.3),
    200: (100, 5.7, 10.8, 25.4),
    225: (110, 6.5, 11.8, 31.2),
    250: (125, 6.9, 12.5, 37.3),
    300: (140, 7.5, 12.4, 44.2),
    350: (140, 8.1, 14.2, 52.4),
    400: (140, 8.9, 16.0, 61.6),
    450: (150, 9.4, 17.4, 72.4),
    500: (180, 10.2, 17.2, 86.9),
    550: (190, 11.2, 19.3, 103.7),
    600: (210, 12.0, 20.8, 122.6),
}
ISMC = {
    75: (40, 4.4, 7.3, 6.8),
    100: (50, 4.7, 7.5, 9.2),
    125: (65, 5.0, 8.1, 12.7),
    150: (75, 5.4, 9.0, 16.4),
    175: (75, 5.7, 10.2, 19.1),
    200: (75, 6.1, 11.4, 22.1),
    225: (80, 6.4, 12.4, 25.9),
    250: (80, 7.1, 14.1, 30.4),
    300: (90, 7.6, 13.6, 35.8),
    350: (100, 8.1, 13.5, 42.1),
    400: (100, 8.6, 15.3, 49.4),
}
# European: depth, width, web, flange, root radius (mm), mass
IPE = {
    80: (80, 46, 3.8, 5.2, 5, 6.0),
    100: (100, 55, 4.1, 5.7, 7, 8.1),
    120: (120, 64, 4.4, 6.3, 7, 10.4),
    140: (140, 73, 4.7, 6.9, 7, 12.9),
    160: (160, 82, 5.0, 7.4, 9, 15.8),
    180: (180, 91, 5.3, 8.0, 9, 18.8),
    200: (200, 100, 5.6, 8.5, 12, 22.4),
    220: (220, 110, 5.9, 9.2, 12, 26.2),
    240: (240, 120, 6.2, 9.8, 15, 30.7),
    270: (270, 135, 6.6, 10.2, 15, 36.1),
    300: (300, 150, 7.1, 10.7, 15, 42.2),
    330: (330, 160, 7.5, 11.5, 18, 49.1),
    360: (360, 170, 8.0, 12.7, 18, 57.1),
    400: (400, 180, 8.6, 13.5, 21, 66.3),
    450: (450, 190, 9.4, 14.6, 21, 77.6),
    500: (500, 200, 10.2, 16.0, 21, 90.7),
    550: (550, 210, 11.1, 17.2, 24, 106.0),
    600: (600, 220, 12.0, 19.0, 24, 122.0),
}
HEA = {
    100: (96, 100, 5, 8, 12, 16.7),
    120: (114, 120, 5, 8, 12, 19.9),
    140: (133, 140, 5.5, 8.5, 12, 24.7),
    160: (152, 160, 6, 9, 15, 30.4),
    180: (171, 180, 6, 9.5, 15, 35.5),
    200: (190, 200, 6.5, 10, 18, 42.3),
    220: (210, 220, 7, 11, 18, 50.5),
    240: (230, 240, 7.5, 12, 21, 60.3),
    260: (250, 260, 7.5, 12.5, 24, 68.2),
    280: (270, 280, 8, 13, 24, 76.4),
    300: (290, 300, 8.5, 14, 27, 88.3),
    320: (310, 300, 9, 15.5, 27, 97.6),
    340: (330, 300, 9.5, 16.5, 27, 105.0),
    360: (350, 300, 10, 17.5, 27, 112.0),
    400: (390, 300, 11, 19, 27, 125.0),
}
HEB = {
    100: (100, 100, 6, 10, 12, 20.4),
    120: (120, 120, 6.5, 11, 12, 26.7),
    140: (140, 140, 7, 12, 12, 33.7),
    160: (160, 160, 8, 13, 15, 42.6),
    180: (180, 180, 8.5, 14, 15, 51.2),
    200: (200, 200, 9, 15, 18, 61.3),
    220: (220, 220, 9.5, 16, 18, 71.5),
    240: (240, 240, 10, 17, 21, 83.2),
    260: (260, 260, 10, 17.5, 24, 93.0),
    280: (280, 280, 10.5, 18, 24, 103.0),
    300: (300, 300, 11, 19, 27, 117.0),
    320: (320, 300, 11.5, 20.5, 27, 127.0),
    340: (340, 300, 12, 21.5, 27, 134.0),
    360: (360, 300, 12.5, 22.5, 27, 142.0),
    400: (400, 300, 13.5, 24, 27, 155.0),
}
HEA |= {
    450: (440, 300, 11.5, 21, 27, 140.0),
    500: (490, 300, 12, 23, 27, 155.0),
    550: (540, 300, 12.5, 24, 27, 166.0),
    600: (590, 300, 13, 25, 27, 178.0),
    650: (640, 300, 13.5, 26, 27, 190.0),
    700: (690, 300, 14.5, 27, 27, 204.0),
    800: (790, 300, 15, 28, 30, 224.0),
    900: (890, 300, 16, 30, 30, 252.0),
    1000: (990, 300, 16.5, 31, 30, 272.0),
}
HEB |= {
    450: (450, 300, 14, 26, 27, 171.0),
    500: (500, 300, 14.5, 28, 27, 187.0),
    550: (550, 300, 15, 29, 27, 199.0),
    600: (600, 300, 15.5, 30, 27, 212.0),
    650: (650, 300, 16, 31, 27, 225.0),
    700: (700, 300, 17, 32, 27, 241.0),
    800: (800, 300, 17.5, 33, 30, 262.0),
    900: (900, 300, 18.5, 35, 30, 291.0),
    1000: (1000, 300, 19, 36, 30, 314.0),
}
HEM = {
    100: (120, 106, 12, 20, 12, 41.8),
    120: (140, 126, 12.5, 21, 12, 52.1),
    140: (160, 146, 13, 22, 12, 63.2),
    160: (180, 166, 14, 23, 15, 76.2),
    180: (200, 186, 14.5, 24, 15, 88.9),
    200: (220, 206, 15, 25, 18, 103.0),
    220: (240, 226, 15.5, 26, 18, 117.0),
    240: (270, 248, 18, 32, 21, 157.0),
    260: (290, 268, 18, 32.5, 24, 172.0),
    280: (310, 288, 18.5, 33, 24, 189.0),
    300: (340, 310, 21, 39, 27, 238.0),
    320: (359, 309, 21, 40, 27, 245.0),
    340: (377, 309, 21, 40, 27, 248.0),
    360: (395, 308, 21, 40, 27, 250.0),
    400: (432, 307, 21, 40, 27, 256.0),
    450: (478, 307, 21, 40, 27, 263.0),
    500: (524, 306, 21, 40, 27, 270.0),
    550: (572, 306, 21, 40, 27, 278.0),
    600: (620, 305, 21, 40, 27, 285.0),
    650: (668, 305, 21, 40, 27, 293.0),
    700: (716, 304, 21, 40, 27, 301.0),
    800: (814, 303, 21, 40, 30, 317.0),
    900: (910, 302, 21, 40, 30, 333.0),
    1000: (1008, 302, 21, 40, 30, 349.0),
}
# Indian light, wide-flange and column sections: flange width, web, flange (mm), mass, flange slope (degrees)
ISLB = {
    75: (50, 3.7, 5.0, 6.1),
    100: (50, 4.0, 6.4, 8.0),
    125: (75, 4.4, 6.5, 11.9),
    150: (80, 4.8, 6.8, 14.2),
    175: (90, 5.1, 6.9, 16.7),
    200: (100, 5.4, 7.3, 19.8),
    225: (100, 5.8, 8.6, 23.5),
    250: (125, 6.1, 8.2, 27.9),
    275: (140, 6.4, 8.8, 33.0),
    300: (150, 6.7, 9.4, 37.7),
    325: (165, 7.0, 9.8, 43.1),
    350: (165, 7.4, 11.4, 49.5),
    400: (165, 8.0, 12.5, 56.9),
    450: (170, 8.6, 13.4, 65.3),
    500: (180, 9.2, 14.1, 75.0),
    550: (190, 9.9, 15.0, 86.3),
    600: (210, 10.5, 15.5, 99.5),
}
ISWB = {
    150: (100, 5.4, 7.0, 17.0),
    175: (125, 5.8, 7.4, 22.1),
    200: (140, 6.1, 9.0, 28.8),
    225: (150, 6.4, 9.9, 33.9),
    250: (200, 6.7, 9.0, 40.9),
    300: (200, 7.4, 10.0, 48.1),
    350: (200, 8.0, 11.4, 56.9),
    400: (200, 8.6, 13.0, 66.7),
    450: (200, 9.2, 15.4, 79.4),
    500: (250, 9.9, 14.7, 95.2),
    550: (250, 10.5, 17.6, 112.5),
    600: (250, 11.2, 21.3, 133.7),
}
ISHB = {
    150: (150, 5.4, 9.0, 27.1),
    200: (200, 6.1, 9.0, 37.3),
    225: (225, 6.5, 9.1, 43.1),
    250: (250, 6.9, 9.7, 51.0),
    300: (250, 7.6, 10.6, 58.8),
    350: (250, 8.3, 11.6, 67.4),
    400: (250, 9.1, 12.7, 77.4),
    450: (250, 9.8, 13.7, 87.2),
}
ISLC = {
    75: (40, 3.7, 6.0, 5.7),
    100: (50, 4.0, 6.4, 7.9),
    125: (65, 4.4, 6.6, 10.7),
    150: (75, 4.8, 7.8, 14.4),
    175: (75, 5.1, 9.5, 17.6),
    200: (75, 5.5, 10.8, 20.6),
    225: (90, 5.8, 10.2, 24.0),
    250: (100, 6.1, 10.7, 28.0),
    300: (100, 6.7, 11.6, 33.1),
    350: (100, 7.4, 12.5, 38.8),
    400: (100, 8.0, 14.0, 45.7),
}
UPN = {
    80: (45, 6, 8, 8.64),
    100: (50, 6, 8.5, 10.6),
    120: (55, 7, 9, 13.4),
    140: (60, 7, 10, 16.0),
    160: (65, 7.5, 10.5, 18.8),
    180: (70, 8, 11, 22.0),
    200: (75, 8.5, 11.5, 25.3),
    220: (80, 9, 12.5, 29.4),
    240: (85, 9.5, 13, 33.2),
    260: (90, 10, 14, 37.9),
    280: (95, 10, 15, 41.8),
    300: (100, 10, 16, 46.2),
    350: (100, 14, 16, 60.6),
    400: (110, 14, 18, 71.8),
}
SLOPED = {
    "ISMB": (ISMB, 8.0),
    "ISLB": (ISLB, 8.0),
    "ISWB": (ISWB, 6.0),
    "ISHB": (ISHB, 4.0),
    "ISMC": (ISMC, 6.0),
    "ISLC": (ISLC, 1.5),
    "UPN": (UPN, 4.57),
}
PARALLEL = {"IPE": IPE, "HEA": HEA, "HEB": HEB, "HEM": HEM}


@lru_cache(maxsize=1)
def _aisc_tables() -> dict:
    """AISC shapes from the steelpy project (Apache-2.0); names normalised to W14X90, L4X4X1/2 and so on."""
    raw = json.loads((Path(__file__).parent / "data" / "aisc_shapes.json").read_text())
    out = {}
    for fam, rows in raw.items():
        for name, r in rows.items():
            key = re.sub(r"^DBL_L", "2L", name)
            if fam in ("HSS", "HSS_R", "L", "DBL_L"):
                p = [
                    (
                        re.sub(
                            r"^(\d+)_(\d+)_(\d+)$",
                            r"\1-\2/\3",
                            re.sub(r"^(1|3|5|7|9|11|13|15)_(2|4|8|16)$", r"\1/\2", q),
                        )
                        if fam != "HSS_R"
                        else q.replace("_", ".")
                    )
                    for q in key.split("X")
                ]
                head = re.match(r"^(HSS|2L|L)(.*)$", p[0])
                p[0] = head[1] + re.sub(r"^(\d+)_(\d+)_(\d+)$", r"\1-\2/\3", head[2])
                key = "X".join(p)
            out[key.replace("_", ".").upper()] = (fam, r)
    return out


def _aisc(key: str) -> dict | None:
    hit = _aisc_tables().get(key)
    if hit is None:
        return None
    fam, r = hit
    i = 0.0254
    if fam in ("W", "M", "S", "HP"):
        o = i_section(r["d"] * i, r["bf"] * i, r["tw"] * i, r["tf"] * i, max(0.0, r["k"] - r["tf"]) * i * 0.7)
    elif fam in ("C", "MC"):
        o = channel(r["d"] * i, r["bf"] * i, r["tw"] * i, r["tf"] * i, 0.0)
        o["cy"], o["y0"] = (r["bf"] - r["x"]) * i, (r["x"] + r["eo"]) * i
    elif fam in ("WT", "MT", "ST"):
        o = tee(r["d"] * i, r["bf"] * i, r["tw"] * i, r["tf"] * i)
        o["cz"] = max(r["y"], r["d"] - r["y"]) * i
    elif fam == "L":
        o = angle(r["d"] * i, r["b"] * i, r["t"] * i)
        o["rmin"] = r["rz"] * i
    elif fam == "DBL_L":
        o = double_angle(r["d"] * i, r["b"] * i, r["t"] * i, 0.0)
    elif fam == "HSS":
        o = box(r["Ht"] * i, r["B"] * i, r["tdes"] * i)
    else:
        o = pipe(r["OD"] * i, r["tdes"] * i)
    o |= {
        "A": r["area"] * i**2,
        "Iy": r["Ix"] * i**4,
        "Iz": r["Iy"] * i**4,
        "Wy": r["Sx"] * i**3,
        "Wz": r["Sy"] * i**3,
        "Zy": r["Zx"] * i**3,
        "Zz": r["Zy"] * i**3,
    }
    if "J" in r:
        o["J"] = r["J"] * i**4
    if r.get("Cw"):
        o["Cw"] = r["Cw"] * i**6
    return o


def i_section(h: float, b: float, tw: float, tf: float, r: float = 0.0, rolled: bool = True) -> dict:
    """Doubly symmetric I-section with circular root fillets."""
    require(h > 2 * tf > 0 and b > tw > 0 and r >= 0, "I-section proportions")
    hw = h - 2 * tf
    a = (1 - math.pi / 4) * r * r
    e = 0.2234 * r  # fillet centroid from the corner
    zf = hw / 2 - e
    A = 2 * b * tf + hw * tw + 4 * a
    Iy = (b * h**3 - (b - tw) * hw**3) / 12 + 4 * a * zf**2
    Iz = 2 * tf * b**3 / 12 + hw * tw**3 / 12 + 4 * a * (tw / 2 + e) ** 2
    Zpy = b * tf * (h - tf) + tw * hw**2 / 4 + 4 * a * zf
    Zpz = tf * b * b / 2 + hw * tw * tw / 4 + 4 * a * (tw / 2 + e)
    J = 2 / 3 * (b - 0.63 * tf) * tf**3 + hw * tw**3 / 3
    if r > 0:
        al = tw / tf * (0.145 + 0.1 * r / tf)
        J += 2 * al * (((r + tw / 2) ** 2 + (r + tf) ** 2 - r * r) / (2 * r + tf)) ** 4
    return {
        "shape": "I",
        "h": h,
        "b": b,
        "tw": tw,
        "tf": tf,
        "r": r,
        "rolled": rolled,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": J,
        "Cw": Iz * (h - tf) ** 2 / 4,
        "Wy": 2 * Iy / h,
        "Wz": 2 * Iz / b,
        "Zy": Zpy,
        "Zz": Zpz,
        "Ay": 2 * b * tf,
        "Az": h * tw,
        "cy": b / 2,
        "cz": h / 2,
        "y0": 0.0,
    }


def channel(h: float, b: float, tw: float, tf: float, r: float = 0.0) -> dict:
    """Channel with web at the origin side; properties about the centroid."""
    require(h > 2 * tf > 0 and b > tw > 0, "Channel proportions")
    hw = h - 2 * tf
    a = (1 - math.pi / 4) * r * r
    e = 0.2234 * r
    parts = [(h * tw, tw / 2), (2 * (b - tw) * tf, tw + (b - tw) / 2), (2 * a, tw + e)]
    A = sum(p for p, _ in parts)
    y = sum(p * q for p, q in parts) / A
    Iy = (b * h**3 - (b - tw) * hw**3) / 12 + 2 * a * (hw / 2 - e) ** 2
    Iz = (
        h * tw**3 / 12
        + h * tw * (y - tw / 2) ** 2
        + 2 * (tf * (b - tw) ** 3 / 12 + tf * (b - tw) * (tw + (b - tw) / 2 - y) ** 2)
        + 2 * a * (tw + e - y) ** 2
    )
    bf, hm = b - tw / 2, h - tf
    q = 3 * bf * tf / (6 * bf * tf + hm * tw)  # shear-centre distance over flange length
    Cw = tf * bf**3 * hm**2 / 12 * (3 * bf * tf + 2 * hm * tw) / (6 * bf * tf + hm * tw)
    Zy = b * tf * (h - tf) + tw * hw**2 / 4 + 2 * a * (hw / 2 - e)
    half = A / 2
    if half <= h * tw:  # plastic neutral axis inside the web
        c = half / h
        Zz = h * (c * c + (tw - c) ** 2) / 2 + 2 * (b - tw) * tf * (tw + (b - tw) / 2 - c)
    else:
        c = tw + (half - h * tw) / (2 * tf)
        Zz = h * tw * (c - tw / 2) + tf * ((c - tw) ** 2 + (b - c) ** 2)
    return {
        "shape": "C",
        "h": h,
        "b": b,
        "tw": tw,
        "tf": tf,
        "r": r,
        "rolled": True,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": (2 * bf * tf**3 + hm * tw**3) / 3,
        "Cw": Cw,
        "Wy": 2 * Iy / h,
        "Wz": Iz / (b - y),
        "Zy": Zy,
        "Zz": Zz,
        "Ay": 2 * b * tf,
        "Az": h * tw,
        "cy": b - y,
        "cz": h / 2,
        "y0": y + q * bf - tw / 2,
    }


def _tapered(sec: dict, slope: float) -> dict:
    """Correct lateral properties for sloping inner flange faces (Indian I and channel).

    Tabulated flange thickness applies midway between web face and flange tip.
    The area is unchanged; material moves towards the web, which reduces the
    minor-axis inertia, modulus and warping constant.
    """
    b, tw = sec["b"], sec["tw"]
    n = 400
    if sec["shape"] == "I":
        w = (b - tw) / 2
        ys = [(k + 0.5) / n * w for k in range(n)]
        dI = 4 * sum(slope * (w / 2 - y) * (y + tw / 2) ** 2 for y in ys) * w / n
        dZ = 4 * sum(slope * (w / 2 - y) * (y + tw / 2) for y in ys) * w / n
        out = sec | {"Iz": sec["Iz"] + dI, "Zz": sec["Zz"] + dZ}
        out |= {"Wz": 2 * out["Iz"] / b, "Cw": out["Iz"] * (sec["h"] - sec["tf"]) ** 2 / 4}
        return out
    w = b - tw
    ys = [(k + 0.5) / n * w for k in range(n)]
    c0 = b - sec["cy"]
    dS = 2 * sum(slope * (w / 2 - y) * (y + tw) for y in ys) * w / n
    c = c0 + dS / sec["A"]
    dI = 2 * sum(slope * (w / 2 - y) * (y + tw) ** 2 for y in ys) * w / n
    Iz = sec["Iz"] + sec["A"] * c0**2 + dI - sec["A"] * c**2
    f = Iz / sec["Iz"]
    return sec | {"Iz": Iz, "cy": b - c, "Wz": Iz / (b - c), "Zz": sec["Zz"] * f, "Cw": sec["Cw"] * f}


def box(h: float, b: float, t: float, tw: float | None = None, rolled: bool = True) -> dict:
    """Rectangular hollow section; ``t`` flange and ``tw`` web thickness."""
    tw = t if tw is None else tw
    require(h > 2 * t > 0 and b > 2 * tw > 0, "Box proportions")
    hi, bi = h - 2 * t, b - 2 * tw
    Iy, Iz = (b * h**3 - bi * hi**3) / 12, (h * b**3 - hi * bi**3) / 12
    Am = (h - t) * (b - tw)
    return {
        "shape": "BOX",
        "h": h,
        "b": b,
        "tw": tw,
        "tf": t,
        "r": 0.0,
        "rolled": rolled,
        "A": b * h - bi * hi,
        "Iy": Iy,
        "Iz": Iz,
        "J": 4 * Am**2 / (2 * (h - t) / tw + 2 * (b - tw) / t),
        "Cw": 0.0,
        "Wy": 2 * Iy / h,
        "Wz": 2 * Iz / b,
        "Zy": (b * h * h - bi * hi * hi) / 4,
        "Zz": (h * b * b - hi * bi * bi) / 4,
        "Ay": 2 * b * t,
        "Az": 2 * h * tw,
        "cy": b / 2,
        "cz": h / 2,
        "y0": 0.0,
    }


def pipe(d: float, t: float) -> dict:
    """Circular hollow section."""
    require(d > 2 * t > 0, "Pipe proportions")
    di = d - 2 * t
    A, I = math.pi * (d * d - di * di) / 4, math.pi * (d**4 - di**4) / 64
    return {
        "shape": "PIPE",
        "h": d,
        "b": d,
        "tw": t,
        "tf": t,
        "r": 0.0,
        "rolled": True,
        "A": A,
        "Iy": I,
        "Iz": I,
        "J": 2 * I,
        "Cw": 0.0,
        "Wy": 2 * I / d,
        "Wz": 2 * I / d,
        "Zy": (d**3 - di**3) / 6,
        "Zz": (d**3 - di**3) / 6,
        "Ay": 2 * A / math.pi,
        "Az": 2 * A / math.pi,
        "cy": d / 2,
        "cz": d / 2,
        "y0": 0.0,
    }


def angle(a: float, b: float, t: float) -> dict:
    """Angle; Iy/Iz are geometric axes, ``rmin`` is the principal minimum radius."""
    require(a > t > 0 and b > t, "Angle proportions")
    A = t * (a + b - t)
    z = (a * t * a / 2 + (b - t) * t * t / 2) / A
    y = (b * t * b / 2 + (a - t) * t * t / 2) / A
    Iy = t * a**3 / 12 + a * t * (a / 2 - z) ** 2 + (b - t) * t**3 / 12 + (b - t) * t * (z - t / 2) ** 2
    Iz = t * b**3 / 12 + b * t * (b / 2 - y) ** 2 + (a - t) * t**3 / 12 + (a - t) * t * (y - t / 2) ** 2
    Iyz = a * t * (t / 2 - y) * (a / 2 - z) + (b - t) * t * (t + (b - t) / 2 - y) * (t / 2 - z)
    m, d = (Iy + Iz) / 2, math.hypot((Iy - Iz) / 2, Iyz)
    return {
        "shape": "L",
        "h": a,
        "b": b,
        "tw": t,
        "tf": t,
        "r": 0.0,
        "rolled": True,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": A * t * t / 3,
        "Cw": 0.0,
        "Wy": Iy / (a - z),
        "Wz": Iz / (b - y),
        "Zy": 1.5 * Iy / (a - z),
        "Zz": 1.5 * Iz / (b - y),
        "Ay": b * t,
        "Az": a * t,
        "cy": b - y,
        "cz": a - z,
        "y0": 0.0,
        "rmin": math.sqrt((m - d) / A),
    }


def tee(h: float, b: float, tw: float, tf: float) -> dict:
    """Tee with the flange at the top; ``cz`` is the distance to the stem tip."""
    require(h > tf > 0 and b > tw > 0, "Tee proportions")
    hw = h - tf
    A = b * tf + hw * tw
    z = (b * tf * tf / 2 + hw * tw * (tf + hw / 2)) / A
    Iy = b * tf**3 / 12 + b * tf * (z - tf / 2) ** 2 + tw * hw**3 / 12 + hw * tw * (tf + hw / 2 - z) ** 2
    Iz = tf * b**3 / 12 + hw * tw**3 / 12
    c = max(z, h - z)
    p = A / 2 / b if A / 2 <= b * tf else tf + (A / 2 - b * tf) / tw  # plastic axis from the top
    if p <= tf:
        Zy = b * p * p / 2 + b * (tf - p) ** 2 / 2 + hw * tw * (tf + hw / 2 - p)
    else:
        Zy = b * tf * (p - tf / 2) + tw * (p - tf) ** 2 / 2 + tw * (h - p) ** 2 / 2
    return {
        "shape": "T",
        "h": h,
        "b": b,
        "tw": tw,
        "tf": tf,
        "r": 0.0,
        "rolled": True,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": (b * tf**3 + hw * tw**3) / 3,
        "Cw": 0.0,
        "Wy": Iy / c,
        "Wz": 2 * Iz / b,
        "Zy": Zy,
        "Zz": tf * b * b / 4 + hw * tw * tw / 4,
        "Ay": b * tf,
        "Az": h * tw,
        "cy": b / 2,
        "cz": c,
        "y0": z - tf / 2,
    }


def double_angle(a: float, b: float, t: float, gap: float = 0.01) -> dict:
    """Two angles back to back; leg ``a`` vertical, legs ``b`` outstanding."""
    s = angle(a, b, t)
    require(0 <= gap <= 0.2, "Gap between angles")
    y = b - s["cy"] + gap / 2
    Iz = 2 * (s["Iz"] + s["A"] * y * y)
    return {
        **s,
        "shape": "2L",
        "A": 2 * s["A"],
        "Iy": 2 * s["Iy"],
        "Iz": Iz,
        "J": 2 * s["J"],
        "Wy": 2 * s["Wy"],
        "Zy": 2 * s["Zy"],
        "Wz": Iz / (b + gap / 2),
        "Zz": 2 * s["A"] * y,
        "Ay": 2 * b * t,
        "Az": 2 * a * t,
        "b": 2 * b + gap,
        "cy": b + gap / 2,
        "y0": a - s["cz"] - t / 2,
        "rmin": s["rmin"],
        "leg": b,
        "gap": gap,
    }


def double_channel(name: str, gap: float, face: bool = False) -> dict:
    """Two channels, back to back or toe to toe, laced or battened."""
    s = section(name)
    require(s["shape"] == "C" and 0 <= gap <= 2, "Double channel needs a channel and a gap up to 2 m")
    back = s["b"] - s["cy"]
    y = gap / 2 + (s["cy"] if face else back)
    Iz = 2 * (s["Iz"] + s["A"] * y * y)
    c = s["b"] + gap / 2
    return {
        **s,
        "shape": "2C",
        "A": 2 * s["A"],
        "Iy": 2 * s["Iy"],
        "Iz": Iz,
        "J": 2 * s["J"],
        "Cw": 0.0,
        "Wy": 2 * s["Wy"],
        "Zy": 2 * s["Zy"],
        "Wz": Iz / c,
        "Zz": 2 * s["A"] * y,
        "Ay": 2 * s["Ay"],
        "Az": 2 * s["Az"],
        "cy": c,
        "y0": 0.0,
        "rmin": math.sqrt(s["Iz"] / s["A"]),
        "gap": gap,
        "leg": s["b"],
        "b": 2 * c,
    }


def rect(b: float, h: float) -> dict:
    """Solid rectangle used for concrete members."""
    a, c = max(b, h), min(b, h)
    return {
        "shape": "RECT",
        "h": h,
        "b": b,
        "A": b * h,
        "Iy": b * h**3 / 12,
        "Iz": h * b**3 / 12,
        "J": a * c**3 * (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4))),
        "Cw": 0.0,
        "Wy": b * h * h / 6,
        "Wz": h * b * b / 6,
        "Zy": b * h * h / 4,
        "Zz": h * b * b / 4,
        "Ay": 5 / 6 * b * h,
        "Az": 5 / 6 * b * h,
        "cy": b / 2,
        "cz": h / 2,
        "y0": 0.0,
    }


def circle(d: float) -> dict:
    """Solid circle for concrete columns and piles."""
    A, I = math.pi * d * d / 4, math.pi * d**4 / 64
    return {
        "shape": "CIRC",
        "h": d,
        "b": d,
        "A": A,
        "Iy": I,
        "Iz": I,
        "J": 2 * I,
        "Cw": 0.0,
        "Wy": 2 * I / d,
        "Wz": 2 * I / d,
        "Zy": d**3 / 6,
        "Zz": d**3 / 6,
        "Ay": 0.9 * A,
        "Az": 0.9 * A,
        "cy": d / 2,
        "cz": d / 2,
        "y0": 0.0,
    }


def _fillet(area: float, target: float) -> float:
    return math.sqrt(max(target - area, 0.0) / (4 - math.pi))


def section(name: str) -> dict:
    """Look up or parse one section name, for example ISMB300, IPE300 or RHS200X100X8."""
    require(isinstance(name, str) and 1 < len(name) <= 40, "Section name")
    key = name.upper().replace(" ", "").replace("*", "X")
    mm = 1e-3
    out = None
    mass = None
    for tag, (table, slope) in SLOPED.items():
        if key.startswith(tag) and key[len(tag) :].isdigit():
            d = table.get(int(key[len(tag) :]))
            require(d is not None, f"{name} is not in the {tag} table")
            h, (b, tw, tf, mass) = int(key[len(tag) :]), d
            fn = channel if tag in ("ISMC", "ISLC", "UPN") else i_section
            r = _fillet(fn(h, b, tw, tf)["A"], mass / RHO * 1e6) * (math.sqrt(2) if fn is channel else 1)
            out = fn(h * mm, b * mm, tw * mm, tf * mm, min(r, b / 6) * mm)
            out = _tapered(out, math.tan(math.radians(slope)))
    for tag, table in PARALLEL.items():
        if key.startswith(tag) and key[len(tag) :].isdigit():
            d = table.get(int(key[len(tag) :]))
            require(d is not None, f"{name} is not in the {tag} table")
            h, b, tw, tf, r, mass = d
            out = i_section(h * mm, b * mm, tw * mm, tf * mm, r * mm)
    out = out or _aisc(key)
    if out is None and key.startswith(("2C", "2F")):
        m = re.match(r"^2([CF])-([A-Z]+[0-9.]+(?:X[0-9.]+)?)-([0-9.]+)$", key)
        require(
            m is not None,
            "Double channel name is 2C-ISMC200-150 (back to back) or 2F-ISMC200-150 (toe to toe)",
        )
        out = double_channel(m[2], float(m[3]) * mm, m[1] == "F")
    if out is None:
        parsed = None
        for tag in ("RHS", "SHS", "CHS", "ISA", "2LA", "TEE", "L", "PG", "RECT", "CIRC"):
            if key.startswith(tag):
                try:
                    parsed = tag, [float(v) * mm for v in key[len(tag) :].split("X")]
                except ValueError as exc:
                    raise ModelError(f"Cannot read section size in {name}") from exc
                break
        require(parsed is not None, f"Unknown section {name}")
        tag, v = parsed
        need = {
            "RHS": 3,
            "SHS": 2,
            "CHS": 2,
            "ISA": 3,
            "2LA": 4,
            "TEE": 4,
            "L": 3,
            "PG": 4,
            "RECT": 2,
            "CIRC": 1,
        }[tag]
        require(len(v) == need, f"{tag} needs {need} dimensions in mm")
        out = {
            "RHS": lambda: box(v[0], v[1], v[2]),
            "SHS": lambda: box(v[0], v[0], v[1]),
            "CHS": lambda: pipe(v[0], v[1]),
            "ISA": lambda: angle(v[0], v[1], v[2]),
            "L": lambda: angle(v[0], v[1], v[2]),
            "RECT": lambda: rect(v[0], v[1]),
            "CIRC": lambda: circle(v[0]),
            "2LA": lambda: double_angle(v[0], v[1], v[2], v[3]),
            "TEE": lambda: tee(v[0], v[1], v[2], v[3]),
            "PG": lambda: i_section(v[0], v[1], v[2], v[3], 0.0, False),
        }[tag]()
    out["name"] = key
    out["mass_kg_m"] = out["A"] * RHO
    if mass:
        out["nominal_mass_kg_m"] = mass
        require(abs(out["mass_kg_m"] / mass - 1) < 0.04, f"{name}: geometry disagrees with nominal mass")
    return out


def family(name: str) -> list:
    """Section names of one family ordered by mass."""
    if name in SLOPED:
        return [f"{name}{k}" for k in sorted(SLOPED[name][0], key=lambda k: SLOPED[name][0][k][-1])]
    if name in PARALLEL:
        return [f"{name}{k}" for k in sorted(PARALLEL[name], key=lambda k: PARALLEL[name][k][-1])]
    us = {"HSS_ROUND": "HSS_R", "2L": "DBL_L"}.get(name, name)
    rows = [(r["area"], k) for k, (f, r) in _aisc_tables().items() if f == us]
    require(
        rows,
        "Unknown family. Use "
        + ", ".join(
            [
                *SLOPED,
                *PARALLEL,
                "W",
                "M",
                "S",
                "HP",
                "C",
                "MC",
                "WT",
                "MT",
                "ST",
                "L",
                "2L",
                "HSS",
                "HSS_ROUND",
                "PIPE",
            ]
        ),
    )
    return [k for _, k in sorted(rows)]


def section_library(name: str | None = None, family_name: str | None = None) -> dict:
    """Properties of one section or a whole family."""
    require((name is None) != (family_name is None), "Give either a section name or a family")
    rows = [section(name)] if name else [section(k) for k in family(family_name)]
    return {
        "sections": rows,
        "source": "Outline dimensions stored; properties calculated and checked against "
        "nominal mass. Verify against the mill certificate or current standard before design use.",
    }


def analysis_section(sec: dict, ident: str) -> dict:
    """Stiffness fields plus the design outline for a model section record."""
    num(sec["A"], "area", 1e-12, 1e4)
    keys = ("A", "Iy", "Iz", "J", "Ay", "Az", "cy", "cz")
    return {"id": ident, **{k: sec[k] for k in keys}, "profile": sec["name"]}
