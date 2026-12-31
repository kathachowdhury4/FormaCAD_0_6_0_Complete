"""STAAD.Pro command-file reader and writer for the production model.

Covers geometry generation, tables, prismatic data, plates, offsets, releases,
one-way members, diaphragms, load items, floor loads, combinations and steel
design parameters. Anything that is not understood is returned in
``unsupported``; it is never dropped silently.
"""

from __future__ import annotations

import math
import re

import numpy as np

from kernels.structures.engine import plain
from kernels.structures.pro_mesh import taper_member
from kernels.structures.pro_loads import floor_load, seismic_forces, wind_forces
from kernels.structures.pro_sections import section, tee
from kernels.structures.pro_solver import G0, ProModel
from kernels.structures.schema import ModelError, require

LEN = {
    "MET": 1.0,
    "CM": 0.01,
    "MMS": 0.001,
    "MM": 0.001,
    "DME": 0.1,
    "FEE": 0.3048,
    "FT": 0.3048,
    "INC": 0.0254,
    "IN": 0.0254,
    "KM": 1000.0,
}
FOR = {
    "KN": 1e3,
    "NEW": 1.0,
    "N": 1.0,
    "KG": G0,
    "MTO": 1000 * G0,
    "MT": 1000 * G0,
    "MN": 1e6,
    "DNS": 10.0,
    "KIP": 4448.2216152605,
    "POU": 4.4482216152605,
    "LB": 4.4482216152605,
}
DOF = {"FX": 0, "FY": 1, "FZ": 2, "MX": 3, "MY": 4, "MZ": 5}
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([EeDd][+-]?\d+)?$")
SKIP = (
    "PRINT",
    "INPUT",
    "OUTPUT",
    "PAGE",
    "FINI",
    "ENGINEER",
    "JOB",
    "CHECKER",
    "APPROVED",
    "DRAW",
    "PLOT",
    "SECTION",
    "CHANGE",
    "CUT",
    "ENDING",
    "SET ECHO",
    "SET NL",
    "LOAD LIST",
    "SEPARATOR",
    "END",
)
MAT0 = {
    "STEEL": (2.05e11, 0.3, 76.8195e3, 1.2e-5),
    "CONCRETE": (2.17185e10, 0.17, 23.5616e3, 1.0e-5),
    "ALUMINUM": (6.89476e10, 0.33, 26.6018e3, 2.3e-5),
}


def _isnum(t: str) -> bool:
    return bool(NUMBER.match(t))


def _f(t: str) -> float:
    require(_isnum(t), f"Expected a number, found {t}")
    return float(t.upper().replace("D", "E"))


def staad_axes(P: np.ndarray, Q: np.ndarray, up: int, beta: float = 0.0) -> np.ndarray:
    """Rows are STAAD local x, y, z for a member from P to Q."""
    x = (Q - P) / np.linalg.norm(Q - P)
    v = np.zeros(3)
    v[up] = 1
    if abs(x @ v) > 1 - 1e-8:
        z = np.array([0.0, 0, 1]) if up == 1 else np.array([0.0, 1, 0])
    else:
        z = np.cross(x, v)
        z /= np.linalg.norm(z)
    y = np.cross(z, x)
    b = math.radians(beta)
    return np.stack([x, y * math.cos(b) + z * math.sin(b), z * math.cos(b) - y * math.sin(b)])


class _Reader:
    def __init__(self, text: str) -> None:
        self.L, self.F = 0.0254, FOR["KIP"]
        self.up = 1
        self.N: dict = {}
        self.M: dict = {}
        self.P: dict = {}
        self.fix: dict = {}
        self.spring: dict = {}
        self.mat: dict = {}
        self.over: dict = {}
        self.sec: dict = {}
        self.thk: dict = {}
        self.beta: dict = {}
        self.rel: dict = {}
        self.off: dict = {}
        self.kind: dict = {}
        self.mmat: dict = {}
        self.group: dict = {}
        self.cases: list = []
        self.combos: list = []
        self.floor: list = []
        self.dia: list = []
        self.unsupported: list = []
        self.design: dict = {}
        self.par: dict = {}
        self.pdelta = False
        self.solid: dict = {}
        self.weight: dict | None = None
        self.inweight = False
        self.eq: dict | None = None
        self.wind: dict = {}
        self.rs: dict = {}
        self.taper: list = []
        self.name = "STAAD model"
        self.lines = []
        buf, start = "", 0
        for n, raw in enumerate(text.splitlines(), 1):
            s = raw.split("*", 1)[0].rstrip() if raw.lstrip().startswith("*") else raw.rstrip()
            if not s.strip():
                continue
            if not buf:
                start = n
            if s.endswith("-") and len(s) > 1 and s[-2] in " \t":
                buf += s[:-1] + " "
                continue
            for part in (buf + s).split(";"):
                if part.strip():
                    self.lines.append((start, part.strip()))
            buf = ""
        require(self.lines, "Empty command file")

    # ---------------------------------------------------- helpers

    def bad(self, n: int, s: str, why: str = "command not supported") -> None:
        self.unsupported.append({"line": n, "text": s[:120], "reason": why})

    def ids(self, ts: list, pool: dict, what: str = "") -> tuple:
        """Read an entity list; returns identifiers and remaining tokens."""
        out: list = []
        k = 0
        keys = list(pool)
        while k < len(ts):
            t = ts[k].upper()
            if t in ("LIST", "MEMB", "MEMBER", "MEM", "JOINT", "ELEMENT"):
                k += 1
            elif t == "ALL":
                out += keys
                k += 1
            elif t.startswith("_"):
                require(t in self.group, f"Unknown group {t}")
                out += self.group[t]
                k += 1
            elif t in ("X", "Y", "Z") and k == 0 and pool is self.M and len(ts) == 1:
                ax = "XYZ".index(t)
                out += [
                    m for m, (a, b) in self.M.items() if np.linalg.norm(np.delete(self.N[b] - self.N[a], ax)) < 1e-6
                ]
                k += 1
            elif t.isdigit():
                if k + 2 < len(ts) and ts[k + 1].upper() == "TO" and ts[k + 2].isdigit():
                    st = 1
                    a, b = int(t), int(ts[k + 2])
                    k += 3
                    if k + 1 < len(ts) and ts[k].upper() == "BY" and ts[k + 1].isdigit():
                        st = int(ts[k + 1])
                        k += 2
                    require(b >= a and (b - a) // st < 200000, "Invalid list range")
                    out += [q for q in range(a, b + 1, st) if q in pool]
                else:
                    require(int(t) in pool, f"Unknown {what or 'entity'} {t}")
                    out.append(int(t))
                    k += 1
            else:
                break
        return out, ts[k:]

    def axes(self, m: int) -> np.ndarray:
        a, b = self.M[m]
        o = self.off.get(m, np.zeros((2, 3)))
        return staad_axes(self.N[a] + o[0], self.N[b] + o[1], self.up, self.beta.get(m, 0.0))

    # ---------------------------------------------------- main loop

    def run(self) -> None:
        mode, sub, k = "", "", 0
        gen: list = []
        lines = self.lines
        while k < len(lines):
            n, s = lines[k]
            k += 1
            before = self._mode
            t = s.split()
            U = [q.upper() for q in t]
            H = " ".join(U)
            try:
                new = self.header(n, s, t, U, H)
                if new is not None:
                    mode, sub = new
                    if self._mode is not before:
                        gen = []
                    continue
                if mode == "skip":
                    if sub:
                        self.bad(n, s, sub)
                    continue
                fn = getattr(self, "do_" + mode, None)
                if fn is None:
                    self.bad(n, s)
                    continue
                fn(n, t, U, sub, gen)
            except ModelError as ex:
                raise ModelError(f"Line {n}: {ex}") from ex
            except (IndexError, KeyError) as ex:
                raise ModelError(f"Line {n}: incomplete or unknown data in '{s[:60]}'") from ex

    def header(self, n: int, s: str, t: list, U: list, H: str) -> tuple | None:
        a, b = U[0], U[1] if len(U) > 1 else ""
        if a == "STAAD":
            require(b in ("SPACE", "PLANE", "TRUSS", "FLOOR"), "Only STAAD SPACE, PLANE, TRUSS or FLOOR")
            self.plane, self.name = b, " ".join(t[2:]) or self.name
            return self._go("skip", "")
        if a == "UNIT":
            for q in U[1:]:
                x = next((v for w, v in FOR.items() if q == w or (len(w) >= 3 and q.startswith(w))), None)
                y = next((v for w, v in LEN.items() if q == w or (len(w) >= 3 and q.startswith(w))), None)
                if q.startswith("MM"):
                    x, y = None, 1e-3
                elif q == "M":
                    x, y = None, 1.0
                elif q.startswith("MET"):
                    x, y = None, 1.0
                elif q.startswith("KNS"):
                    x, y = 1e3, None
                require(x is not None or y is not None, f"Unknown unit {q}")
                if x is not None:
                    self.F = x
                else:
                    self.L = y
            return self._stay()
        if H.startswith("SET Z UP"):
            self.up = 2
            return self._stay()
        if H.startswith("START JOB"):
            return self._go("job", "")
        if a == "END" and self.mode_is("job"):
            return self._go("skip", "")
        if self.mode_is("job"):
            return self._stay()
        if H.startswith("DEFINE 1893") or H.startswith("DEFINE IS1893"):
            self.inweight, self.weight = True, {"id": "ZZWEIGHT", "gravity": [0.0, 0.0, 0.0]}
            return self._go("def1893", "")
        if self.inweight:
            if a.startswith("SELFW"):
                self.weight["gravity"][self.up] = -G0 * (_f(U[-1]) if len(U) > 1 and _isnum(U[-1]) else 1.0)
                return self._stay()
            if b.startswith("WEIG") and a in ("MEMBER", "JOINT", "FLOOR", "ELEMENT"):
                return self._go(
                    {"MEMBER": "mweight", "JOINT": "jweight", "FLOOR": "fload", "ELEMENT": "eweight"}[a], ""
                )
            if self._mode[0] in ("def1893", "mweight", "jweight", "fload", "eweight") and (
                U[0].isdigit()
                or a in ("ZONE", "DT", "PX", "PZ", "RF")
                or a.startswith("_")
                or a.startswith("YRA")
                or a.startswith("ZRA")
            ):
                return None
            self.inweight = False
        if H.startswith("DEFINE WIND"):
            return self._go("defwind", "")
        if self.mode_is("defwind") and (a in ("TYPE", "INT", "EXP", "INTENSITY", "EXPOSURE") or a.startswith("<!")):
            return None
        if self.cases and a == "1893" and b == "LOAD":
            self.case["_eq"] = (U[2], _f(U[3]) if len(U) > 3 and _isnum(U[3]) else 1.0)
            if len(U) > 4:
                self.bad(n, s, "accidental torsion or extra option on this load; add it in the seismic tool")
            return self._go("skip", "part of an unsupported load item")
        if self.cases and a == "WIND" and b == "LOAD":
            q = U[2].strip("+-")
            f = _f(U[3]) if len(U) > 3 and _isnum(U[3]) else 1.0
            ty = U[U.index("TYPE") + 1] if "TYPE" in U else "1"
            self.case.setdefault("_wind", []).append((q, -f if U[2].startswith("-") else f, ty))
            if len(U) > (6 if "TYPE" in U else 4):
                self.bad(n, s, "wind load limited to part of the structure: the whole width was loaded")
            return self._go("skip", "part of an unsupported load item")
        if self.cases and a == "SPECTRUM":
            return self.spectrum(n, s, U)
        if a in ("PUSHOVER",) and len(U) == 1:
            self.bad(n, s, "use the pushover tool")
            return self._go("skip", "")
        if a == "JOINT" and b.startswith("COORD"):
            return self._go("joints", "")
        if a == "MEMBER" and b.startswith("INCI"):
            return self._go("members", "")
        if a == "ELEMENT" and b.startswith("INCI"):
            return self._go("solids" if "SOLID" in U else "elements", "")
        if a == "ELEMENT" and b.startswith("PROP"):
            return self._go("thickness", "")
        if a in ("MEMBER", "UPTABLE") and b.startswith("PROP"):
            return self._go("property", " ".join(U[2:]))
        if H.startswith("START GROUP"):
            return self._go("group", "")
        if H.startswith("END GROUP") or H.startswith("END DEFINE MATERIAL"):
            return self._go("skip", "")
        if H.startswith("DEFINE MATERIAL"):
            return self._go("material", "")
        if a.startswith("CONSTANT"):
            return self._go("constants", "")
        if a.startswith("SUPPORT") and not b.startswith("DISP"):
            return self._go("supports", "")
        if a == "MEMBER" and b.startswith("RELE"):
            return self._go("release", "")
        if a == "MEMBER" and b.startswith("OFFS"):
            return self._go("offset", "")
        if a == "MEMBER" and b[:4] in ("TRUS", "TENS", "COMP"):
            return self._go("kind", {"TRUS": "truss", "TENS": "tension", "COMP": "compression"}[b[:4]])
        if a.startswith("SLAVE"):
            self.slave(n, s, U)
            return self._stay()
        if H.startswith("FLOOR DIA"):
            return self._go("diaphragm", "")
        if a == "LOAD" and b.startswith("COMB"):
            q = [x for x in U[2:] if x.isdigit()]
            require(q, "Load combination number missing")
            if U[2] in ("SRSS", "ABS"):
                self.bad(n, s, "SRSS/ABS load combination")
                return self._go("skip", "part of an unsupported load combination")
            self.combos.append({"id": f"L{q[0]}", "label": " ".join(t[3:])[:80], "factors": {}})
            return self._go("combo", "")
        if a == "LOAD" and b.isdigit() or (a == "LOADING" and b.isdigit()):
            self.cases.append({"id": f"L{b}", "label": " ".join(t[2:])[:80]})
            return self._go("loadhead", "")
        if self.cases or self.combos:
            r = {
                "JOINT LOAD": "jload",
                "MEMBER LOAD": "mload",
                "ELEMENT LOAD": "eload",
                "FLOOR LOAD": "fload",
                "ONEWAY LOAD": "oload",
                "TEMPERATURE LOAD": "tload",
                "SUPPORT DISPLACEMENT": "sload",
                "REPEAT LOAD": "repeat",
            }
            for w, m in r.items():
                if H.startswith(w[: len(w.split()[0]) + 5]):
                    return self._go(m, "")
            if a.startswith("SELF"):
                self.self_weight(n, s, U)
                return self._stay()
        if a == "PERFORM" or a == "PDELTA" or H.startswith("P-DELTA"):
            self.pdelta |= a != "PERFORM"
            if "BUCKLING" in H or "NONLINEAR" in H or a == "PERFORM" and b not in ("ANALYSIS",):
                self.bad(n, s, "analysis type; run it from the program menu")
            return self._go("skip", "")
        if a.startswith("PARAM"):
            return self._go("parameter", "")
        if a == "CODE" and self.mode_is("parameter"):
            return None
        if H.startswith("CHECK CODE") or a == "SELECT":
            return self._go("skip", "")
        if H.startswith("START CONCRETE") or H.startswith("START"):
            self.bad(n, s, "design block; use the program's concrete design")
            return self._go("skip", "part of an unsupported block")
        if a == "DEFINE" or a in (
            "SPECTRUM",
            "GENERATE",
            "WIND",
            "MOVING",
            "PRESTRESS",
            "FIXED",
            "TIME",
            "MODAL",
            "FLOOR",
            "AREA",
            "CABLE",
            "1893",
            "PUSHOVER",
            "SOLID",
            "SURFACE",
            "REFERENCE",
            "NOTIONAL",
            "INACTIVE",
            "FIREPROOFING",
            "CURVED",
            "PLATE",
            "MASTER",
            "IGNORE",
            "STEEL",
            "DESIGN",
            "RESPONSE",
            "FREQUENCY",
            "CALCULATE",
        ):
            if a == "FIXED" and self.mode_is("supports"):
                return None
            if H.startswith("DEFINE MESH") or a == "INACTIVE" or a == "IGNORE":
                self.bad(n, s)
                return self._go("skip", "")
            self.bad(
                n,
                s,
                (
                    "use the wind, seismic or analysis tools of this program"
                    if a in ("DEFINE", "WIND", "SPECTRUM", "1893", "GENERATE", "MODAL")
                    else "command not supported"
                ),
            )
            return self._go("skip", "part of an unsupported block")
        if any(H.startswith(w) for w in SKIP):
            return self._go("skip", "")
        return None

    _mode = ("skip", "")

    def mode_is(self, m: str) -> bool:
        return self._mode[0] == m

    def _go(self, m: str, sub: str) -> tuple:
        self._mode = (m, sub)
        return self._mode

    def _stay(self) -> tuple:
        return self._mode

    # ---------------------------------------------------- geometry

    def do_job(self, *a: object) -> None:
        return

    def do_skip(self, *a: object) -> None:
        return

    def do_joints(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] == "REPEAT":
            al = U[1] == "ALL"
            v = t[2:] if al else t[1:]
            src = list(self.N) if al else list(gen[-1])
            step = max(src) - min(src) + 1
            d = np.array([_f(q) for q in v[1:4]]) * self.L
            new = []
            for r in range(1, int(v[0]) + 1):
                for i in src:
                    require(i + r * step not in self.N, "REPEAT creates a duplicate joint")
                    self.N[i + r * step] = self.N[i] + r * d
                    new.append(i + r * step)
            gen.append(new)
            return
        v = [_f(q) for q in t]
        require(len(v) in (4, 8, 9), "Joint line needs number, x, y, z")
        i = int(v[0])
        p = np.array(v[1:4]) * self.L
        require(i not in self.N, f"Joint {i} defined twice")
        self.N[i] = p
        new = [i]
        if len(v) > 4:
            j, e = int(v[4]), np.array(v[5:8]) * self.L
            st = int(v[8]) if len(v) == 9 else 1
            c = (j - i) // st
            require(c > 0, "Invalid joint generation")
            for r in range(1, c + 1):
                self.N[i + r * st] = p + (e - p) * r / c
                new.append(i + r * st)
        gen.append(new)

    def do_members(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] == "REPEAT":
            al = U[1] == "ALL"
            c, mi, ji = (int(q) for q in (t[2:5] if al else t[1:4]))
            src = list(self.M) if al else list(gen[-1])
            new = []
            for r in range(1, c + 1):
                for m in src:
                    a, b = self.M[m]
                    self.member(m + r * mi, a + r * ji, b + r * ji)
                    new.append(m + r * mi)
            gen.append(new)
            return
        v = [int(q) for q in U if q != "TO"]
        self.member(*v[:3])
        new = [v[0]]
        if len(v) > 3:
            mi, ji = (v[4], v[5]) if len(v) > 5 else (1, 1)
            for r, m in enumerate(range(v[0] + mi, v[3] + 1, mi), 1):
                self.member(m, v[1] + r * ji, v[2] + r * ji)
                new.append(m)
        gen.append(new)

    def member(self, m: int, a: int, b: int) -> None:
        require(m not in self.M, f"Member {m} defined twice")
        require(a in self.N and b in self.N, f"Member {m}: unknown joint")
        self.M[m] = (a, b)

    def do_elements(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        to = None
        if "TO" in U:
            to = U.index("TO")
        v = [int(q) for q in (U if to is None else U[:to])]
        if len(v) == 5 and v[4] in (0, v[3]):
            v = v[:4]
        require(len(v) in (4, 5), "Element needs 3 or 4 joints")
        self.P[v[0]] = v[1:]
        if to is not None:
            w = [int(q) for q in U[to + 1 :]]
            mi, ji = (w[1], w[2]) if len(w) > 2 else (1, 1)
            for r, m in enumerate(range(v[0] + mi, w[0] + 1, mi), 1):
                self.P[m] = [q + r * ji for q in v[1:]]

    def do_solids(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        to = U.index("TO") if "TO" in U else None
        v = [int(q) for q in (U if to is None else U[:to])]
        if len(v) != 9:
            self.bad(n, " ".join(t), "solid with fewer than eight joints")
            return
        self.solid[v[0]] = v[1:]
        if to is not None:
            w = [int(q) for q in U[to + 1 :]]
            mi, ji = (w[1], w[2]) if len(w) > 2 else (1, 1)
            for r, m in enumerate(range(v[0] + mi, w[0] + 1, mi), 1):
                self.solid[m] = [q + r * ji for q in v[1:]]

    def do_def1893(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        q = dict(self.eq or {})
        k = 0
        while k + 1 < len(U):
            if _isnum(U[k + 1]):
                q[U[k]] = _f(U[k + 1])
                k += 2
            else:
                k += 1
        self.eq = q

    def do_mweight(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        k = next((i for i, q in enumerate(U) if q in ("UNI", "CON")), None)
        require(k is not None, "Member weight needs UNI or CON")
        self.do_mload(n, [*t[: k + 1], "G" + "XYZ"[self.up], str(-abs(_f(t[k + 1]))), *t[k + 2 :]], U, sub, gen)

    def do_jweight(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.N, "joint")
        require(r and r[0].upper().startswith("WEI"), "WEIGHT expected")
        f = [0.0] * 6
        f[self.up] = -abs(_f(r[1])) * self.F
        self.case.setdefault("nodal", []).extend({"node": f"N{i}", "f": f} for i in ids)

    def do_eweight(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.P, "element")
        p = -abs(_f(next(q for q in r if _isnum(q)))) * self.F / self.L**2
        self.case.setdefault("pressure", []).extend(
            {"plate": f"P{i}", "p": p, "direction": "XYZ"[self.up]} for i in ids
        )

    def do_defwind(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] == "TYPE":
            self.wind[U[1]] = {}
            self._wt = U[1]
        elif U[0].startswith("INT"):
            h = next((i for i, q in enumerate(U) if q.startswith("HEI")), None)
            require(h is not None, "Wind intensity needs HEIGHT")
            self.wind[self._wt] = {
                "pressure_Pa": [_f(q) * self.F / self.L**2 for q in U[1:h]],
                "height_m": [_f(q) * self.L for q in U[h + 1 :]],
            }
        elif U[0].startswith("EXP") and _f(U[1]) != 1.0:
            self.bad(n, " ".join(t), "wind exposure factor on selected joints")

    def spectrum(self, n: int, s: str, U: list) -> tuple:
        q = {"method": U[1], "dir": [0.0, 0.0, 0.0], "damping": 0.05, "scale": 1.0, "pairs": []}
        if U[1] not in ("CQC", "SRSS") or not ({"ACC"} & set(U)) or "1893" in U or "FILE" in U:
            self.bad(n, s, "spectrum option; generate the spectrum in this program")
            return self._go("skip", "part of an unsupported spectrum")
        for k in range(2, len(U) - 1):
            if U[k] in ("X", "Y", "Z") and _isnum(U[k + 1]):
                q["dir"]["XYZ".index(U[k])] = _f(U[k + 1])
            elif U[k] == "DAMP":
                q["damping"] = _f(U[k + 1])
            elif U[k] == "SCALE":
                q["scale"] = _f(U[k + 1])
        self.rs[self.case["id"]] = q
        return self._go("specpairs", self.case["id"])

    def do_specpairs(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        v = [_f(q) for q in t]
        require(len(v) % 2 == 0, "Spectrum values come in pairs")
        self.rs[sub]["pairs"] += [(v[k], v[k + 1] * self.L) for k in range(0, len(v), 2)]

    def do_thickness(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.P, "element")
        require(r and r[0].upper().startswith("THI"), "THICKNESS expected")
        v = [_f(q) for q in r[1:]]
        if len(set(v)) > 1:
            self.bad(n, " ".join(t), "varying element thickness")
            v = [sum(v) / len(v)]
        for i in ids:
            self.thk[i] = v[0] * self.L

    def do_group(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] in ("JOINT", "MEMBER", "ELEMENT", "FLOOR", "SOLID", "GEOMETRY"):
            gen.append({"JOINT": self.N, "MEMBER": self.M, "ELEMENT": self.P}.get(U[0], {}))
            return
        require(U[0].startswith("_"), "Group name must start with _")
        pool = gen[-1] if gen else {**self.M, **self.P, **self.N}
        self.group[U[0]] = self.ids(t[1:], pool)[0]

    # ---------------------------------------------------- properties

    def do_property(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.M, "member")
        R = [q.upper() for q in r]
        require(ids and R, "Property needs members and data")
        spec: dict
        if R[0].startswith("PRI"):
            q = {R[k]: _f(R[k + 1]) for k in range(1, len(R) - 1, 2)}
            L = self.L
            if "AX" in q:
                spec = {
                    "A": q["AX"] * L**2,
                    "J": q.get("IX", 0) * L**4,
                    "Iz": q.get("IY", 0) * L**4,
                    "Iy": q.get("IZ", 0) * L**4,
                }
                if q.get("AY"):
                    spec["Az"] = q["AY"] * L**2
                if q.get("AZ"):
                    spec["Ay"] = q["AZ"] * L**2
                if "YD" in q:
                    spec["cz"] = q["YD"] * L / 2
                if "ZD" in q:
                    spec["cy"] = q["ZD"] * L / 2
                spec = {k: (max(v, 1e-14) if k in ("J", "Iz", "Iy") else v) for k, v in spec.items()}
            elif "YD" in q and "ZD" in q and "YB" not in q:
                spec = {"profile": f"RECT{q['ZD'] * L * 1e3:.6g}X{q['YD'] * L * 1e3:.6g}"}
            elif "YD" in q and "YB" not in q:
                d = q["YD"] * L
                i = math.pi * d**4 / 64
                spec = {
                    "A": math.pi * d * d / 4,
                    "Iy": i,
                    "Iz": i,
                    "J": 2 * i,
                    "cy": d / 2,
                    "cz": d / 2,
                    "Ay": 0.9 * math.pi * d * d / 4,
                    "Az": 0.9 * math.pi * d * d / 4,
                }
            elif {"YD", "ZD", "YB", "ZB"} <= set(q) and q["YB"] < q["YD"] and q["ZB"] < q["ZD"]:
                o = tee(q["YD"] * L, q["ZD"] * L, q["ZB"] * L, (q["YD"] - q["YB"]) * L)
                spec = {k: o[k] for k in ("A", "Iy", "Iz", "J", "Ay", "Az", "cy", "cz")}
            else:
                self.bad(n, " ".join(t), "tapered prismatic section")
                return
        elif R[0].startswith("TAP"):
            v = [_f(q) * self.L for q in R[1:]]
            require(len(v) >= 5, "TAPERED needs at least five sizes")
            f4, f5 = v[3], v[4]
            f6, f7 = (v[5], v[6]) if len(v) > 6 else (f4, f5)
            if abs(f4 - f6) > 1e-6 or abs(f5 - f7) > 1e-6:
                self.bad(n, " ".join(t), "tapered member with different flanges; the average flange was used")
            b, tf = (f4 + f6) / 2, (f5 + f7) / 2
            self.taper.append((ids, [v[0], b, v[1], tf], [v[2], b, v[1], tf]))
            h = (v[0] + v[2]) / 2
            spec = {"profile": "PG" + "X".join(f"{q * 1e3:.6g}" for q in (h, b, v[1], tf))}
        elif R[0].startswith("TAB"):
            require(len(R) > 2, "Table section name missing")
            if R[1] not in ("ST", "LD", "SD", "D", "T"):
                self.bad(n, " ".join(t), f"composite table specification {R[1]}")
                return
            name = R[2]
            v = {R[k]: _f(R[k + 1]) for k in range(3, len(R) - 1) if _isnum(R[k + 1]) and not _isnum(R[k])}
            mm = self.L * 1e3
            if name == "PIPE":
                name = f"CHS{v['OD'] * mm:.6g}X{(v['OD'] - v['ID']) / 2 * mm:.6g}"
            elif name == "TUBE":
                name = f"RHS{v['DT'] * mm:.6g}X{v['WT'] * mm:.6g}X{v['TH'] * mm:.6g}"
            else:
                h = re.match(r"^HE(\d+)([ABM])$", name)
                if h:
                    name = f"HE{h[2]}{h[1]}"
            gap = v.get("SP", 0.0) * mm
            if R[1] in ("LD", "SD"):
                g = re.match(r"^(?:ISA|L)([\d.]+)X([\d.]+)X([\d.]+)$", name)
                if g is None:
                    self.bad(n, " ".join(t), "double angle with this section name")
                    return
                a, b = sorted((float(g[1]), float(g[2])), reverse=R[1] == "LD")
                name = f"2LA{a:g}X{b:g}X{g[3]}X{gap:.6g}"
            elif R[1] == "D":
                name = f"2C-{name}-{gap:.6g}"
            elif R[1] == "T":
                try:
                    o = section(name)
                except ModelError as ex:
                    self.bad(n, " ".join(t), str(ex))
                    return
                name = "TEE" + "X".join(f"{o[k] * 1e3 / (2 if k == 'h' else 1):.6g}" for k in ("h", "b", "tw", "tf"))
            try:
                section(name)
            except ModelError as ex:
                self.bad(n, " ".join(t), str(ex))
                return
            spec = {"profile": name}
        else:
            self.bad(n, " ".join(t), "property type")
            return
        key = repr(sorted(spec.items()))
        for i in ids:
            self.sec[i] = (key, spec)

    def do_material(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] == "ISOTROPIC":
            self.mat[U[1]] = dict(zip(("E", "nu", "w", "alpha"), MAT0.get(U[1], (None, 0.3, 0, 0)), strict=True))
            gen.append(U[1])
            return
        if not gen:
            self.bad(n, " ".join(t), "material type")
            return
        m = self.mat[gen[-1]]
        if U[0] in ("E", "DENSITY", "ALPHA", "POISSON", "G"):
            v = _f(t[1])
            if U[0] == "E":
                m["E"] = v * self.F / self.L**2
            elif U[0] == "DENSITY":
                m["w"] = v * self.F / self.L**3
            elif U[0] == "G":
                m["G"] = v * self.F / self.L**2
            else:
                m["alpha" if U[0] == "ALPHA" else "nu"] = v

    def do_constants(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        c = U[0]
        if c == "MATERIAL":
            ids, _ = self.ids(t[2:], {**self.M, **self.P, **self.solid})
            for i in ids:
                self.mmat[i] = U[1]
            return
        ids, _ = self.ids(t[2:], {**self.M, **self.P, **self.solid} if c != "BETA" else self.M)
        if c == "BETA":
            if not _isnum(t[1]):
                self.bad(n, " ".join(t), "symbolic beta angle")
                return
            for i in ids:
                self.beta[i] = _f(t[1])
            return
        key = {"E": "E", "POISSON": "nu", "DENSITY": "w", "ALPHA": "alpha", "G": "G"}.get(c)
        if key is None:
            if c not in ("CDAMP", "DAMP"):
                self.bad(n, " ".join(t), "material constant")
            return
        if _isnum(t[1]):
            v = _f(t[1]) * {
                "E": self.F / self.L**2,
                "G": self.F / self.L**2,
                "w": self.F / self.L**3,
            }.get(key, 1.0)
        else:
            require(U[1] in MAT0, "Unknown built-in material")
            v = MAT0[U[1]][("E", "nu", "w", "alpha").index(key)]
        for i in ids:
            self.over.setdefault(i, {})[key] = v

    def do_supports(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.N, "joint")
        R = [q.upper() for q in r]
        require(ids and R, "Support needs joints and a type")
        fx, sp = [True] * 6, [0.0] * 6
        if R[0].startswith("PIN"):
            fx = [True] * 3 + [False] * 3
        elif R[0].startswith("ENF") or R[0].startswith("FIX"):
            k = 2 if len(R) > 1 and R[1] == "BUT" else len(R)
            while k < len(R):
                q = R[k]
                if q in DOF:
                    fx[DOF[q]] = False
                    k += 1
                elif q.startswith("K") and q[1:] in DOF:
                    d = DOF[q[1:]]
                    fx[d] = False
                    sp[d] = _f(R[k + 1]) * (self.F / self.L if d < 3 else self.F * self.L * 180 / math.pi)
                    k += 2
                else:
                    self.bad(n, " ".join(t), "support option " + q)
                    k += 1
        else:
            self.bad(n, " ".join(t), "support type")
            return
        for i in ids:
            self.fix[i], self.spring[i] = fx, sp

    def do_release(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        for end in ("START", "END", "BOTH"):
            if end in U:
                k = U.index(end)
                break
        else:
            raise ModelError("Release needs START, END or BOTH")
        ids, _ = self.ids(t[:k], self.M, "member")
        out = []
        for q in U[k + 1 :]:
            if q in DOF:
                j = {0: 0, 1: 2, 2: 1, 3: 3, 4: 5, 5: 4}[DOF[q]]
                out += {"START": [j], "END": [j + 6], "BOTH": [j, j + 6]}[end]
            else:
                self.bad(n, " ".join(t), "partial or spring release")
                return
        for i in ids:
            self.rel[i] = sorted(set(self.rel.get(i, []) + out))

    def do_offset(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        k = next((i for i, q in enumerate(U) if q in ("START", "END")), None)
        require(k is not None, "Offset needs START or END")
        ids, _ = self.ids(t[:k], self.M, "member")
        loc = U[k + 1] == "LOCAL"
        v = np.array([_f(q) for q in t[k + 1 + loc : k + 4 + loc]]) * self.L
        for i in ids:
            o = self.off.setdefault(i, np.zeros((2, 3)))
            a, b = self.M[i]
            d = staad_axes(self.N[a], self.N[b], self.up, self.beta.get(i, 0)).T @ v if loc else v
            o[int(U[k] == "END")] = d

    def do_kind(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.M, "member")
        if r:
            self.bad(n, " ".join(t), "initial tension or option on one-way members")
        for i in ids:
            self.kind[i] = sub

    def slave(self, n: int, s: str, U: list) -> None:
        dof = [q for q in U[1 : U.index("MASTER")]] if "MASTER" in U else []
        flat = "ZX" if self.up == 1 else "XY"
        if not ({flat, flat[::-1]} & set(dof)):
            self.bad(n, s, "only rigid floor diaphragms are supported for master/slave joints")
            return
        k = U.index("MASTER")
        ms = int(U[k + 1])
        rest = U[k + 2 :]
        if rest and rest[0] in ("YRANGE", "YR", "ZRANGE", "ZR"):
            a, b = sorted(_f(q) * self.L for q in rest[1:3])
            ids = [i for i, x in self.N.items() if a <= x[self.up] <= b]
        else:
            ids, _ = self.ids(rest, self.N, "joint")
        self.dia.append(sorted({ms, *ids}))

    def do_diaphragm(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        w = next((k for k, q in enumerate(U) if q.startswith("HEI")), None)
        if w is None or not any(q.startswith("RIG") for q in U):
            self.bad(n, " ".join(t), "only rigid diaphragms given by height")
            return
        h = _f(U[w + 1]) * self.L
        self.dia.append([i for i, x in self.N.items() if abs(x[self.up] - h) < 1e-3])

    # ---------------------------------------------------- loads

    @property
    def case(self) -> dict:
        if self.inweight:
            return self.weight
        return self.cases[-1]

    def self_weight(self, n: int, s: str, U: list) -> None:
        r = U[1:]
        ax, v = self.up, -1.0
        if r and r[0] in ("X", "Y", "Z"):
            ax, v, r = "XYZ".index(r[0]), _f(r[1]), r[2:]
        if r and not (r[-1] == "ALL"):
            self.bad(n, s, "self weight for part of the structure")
            return
        g = self.case.setdefault("gravity", [0.0, 0.0, 0.0])
        g[ax] += v * G0

    def do_loadhead(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        self.bad(n, " ".join(t), "load item")

    def do_jload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.N, "joint")
        f = [0.0] * 6
        for k in range(0, len(r), 2):
            d = DOF[r[k].upper()]
            f[d] = _f(r[k + 1]) * self.F * (self.L if d > 2 else 1)
        self.case.setdefault("nodal", []).extend({"node": f"N{i}", "f": f} for i in ids)

    def do_mload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.M, "member")
        R = [q.upper() for q in r]
        kind, d, v = R[0], R[1], [_f(q) for q in R[2:]]
        m = re.match(r"^([GP]?)([XYZ])$", d)
        if not m or kind[:3] not in ("UNI", "CON", "LIN", "TRA", "CMO", "UMO"):
            self.bad(n, " ".join(t), "member load type")
            return
        ax = "XYZ".index(m[2])
        F, L = self.F, self.L
        for i in ids:
            T = self.axes(i)
            u = T[ax] if m[1] == "" else np.eye(3)[ax]
            sc = math.sqrt(max(1 - T[0][ax] ** 2, 0)) if m[1] == "P" else 1.0
            a, b = self.M[i]
            o = self.off.get(i, np.zeros((2, 3)))
            Le = float(np.linalg.norm(self.N[b] + o[1] - self.N[a] - o[0]))

            def add(x0: float, x1: float, w0: float, w1: float) -> None:
                require(-1e-6 <= x0 < x1 <= Le * (1 + 1e-6), f"Load position outside member {i}")
                self.case.setdefault("line", []).append(
                    {
                        "member": f"M{i}",
                        "a": max(0.0, x0 / Le),
                        "b": min(1.0, x1 / Le),
                        "qa": (u * w0 * sc * F / L).tolist(),
                        "qb": (u * w1 * sc * F / L).tolist(),
                    }
                )

            if kind.startswith("UNI"):
                if len(v) > 3 and v[3]:
                    self.bad(n, " ".join(t), "load eccentricity")
                x0, x1 = (v[1] * L, v[2] * L) if len(v) > 2 and v[2] else (0.0, Le)
                add(x0, x1, v[0], v[0])
            elif kind.startswith("LIN"):
                if len(v) > 2 and v[2]:
                    add(0, Le / 2, 0, v[2])
                    add(Le / 2, Le, v[2], 0)
                else:
                    add(0, Le, v[0], v[1])
            elif kind.startswith("TRA"):
                x0, x1 = (v[2] * L, v[3] * L) if len(v) > 3 else (0.0, Le)
                add(x0, x1, v[0], v[1])
            elif kind.startswith("UMO"):
                self.bad(n, " ".join(t), "distributed moment")
                break
            else:
                if len(v) > 2 and v[2]:
                    self.bad(n, " ".join(t), "load eccentricity")
                x = v[1] * L if len(v) > 1 else Le / 2
                require(0 <= x <= Le * (1 + 1e-6), f"Load position outside member {i}")
                f = u * v[0] * F * (L if kind.startswith("CMO") else 1)
                p = [0.0] * 6
                p[3 if kind.startswith("CMO") else 0 : 6 if kind.startswith("CMO") else 3] = f.tolist()
                self.case.setdefault("point", []).append({"member": f"M{i}", "t": min(1.0, x / Le), "f": p})

    def do_eload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.P, "element")
        R = [q.upper() for q in r]
        if not R[0].startswith("PR"):
            self.bad(n, " ".join(t), "element load type")
            return
        d = "normal"
        k = 1
        if not _isnum(R[1]):
            d = R[1][-1]
            require(R[1] in ("GX", "GY", "GZ"), "Element pressure direction must be global")
            k = 2
        if len(R) > k + 1:
            self.bad(n, " ".join(t), "partial element pressure")
            return
        p = _f(R[k]) * self.F / self.L**2
        self.case.setdefault("pressure", []).extend({"plate": f"P{i}", "p": p, "direction": d} for i in ids)

    def _fl(self, n: int, t: list, U: list, one: bool) -> None:
        q = next((k for k, w in enumerate(U) if w.startswith("FLOAD") or w.startswith("ONE")), None)
        lim, tail = {}, U[q + 2 :] if q is not None else []
        while tail:  # plan limits follow the load value
            if tail[0][0] in "XYZ" and tail[0][1:3] == "RA" and len(tail) >= 3:
                lim[tail[0][0]] = sorted(_f(w) * self.L for w in tail[1:3])
                tail = tail[3:]
            elif tail[0].startswith("G") and len(tail[0]) == 2:
                tail = tail[1:]
            else:
                break
        if q is None or tail or not U[0].startswith("XYZ"[self.up] + "RA") or q != 3:
            self.bad(n, " ".join(t), "floor load with groups or unusual limits")
            return
        U = [*U[: q + 2], *(w for w in U[q + 2 :] if w.startswith("G"))]
        a, b = sorted(_f(w) * self.L for w in U[1:3])
        d = U[q + 2] if len(U) > q + 2 else "GY" if self.up == 1 else "GZ"
        if d != "G" + "XYZ"[self.up]:
            self.bad(n, " ".join(t), "floor load direction")
            return
        self.floor.append(
            {
                "case": self.case["id"],
                "lo": a,
                "hi": b,
                "p": _f(U[q + 1]) * self.F / self.L**2,
                "one": one,
                "limits": lim,
                "line": n,
                "text": " ".join(t),
            }
        )

    def do_fload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        self._fl(n, t, U, False)

    def do_oload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        self._fl(n, t, U, True)

    def do_tload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.M, "member")
        require(r and r[0].upper().startswith("TEMP"), "TEMP expected")
        if len(r) > 2 and any(_f(q) for q in r[2:]):
            self.bad(n, " ".join(t), "temperature gradient")
        self.case.setdefault("thermal", []).extend({"member": f"M{i}", "delta_k": _f(r[1])} for i in ids)

    def do_sload(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        ids, r = self.ids(t, self.N, "joint")
        u = [0.0] * 6
        for k in range(0, len(r), 2):
            d = DOF[r[k].upper()]
            u[d] = _f(r[k + 1]) * (self.L if d < 3 else math.pi / 180)
        self.case.setdefault("settlement", []).extend({"node": f"N{i}", "u": u} for i in ids)

    def _factors(self, t: list) -> dict:
        require(len(t) % 2 == 0, "Factors come in pairs")
        return {f"L{int(t[k])}": _f(t[k + 1]) for k in range(0, len(t), 2)}

    def do_repeat(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        c = self.case
        for k, f in self._factors(t).items():
            c.setdefault("_repeat", {})[k] = c.get("_repeat", {}).get(k, 0) + f

    def do_combo(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        self.combos[-1]["factors"].update(self._factors(t))

    # ---------------------------------------------------- design

    def do_parameter(self, n: int, t: list, U: list, sub: str, gen: list) -> None:
        if U[0] == "CODE":
            H = " ".join(U)
            code = (
                "IS800"
                if "IS800" in H or "INDIAN" in H
                else ("AISC360" if "AISC" in H else "EC3" if ("1993" in H or "EUROCODE" in H or "EC3" in H) else None)
            )
            if code is None:
                self.bad(n, H, "design code")
            else:
                self.design["code"] = code
            return
        key = {
            "KZ": ("ky", 1),
            "KY": ("kz", 1),
            "LZ": ("ly", self.L),
            "LY": ("lz", self.L),
            "UNL": ("llt", self.L),
            "UNT": ("llt", self.L),
            "FYLD": ("fy", self.F / self.L**2),
            "FU": ("fu", self.F / self.L**2),
            "PY": ("fy", self.F / self.L**2),
            "NSF": ("net_area_ratio", 1),
            "MAIN": ("slender_c", 1),
            "TMAIN": ("slender_t", 1),
            "CB": ("cb", 1),
            "DFF": ("deflection_limit", 1),
        }.get(U[0])
        if key is None:
            if U[0] not in ("TRACK", "BEAM", "CMZ", "CMY"):
                self.bad(n, " ".join(t), "design parameter")
            return
        v = _f(t[1]) * key[1]
        if key[0] in ("slender_c", "slender_t") and v <= 1:
            return
        ids, _ = self.ids(t[2:] or ["ALL"], self.M)
        for i in ids:
            self.par.setdefault(i, {})[key[0]] = v

    # ---------------------------------------------------- assembly

    def model(self) -> dict:
        used = {q for g in (self.M, self.P, self.solid) for v in g.values() for q in v}
        plane = getattr(self, "plane", "SPACE")
        nodes = []
        for i, x in self.N.items():
            if i not in used:
                continue
            f = list(self.fix.get(i, [False] * 6))
            if plane == "PLANE":
                f = [f[0], f[1], True, True, True, f[5]]
            r = {"id": f"N{i}", "xyz": x.tolist(), "fix": f}
            if any(self.spring.get(i, [0])):
                r["spring"] = [0.0 if a else b for a, b in zip(f, self.spring[i], strict=True)]
            nodes.append(r)
        mats, secs, mem, pl = {}, {}, [], []

        def material(i: int) -> str:
            m = dict(self.mat.get(self.mmat.get(i, ""), {}))
            if not m and i in self.mmat:
                require(self.mmat[i] in MAT0, f"Material {self.mmat[i]} is not defined")
                m = dict(zip(("E", "nu", "w", "alpha"), MAT0[self.mmat[i]], strict=True))
            m.update(self.over.get(i, {}))
            require(m.get("E"), f"Member or element {i} has no elastic modulus")
            r = {"E": m["E"], "rho": m.get("w", 0) / G0, "alpha": m.get("alpha", 0)}
            r["G" if "G" in m else "nu"] = m.get("G", m.get("nu", 0.3))
            k = repr(r)
            mats.setdefault(k, {"id": f"MAT{len(mats) + 1}", **r})
            return mats[k]["id"]

        missing = [i for i in self.M if i not in self.sec]
        require(len(missing) < len(self.M) or not self.M, "No supported member properties were found")
        for i, (a, b) in self.M.items():
            if i in missing:
                continue
            k, sp = self.sec[i]
            secs.setdefault(k, {"id": f"SEC{len(secs) + 1}", **sp})
            y = self.axes(i)[1]
            r = {
                "id": f"M{i}",
                "i": f"N{a}",
                "j": f"N{b}",
                "material": material(i),
                "section": secs[k]["id"],
                "ref": [float(q) for q in y],
            }
            kd = self.kind.get(i, "truss" if plane == "TRUSS" else "frame")
            if kd != "frame":
                r["kind"] = kd
            if self.rel.get(i) and kd == "frame":
                r["release"] = self.rel[i]
            if i in self.off:
                r["offset_i"], r["offset_j"] = self.off[i].tolist()
            mem.append(r)
        if missing:
            self.unsupported.append(
                {
                    "line": 0,
                    "text": f"{len(missing)} members without a usable property",
                    "reason": "members left out: " + ", ".join(map(str, missing[:20])),
                }
            )
        for i, q in self.P.items():
            require(i in self.thk, f"Element {i} has no thickness")
            pl.append(
                {
                    "id": f"P{i}",
                    "nodes": [f"N{j}" for j in q],
                    "material": material(i),
                    "thickness": self.thk[i],
                }
            )
        combos = []
        ids = {c["id"] for c in self.cases}
        for c in self.cases:
            rp = c.pop("_repeat", None)
            if rp:  # a repeat load becomes a combination of its parts
                if len(c) > 2:
                    self.unsupported.append(
                        {"line": 0, "text": c["id"], "reason": "REPEAT LOAD mixed with other loads"}
                    )
                else:
                    combos.append({"id": c["id"], "label": c.get("label", ""), "factors": rp})
                    ids.discard(c["id"])
        flat = {c["id"]: c["factors"] for c in combos}
        for c in self.combos:
            f: dict = {}
            for k, v in c["factors"].items():
                for kk, vv in flat.get(k, {k: 1.0}).items():
                    require(kk in ids, f"Combination {c['id']} uses unknown load {kk}")
                    f[kk] = f.get(kk, 0) + v * vv
            combos.append({**c, "factors": f})
        special = {c["id"]: (c.pop("_eq", None), c.pop("_wind", [])) for c in self.cases}
        cases = [c for c in self.cases if c["id"] in ids and c["id"] not in self.rs]
        if self.weight:
            cases.append(self.weight)
        masses = [c for c in (self._mass_case(c) for c in self.cases if c["id"] in self.rs) if c]
        cases += masses[:1]
        if len(masses) > 1 and any(
            {k: v for k, v in c.items() if k != "id"} != {k: v for k, v in masses[0].items() if k != "id"}
            for c in masses
        ):
            self.unsupported.append(
                {
                    "line": 0,
                    "text": "SPECTRUM",
                    "reason": "spectrum cases with different masses; the first set was used",
                }
            )
        have = {r["id"] for r in mem}
        for c in cases:
            for k in ("line", "point", "thermal"):
                if k in c:
                    c[k] = [q for q in c[k] if q["member"] in have]
            if "nodal" in c:
                c["nodal"] = [q for q in c["nodal"] if int(q["node"][1:]) in used]
        require(cases, "No load cases were found")
        out = {
            "name": self.name[:80],
            "units": "SI",
            "up": "XYZ"[self.up],
            "nodes": nodes,
            "materials": list(mats.values()),
            "sections": list(secs.values()),
            "members": mem,
            "cases": cases,
        }
        if self.solid:
            out["solids"] = [
                {"id": f"S{i}", "nodes": [f"N{j}" for j in q], "material": material(i)} for i, q in self.solid.items()
            ]
            out["materials"] = list(mats.values())
        if pl:
            out["plates"] = pl
        if self.dia:
            nid = {r["id"] for r in nodes}
            out["diaphragms"] = [
                {"id": f"D{k + 1}", "nodes": [f"N{i}" for i in g if f"N{i}" in nid]} for k, g in enumerate(self.dia)
            ]
        if combos:
            for c in combos:
                c["factors"] = {f"RS{k}" if k in self.rs else k: v for k, v in c["factors"].items()}
            out["combinations"] = combos
        for f in self.floor:
            lev = sorted(
                {round(float(self.N[i][self.up]), 4) for i in used if f["lo"] <= self.N[i][self.up] <= f["hi"]}
            )
            done = False
            for z in lev:
                p = {
                    "case": f["case"],
                    "level_m": z,
                    "pressure_Pa": -abs(f["p"]) if f["case"] == "ZZWEIGHT" else f["p"],
                    "limits": f["limits"],
                }
                try:
                    out = floor_load(out, p | ({"one_way": self._short(z)} if f["one"] else {}))["model"]
                    done = True
                except ModelError:
                    continue
            if not done:
                self.unsupported.append(
                    {"line": f["line"], "text": f["text"], "reason": "no enclosed beam panels found"}
                )
        out = self._generated(out, special)
        for ids_, a, b in self.taper:
            for i in ids_:
                if f"M{i}" in have:
                    out = taper_member(out, f"M{i}", a, b, 8)["model"]
        if self.par or self.design:
            by: dict = {}
            for i, p in self.par.items():
                if f"M{i}" in have:
                    by.setdefault(repr(sorted(p.items())), (p, []))[1].append(f"M{i}")
            split = out.get("physical", {})
            out["design"] = {
                "code": self.design.get("code", "IS800"),
                "parameters": [{"members": [s for k in g for s in split.get(k, [k])], **p} for p, g in by.values()],
            }
            if self.pdelta:
                out["design"]["second_order"] = True
        if self.rs:
            sp = []
            for k, q in self.rs.items():
                require(len(q["pairs"]) >= 2, f"Spectrum case {k} has no data")
                f = float(np.linalg.norm(q["dir"]))
                sp.append(
                    {
                        "id": f"RS{k}",
                        "direction": [v / f for v in q["dir"]],
                        "periods": [a for a, _ in q["pairs"]],
                        "acceleration": [b for _, b in q["pairs"]],
                        "damping": q["damping"],
                        "method": q["method"],
                        "scale": q["scale"] * f,
                    }
                )
            out.setdefault("design", {})["analysis"] = {
                "modes": 30,
                "spectra": sp,
                "mass_source": self.rs_mass,
            }
        return out

    def _mass_case(self, c: dict) -> dict | None:
        """STAAD lists the vibrating weights as loads of the spectrum case; keep them as one vertical case."""
        up = self.up
        node: dict = {}
        for q in c.get("nodal", []):
            node[q["node"]] = max(node.get(q["node"], 0.0), *(abs(v) for v in q["f"][:3]))
        out = {"id": f"MASS{c['id']}", "label": "Weights for the response spectrum"}
        if node:
            out["nodal"] = [{"node": k, "f": [-v if a == up else 0.0 for a in range(6)]} for k, v in node.items() if v]
        rows = [(q, int(np.argmax(np.abs(q["qa"]) + np.abs(q["qb"])))) for q in c.get("line", [])]
        if rows:  # the same weight is repeated for each direction: read one direction only
            d = min(a for _, a in rows)
            vert = lambda v, d=d: [-abs(v[d]) if a == up else 0.0 for a in range(3)]
            out["line"] = [{**q, "qa": vert(q["qa"]), "qb": vert(q["qb"])} for q, a in rows if a == d]
        if c.get("point") or c.get("pressure"):
            self.unsupported.append(
                {
                    "line": 0,
                    "text": c["id"],
                    "reason": "concentrated member or element weights in a spectrum case were not used as mass",
                }
            )
        self.rs_mass = [{"case": out["id"], "factor": 1}] if len(out) > 2 else []
        return out if len(out) > 2 else None

    rs_mass: list = []

    def _generated(self, out: dict, special: dict) -> dict:
        """Turn seismic and wind definitions into nodal loads of their cases."""
        for cid, (eq, wind) in special.items():
            jobs = []
            if eq:
                q = self.eq or {}
                if not {"ZONE", "RF"} <= set(q):
                    self.unsupported.append(
                        {"line": 0, "text": cid, "reason": "1893 load without ZONE and RF in the definition"}
                    )
                else:
                    ax = 0 if eq[0] == "X" else 1
                    d = {
                        "code": "IS1893",
                        "id": "ZZTEMP",
                        "direction": eq[0],
                        "mass_source": [{"case": "ZZWEIGHT", "factor": 1}] if self.weight else [],
                        "eccentricity": 0.0,
                        "building": {1: "concrete_frame", 2: "steel_frame"}.get(int(q.get("ST", 1)), "concrete_frame"),
                        "data": {
                            "zone": q["ZONE"],
                            "soil": {1: "hard", 2: "medium", 3: "soft"}[int(q.get("SS", 2))],
                            "importance": q.get("I", 1.0),
                            "R": q["RF"],
                        },
                    }
                    per = q.get("PX" if ax == 0 else "PZ")
                    if per:
                        d["period_s"] = per
                    if int(q.get("ST", 1)) == 3 and not per:
                        d["building"] = "infill"
                    jobs.append((seismic_forces, d, eq[1]))
            for a, f, ty in wind:
                w = self.wind.get(ty)
                if not w:
                    self.unsupported.append(
                        {"line": 0, "text": cid, "reason": f"wind type {ty} has no intensity table"}
                    )
                    continue
                jobs.append(
                    (
                        wind_forces,
                        {
                            "id": "ZZTEMP",
                            "direction": a,
                            "code": "TABLE",
                            "data": w,
                            "force_coefficient": abs(f),
                        },
                        math.copysign(1.0, f),
                    )
                )
            for fn, d, f in jobs:
                r = fn(out, d)["model"]["cases"][-1]
                c = next(c for c in out["cases"] if c["id"] == cid)
                c["nodal"] = [
                    *c.get("nodal", []),
                    *({"node": q["node"], "f": [v * f for v in q["f"]]} for q in r["nodal"]),
                ]
        return {**out, "cases": [c for c in out["cases"] if c["id"] != "ZZWEIGHT"]}

    def _short(self, z: float) -> str:
        """Axis of the shorter average beam span; one-way slabs span that way."""
        pl = [k for k in range(3) if k != self.up]
        s: dict = {k: [] for k in pl}
        for a, b in self.M.values():
            if abs(self.N[a][self.up] - z) < 1e-3 and abs(self.N[b][self.up] - z) < 1e-3:
                d = np.abs(self.N[b] - self.N[a])
                s[pl[int(d[pl[1]] > d[pl[0]])]].append(float(d.max()))
        return "XYZ"[min(pl, key=lambda k: np.mean(s[k]) if s[k] else 1e9)]


def staad_import(text: str) -> dict:
    """Read a STAAD.Pro .std command file into a production model."""
    require(isinstance(text, str) and 10 < len(text) <= 20_000_000, "Provide STAAD command text")
    r = _Reader(text)
    r.run()
    m = r.model()
    ProModel(m)
    return plain(
        {
            "model": m,
            "complete": not r.unsupported,
            "unsupported": r.unsupported,
            "second_order": r.pdelta,
            "nodes": len(m["nodes"]),
            "members": len(m["members"]),
            "plates": len(m.get("plates", [])),
            "notice": "Review every unsupported item before relying on the model.",
        }
    )


def staad_export(model: dict) -> dict:
    """Write a production model as STAAD.Pro command text in metres and kilonewtons."""
    m = ProModel(model)
    ns = {k: i + 1 for i, k in enumerate(m.ids)}
    ms = {k: i + 1 for i, k in enumerate(m.mids)}
    ps = {k: len(ms) + i + 1 for i, k in enumerate(m.pids)}
    g = lambda v: f"{v:.9g}"
    o = [
        "STAAD SPACE " + re.sub(r"[^A-Za-z0-9 ]", " ", m.name)[:60],
        "START JOB INFORMATION",
        "END JOB INFORMATION",
    ]
    if m.up == 2:
        o.append("SET Z UP")
    o += ["INPUT WIDTH 79", "UNIT METER KN", "JOINT COORDINATES"]
    o += [f"{i + 1} {g(x[0])} {g(x[1])} {g(x[2])};" for i, x in enumerate(m.X)]
    if m.mids:
        o.append("MEMBER INCIDENCES")
        o += [f"{e + 1} {a + 1} {b + 1};" for e, (a, b) in enumerate(m.conn)]
    if m.pids:
        o.append("ELEMENT INCIDENCES SHELL")
        o += [f"{ps[k]} {' '.join(str(i + 1) for i in m.pnodes[e])};" for e, k in enumerate(m.pids)]
        o.append("ELEMENT PROPERTY")
        o += [f"{ps[k]} THICKNESS {g(m.pthk[e])}" for e, k in enumerate(m.pids)]

    def lst(v: list) -> str:
        v = sorted(v)
        out, k = [], 0
        while k < len(v):
            j = k
            while j + 1 < len(v) and v[j + 1] == v[j] + 1:
                j += 1
            out.append(str(v[k]) if j == k else f"{v[k]} TO {v[j]}" if j > k + 1 else f"{v[k]} {v[j]}")
            k = j + 1
        return " ".join(out)

    def wrap(s: str) -> list:
        w, line = [], ""
        for q in s.split():
            if len(line) + len(q) > 72:
                w.append(line + " -")
                line = ""
            line += (" " if line else "") + q
        return [*w, line]

    use: dict = {}
    for e, s in enumerate(m.msec):
        use.setdefault(s, []).append(e + 1)
    blocks: dict = {"INDIAN": [], "EUROPEAN": [], "AMERICAN": []}
    for s, v in use.items():
        q = m.secs[s]
        name = q.get("name", "")
        tab = (
            "INDIAN"
            if name.startswith(("ISMB", "ISMC"))
            else "EUROPEAN"
            if name.startswith(("IPE", "HE"))
            else "AMERICAN"
        )
        if name.startswith("RECT"):
            d = f"PRIS YD {g(q['h'])} ZD {g(q['b'])}"
        elif name.startswith(("HEA", "HEB")):
            d = f"TABLE ST HE{name[3:]}{name[2]}"
        elif name.startswith(("ISMB", "ISMC", "IPE", "W")):
            d = f"TABLE ST {name}"
        elif q.get("shape") == "PIPE":
            d = f"TABLE ST PIPE OD {g(q['h'])} ID {g(q['h'] - 2 * q['tw'])}"
        elif q.get("shape") == "BOX":
            d = f"TABLE ST TUBE TH {g(q['tf'])} WT {g(q['b'])} DT {g(q['h'])}"
        else:
            d = f"PRIS AX {g(q['A'])} IX {g(q['J'])} IY {g(q['Iz'])} IZ {g(q['Iy'])}"
            if np.isfinite(q["Az"]):
                d += f" AY {g(q['Az'])} AZ {g(q['Ay'])}"
        blocks[tab] += wrap(f"{lst(v)} {d}")
    for tab, b in blocks.items():
        if b:
            o += [f"MEMBER PROPERTY {tab}", *b]
    used = list(dict.fromkeys([*m.mmat, *m.pmat]))
    o.append("DEFINE MATERIAL START")
    for k, q in enumerate(used, 1):
        a = m.mats[q]
        o += [
            f"ISOTROPIC MATERIAL{k}",
            f"E {g(a['E'] / 1e3)}",
            f"POISSON {g(a.get('nu', a['E'] / (2 * m._g(a)) - 1))}",
            f"DENSITY {g(a.get('rho', 0) * G0 / 1e3)}",
            f"ALPHA {g(a.get('alpha', 0))}",
        ]
    o += ["END DEFINE MATERIAL", "CONSTANTS"]
    for k, q in enumerate(used, 1):
        v = [ms[r] for r, w in zip(m.mids, m.mmat, strict=True) if w == q] + [
            ps[r] for r, w in zip(m.pids, m.pmat, strict=True) if w == q
        ]
        o += wrap(f"MATERIAL MATERIAL{k} MEMB {lst(v)}")
    bet: dict = {}
    for e in range(len(m.mids)):
        P = m.X[m.conn[e]] + m.off[e]
        T = staad_axes(P[0], P[1], m.up)
        b = round(math.degrees(math.atan2(m.E[e, 2] @ T[2], m.E[e, 2] @ T[1])), 6)
        if abs(b) > 1e-6:
            bet.setdefault(b, []).append(e + 1)
    for b, v in bet.items():
        o += wrap(f"BETA {g(b)} MEMB {lst(v)}")
    sup: dict = {}
    for i in range(m.n):
        if m.fix[i].any() or m.spring[i].any():
            sup.setdefault((tuple(m.fix[i].tolist()), tuple(m.spring[i].tolist())), []).append(i + 1)
    if sup:
        o.append("SUPPORTS")
    dof = list(DOF)
    for (f, s), v in sup.items():
        if all(f):
            d = "FIXED"
        elif f == (True,) * 3 + (False,) * 3 and not any(s):
            d = "PINNED"
        else:
            d = "FIXED BUT " + " ".join(
                f"K{dof[k]} {g(s[k] / (1e3 if k < 3 else 1e3 * 180 / math.pi))}" if s[k] else dof[k]
                for k in range(6)
                if not f[k]
            )
        o += wrap(f"{lst(v)} {d}")
    rl = []
    back = {0: "FX", 2: "FY", 1: "FZ", 3: "MX", 5: "MY", 4: "MZ"}
    for e in np.flatnonzero(m.rel.any(1)):
        for end, w in ((0, "START"), (6, "END")):
            q = [back[k] for k in range(6) if m.rel[e, end + k]]
            if q:
                rl.append(f"{e + 1} {w} {' '.join(q)}")
    if rl:
        o += ["MEMBER RELEASE", *rl]
    ofs = [
        f"{e + 1} {w} {' '.join(g(v) for v in m.off[e, q])}"
        for e in range(len(m.mids))
        for q, w in enumerate(("START", "END"))
        if m.off[e, q].any()
    ]
    if ofs:
        o += ["MEMBER OFFSET", *ofs]
    for k, w in ((1, "TRUSS"), (2, "TENSION"), (3, "COMPRESSION")):
        v = (np.flatnonzero(m.kind == k) + 1).tolist()
        if v:
            o += [f"MEMBER {w}", *wrap(lst(v))]
    for _, a in m.dia:
        o += wrap(f"SLAVE {'ZX' if m.up == 1 else 'XY'} MASTER {a[0] + 1} JOINT {lst((a[1:] + 1).tolist())}")
    cn = {}
    for c, (k, r) in enumerate(m.cases.items()):
        cn[k] = c + 1
        o.append(f"LOAD {c + 1} {re.sub(r'[^A-Za-z0-9 ]', ' ', str(r.get('label') or k))[:50]}")
        gr = r.get("gravity", [0, 0, 0])
        o += [f"SELFWEIGHT {'XYZ'[a]} {g(gr[a] / G0)}" for a in range(3) if gr[a]]
        nl = [
            f"{ns[q['node']]} " + " ".join(f"{dof[a]} {g(v / 1e3)}" for a, v in enumerate(q["f"]) if v)
            for q in r.get("nodal", [])
            if any(q["f"])
        ]
        if nl:
            o += ["JOINT LOAD", *nl]
        ml = []
        for q in [
            *({**u, "a": 0.0, "b": 1.0, "qa": u["q"], "qb": u["q"]} for u in r.get("uniform", [])),
            *r.get("line", []),
        ]:
            e = m.mix[q["member"]]
            qa, qb = np.array(q["qa"], float), np.array(q["qb"], float)
            if q.get("system", "global") == "local":
                qa, qb = m.E[e].T @ qa, m.E[e].T @ qb
            for a in range(3):
                if qa[a] or qb[a]:
                    if q["a"] == 0 and q["b"] == 1 and qa[a] == qb[a]:
                        ml.append(f"{e + 1} UNI G{'XYZ'[a]} {g(qa[a] / 1e3)}")
                    else:
                        ml.append(
                            f"{e + 1} TRAP G{'XYZ'[a]} {g(qa[a] / 1e3)} {g(qb[a] / 1e3)} {g(q['a'] * m.L[e])} {g(q['b'] * m.L[e])}"
                        )
        for q in r.get("point", []):
            e = m.mix[q["member"]]
            f = np.array(q["f"], float)
            if q.get("system", "global") == "local":
                f = np.r_[m.E[e].T @ f[:3], m.E[e].T @ f[3:]]
            ml += [
                f"{e + 1} {'CON' if a < 3 else 'CMOM'} G{'XYZ'[a % 3]} {g(f[a] / 1e3)} {g(q['t'] * m.L[e])}"
                for a in range(6)
                if f[a]
            ]
        if ml:
            o += ["MEMBER LOAD", *ml]
        if r.get("pressure"):
            o.append("ELEMENT LOAD")
            o += [
                f"{ps[q['plate']]} PR {'' if q.get('direction', 'normal') == 'normal' else 'G' + q['direction']} {g(q['p'] / 1e3)}"
                for q in r["pressure"]
            ]
        if r.get("thermal"):
            o += ["TEMPERATURE LOAD", *(f"{ms[q['member']]} TEMP {g(q['delta_k'])}" for q in r["thermal"])]
        if r.get("settlement"):
            o.append("SUPPORT DISPLACEMENT LOAD")
            o += [
                f"{ns[q['node']]} "
                + " ".join(f"{dof[a]} {g(v * (1 if a < 3 else 180 / math.pi))}" for a, v in enumerate(q["u"]) if v)
                for q in r["settlement"]
                if any(q["u"])
            ]
    n = len(cn)
    skipped = []
    for k, f in m.combos.items():
        if any(q not in cn for q in f):
            skipped.append(k)
            continue
        n += 1
        o.append(f"LOAD COMB {n} {re.sub(r'[^A-Za-z0-9 ]', ' ', k)}")
        q = [f"{cn[a]} {g(v)}" for a, v in f.items()]
        o += [" ".join(q[j : j + 6]) for j in range(0, len(q), 6)]
    o += ["PERFORM ANALYSIS PRINT STATICS CHECK", "FINISH"]
    return {
        "std_text": "\n".join(o) + "\n",
        "nodes": ns,
        "members": ms,
        "plates": ps,
        "cases": cn,
        "combinations_not_exported": skipped,
        "notice": "Run in STAAD.Pro and compare reactions and joint displacements.",
    }
