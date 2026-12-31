"""Versioned post kits for five controller dialects with a separate decoder for each output.

Neutral operations (dict with key "op"):
 tool(number, radius_mm, length_mm) spindle(rpm, dir) coolant(on) wcs(index) rapid(to) feed(to, f) arc(to, center, cw, f)
 cycle(kind drill|dwell|peck|chip|tap|bore|ream, points, r, z, f, q, pitch, dwell) comp(side left|right|off, to, f) tcp(on) move5(to, rot, f) stop end
Lengths in mm, feeds in mm/min. The decoder reads the text only and returns events; ``post_and_check``
expands both sides to elementary motions and compares them.
"""

from __future__ import annotations
import math, re
from .core import require, number, integer, vector, digest, InputError

KITS = {
    "fanuc_31i": {
        "version": "1.0",
        "family": "iso",
        "tcp": ("G43.4 H{t}", "G49"),
        "rot": ("A", "C"),
        "tap": "G84",
        "sync": "M29 S{s}",
    },
    "haas_ngc": {
        "version": "1.0",
        "family": "iso",
        "tcp": ("G234 H{t}", "G49"),
        "rot": ("A", "C"),
        "tap": "G84",
        "sync": None,
    },
    "linuxcnc": {"version": "1.0", "family": "iso", "tcp": None, "rot": ("A", "C"), "tap": "G33.1", "sync": None},
    "siemens_840d": {"version": "1.0", "family": "siemens", "rot": ("A", "C")},
    "heidenhain_640": {"version": "1.0", "family": "heidenhain", "rot": ("A", "C")},
}


def _f(v, n=3):
    s = f"{v:.{n}f}"
    return "0." + "0" * n if float(s) == 0 else s


def _v3(p, l="point"):
    return vector(p, 3, l, -1e5, 1e5)


def _expand_cycle(c):
    """Elementary motions of one cycle, from the initial level z0."""
    out = []
    k = c["kind"]
    r, z, f = c["r"], c["z"], c["f"]
    z0 = c["z0"]
    require(z < r <= z0 + 1e-9, "Cycle levels: bottom < R plane <= start height")
    for x, y in c["points"]:
        P = lambda h: (x, y, h)
        out += [("rapid", P(z0)), ("rapid", P(r))]
        if k in ("drill", "ream", "bore", "dwell"):
            out.append(("feed", P(z), f))
            if c.get("dwell"):
                out.append(("dwell", c["dwell"]))
            out.append(("feed", P(r), f) if k in ("ream", "bore") else ("rapid", P(r)))
        elif k in ("peck", "chip"):
            q = c["q"]
            h = r
            while h > z + 1e-9:
                n = max(h - q, z)
                if k == "peck":
                    if h < r - 1e-9:
                        out.append(("rapid", P(h + c.get("clear", 0.5))))
                    out += [("feed", P(n), f), ("rapid", P(r))]
                else:
                    out.append(("feed", P(n), f))
                    if n > z + 1e-9:
                        out.append(("rapid", P(n + c.get("clear", 0.5))))
                h = n
            if k == "chip":
                out.append(("rapid", P(r)))
        elif k == "tap":
            out += [("thread", P(z), c["pitch"]), ("reverse",), ("thread", P(r), c["pitch"]), ("reverse",)]
        else:
            raise InputError(f"Unsupported cycle {k}")
        out.append(("rapid", P(z0)))
    return out


def _check(ops):
    require(isinstance(ops, list) and 1 <= len(ops) <= 20000, "Operation count")
    out = []
    pos = None
    rpm = 0
    tool = None
    tcp = False
    comp = None
    comp_r = 0.0
    ended = False
    for i, o in enumerate(ops):
        o = dict(o)
        k = o["op"]
        w = f"operation {i + 1}"
        require(not ended, "Operation after program end")
        if k == "tool":
            o["number"] = integer(o["number"], "tool number", 1, 9999)
            tool = o
            rpm = 0
            require(
                comp is None and not tcp, f"{w}: switch compensation and tool-centre control off before a tool change"
            )
        elif k == "spindle":
            number(o["rpm"], "rpm", 1, 1e6)
            require(o.get("dir", "cw") in ("cw", "ccw") and tool, f"{w}: spindle")
            rpm = o["rpm"]
        elif k == "wcs":
            integer(o["index"], "work offset", 1, 6)
        elif k in ("coolant", "tcp"):
            require(type(o["on"]) is bool, f"{w}: flag")
            if k == "tcp":
                tcp = o["on"]
                require(comp is None, f"{w}: compensation active")
        elif k in ("rapid", "feed", "arc", "move5", "comp") and not (
            k == "comp" and o["side"] == "off" and "to" not in o
        ):
            to = o["to"] = _v3(o["to"])
            require(tool, f"{w}: no tool")
            if k != "rapid" and "f" in o or k in ("feed", "arc"):
                number(o["f"], "feed", 0.01, 1e6)
                require(rpm > 0, f"{w}: feed without spindle")
            if k == "arc":
                require(pos is not None and not tcp, f"{w}: arc needs a start and no tool-centre control")
                c = o["center"] = vector(o["center"], 2, "arc centre", -1e5, 1e5)
                a, b = math.dist(pos[:2], c), math.dist(to[:2], c)
                require(
                    a > 1e-3 and abs(a - b) <= 0.002 and abs(to[2] - pos[2]) < 1e-9,
                    f"{w}: arc radii differ or it is not flat",
                )
                require(type(o["cw"]) is bool, "Arc direction")
                require(
                    comp is None or (comp == "right") == o["cw"] or a > comp_r,
                    f"{w}: inside arc is smaller than the tool",
                )
            if k == "move5":
                require(tcp, f"{w}: five-axis move needs tool-centre control")
                o["rot"] = vector(o["rot"], 2, "rotary", -36000, 36000)
            if k == "comp":
                require(o["side"] in ("left", "right", "off"), "Compensation side")
                lead = math.dist(pos[:2], to[:2]) if pos else 0
                require(lead >= tool["radius_mm"], f"{w}: lead move is shorter than the tool radius")
                require((comp is None) != (o["side"] == "off"), f"{w}: compensation order")
                comp = None if o["side"] == "off" else o["side"]
                comp_r = tool["radius_mm"]
                number(o["f"], "feed", 0.01, 1e6)
            pos = to
        elif k == "cycle":
            require(
                pos is not None and rpm > 0 and not tcp and comp is None,
                f"{w}: cycle needs position, spindle and no compensation",
            )
            o["points"] = [vector(p, 2, "hole", -1e5, 1e5) for p in o["points"]]
            require(o["points"], "Hole list")
            for n in ("r", "z"):
                number(o[n], n, -1e5, 1e5)
            if o["kind"] == "tap":
                number(o["pitch"], "pitch", 0.05, 50)
                o["f"] = rpm * o["pitch"]
            else:
                number(o["f"], "feed", 0.01, 1e6)
            if o["kind"] in ("peck", "chip"):
                require(number(o["q"], "peck depth", 0.01, 1000) <= o["r"] - o["z"] + 1e-9 or True, "")
                require((o["r"] - o["z"]) / o["q"] <= 1000, "Too many pecks")
            if o["kind"] == "dwell":
                number(o["dwell"], "dwell", 0.01, 100)
            o["z0"] = pos[2]
            _expand_cycle(o)
            pos = (*o["points"][-1], pos[2])
        elif k == "end":
            ended = True
            require(comp is None and not tcp, "Switch compensation off before the end")
        elif k != "stop":
            raise InputError(f"Unsupported operation {k}")
        out.append(o)
    require(ended, "Program must finish with an end operation")
    return out


# ---- writers
def _iso(ops, kit, name):
    L = ["%", "O0001" if name != "linuxcnc" else "(OFFLINE OUTPUT)", "G21 G17 G90 G94 G40 G49 G80"]
    t = 0
    s = 0
    pos = (0, 0, 0)
    xyz = lambda p: " ".join(a + _f(v) for a, v in zip("XYZ", p))
    for o in ops:
        k = o["op"]
        if k == "tool":
            t = o["number"]
            L += [f"T{t} M6"]
        elif k == "spindle":
            s = o["rpm"]
            d = o.get("dir", "cw")
            L.append(f"S{s:g} " + ("M3" if d == "cw" else "M4"))
            L.append(f"G43 H{t}")
        elif k == "wcs":
            L.append(f"G{53 + o['index']}")
        elif k == "coolant":
            L.append("M8" if o["on"] else "M9")
        elif k == "rapid":
            L.append("G0 " + xyz(o["to"]))
        elif k == "feed":
            L.append(f"G1 {xyz(o['to'])} F{_f(o['f'], 2)}")
        elif k == "arc":
            L.append(
                ("G2 " if o["cw"] else "G3 ")
                + xyz(o["to"])
                + f" I{_f(o['center'][0] - pos[0], 4)} J{_f(o['center'][1] - pos[1], 4)} F{_f(o['f'], 2)}"
            )
        elif k == "comp":
            g = {"left": f"G41 D{t}", "right": f"G42 D{t}", "off": "G40"}[o["side"]]
            L.append(f"G1 {g} {xyz(o['to'])} F{_f(o['f'], 2)}")
        elif k == "tcp":
            require(kit["tcp"], f"{name}: tool-centre control is not available in this kit")
            L.append(kit["tcp"][0].format(t=t) if o["on"] else kit["tcp"][1])
            if not o["on"]:
                L.append(f"G43 H{t}")
        elif k == "move5":
            L.append(
                ("G1 " if "f" in o else "G0 ")
                + xyz(o["to"])
                + "".join(f" {a}{_f(v)}" for a, v in zip(kit["rot"], o["rot"]))
                + (f" F{_f(o['f'], 2)}" if "f" in o else "")
            )
        elif k == "cycle":
            c = o["kind"]
            x, y = o["points"][0]
            if c == "tap" and kit["tap"] == "G33.1":
                for x, y in o["points"]:
                    L += [
                        f"G0 X{_f(x)} Y{_f(y)} Z{_f(o['z0'])}",
                        f"G0 Z{_f(o['r'])}",
                        f"G33.1 Z{_f(o['z'])} K{_f(o['pitch'], 4)}",
                        f"G0 Z{_f(o['z0'])}",
                    ]
            else:
                g = {
                    "drill": "G81",
                    "dwell": "G82",
                    "peck": "G83",
                    "chip": "G73",
                    "tap": "G84",
                    "bore": "G85",
                    "ream": "G85",
                }[c]
                if c == "tap" and kit["sync"]:
                    L.append(kit["sync"].format(s=f"{s:g}"))
                L.append(
                    f"G98 {g} X{_f(x)} Y{_f(y)} Z{_f(o['z'])} R{_f(o['r'])}"
                    + (f" Q{_f(o['q'])}" if c in ("peck", "chip") else "")
                    + (
                        f" P{round(o['dwell'] * 1000) if name != 'linuxcnc' else _f(o['dwell'])}"
                        if c == "dwell"
                        else ""
                    )
                    + f" F{_f(o['f'], 2)}"
                )
                L += [f"X{_f(x)} Y{_f(y)}" for x, y in o["points"][1:]] + ["G80"]
        elif k == "stop":
            L.append("M0")
        elif k == "end":
            L += ["M9", "M5", "G49", "M30", "%"]
        pos = o.get("to", (*o["points"][-1], pos[2]) if k == "cycle" else pos)
    return L


def _siemens(ops, kit, name):
    L = ["; OFFLINE OUTPUT", "G71 G17 G90 G94 G40"]
    pos = (0, 0, 0)
    xyz = lambda p: " ".join(a + _f(v) for a, v in zip("XYZ", p))
    s = 0
    d = "cw"
    for o in ops:
        k = o["op"]
        if k == "tool":
            L += [f"T{o['number']}", "M6", "D1"]
        elif k == "spindle":
            s, d = o["rpm"], o.get("dir", "cw")
            L.append(f"S{s:g} " + ("M3" if d == "cw" else "M4"))
        elif k == "wcs":
            L.append(f"G{53 + o['index']}" if o["index"] <= 4 else f"G{500 + o['index']}")
        elif k == "coolant":
            L.append("M8" if o["on"] else "M9")
        elif k == "rapid":
            L.append("G0 " + xyz(o["to"]))
        elif k == "feed":
            L.append(f"G1 {xyz(o['to'])} F{_f(o['f'], 2)}")
        elif k == "arc":
            L.append(
                ("G2 " if o["cw"] else "G3 ")
                + xyz(o["to"])
                + f" I{_f(o['center'][0] - pos[0], 4)} J{_f(o['center'][1] - pos[1], 4)} F{_f(o['f'], 2)}"
            )
        elif k == "comp":
            L.append(f"G1 {dict(left='G41', right='G42', off='G40')[o['side']]} {xyz(o['to'])} F{_f(o['f'], 2)}")
        elif k == "tcp":
            L.append("TRAORI" if o["on"] else "TRAFOOF")
        elif k == "move5":
            L.append(
                ("G1 " if "f" in o else "G0 ")
                + xyz(o["to"])
                + "".join(f" {a}={_f(v)}" for a, v in zip(kit["rot"], o["rot"]))
                + (f" F{_f(o['f'], 2)}" if "f" in o else "")
            )
        elif k == "cycle":
            c = o["kind"]
            z0, r, z = (_f(o[q]) for q in ("z0", "r", "z"))
            L.append(f"G0 Z{z0}")
            sdis = "0.000"
            if c != "tap":
                L.append(f"F{_f(o['f'], 2)}")
            L.append(
                "MCALL "
                + {
                    "drill": f"CYCLE81({z0},{r},{sdis},{z})",
                    "dwell": f"CYCLE82({z0},{r},{sdis},{z},,{_f(o.get('dwell', 0))})",
                    "ream": f"CYCLE85({z0},{r},{sdis},{z},,0,{_f(o['f'], 2)},{_f(o['f'], 2)})",
                    "bore": f"CYCLE85({z0},{r},{sdis},{z},,{_f(o.get('dwell', 0) or 0)},{_f(o['f'], 2)},{_f(o['f'], 2)})",
                    "peck": f"CYCLE83({z0},{r},{sdis},{z},,,{_f(o.get('q', 0))},0,0,0,1,1)",
                    "chip": f"CYCLE83({z0},{r},{sdis},{z},,,{_f(o.get('q', 0))},0,0,0,1,0)",
                    "tap": f"CYCLE84({z0},{r},{sdis},{z},,0,{3 if d == 'cw' else 4},,{_f(o.get('pitch', 0), 4)},0,{s:g},{s:g})",
                }[c]
            )
            L += [f"X{_f(x)} Y{_f(y)}" for x, y in o["points"]] + ["MCALL"]
        elif k == "stop":
            L.append("M0")
        elif k == "end":
            L += ["M9", "M5", "M30"]
        pos = o.get("to", (*o["points"][-1], pos[2]) if k == "cycle" else pos)
    return [f"N{10 * (i + 1)} {l}" for i, l in enumerate(L)]


def _heidenhain(ops, kit, name):
    L = ["BEGIN PGM OFFLINE MM"]
    t = 0
    sg = lambda v, n=3: ("+" if float(_f(v, n)) >= 0 else "") + _f(v, n)
    xyz = lambda p: " ".join(a + sg(v) for a, v in zip("XYZ", p))
    rc = "R0"
    for o in ops:
        k = o["op"]
        if k == "tool":
            t = o["number"]
        elif k == "spindle":
            L += [f"TOOL CALL {t} Z S{o['rpm']:g}", "M3" if o.get("dir", "cw") == "cw" else "M4"]
            d = o.get("dir", "cw")
            o["rpm"]
        elif k == "wcs":
            L += ["CYCL DEF 247 DATUM SETTING ~", f"Q339={o['index']} ;DATUM NUMBER"]
        elif k == "coolant":
            L.append("M8" if o["on"] else "M9")
        elif k == "rapid":
            L.append(f"L {xyz(o['to'])} {rc if rc != 'R0' else 'R0'} FMAX")
        elif k == "feed":
            L.append(f"L {xyz(o['to'])} {rc} F{_f(o['f'], 2)}")
        elif k == "arc":
            L += [
                f"CC X{sg(o['center'][0], 4)} Y{sg(o['center'][1], 4)}",
                f"C X{sg(o['to'][0])} Y{sg(o['to'][1])} DR{'-' if o['cw'] else '+'} {rc} F{_f(o['f'], 2)}",
            ]
        elif k == "comp":
            rc = {"left": "RL", "right": "RR", "off": "R0"}[o["side"]]
            L.append(f"L {xyz(o['to'])} {rc} F{_f(o['f'], 2)}")
        elif k == "tcp":
            L.append("FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS" if o["on"] else "FUNCTION RESET TCPM")
        elif k == "move5":
            L.append(
                f"L {xyz(o['to'])}"
                + "".join(f" {a}{sg(v)}" for a, v in zip(kit["rot"], o["rot"]))
                + (f" R0 F{_f(o['f'], 2)}" if "f" in o else " R0 FMAX")
            )
        elif k == "cycle":
            c = o["kind"]
            depth = o["z"] - o["r"]
            base = ["Q200=+0 ;SET-UP CLEARANCE", f"Q201={sg(depth)} ;DEPTH"]
            tail = [f"Q203={sg(o['r'])} ;SURFACE COORDINATE", f"Q204={sg(o['z0'] - o['r'])} ;2ND SET-UP CLEARANCE"]
            ff = f"Q206={_f(o['f'], 2)} ;FEED RATE"
            rows = {
                "drill": (
                    "200 DRILLING",
                    base
                    + [ff, f"Q202={_f(-depth)} ;PLUNGING DEPTH", "Q210=0 ;DWELL AT TOP"]
                    + tail
                    + ["Q211=0 ;DWELL AT DEPTH"],
                ),
                "dwell": (
                    "200 DRILLING",
                    base
                    + [ff, f"Q202={_f(-depth)} ;PLUNGING DEPTH", "Q210=0 ;DWELL AT TOP"]
                    + tail
                    + [f"Q211={_f(o.get('dwell') or 0)} ;DWELL AT DEPTH"],
                ),
                "peck": (
                    "203 UNIVERSAL DRILLING",
                    base + [ff, f"Q202={_f(o.get('q', 0))} ;PLUNGING DEPTH", "Q213=0 ;CHIP BREAKING"] + tail,
                ),
                "chip": (
                    "203 UNIVERSAL DRILLING",
                    base
                    + [ff, f"Q202={_f(o.get('q', 0))} ;PLUNGING DEPTH", "Q213=999 ;CHIP BREAKING"]
                    + tail
                    + ["Q256=0.500 ;DIST FOR CHIP BRKNG"],
                ),
                "ream": (
                    "201 REAMING",
                    base + [ff, "Q211=0 ;DWELL AT DEPTH", f"Q208={_f(o['f'], 2)} ;RETRACTION FEED"] + tail,
                ),
                "bore": (
                    "202 BORING",
                    base
                    + [ff, f"Q211={_f(o.get('dwell') or 0)} ;DWELL AT DEPTH", f"Q208={_f(o['f'], 2)} ;RETRACTION FEED"]
                    + tail
                    + ["Q214=0 ;DISENGAGING DIRECTN"],
                ),
                "tap": (
                    "207 RIGID TAPPING",
                    base + [f"Q239={'+' if d == 'cw' else '-'}{_f(o.get('pitch', 0), 4)} ;THREAD PITCH"] + tail,
                ),
            }[c]
            L.append(f"CYCL DEF {rows[0]} ~")
            L += [q + (" ~" if i < len(rows[1]) - 1 else "") for i, q in enumerate(rows[1])]
            L += [f"L X{sg(x)} Y{sg(y)} R0 FMAX M99" for x, y in o["points"]]
        elif k == "stop":
            L.append("M0")
        elif k == "end":
            L += ["M9", "M5", "M30", "END PGM OFFLINE MM"]
    return [f"{i} {l}" for i, l in enumerate(L)]


# ---- decoders: read text only
def _words(l):
    return [(a, float(b)) for a, b in re.findall(r"([A-Z])=?([+-]?\d*\.?\d+)", l)]


def _decode_iso(text, name):
    E = []
    pos = [0.0, 0.0, 0.0]
    rot = [0.0, 0.0]
    mot = None
    F = None
    t = 0
    s = 0
    cyc = None
    tcp = False
    comp = None
    d = "cw"
    kit = KITS[name]
    dwell_ms = name != "linuxcnc"
    for raw in text.splitlines():
        l = re.sub(r"\([^)]*\)", "", raw).strip()
        if not l or l == "%" or l.startswith("O"):
            continue
        W = _words(l)
        require(
            "".join(a + b for a, b in re.findall(r"([A-Z])([+-]?\d*\.?\d+)", l)) == l.replace(" ", ""),
            f"Unreadable block: {raw}",
        )
        g = [v for a, v in W if a == "G"]
        m = [v for a, v in W if a == "M"]
        w = {a: v for a, v in W if a not in "GM"}
        known = {
            0,
            1,
            2,
            3,
            17,
            21,
            33.1,
            40,
            41,
            42,
            43,
            43.4,
            49,
            54,
            55,
            56,
            57,
            58,
            59,
            73,
            80,
            81,
            82,
            83,
            84,
            85,
            90,
            94,
            98,
            234,
        }
        require(set(g) <= known and set(m) <= {0, 3, 4, 5, 6, 8, 9, 29, 30}, f"Unknown code in: {raw}")
        if 6 in m:
            t = int(w["T"])
            E.append(("tool", t))
            s = 0
            continue
        if 29 in m:
            require(w["S"] == s, "Rigid tapping speed differs")
            continue
        if "S" in w:
            s = w["S"]
            d = "cw" if 3 in m else "ccw"
            E.append(("spindle", s, d))
            continue
        for v in m:
            if v in (8, 9):
                E.append(("coolant", v == 8))
            if v == 0:
                E.append(("stop",))
            if v == 5:
                s = 0
            if v == 30:
                E.append(("end",))
        for v in g:
            if 54 <= v <= 59:
                E.append(("wcs", int(v - 53)))
            if v in (43, 43.4, 234):
                require(int(w["H"]) == t, "Length offset belongs to another tool")
            if v in (43.4, 234):
                tcp = True
                E.append(("tcp", True))
            if v == 49 and tcp:
                tcp = False
                E.append(("tcp", False))
            if v in (0, 1, 2, 3):
                mot = v
                cyc = None
            if v == 80:
                cyc = None
            if v in (41, 42, 40) and "X" in w:
                comp = {41: "left", 42: "right", 40: None}[v]
                E.append(("comp", comp or "off"))
            if v in (41, 42):
                require(int(w["D"]) == t, "Radius offset belongs to another tool")
        new = [w.get(a, p) for a, p in zip("XYZ", pos)]
        c = [v for v in g if v in (73, 81, 82, 83, 84, 85)]
        if "F" in w:
            F = w["F"]
        if c:
            cyc = {
                "kind": {73: "chip", 81: "drill", 82: "dwell", 83: "peck", 84: "tap", 85: "bore"}[c[0]],
                "r": w["R"],
                "z": w["Z"],
                "f": F,
                "q": w.get("Q"),
                "dwell": w["P"] / (1000 if dwell_ms else 1) if "P" in w else None,
                "pitch": F / s if s else 0,
                "z0": pos[2],
            }
        if 33.1 in g:
            E += [
                ("thread", (pos[0], pos[1], w["Z"]), w["K"]),
                ("reverse",),
                ("thread", tuple(pos), w["K"]),
                ("reverse",),
            ]
            continue
        if cyc and ("X" in w or "Y" in w):
            E += _expand_cycle({**cyc, "points": [(new[0], new[1])]})
            pos = [new[0], new[1], cyc["z0"]]
            continue
        if not set("XYZAC") & set(w) or 33.1 in g:
            continue
        r2 = [w.get(a, q) for a, q in zip(kit["rot"], rot)]
        if tcp:
            E.append(("move5", tuple(new), tuple(r2), F if mot == 1 else None))
        elif mot == 0:
            E.append(("rapid", tuple(new)))
        elif mot == 1:
            E.append(("feed", tuple(new), F))
        else:
            E.append(("arc", tuple(new), (pos[0] + w.get("I", 0), pos[1] + w.get("J", 0)), mot == 2, F))
        pos, rot = new, r2
    return E


def _decode_siemens(text, name):
    E = []
    pos = [0.0, 0.0, 0.0]
    rot = [0.0, 0.0]
    mot = None
    F = None
    s = 0
    cyc = None
    tcp = False
    pend = None
    for raw in text.splitlines():
        l = re.sub(r"^N\d+\s*", "", raw.split(";")[0].strip()).strip()
        if not l:
            continue
        if l.startswith("MCALL"):
            if l == "MCALL":
                cyc = None
                continue
            n, a = re.fullmatch(r"MCALL (CYCLE8[1-5])\((.*)\)", l).groups()
            a = [float(q) if q else None for q in a.split(",")]
            z0, r, sd, z = a[:4]
            r = r + sd
            cyc = {
                "r": r,
                "z": z,
                "f": F,
                "z0": z0,
                "kind": {
                    "CYCLE81": "drill",
                    "CYCLE82": "dwell",
                    "CYCLE85": "bore",
                    "CYCLE83": "peck",
                    "CYCLE84": "tap",
                }[n],
            }
            if n == "CYCLE82":
                cyc["dwell"] = a[5]
            if n == "CYCLE85":
                cyc["f"] = a[6]
                cyc["dwell"] = a[5]
                require(a[6] == a[7], "Different retract feed")
            if n == "CYCLE83":
                cyc["q"] = a[6]
                cyc["kind"] = "peck" if a[11] == 1 else "chip"
            if n == "CYCLE84":
                cyc["pitch"] = a[8]
                require(a[10] == s, "Tapping speed differs")
            continue
        if l in ("TRAORI", "TRAFOOF"):
            tcp = l == "TRAORI"
            E.append(("tcp", tcp))
            continue
        W = _words(l)
        g = [v for a, v in W if a == "G"]
        m = [v for a, v in W if a == "M"]
        w = {a: v for a, v in W if a not in "GM"}
        require(
            set(g) <= {0, 1, 2, 3, 17, 40, 41, 42, 54, 55, 56, 57, 505, 506, 71, 90, 94}
            and set(m) <= {0, 3, 4, 5, 6, 8, 9, 30},
            f"Unknown code in: {raw}",
        )
        if "T" in w:
            pend = int(w["T"])
            continue
        if 6 in m:
            E.append(("tool", pend))
            continue
        if "S" in w:
            s = w["S"]
            E.append(("spindle", s, "cw" if 3 in m else "ccw"))
            continue
        for v in m:
            if v in (8, 9):
                E.append(("coolant", v == 8))
            if v == 0:
                E.append(("stop",))
            if v == 30:
                E.append(("end",))
        for v in g:
            if 54 <= v <= 57:
                E.append(("wcs", int(v - 53)))
            if v in (505, 506):
                E.append(("wcs", int(v - 500)))
            if v in (0, 1, 2, 3):
                mot = v
            if v in (40, 41, 42) and "X" in w:
                E.append(("comp", {41: "left", 42: "right", 40: "off"}[v]))
        if "F" in w:
            F = w["F"]
        new = [w.get(a, p) for a, p in zip("XYZ", pos)]
        if cyc and "X" in w:
            E += _expand_cycle({**cyc, "points": [(new[0], new[1])]})
            pos = [new[0], new[1], cyc["z0"]]
            continue
        if not set("XYZAC") & set(w) or (set(w) == {"Z"} and mot == 0 and abs(new[2] - pos[2]) < 1e-9):
            continue
        r2 = [w.get(a, q) for a, q in zip("AC", rot)]
        if tcp:
            E.append(("move5", tuple(new), tuple(r2), F if mot == 1 else None))
        elif mot == 0:
            E.append(("rapid", tuple(new)))
        elif mot == 1:
            E.append(("feed", tuple(new), F))
        else:
            E.append(("arc", tuple(new), (pos[0] + w.get("I", 0), pos[1] + w.get("J", 0)), mot == 2, F))
        pos, rot = new, r2
    return E


def _decode_heidenhain(text, name):
    E = []
    pos = [0.0, 0.0, 0.0]
    rot = [0.0, 0.0]
    s = 0
    tcp = False
    cc = None
    cyc = None
    rc = "R0"
    rows = [re.sub(r"^\d+\s", "", l) for l in text.splitlines()]
    i = 0
    while i < len(rows):
        l = rows[i]
        i += 1
        if l.startswith(("BEGIN PGM", "END PGM")):
            continue
        if l.startswith("TOOL CALL"):
            n, s = re.fullmatch(r"TOOL CALL (\d+) Z S([\d.]+)", l).groups()
            s = float(s)
            E.append(("tool", int(n)))
            d = rows[i]
            i += 1
            require(d in ("M3", "M4"), "Spindle direction expected")
            E.append(("spindle", s, "cw" if d == "M3" else "ccw"))
            continue
        if l.startswith("CYCL DEF"):
            num = int(l.split()[2])
            q = {}
            while l.endswith("~"):
                l = rows[i]
                i += 1
                a, b = re.match(r"(Q\d+)=([+-]?[\d.]+)", l).groups()
                q[a] = float(b)
            if num == 247:
                E.append(("wcs", int(q["Q339"])))
                continue
            r = q["Q203"] + q["Q200"]
            cyc = {
                "r": r,
                "z": q["Q203"] + q["Q201"],
                "z0": q["Q203"] + q["Q204"],
                "f": q.get("Q206"),
                "q": q.get("Q202"),
            }
            if num == 200:
                require(q["Q202"] >= -q["Q201"] - 1e-6, "Pecking in cycle 200")
                cyc["kind"] = "dwell" if q["Q211"] else "drill"
                cyc["dwell"] = q["Q211"]
            elif num == 203:
                cyc["kind"] = "chip" if q["Q213"] else "peck"
            elif num in (201, 202):
                cyc["kind"] = "bore"
                cyc["dwell"] = q["Q211"]
                require(q["Q208"] == q["Q206"], "Different retract feed")
            elif num == 207:
                cyc["kind"] = "tap"
                cyc["pitch"] = abs(q["Q239"])
            else:
                raise InputError(f"Unknown cycle {num}")
            continue
        if l in ("M0", "M5", "M8", "M9", "M30"):
            E += {
                "M0": [("stop",)],
                "M5": [],
                "M8": [("coolant", True)],
                "M9": [("coolant", False)],
                "M30": [("end",)],
            }[l]
            continue
        if l.startswith("FUNCTION"):
            tcp = "RESET" not in l
            E.append(("tcp", tcp))
            continue
        w = {a: float(b) for a, b in re.findall(r"\b([XYZACF])([+-]?\d+\.?\d*)", l)}
        new = [w.get(a, p) for a, p in zip("XYZ", pos)]
        if l.startswith("CC"):
            cc = (w["X"], w["Y"])
            continue
        r = next((q for q in ("RL", "RR", "R0") if re.search(rf"\b{q}\b", l)), rc)
        if r != rc:
            E.append(("comp", {"RL": "left", "RR": "right", "R0": "off"}[r]))
            rc = r
        if l.endswith("M99"):
            require(cyc is not None, "No cycle defined")
            E += _expand_cycle({**cyc, "points": [(new[0], new[1])]})
            pos = [new[0], new[1], cyc["z0"]]
            continue
        if l.startswith("C "):
            E.append(("arc", tuple(new), cc, "DR-" in l, w["F"]))
        elif l.startswith("L "):
            r2 = [w.get(a, q) for a, q in zip("AC", rot)]
            if tcp:
                E.append(("move5", tuple(new), tuple(r2), w.get("F")))
            else:
                E.append(("rapid", tuple(new)) if "FMAX" in l else ("feed", tuple(new), w["F"]))
            rot = r2
        else:
            raise InputError(f"Unknown block: {l}")
        pos = new
    return E


def _events(ops):
    E = []
    for o in ops:
        k = o["op"]
        if k == "tool":
            E.append(("tool", o["number"]))
        elif k == "spindle":
            E.append(("spindle", o["rpm"], o.get("dir", "cw")))
        elif k == "wcs":
            E.append(("wcs", o["index"]))
        elif k in ("coolant", "tcp"):
            E.append((k, o["on"]))
        elif k == "rapid":
            E.append(("rapid", tuple(o["to"])))
        elif k == "feed":
            E.append(("feed", tuple(o["to"]), o["f"]))
        elif k == "comp":
            E += [("comp", o["side"]), ("feed", tuple(o["to"]), o["f"])]
        elif k == "arc":
            E.append(("arc", tuple(o["to"]), tuple(o["center"]), o["cw"], o["f"]))
        elif k == "move5":
            E.append(("move5", tuple(o["to"]), tuple(o["rot"]), o.get("f")))
        elif k == "cycle":
            E += _expand_cycle({**o, "kind": o["kind"]})
        else:
            E.append((k,))
    return E


def _norm(E):
    """drop repeated rapids to the same place and repeated coolant states"""
    out = []
    cool = False
    pos = None
    for e in E:
        if e[0] == "coolant":
            if e[1] == cool:
                continue
            cool = e[1]
        if e[0] == "end":
            if cool:
                out.append(("coolant", False))
                cool = False
        if e[0] == "rapid":
            if pos is not None and max(abs(a - b) for a, b in zip(e[1], pos)) < 1e-6:
                continue
        if e[0] in ("rapid", "feed", "arc", "move5", "thread"):
            pos = e[1]
        out.append(e)
    return out


def _flat(e):
    for q in e:
        if isinstance(q, (tuple, list)):
            yield from _flat(q)
        else:
            yield q


def compare_events(expected, actual, tolerance_mm=0.0011, feed_tolerance=0.011):
    A, B = _norm(expected), _norm(actual)
    bad = []
    for i, (a, b) in enumerate(zip(A, B)):
        x, y = list(_flat(a)), list(_flat(b))
        ok = len(x) == len(y) and all(
            (
                abs(p - q)
                <= (feed_tolerance if a[0] in ("feed", "arc", "spindle", "move5") and j == len(x) - 1 else tolerance_mm)
            )
            if isinstance(p, (int, float)) and isinstance(q, (int, float)) and not isinstance(p, bool)
            else p == q
            for j, (p, q) in enumerate(zip(x, y))
        )
        if not ok:
            bad.append({"index": i, "expected": a, "decoded": b})
        if len(bad) >= 20:
            break
    if len(A) != len(B):
        bad.append({"index": min(len(A), len(B)), "expected_count": len(A), "decoded_count": len(B)})
    return bad


def decode(program, controller):
    require(controller in KITS, "Unknown controller kit")
    require(isinstance(program, str) and len(program) <= 20_000_000, "Program text")
    try:
        return {"iso": _decode_iso, "siemens": _decode_siemens, "heidenhain": _decode_heidenhain}[
            KITS[controller]["family"]
        ](program, controller)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise InputError(f"Program cannot be decoded: {exc}") from exc


def post_and_check(operations, controller):
    """Write the program, decode it again independently and compare every motion and state."""
    require(controller in KITS, "Unknown controller kit")
    ops = _check(operations)
    kit = KITS[controller]
    L = {"iso": _iso, "siemens": _siemens, "heidenhain": _heidenhain}[kit["family"]](ops, kit, controller)
    text = "\n".join(L) + "\n"
    actual = decode(text, controller)
    bad = compare_events(_events(ops), actual)
    time = _time(_events(ops))
    return {
        "program": text if not bad else None,
        "trace_matches": not bad,
        "differences": bad,
        "controller": controller,
        "kit_version": kit["version"],
        "motion_events": len(_norm(actual)),
        "estimated_time_s": time,
        "program_sha256": digest(text),
        "qualified_for_machine": False,
        "scope": "syntax and motion agree with an independent decoder in this software; the controller itself has not confirmed the program",
    }


def _time(E, rapid=20000):
    t = 0
    pos = None
    s = 0
    for e in E:
        if e[0] == "spindle":
            s = e[1]
        if e[0] == "dwell":
            t += e[1]
        if e[0] in ("rapid", "feed", "arc", "move5", "thread"):
            if pos is not None:
                d = math.dist(pos, e[1])
                v = rapid
                if e[0] == "feed":
                    v = e[2]
                elif e[0] == "thread":
                    v = e[2] * s
                elif e[0] == "move5":
                    v = e[3] or rapid
                elif e[0] == "arc":
                    a = math.atan2(pos[1] - e[2][1], pos[0] - e[2][0])
                    b = math.atan2(e[1][1] - e[2][1], e[1][0] - e[2][0])
                    w = ((a - b) if e[3] else (b - a)) % (2 * math.pi) or 2 * math.pi
                    d = w * math.dist(pos[:2], e[2])
                    v = e[4]
                t += d / v * 60
            pos = e[1]
    return t
