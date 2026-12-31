"""A part from a short description in English, by fixed rules.

The text is cut into clauses at words such as "with" and "and". Each clause has a noun (plate, hole, corner ...) and
sizes. Every rule marks the words that it used. Words that no rule used are reported, so nothing is left out in
silence. The result is a list of ordinary steps with named values, which can be changed like any other step.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .core import InputError, require

COUNTS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "single": 1, "pair": 2, "both": 2,
}  # fmt: skip
UNITS = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "inch": 25.4,
    "inches": 25.4,
    '"': 25.4,
    "millimetre": 1.0,
    "millimetres": 1.0,
}
FILLERS = set(
    "add a an of the with and has have having which that is are be it its to each all for by please make create me want i need "
    "part piece mm size sized dimensions measuring about made from on at in into through thru drilled one also then "
    "there will placed located positioned this straight simple plain use @ plate block box body cylinder disc".split()
)
CLEARANCE = {3: 3.4, 4: 4.5, 5: 5.5, 6: 6.6, 8: 9.0, 10: 11.0, 12: 13.5, 16: 17.5, 20: 22.0}  # ISO 273, medium
MATERIALS = {
    "stainless steel": 7900,
    "steel": 7850,
    "aluminium": 2700,
    "aluminum": 2700,
    "brass": 8500,
    "titanium": 4430,
    "nylon": 1140,
    "pla": 1240,
}
NUMBER = r"(\d+(?:\.\d+)?)u?(?![\du])"  # the u marks a number that had a unit
CUT = re.compile(r"\s*(?:;|,(?!\d)|\.(?=\s|$)|\n|\bwith\b|\band\b|\bplus\b)\s*")
HEADS = [
    ("holes", r"\b(?:through[- ]?)?(?:holes?|bores?)\b"),
    ("round", r"\b(?:round(?:ed|s)?(?! bar)|fillet(?:ed|s)?|radii)\b"),
    ("chamfer", r"\bchamfer(?:ed|s)?\b|\bbevel(?:led|s)?\b"),
    ("slot", r"\bslots?\b"),
    ("pocket", r"\b(?:pocket|recess|cavity|cut-?out)\b"),
    ("boss", r"\b(?:boss|stud|pad|raised cylinder)\b"),
    ("hollow", r"\b(?:hollow(?:ed)?|shell(?:ed)?)\b"),
    ("tube", r"\b(?:tube|pipe|ring|sleeve|bushing|washer)\b"),
    ("cylinder", r"\b(?:cylinder|shaft|rod|round bar|pin|dis[ck]|puck)\b"),
    ("sphere", r"\b(?:sphere|ball)\b"),
    ("cone", r"\bcone\b"),
    ("angle", r"\b(?:l[- ]?(?:bracket|profile|shape|angle)|angle bracket)\b"),
    ("box", r"\b(?:plate|block|box|bar|slab|cuboid|cube|sheet|brick|base)\b"),
]
BASES = ("tube", "cylinder", "sphere", "cone", "angle", "box")
# "80 diameter 10 thick" is a diameter of 80, "diameter 10" is one of 10
DIAMETER_FIRST = r"\bdiameter (?:of )?#(?! (?:long|high|tall|thick|deep|wide|apart|from|x)\b)"
EXAMPLES = [
    "plate 100 x 60 x 8 with four 6 mm holes 10 mm from the edges and 3 mm rounded corners",
    "shaft 30 mm diameter, 120 long with 1 mm chamfered edges",
    "disc 80 mm diameter 10 thick with six 7 mm holes on a 60 mm bolt circle and a 20 mm hole in the centre",
    "box 80 x 50 x 30 hollow with 2 mm walls",
    "block 60 x 40 x 20 with a pocket 30 x 20 x 5 deep in the middle",
]


@dataclass
class Clause:
    """One noun with its words. Rules take what they understand; the rest stays."""

    head: str
    text: str

    def __post_init__(self) -> None:
        self.text = re.sub(r"\s+", " ", self.text)

    def take(self, pattern: str) -> re.Match | None:
        found = re.search(pattern, self.text)
        if found:
            self.text = re.sub(r"\s+", " ", f"{self.text[: found.start()]} {self.text[found.end() :]}")
        return found

    def value(self, *patterns: str) -> float | None:
        for p in patterns:
            found = self.take(p.replace("#", NUMBER))
            if found:
                return float(found[1])
        return None

    def left_over(self) -> list[str]:
        words = re.findall(r"[^\s,()]+", self.text)
        return [re.sub(r"(?<=\d)u$", "", w) for w in words if w not in FILLERS and not re.fullmatch(r"[-–:x×|]+", w)]


@dataclass
class Draft:
    """The part that grows clause by clause."""

    features: list[dict] = field(default_factory=list)
    parameters: dict[str, float] = field(default_factory=dict)
    understood: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    base: str = ""
    body: str = "Body1"
    density: float | None = None
    late: list[Callable[[], None]] = field(default_factory=list)

    def named(self, name: str, value: float) -> dict:
        """Keep a value under a name, so that it can be changed in one place."""
        key, n = name, 2
        while key in self.parameters and self.parameters[key] != value:
            key, n = f"{name}{n}", n + 1
        self.parameters[key] = value
        return {"$expr": key}

    def fresh(self, stem: str) -> str:
        used = {f["id"] for f in self.features}
        return next(f"{stem}{n}" for n in range(1, 1000) if f"{stem}{n}" not in used)

    def say(self, text: str) -> None:
        self.understood.append(text)


def expr(text: str) -> dict:
    return {"$expr": text}


def normal(text: str) -> str:
    """Small letters, sizes in mm without unit, one sign for 'by'."""
    text = text.lower().replace("×", " x ").replace("⌀", " diameter ").replace("ø", " diameter ").replace("–", "-")
    text = re.sub(r"\([^)]*\)", lambda m: m[0].replace(",", " | ").replace(";", " | "), text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"\b(?:1/2|half an?) (?=inch)", "0.5 ", text)

    def size(m: re.Match) -> str:
        return f" {float(m[1]) * UNITS[m[2]]:.6g}u "

    text = re.sub(r"(\d+(?:\.\d+)?)\s*-?\s*(millimetres?|mm|cm|inch(?:es)?|m(?![a-z0-9])|\")", size, text)
    text = re.sub(r"(?<=[\du])\s*(?:x|by|\*)\s*(?=\d)", " x ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def clauses(text: str) -> list[Clause]:
    """Pieces between separators; a piece without a noun belongs to the noun before it."""
    out: list[Clause] = []
    waiting = ""
    for piece in filter(None, (p.strip() for p in CUT.split(text))):
        found = [(m.start(), name, m) for name, pattern in HEADS if (m := re.search(pattern, piece))]
        if not found:
            if out:
                out[-1].text += f" , {piece}"
            else:
                waiting += f" {piece} ,"
            continue
        bodies = [f for f in found if f[1] in BASES]
        inside = lambda f: any(g is not f and g[2].start() <= f[2].start() and f[2].end() <= g[2].end() for g in bodies)
        bodies = sorted((f for f in bodies if not inside(f)), key=lambda f: f[0])  # "round bar" is no "bar"
        extras = [f for f in found if f[1] not in BASES]
        had_body = any(q.head in BASES for q in out)
        if bodies and not had_body:
            m = bodies[0][2]
            later = [f[0] for f in extras if f[0] > m.start()]
            end = min(later, default=len(piece))
            cube = " cube" if m[0] == "cube" else ""
            start = 0 if not extras or later else max(f[2].end() for f in extras)
            out.append(Clause(bodies[0][1], f"{waiting} {piece[start : m.start()]} @ {piece[m.end() : end]}{cube}"))
            piece, waiting = (piece[end:] if later else piece[: m.start()]), ""
        if extras:
            m = re.search(dict(HEADS)[extras[0][1]], piece)
            out.append(Clause(extras[0][1], f"{waiting} {piece[: m.start()]} @ {piece[m.end() :]}"))
            waiting = ""
        elif len(bodies) > (0 if had_body else 1):
            out.append(Clause(bodies[-1][1], piece))
    if waiting and not out:
        out.append(Clause("", waiting))
    return out


# -- base bodies ---------------------------------------------------------------------------------
def three_sizes(c: Clause) -> tuple[float, float, float] | None:
    m = c.take(rf"{NUMBER} x {NUMBER} x {NUMBER}")
    if m:
        return float(m[1]), float(m[2]), float(m[3])
    if c.take(r"\bcube\b"):
        side = c.value(r"#")
        return None if side is None else (side, side, side)
    pair = c.take(rf"{NUMBER} x {NUMBER}")
    long, wide = (float(pair[1]), float(pair[2])) if pair else (None, None)
    long = long or c.value(r"# long\b", r"\blength (?:of )?#")
    wide = wide or c.value(r"# (?:wide|deep)\b", r"\b(?:width|depth) (?:of )?#")
    high = c.value(r"# (?:thick|high|tall)\b", r"\b(?:thickness|height) (?:of )?#")
    return (long, wide, high) if long and wide and high else None


def round_sizes(c: Clause) -> tuple[float | None, float | None]:
    """Diameter and length."""
    pair = c.take(rf"{NUMBER} x {NUMBER}")
    if pair:
        c.take(r"\bdiameter\b")
        return float(pair[1]), float(pair[2])
    d = c.value(DIAMETER_FIRST, r"# (?:in )?diameter\b", r"# dia\b")
    if d is None:
        r = c.value(r"\bradius (?:of )?#", r"# radius\b")
        d = None if r is None else 2 * r
    length = c.value(r"# (?:long|high|tall|thick)\b", r"\b(?:length|height|thickness) (?:of )?#")
    if d is None:
        d = c.value(r"#")
    return d, length


def make_box(c: Clause, d: Draft) -> None:
    sizes = three_sizes(c)
    require(sizes is not None, "The block needs three sizes, for example 100 x 60 x 8.")
    names = [d.named(k, v) for k, v in zip(("width", "depth", "height"), sizes, strict=True)]
    shape = {"type": "box", "width": names[0], "depth": names[1], "height": names[2]}
    d.features.append({"id": d.body, "op": "base", "shape": shape})
    d.say(f"Block {sizes[0]:g} × {sizes[1]:g} × {sizes[2]:g} mm")


def make_cylinder(c: Clause, d: Draft) -> None:
    size, length = round_sizes(c)
    require(
        size is not None and length is not None,
        "The cylinder needs a diameter and a length, for example 30 mm diameter, 120 long.",
    )
    d.named("diameter", size)
    shape = {"type": "cylinder", "radius": expr("diameter/2"), "height": d.named("height", length)}
    d.features.append({"id": d.body, "op": "base", "shape": shape})
    d.say(f"Cylinder Ø{size:g} × {length:g} mm")


def make_tube(c: Clause, d: Draft) -> None:
    inner = c.value(
        r"\b(?:inner|inside) (?:diameter )?(?:of )?#", r"# (?:inner|inside)(?: diameter)?\b", r"\bbore (?:of )?#"
    )
    outer = c.value(r"\b(?:outer|outside) (?:diameter )?(?:of )?#", r"# (?:outer|outside)(?: diameter)?\b")
    wall = c.value(r"\bwall(?: thickness)? (?:of )?#", r"# walls?(?: thickness)?\b", r"# thick walls?\b")
    size, length = (
        round_sizes(c)
        if outer is None
        else (None, c.value(r"# (?:long|high|tall|thick)\b", r"\b(?:length|height|thickness) (?:of )?#"))
    )
    outer = outer or size
    if inner is None and wall is not None and outer is not None:
        inner = outer - 2 * wall
    require(
        None not in (outer, inner, length),
        "The tube needs an outer diameter, an inner diameter or a wall, and a length.",
    )
    require(0 < inner < outer, "The inner diameter of the tube must be smaller than the outer one.")
    d.named("diameter", outer)
    d.named("bore", inner)
    shape = {
        "type": "tube",
        "outer_radius": expr("diameter/2"),
        "inner_radius": expr("bore/2"),
        "height": d.named("height", length),
    }
    d.features.append({"id": d.body, "op": "base", "shape": shape})
    d.say(f"Tube Ø{outer:g} / Ø{inner:g} × {length:g} mm")


def make_sphere(c: Clause, d: Draft) -> None:
    size, _ = round_sizes(c)
    require(size is not None, "The sphere needs a diameter.")
    d.named("diameter", size)
    d.features.append({"id": d.body, "op": "base", "shape": {"type": "sphere", "radius": expr("diameter/2")}})
    d.say(f"Sphere Ø{size:g} mm")


def make_cone(c: Clause, d: Draft) -> None:
    top = c.value(r"\btop (?:diameter )?(?:of )?#", r"# (?:at the )?top\b")
    size, length = round_sizes(c)
    require(None not in (size, length, top), "The cone needs a lower diameter, a top diameter and a height.")
    d.named("diameter", size)
    d.named("top_diameter", top)
    shape = {
        "type": "cone",
        "radius": expr("diameter/2"),
        "top_radius": expr("top_diameter/2"),
        "height": d.named("height", length),
    }
    d.features.append({"id": d.body, "op": "base", "shape": shape})
    d.say(f"Cone Ø{size:g} to Ø{top:g} × {length:g} mm")


def make_angle(c: Clause, d: Draft) -> None:
    sizes = three_sizes(c)
    wide = c.value(r"# (?:wide|long)\b", r"\b(?:width|length) (?:of )?#")
    require(
        sizes is not None and wide is not None,
        "The L-bracket needs two legs, a thickness and a width, for example 60 x 40 x 5, 30 wide.",
    )
    a, b, t = sizes
    require(t < min(a, b), "The thickness of the L-bracket must be smaller than its legs.")
    for k, v in (("leg", a), ("back", b), ("thickness", t)):
        d.named(k, v)
    corners = [
        [0, 0],
        [expr("leg"), 0],
        [expr("leg"), expr("thickness")],
        [expr("thickness"), expr("thickness")],
        [expr("thickness"), expr("back")],
        [0, expr("back")],
    ]
    plane = {"origin": [0, 0, 0], "normal": [0, -1, 0], "x": [1, 0, 0]}
    shape = {"type": "profile", "loops": [{"points": corners}], "height": d.named("width", wide), "plane": plane}
    d.features.append({"id": d.body, "op": "base", "shape": shape})
    d.say(f"L-bracket {a:g} × {b:g} × {t:g} mm, {wide:g} mm wide")


# -- features ------------------------------------------------------------------------------------
class Top:
    """Places on the upper side of the base in its own sketch coordinates."""

    def __init__(self, d: Draft) -> None:
        self.square = d.base == "box"
        require(
            d.base in ("box", "cylinder", "tube"),
            "Holes, pockets and bosses need a block, a cylinder or a tube below them.",
        )
        self.centre = [expr("width/2"), expr("depth/2")] if self.square else [0, 0]
        p = d.parameters
        self.middle = (p["width"] / 2, p["depth"] / 2) if self.square else (0.0, 0.0)
        self.half = self.middle if self.square else (p["diameter"] / 2, p["diameter"] / 2)
        self.height = p["height"]

    def shifted(self, dx: float, dy: float) -> list:
        """A place at a distance from the middle; it follows the middle when the block changes."""
        if not self.square:
            return [round(dx, 6), round(dy, 6)]
        return [expr(f"{n}/2{v:+.6g}") if abs(v) > 1e-9 else expr(f"{n}/2") for n, v in (("width", dx), ("depth", dy))]


def count_of(c: Clause) -> int | None:
    m = c.take(r"\b(\d+)(?: (?:x|off|times)\b|(?= (?:@|m\d|equal)))")
    if m:
        return int(m[1])
    m = c.take(r"\b(" + "|".join(k for k in COUNTS if len(k) > 2) + r")\b(?: of)?")
    if m:
        return COUNTS[m[1]]
    return 1 if c.take(r"\ban?\b") else None


def places_of(c: Clause, top: Top, count: int | None, radius: float) -> tuple[list, str]:
    """Centres of holes from words about their place, and the same in short words."""
    fixed = [m.groups() for m in re.finditer(r"\(\s*(-?\d+(?:\.\d+)?)u?\s*\|\s*(-?\d+(?:\.\d+)?)u?\s*\)", c.text)]
    if fixed:
        c.text = re.sub(r"\([^)]*\)", " ", c.text)
        return [
            [float(a), float(b)] for a, b in fixed
        ], f"at {', '.join(f'({float(a):g}, {float(b):g})' for a, b in fixed)}"
    ring = c.value(
        r"\b(?:bolt|pitch|hole)[- ]circle (?:diameter )?(?:of )?(?:diameter )?#",
        r"# (?:diameter )?(?:bolt|pitch|hole)[- ]circle(?: diameter)?\b",
        r"\bpcd (?:of )?#",
        r"# pcd\b",
    )
    if ring is not None:
        n = count or 6
        import math

        spots = [
            top.shifted(ring / 2 * math.cos(2 * math.pi * k / n), ring / 2 * math.sin(2 * math.pi * k / n))
            for k in range(n)
        ]
        return spots, f"on a circle of Ø{ring:g}"
    grid = c.take(
        rf"\b(?:grid (?:of )?)?{NUMBER} x {NUMBER} (?:grid|pattern|array)\b|\bgrid (?:of )?{NUMBER} x {NUMBER}"
    )
    step = c.value(r"# (?:apart|spacing|pitch)\b", r"\b(?:spacing|pitch|spaced|distance) (?:of )?#")
    if grid:
        nx, ny = (int(float(v)) for v in grid.groups() if v is not None)
        require(step is not None, "The grid of holes needs a spacing, for example 20 mm apart.")
        return [
            top.shifted((i - (nx - 1) / 2) * step, (j - (ny - 1) / 2) * step) for j in range(ny) for i in range(nx)
        ], f"in a grid of {nx} × {ny}, {step:g} mm apart"
    if step is not None:
        c.take(r"\b(?:in a|a) (?:row|line)\b|\brow\b")
        n, along = count or 2, 1 if c.take(r"\balong (?:the )?(?:y|depth|width)\b") else 0
        c.take(r"\balong (?:the )?(?:x|length)\b")
        spots = [top.shifted(*((v, 0) if along == 0 else (0, v))) for v in ((k - (n - 1) / 2) * step for k in range(n))]
        return spots, f"in a row, {step:g} mm apart"
    edge = c.value(
        r"# (?:away )?from (?:the |each |all |every )*(?:edges?|sides?|borders?|corners?)\b",
        r"\b(?:edge distance|margin|inset) (?:of )?#",
    )
    corner = c.take(r"\b(?:in|at|near)?\s*(?:the |each |all |every )*(?:four )?corners?\b")
    if edge is not None or corner:
        require(top.square, "Holes in the corners need a block. For a disc, give a bolt circle.")
        gap = edge if edge is not None else max(2 * radius, min(top.half) * 0.2)
        require(gap < min(top.half), "The holes are further from the edges than the middle of the block.")
        return _by_edges(count or 4, gap, top), f"{gap:g} mm from the edges"
    c.take(r"\b(?:in |at |through )?(?:the )?(?:centre|center|middle)\b")
    require(
        count in (None, 1),
        "Say where the holes go: from the edges, on a bolt circle, in a row with a distance, or at (x, y).",
    )
    return [top.centre], "in the middle"


def _by_edges(count: int, gap: float, top: Top) -> list:
    far = [expr(f"width-{gap:g}"), expr(f"depth-{gap:g}")]
    middle = top.centre
    corners = [[gap, gap], [far[0], gap], [far[0], far[1]], [gap, far[1]]]
    if count == 4:
        return corners
    if count == 2:
        return [[gap, middle[1]], [far[0], middle[1]]]
    if count == 6:
        return [*corners, [middle[0], gap], [middle[0], far[1]]]
    if count == 1:
        return [[gap, gap]]
    raise InputError(f"{count} holes from the edges are not clear. Use 1, 2, 4 or 6, a row, or a bolt circle.")


def add_holes(c: Clause, d: Draft) -> None:
    top = Top(d)
    bore = c.take(
        rf"\b(?:counter-?bored?|counterbore) (?:of )?(?:diameter )?{NUMBER}(?: x {NUMBER}| {NUMBER} deep)?(?: deep)?"
    )
    screw = c.take(r"\bm(\d+)\b")
    deep = c.value(r"# deep\b", r"\bdepth (?:of )?#")
    spot = _reserved(c)
    count = count_of(c)
    if screw:
        size = CLEARANCE.get(int(screw[1]))
        require(size is not None, f"No clearance hole is known for M{screw[1]}.")
        c.take(r"\b(?:screws?|bolts?|clearance)\b")
    else:
        size = c.value(DIAMETER_FIRST, r"# (?:in )?diameter\b")
        r = None if size is not None else c.value(r"\bradius (?:of )?#", r"# radius\b")
        size = 2 * r if r is not None else size if size is not None else c.value(r"#")
    c.text += spot
    require(size is not None, "The holes need a diameter, for example 6 mm holes.")
    spots, words = places_of(c, top, count, size / 2)
    name = d.named("hole", size)["$expr"]
    loops = [{"center": s, "radius": expr(f"{name}/2")} for s in spots]
    depth = expr("height") if deep is None else deep
    face = {"face": f"{d.body}/z+"}
    d.features.append(
        {
            "id": d.fresh("Holes"),
            "op": "cut",
            "shape": {"type": "profile", "loops": loops, "height": depth, "reverse": True, "plane": face},
        }
    )
    many = f"{len(spots)} holes" if len(spots) > 1 else "Hole"
    d.say(
        f"{many} Ø{size:g} mm{f' for M{screw[1]} screws' if screw else ''}, {'through' if deep is None else f'{deep:g} mm deep'}, {words}"
    )
    if bore:
        wide, low = float(bore[1]), float(bore[2] or bore[3] or size)
        rows = [{"center": s, "radius": wide / 2} for s in spots]
        d.features.append(
            {
                "id": d.fresh("Counterbore"),
                "op": "cut",
                "shape": {"type": "profile", "loops": rows, "height": low, "reverse": True, "plane": face},
            }
        )
        d.say(f"Counterbore Ø{wide:g} × {low:g} mm")


def _reserved(c: Clause) -> str:
    """Take words with other numbers aside, so that the diameter is not mixed up with a distance."""
    n = r"\d+(?:\.\d+)?u?"
    pattern = (
        rf"\([^)]*\)|(?:{n} (?:diameter )?)?(?:bolt|pitch|hole)[- ]circle(?: (?:of |diameter )*{n})?|\bpcd (?:of )?{n}|{n} pcd\b"
        rf"|{n} (?:away )?from (?:\w+ )*?(?:edges?|sides?|borders?|corners?)|{n} (?:apart|spacing|pitch)\b"
        rf"|\b(?:spacing|pitch|spaced|distance|margin|inset|edge distance) (?:of )?{n}"
        rf"|\bgrid (?:of )?{n} x {n}|{n} x {n} (?:grid|pattern|array)"
    )
    kept = ""
    while m := c.take(pattern):
        kept += f" {m[0]}"
    return kept


def _edge_words(c: Clause, d: Draft, corners_default: bool) -> tuple[dict, str]:
    """Which edges a rounding or a chamfer takes."""
    if c.take(r"\b(?:all|every) (?:the )?edges?\b") and d.base == "box":
        sides = [f"{d.body}/{a}{s}" for a in "xyz" for s in "-+"]
        pairs = [[a, b] for i, a in enumerate(sides) for b in sides[i + 1 :] if a[-2] != b[-2]]
        return {"edges": pairs}, "all edges"
    if c.take(r"\b(?:top|upper) (?:edges?|rim)\b|\bedges? (?:at|on) (?:the )?top\b"):
        return {"selector": ">Z"}, "the upper edges"
    if c.take(r"\b(?:bottom|lower) (?:edges?|rim)\b"):
        return {"selector": "<Z"}, "the lower edges"
    upright = c.take(r"\b(?:vertical |upright )?corners?\b|\b(?:vertical|upright) edges?\b")
    if d.base == "box" and (upright or corners_default):
        c.take(r"\bedges?\b")
        return {"edges": [[f"{d.body}/x{a}", f"{d.body}/y{b}"] for a in "-+" for b in "-+"]}, "the four upright corners"
    c.take(r"\bedges?\b|\bends?\b")
    require(d.base in ("box", "cylinder", "tube", "cone"), "Say which edges are meant.")
    if d.base == "box":
        return {"selector": ">Z"}, "the upper edges"
    return {"selector": "%CIRCLE"}, "both ends"


def add_round(c: Clause, d: Draft) -> None:
    where, words = _edge_words(c, d, True)
    c.take(r"\b(?:radius|r)\b")
    size = c.value(r"#")
    require(size is not None, "The rounding needs a radius, for example 3 mm rounded corners.")
    d.features.append({"id": d.fresh("Round"), "op": "fillet", "radius": d.named("round", size), **where})
    d.say(f"Rounding of {size:g} mm at {words}")


def add_chamfer(c: Clause, d: Draft) -> None:
    where, words = _edge_words(c, d, False)
    c.take(r"\bx 45(?: degrees?|°)?|\b45(?: degrees?|°)")
    size = c.value(r"#")
    require(size is not None, "The chamfer needs a size, for example 1 mm chamfered edges.")
    d.features.append({"id": d.fresh("Chamfer"), "op": "chamfer", "distance": d.named("chamfer", size), **where})
    d.say(f"Chamfer of {size:g} mm at {words}")


def add_pocket(c: Clause, d: Draft) -> None:
    top = Top(d)
    c.take(r"\ban?\b")
    sizes = c.take(rf"{NUMBER} x {NUMBER}(?: x {NUMBER})?(?: deep)?")
    deep = float(sizes[3]) if sizes and sizes[3] else c.value(r"# deep\b", r"\bdepth (?:of )?#")
    through = deep is None and c.head == "slot"
    require(sizes is not None, f"The {c.head} needs a length and a width, for example 30 x 20 x 5 deep.")
    require(through or deep is not None, f"The {c.head} needs a depth, for example 5 deep.")
    long, wide = float(sizes[1]), float(sizes[2])
    spots, words = places_of(c, top, 1, 0)
    x, y = spots[0]
    text = lambda v: v["$expr"] if isinstance(v, dict) else f"{v:g}"
    loops = [
        {
            "points": [
                [expr(f"{text(x)}{sx * long / 2:+g}"), expr(f"{text(y)}{sy * wide / 2:+g}")]
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        }
    ]
    key = d.fresh("Slot" if c.head == "slot" else "Pocket")
    height = expr("height") if through else d.named("pocket_depth", deep)
    d.features.append(
        {
            "id": key,
            "op": "cut",
            "shape": {
                "type": "profile",
                "loops": loops,
                "height": height,
                "reverse": True,
                "plane": {"face": f"{d.body}/z+"},
            },
        }
    )
    if c.head == "slot":
        r = round(wide / 2 * 0.999, 4)
        d.features.append(
            {
                "id": d.fresh("Round"),
                "op": "fillet",
                "radius": r,
                "edges": [[f"{key}/x{a}", f"{key}/y{b}"] for a in "-+" for b in "-+"],
            }
        )
    d.say(f"{c.head.capitalize()} {long:g} × {wide:g} mm, {'through' if through else f'{deep:g} mm deep'}, {words}")


def add_boss(c: Clause, d: Draft) -> None:
    top = Top(d)
    spot = _reserved(c)
    count = count_of(c)
    size, high = round_sizes(c)
    c.text += spot
    require(
        size is not None and high is not None,
        "The boss needs a diameter and a height, for example a 20 mm boss 10 high.",
    )
    spots, words = places_of(c, top, count, size / 2)
    loops = [{"center": s, "radius": size / 2} for s in spots]
    d.features.append(
        {
            "id": d.fresh("Boss"),
            "op": "add",
            "shape": {
                "type": "profile",
                "loops": loops,
                "height": d.named("boss_height", high),
                "plane": {"face": f"{d.body}/z+"},
            },
        }
    )
    d.say(f"Boss Ø{size:g} × {high:g} mm, {words}")


def add_hollow(c: Clause, d: Draft) -> None:
    wall = c.value(r"\bwalls?(?: thickness)? (?:of )?#", r"# (?:thick )?walls?(?: thickness)?\b", r"#(?: thick)?")
    require(wall is not None, "The hollow body needs a wall, for example 2 mm walls.")
    c.take(r"\bopen (?:at |on )?(?:the )?top\b|\btop open\b|\bopen\b")
    require(d.base in ("box", "cylinder"), "Only a block or a cylinder can be hollowed by words.")
    d.features.append(
        {"id": d.fresh("Hollow"), "op": "shell", "thickness": d.named("wall", wall), "open_faces": [f"{d.body}/z+"]}
    )
    d.say(f"Hollow with {wall:g} mm walls, open at the top")


MAKERS = {
    "box": make_box,
    "cylinder": make_cylinder,
    "tube": make_tube,
    "sphere": make_sphere,
    "cone": make_cone,
    "angle": make_angle,
}
ADDERS = {
    "holes": add_holes,
    "round": add_round,
    "chamfer": add_chamfer,
    "pocket": add_pocket,
    "slot": add_pocket,
    "boss": add_boss,
    "hollow": add_hollow,
}
ORDER = (
    "round",
    "hollow",
    "chamfer",
    "boss",
    "pocket",
    "slot",
    "holes",
)  # edges first, while they still have their first names


def describe_part(text: str, document: dict | None = None) -> dict[str, Any]:
    """Steps from a description. With a document the words add to its first body."""
    require(isinstance(text, str) and 3 <= len(text.strip()) <= 2000, "Describe the part in one or a few sentences.")
    rows = clauses(normal(_without_material(text, draft := Draft())))
    bases = [c for c in rows if c.head in BASES]
    if bases:
        _run(MAKERS[bases[0].head], bases[0], draft, bases[0].head)
        draft.problems += [f"Only one body can be described at a time; “{c.head}” was left out." for c in bases[1:]]
    elif document and document.get("features"):
        _continue(document, draft)
    else:
        raise InputError("Start with a body, for example: plate 100 x 60 x 8.")
    require(bool(draft.features), " ".join(draft.problems) or "No body was understood.")
    before = len(draft.features)
    for c in sorted((c for c in rows if c.head in ADDERS), key=lambda c: ORDER.index(c.head)):
        _run(ADDERS[c.head], c, draft)
    for c in rows:
        if c.head not in MAKERS and c.head not in ADDERS:
            draft.problems.append(f"Not understood: “{c.text.strip(' ,')}”.")
    made = {"parameters": draft.parameters, "features": draft.features}
    if draft.density or (document and document.get("density") and not bases):
        made["density"] = draft.density or document["density"]
    facts = _built(made, draft, before if not bases else 1)
    name = (document or {}).get("name") if not bases else text.strip()[:60]
    return {
        "document": {"name": name, **made},
        "understood": draft.understood,
        "not_understood": draft.problems,
        "complete": not draft.problems,
        "facts": facts,
        "method": "fixed rules on this computer; no text leaves it",
        "examples": EXAMPLES,
    }


def _without_material(text: str, d: Draft) -> str:
    for name, density in MATERIALS.items():
        found = re.search(rf"\b(?:(?:made |cut )?(?:from|of|in|out of) )?{name}\b", text, re.I)
        if found:
            d.density = density
            d.say(f"Material: {name}")
            return f"{text[: found.start()]} {text[found.end() :]}"
    return text


def _run(rule: Callable, c: Clause, d: Draft, base: str = "") -> None:
    """Use one rule. A clause that cannot be used is reported and leaves no half-made step."""
    d.base = base or d.base
    steps, values = len(d.features), dict(d.parameters)
    try:
        rule(c, d)
    except InputError as exc:
        del d.features[steps:]
        d.parameters = values
        d.problems.append(str(exc))
        return
    rest = c.left_over()
    if rest:
        d.problems.append(f"Not understood: “{' '.join(rest)}”.")


def _continue(document: dict, d: Draft) -> None:
    """Add to a part that exists. Its first body must be a plain block or cylinder at the origin."""
    from .cad import resolve_parameters

    first = document["features"][0]
    shape = resolve_parameters([first], document.get("parameters"))[0].get("shape", {})
    kind = shape.get("type")
    plain = kind in ("box", "cylinder") and not any(shape.get("at", ())) and "plane" not in shape
    require(
        plain, "Words can add to a part whose first step is a block or a cylinder at the origin. Or start with a body."
    )
    d.base, d.body = kind, first["id"]
    d.features = [dict(f) for f in document["features"]]
    d.parameters = dict(document.get("parameters") or {})
    wanted = (
        {"width": shape.get("width"), "depth": shape.get("depth"), "height": shape["height"]}
        if kind == "box"
        else {"diameter": 2 * shape["radius"], "height": shape["height"]}
    )
    for key, value in wanted.items():
        require(d.parameters.get(key, value) == value, f"The project uses the name {key} for something else.")
        d.parameters[key] = value
    if kind == "box":
        d.features[0] = {**first, "shape": {**first["shape"], **{k: expr(k) for k in wanted}}}
    else:
        d.features[0] = {**first, "shape": {**first["shape"], "radius": expr("diameter/2"), "height": expr("height")}}


def _built(made: dict, d: Draft, first: int) -> dict[str, Any] | None:
    """Build the steps. A step that fails or changes nothing is reported and taken out."""
    from .identity import named_build

    while True:
        try:
            solid = named_build(made)
            break
        except InputError as exc:
            found = re.match(r"Step ([^:]+): (.*)", str(exc))
            row = next((f for f in made["features"][first:] if found and f["id"] == found[1]), None)
            if row is None:
                raise
            made["features"].remove(row)
            d.problems.append(f"{row['id']} is not possible: {found[2]}.")
    history = solid.history
    for before, row in zip(history, history[1:], strict=False):
        if abs(row["volume_mm3"] - before["volume_mm3"]) < 1e-9 * before["volume_mm3"] and row["id"] in {
            f["id"] for f in made["features"][first:]
        }:
            d.problems.append(f"{row['id']} lies outside of the part and changes nothing.")
    require(len(solid.shape.Solids()) == 1, "The described part falls into several pieces.")
    b = solid.shape.BoundingBox()
    return {"volume_mm3": solid.shape.Volume(), "size_mm": [b.xlen, b.ylen, b.zlen], "steps": len(made["features"])}
