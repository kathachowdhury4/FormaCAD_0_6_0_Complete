"""Everything on a drawing that is not the part itself: dimensions, frames, symbols, tables and texts.

All marks become lines, circles, filled shapes and texts on the sheet, in mm on paper. The screen, the PDF
and the DXF file draw the same list, so they cannot differ.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import InputError, number, require

TEXT = 3.0
SMALL = 2.2
ARROW = 3.0
FONT = "DejaVuSans"


@lru_cache(maxsize=1)
def _font() -> str:
    """Register the font once; it knows Latin, Greek and Cyrillic letters."""
    import matplotlib
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    pdfmetrics.registerFont(TTFont(FONT, str(path)))
    return FONT


def text_width(text: str, size: float) -> float:
    """Width in mm of a text whose capital letters are ``size`` mm high."""
    from reportlab.pdfbase import pdfmetrics

    return pdfmetrics.stringWidth(text, _font(), size * CAP) * 1.0


CAP = 1 / 0.729  # font size for a capital height of one
_font()


def plain(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


class Sheet:
    """Collects the marks of one sheet."""

    def __init__(self) -> None:
        self.marks: list[dict] = []
        self.group: str | None = None
        self.dimension: dict | None = None

    def add(self, row: dict) -> None:
        if self.group:
            row["id"] = self.group
        if self.dimension is not None:
            row["dim"] = self.dimension
        self.marks.append(row)

    def line(self, points, layer: str) -> None:
        self.add({"t": "line", "layer": layer, "p": [[round(float(x), 4), round(float(y), 4)] for x, y in points]})

    def circle(self, centre, radius: float, layer: str) -> None:
        self.add({"t": "circle", "layer": layer, "c": [float(v) for v in centre], "r": float(radius)})

    def arc(self, centre, radius: float, start: float, end: float, layer: str) -> None:
        row = {"t": "arc", "layer": layer, "c": [float(v) for v in centre], "r": float(radius)}
        self.add({**row, "a": [float(start), float(end)]})

    def fill(self, points, layer: str = "dimension") -> None:
        self.add({"t": "fill", "layer": layer, "p": [[float(x), float(y)] for x, y in points]})

    def text(self, at, text: str, size: float = TEXT, align: str = "middle", angle: float = 0, layer="text") -> None:
        """``at`` is the point on the base line: its left end, middle or right end."""
        if text:
            row = {"t": "text", "layer": layer, "at": [float(at[0]), float(at[1])], "text": text, "size": size}
            self.add({**row, "align": align, "angle": float(angle), "width": text_width(text, size)})

    def box(self, x: float, y: float, w: float, h: float, layer: str) -> None:
        self.line([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], layer)

    def arrow(self, tip, way) -> None:
        """Filled arrow head whose tip points along ``way``."""
        tip, way = np.asarray(tip, float), np.asarray(way, float)
        way = way / np.linalg.norm(way)
        side = np.array([-way[1], way[0]]) * ARROW / 6
        back = tip - way * ARROW
        self.fill([tip, back + side, back - side])


# -- dimensions ----------------------------------------------------------------------------------
def tolerance_of(row: dict | None, value: float) -> tuple[str, str, str]:
    """(suffix, upper, lower) of a tolerance row."""
    if not row:
        return "", "", ""
    kind = row.get("kind")
    signed = lambda v: "0" if abs(v) < 1e-9 else ("+" if v > 0 else "−") + plain(abs(v))
    if kind == "plus_minus":
        return f" ±{plain(number(row.get('value'), 'tolerance', 0, 1e4))}", "", ""
    if kind == "limits":
        up, low = number(row.get("upper"), "upper limit", -1e4, 1e4), number(row.get("lower"), "lower limit", -1e4, 1e4)
        require(up >= low, "The upper limit is below the lower limit")
        return "", signed(up), signed(low)
    if kind == "fit":
        from .assurance import iso286

        fit = iso286(value, str(row.get("zone", "")))
        return f" {row['zone']}", signed(fit["upper_um"] / 1000), signed(fit["lower_um"] / 1000)
    raise InputError(f"Unknown tolerance kind {kind}")


def _dimension_text(sheet: Sheet, middle, angle: float, text: str, upper: str, lower: str) -> None:
    """Main text with the two limits behind it, one above the other."""
    a = math.radians(angle)
    way, up = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    limits = max(text_width(upper, SMALL), text_width(lower, SMALL)) + 0.8 if upper or lower else 0
    width = text_width(text, TEXT)
    start = np.asarray(middle, float) - way * (width + limits) / 2
    sheet.text(start, text, TEXT, "start", angle, "dimension")
    if limits:
        at = start + way * (width + 0.8)
        sheet.text(at + up * (SMALL + 0.5), upper, SMALL, "start", angle, "dimension")
        sheet.text(at - up * 0.5, lower, SMALL, "start", angle, "dimension")


def linear_dimension(sheet: Sheet, a, b, way, place, text: str, limits=("", ""), true_scale: float = 1.0) -> None:
    """Dimension between two points along ``way``. Its line goes through ``place``."""
    a, b, way, place = (np.asarray(v, float) for v in (a, b, way, place))
    way = way / np.linalg.norm(way)
    if (b - a) @ way < 0:
        a, b = b, a
    off = np.array([-way[1], way[0]])
    qa, qb = a + off * ((place - a) @ off), b + off * ((place - b) @ off)
    for p, q in ((a, qa), (b, qb)):
        length = np.linalg.norm(q - p)
        if length > 1.5:
            u = (q - p) / length
            sheet.line([p + u * 1.0, q + u * 1.8], "dimension")
    size = float(np.linalg.norm(qb - qa))
    angle = math.degrees(math.atan2(way[1], way[0]))
    angle = angle - 180 if angle > 90 + 1e-6 else angle + 180 if angle <= -90 + 1e-6 else angle
    if abs(angle + 90) < 1e-6:
        angle = 90.0
    wide = text_width(text, TEXT) + (max(text_width(q, SMALL) for q in limits) + 0.8 if any(limits) else 0)
    up = np.array([-math.sin(math.radians(angle)), math.cos(math.radians(angle))])
    along = float((place - qa) @ way)
    if size >= wide + 2 * ARROW:
        spot = min(max(along, wide / 2 + ARROW), size - wide / 2 - ARROW) if 0 < along < size else size / 2
        sheet.line([qa, qb], "dimension")
    else:
        inside = size >= wide + 1
        spot = size / 2 if inside else (-wide / 2 - ARROW - 2 if along < 0 else size + wide / 2 + ARROW + 2)
        low, high = min(-ARROW - 2, spot - wide / 2 - 0.5), max(size + ARROW + 2, spot + wide / 2 + 0.5)
        sheet.line(
            [qa + way * (low if spot < 0 else -ARROW - 2), qb + way * (high - size if spot > size else ARROW + 2)],
            "dimension",
        )
    outside = size < wide + 2 * ARROW
    sheet.arrow(qa, way if outside else -way)
    sheet.arrow(qb, -way if outside else way)
    _dimension_text(sheet, qa + way * spot + up * 0.9, angle, text, *limits)


def leader(sheet: Sheet, tip, place, text: str, limits=("", ""), arrow: bool = True) -> tuple[np.ndarray, int]:
    """Arrow to a point with a short shelf that carries a text. Returns the end of the shelf and its side."""
    tip, place = np.asarray(tip, float), np.asarray(place, float)
    side = 1 if place[0] >= tip[0] else -1
    shelf = place + np.array([side * 3.0, 0])
    sheet.line([tip, place, shelf], "dimension")
    if arrow and np.linalg.norm(tip - place) > 1e-6:
        sheet.arrow(tip, tip - place)
    if text:
        wide = text_width(text, TEXT) + (max(text_width(q, SMALL) for q in limits) + 0.8 if any(limits) else 0)
        _dimension_text(sheet, shelf + np.array([side * (wide / 2 + 0.8), -TEXT / 2]), 0, text, *limits)
    return shelf, side


def angle_dimension(sheet: Sheet, corner, start: float, end: float, place, text: str) -> None:
    """Arc between two directions (degrees) at the distance of ``place``."""
    corner, place = np.asarray(corner, float), np.asarray(place, float)
    radius = max(float(np.linalg.norm(place - corner)), 6.0)
    sheet.arc(corner, radius, start, end, "dimension")
    for a, turn in ((start, -1), (end, 1)):
        r = math.radians(a)
        point = corner + radius * np.array([math.cos(r), math.sin(r)])
        sheet.line([corner, point + 1.8 * np.array([math.cos(r), math.sin(r)])], "dimension")
        lean = math.degrees(ARROW / radius / 2)
        t = math.radians(a - turn * lean)
        sheet.arrow(point, turn * np.array([-math.sin(t), math.cos(t)]))
    middle = math.radians((start + end) / 2)
    way = np.array([math.cos(middle), math.sin(middle)])
    spot = corner + way * (radius + 1.5 + text_width(text, TEXT) / 2 * abs(way[0]) + TEXT / 2 * abs(way[1]))
    sheet.text(spot - np.array([0, TEXT / 2]), text, TEXT, "middle", 0, "dimension")


# -- geometric tolerances ------------------------------------------------------------------------
KINDS = (
    "flatness", "straightness", "roundness", "cylindricity", "perpendicularity", "parallelism", "angularity",
    "position", "profile_surface", "runout", "total_runout",
)  # fmt: skip


def symbol(sheet: Sheet, kind: str, x: float, y: float, h: float) -> None:
    """Sign of a geometric tolerance inside a square cell with its lower left corner at (x, y)."""
    c = np.array([x + h / 2, y + h / 2])
    s = h * 0.34
    line = lambda *p: sheet.line([c + np.array(q) * s for q in p], "dimension")
    if kind == "flatness":
        line((-1.1, -0.6), (0.5, -0.6), (1.1, 0.6), (-0.5, 0.6), (-1.1, -0.6))
    elif kind == "straightness":
        line((-1.1, 0), (1.1, 0))
    elif kind == "roundness":
        sheet.circle(c, s * 0.85, "dimension")
    elif kind == "cylindricity":
        sheet.circle(c, s * 0.6, "dimension")
        line((-1.05, -0.9), (-0.35, 0.95))
        line((0.35, -0.95), (1.05, 0.9))
    elif kind == "perpendicularity":
        line((-0.9, -0.8), (0.9, -0.8))
        line((0, -0.8), (0, 0.9))
    elif kind == "parallelism":
        line((-0.8, -0.9), (-0.1, 0.9))
        line((0.1, -0.9), (0.8, 0.9))
    elif kind == "angularity":
        line((1.0, -0.8), (-1.0, -0.8), (0.7, 0.8))
    elif kind == "position":
        sheet.circle(c, s * 0.6, "dimension")
        line((-1.05, 0), (1.05, 0))
        line((0, -1.05), (0, 1.05))
    elif kind == "profile_surface":
        sheet.arc(c - np.array([0, s * 0.45]), s * 0.95, 0, 180, "dimension")
        line((-0.95, -0.45), (0.95, -0.45))
    elif kind in ("runout", "total_runout"):
        for shift in (0.0,) if kind == "runout" else (-0.4, 0.4):
            a, b = c + np.array([shift - 0.6, -0.9]) * s, c + np.array([shift + 0.5, 0.9]) * s
            sheet.line([a, b], "dimension")
            way = (b - a) / np.linalg.norm(b - a)
            side = np.array([-way[1], way[0]]) * s * 0.28
            sheet.fill([b, b - way * s * 0.8 + side, b - way * s * 0.8 - side])
        if kind == "total_runout":
            line((-1.0, -0.9), (-0.2, -0.9))
    else:
        raise InputError(f"Unknown geometric tolerance {kind}")


def control_frame(sheet: Sheet, tip, place, row: dict) -> None:
    """Feature control frame with its arrow."""
    require(row.get("kind") in KINDS, f"Unknown geometric tolerance {row.get('kind')}")
    value = number(row.get("value_mm"), "geometric tolerance", 0, 1e3)
    h = 6.0
    shelf, side = leader(sheet, tip, place, "")
    main = ("Ø" if row.get("diameter") else "") + plain(value)
    cells = [h, text_width(main, TEXT) + (4.4 if row.get("modifier") else 0) + 2.4]
    datums = [str(d) for d in row.get("datums", [])]
    cells += [max(text_width(d, TEXT) + 2.4, h) for d in datums]
    x = shelf[0] if side > 0 else shelf[0] - sum(cells)
    y = shelf[1] - h / 2
    sheet.box(x, y, sum(cells), h, "dimension")
    symbol(sheet, row["kind"], x, y, h)
    x += h
    sheet.line([(x, y), (x, y + h)], "dimension")
    sheet.text((x + 1.2, y + 1.5), main, TEXT, "start", 0, "dimension")
    if row.get("modifier"):
        centre = (x + cells[1] - 3.0, y + h / 2)
        sheet.circle(centre, 1.9, "dimension")
        sheet.text((centre[0], centre[1] - SMALL / 2), str(row["modifier"])[:1], SMALL, "middle", 0, "dimension")
    x += cells[1]
    for d, w in zip(datums, cells[2:], strict=True):
        sheet.line([(x, y), (x, y + h)], "dimension")
        sheet.text((x + w / 2, y + 1.5), d, TEXT, "middle", 0, "dimension")
        x += w


def datum_mark(sheet: Sheet, tip, place, letter: str) -> None:
    """Letter in a box on a filled triangle that stands on the surface."""
    tip, place = np.asarray(tip, float), np.asarray(place, float)
    way = place - tip
    length = np.linalg.norm(way)
    way = way / length if length > 1e-6 else np.array([0.0, -1.0])
    side = np.array([-way[1], way[0]])
    sheet.fill([tip + side * 1.6, tip - side * 1.6, tip + way * 2.6])
    sheet.line([tip + way * 2.6, place], "dimension")
    sheet.box(place[0] - 3, place[1] - 3 + 3 * np.sign(way[1]) * (abs(way[1]) > 0.5), 6, 6, "dimension")
    middle = place[1] - 1.5 + 3 * np.sign(way[1]) * (abs(way[1]) > 0.5)
    sheet.text((place[0], middle), letter, TEXT, "middle", 0, "dimension")


def table(sheet: Sheet, x: float, top: float, widths: list[float], rows: list[list[str]], h: float = 6.0) -> float:
    """Table with its upper left corner at (x, top). Long texts are cut with three dots. Returns the lower edge."""
    bottom = top - h * len(rows)
    for i in range(len(rows) + 1):
        sheet.line([(x, top - i * h), (x + sum(widths), top - i * h)], "frame_thin")
    at = x
    for k, w in enumerate(widths):
        sheet.line([(at, top), (at, bottom)], "frame_thin")
        for i, row in enumerate(rows):
            sheet.text((at + 1.5, top - (i + 1) * h + (h - 2.5) / 2), fitted(row[k], w - 3, 2.5), 2.5, "start")
        at += w
    sheet.line([(at, top), (at, bottom)], "frame_thin")
    return bottom


def fitted(text: str, width: float, size: float) -> str:
    text = str(text)
    if text_width(text, size) <= width:
        return text
    while text and text_width(text + "…", size) > width:
        text = text[:-1]
    return text + "…"
