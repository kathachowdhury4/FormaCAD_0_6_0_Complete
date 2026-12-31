"""Parts from words: every volume is calculated by hand, and what is not understood must be said."""

import math

import pytest

from workbench.core import InputError
from workbench.identity import named_build
from workbench.operations import execute
from workbench.part_words import EXAMPLES, describe_part

CORNER = 4 - math.pi  # area that four rounded corners of radius 1 take away
hole = lambda d, h=8: math.pi * d * d / 4 * h


@pytest.mark.parametrize(
    "text,volume",
    [
        (EXAMPLES[0], 48000 - 4 * hole(6) - CORNER * 9 * 8),
        ("Make a 10 cm by 60 mm by 8 mm plate with 4 holes of 6 mm diameter, 10 mm from the edges.", 48000 - 4 * hole(6)),
        ("plate, 100 long, 60 wide and 8 thick, with 4x 6 mm holes in the corners, 10 mm from the edges", 48000 - 4 * hole(6)),
        ("100x60x8 plate with a 6 mm hole in the middle of the plate and a 4 mm hole at (20, 15), 5 mm deep", 48000 - hole(6) - hole(4, 5)),
        (EXAMPLES[2], math.pi * 1600 * 10 - 6 * hole(7, 10) - hole(20, 10)),
        (EXAMPLES[3], 80 * 50 * 30 - 76 * 46 * 28),
        ("hollow box 80 x 50 x 30 with 2 mm walls", 80 * 50 * 30 - 76 * 46 * 28),
        (EXAMPLES[4], 60 * 40 * 20 - 30 * 20 * 5),
        ("tube 40 mm outer diameter, 30 inner, 100 long", math.pi / 4 * 700 * 100),
        ("pipe 40 mm diameter, 5 mm wall, 100 long", math.pi / 4 * 700 * 100),
        ("L-bracket 60 x 40 x 5, 30 wide", (60 * 5 + 35 * 5) * 30),
        ("round bar diameter 20 length 50", math.pi * 100 * 50),
        ("disc 80 mm diameter 10 thick with 6 holes of 5 mm on a 50 mm pitch circle", math.pi * 16000 - 6 * hole(5, 10)),
        ("cube 20 mm", 8000),
        ("ball 30 mm", 4 / 3 * math.pi * 15**3),
        ("cone 40 mm diameter, 20 mm top, 30 high", math.pi * 30 / 12 * (1600 + 800 + 400)),
        ("plate 200 x 100 x 10 with 3 x 2 grid of 8 mm holes 40 mm apart", 200000 - 6 * hole(8, 10)),
        ("block 60x40x20 with two M6 holes in a row 30 mm apart", 48000 - 2 * hole(6.6, 20)),
        ("plate 100 x 60 x 8 with four M5 holes 8 mm from the edges counterbored 10 x 5", 48000 - 4 * (hole(5.5, 3) + hole(10, 5))),
        ("4 inch by 2 inch by 1/2 inch plate with a 1 inch hole in the centre", 101.6 * 50.8 * 12.7 - hole(25.4, 12.7)),
        ("plate 120x80x10 with a 25 mm boss 12 high in the middle", 96000 + hole(25, 12)),
        (EXAMPLES[1], math.pi * 225 * 120 - 2 * math.pi * (0.5 * 30 - 1 / 3)),
    ],
)  # fmt: skip
def test_volume_by_hand(text, volume):
    r = describe_part(text)
    assert r["complete"], r["not_understood"]
    assert r["facts"]["volume_mm3"] == pytest.approx(volume, rel=1e-6)
    # the steps are ordinary steps: they build again from the document alone
    assert named_build(r["document"]).shape.Volume() == pytest.approx(volume, rel=1e-6)


def test_steps_follow_their_named_values():
    d = describe_part(EXAMPLES[0])["document"]
    assert d["parameters"] == {"width": 100, "depth": 60, "height": 8, "hole": 6, "round": 3}
    d["parameters"].update(width=140, height=12, hole=9)
    b = named_build(d)
    assert b.shape.Volume() == pytest.approx(140 * 60 * 12 - 4 * hole(9, 12) - CORNER * 9 * 12)
    centres = sorted(round(f.Center().x) for n, v in b.names.items() if n.startswith("Holes1/") for f in v)
    assert centres == [10, 10, 130, 130]  # still 10 mm from the edges


@pytest.mark.parametrize(
    "text,words",
    [
        ("block 60x40x20 with two 5 mm holes 30 mm apart and an engraved logo", "engraved logo"),
        ("plate 100 x 60 x 8 with a flux capacitor", "flux capacitor"),
        ("plate 50 x 50 x 5 with two 60 mm holes 10 mm apart", "Holes1 is not possible"),
        ("plate 50 x 50 x 5 with a 6 mm hole at (90, 90)", "changes nothing"),
        ("plate 100 x 60 x 8 with holes", "need a diameter"),
        ("plate 100 x 60 x 8 with five 6 mm holes", "Say where the holes go"),
        ("plate 100 x 60 x 8 and a cylinder 20 x 30", "Only one body"),
        ("plate 100 x 60 x 8 with rounded corners", "needs a radius"),
    ],
)
def test_what_is_not_understood_is_said(text, words):
    r = describe_part(text)
    assert not r["complete"]
    assert any(words in q for q in r["not_understood"]), r["not_understood"]


def test_without_a_body_nothing_is_guessed():
    for text in ("four 6 mm holes", "something nice", "plate 100 x 60"):
        with pytest.raises(InputError):
            describe_part(text)


def test_words_add_to_a_part():
    first = describe_part("steel plate 100 x 60 x 8")["document"]
    assert first["density"] == 7850
    r = describe_part("add a 12 mm hole in the centre", first)
    assert r["complete"], r["not_understood"]
    assert r["facts"]["volume_mm3"] == pytest.approx(48000 - hole(12))
    assert [f["id"] for f in r["document"]["features"]] == ["Body1", "Holes1"]
    assert r["document"]["density"] == 7850


def test_workflow():
    r = execute("cad", "cad.part_from_words", {"text": EXAMPLES[0]})
    assert r["method"].startswith("fixed rules")
