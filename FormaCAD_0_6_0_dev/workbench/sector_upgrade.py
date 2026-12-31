"""51-industry applicability and evidence framework.

The original sector profiles describe engineering requirements rather than
certified legal rules. A reviewer supplies current standard editions and
clause assessments against the resulting exact sector profile.
"""

from .industry import profiles
from .core import require, integer, digest
from .compliance import COUNTRIES


def profile(industry, product):
    industry = integer(industry, "industry", 1, 51)
    require(product in ("cad", "cam"), "Unknown product")
    p = profiles()[industry - 1]
    prefix = f"I{industry:02d}-{product.upper()}"
    common = [
        ("material", p["material"]),
        ("conditions", p["conditions"]),
        ("physics", p["physics"]),
        ("tolerance", p["tolerance"]),
        ("inspection", p["inspection"]),
        ("risk", p["risk"]),
    ]
    extra = (
        [("geometry", p["geometry"]), ("assembly", p["assembly"])]
        if product == "cad"
        else [
            ("route", p["route"]),
            ("fixture", p["fixture"]),
            ("toolpath", p["toolpath"]),
            ("special", p["special"]),
            ("operations", p["operations"]),
        ]
    )
    body = {
        "industry": industry,
        "name": p["industry"],
        "asset": p["asset"],
        "product": product,
        "obligations": [{"id": f"{prefix}-{k.upper()}", "category": k, "requirement": v} for k, v in common + extra],
        "countries": COUNTRIES,
        "default": "core",
        "scope": "sector-specific review checklist; not a populated or certified standard clause library",
    }
    return {**body, "profile_sha256": digest(body)}


def catalogue(product):
    return [profile(i, product) for i in range(1, 52)]
