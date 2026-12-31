"""Which steel and concrete equations are run for each of the 26 countries, and how well each choice is supported."""

from __future__ import annotations
from .core import require, number
from .science import invoke

P = "structures."
TIERS = {
    "national": "equations of the country's own code, already in the solver",
    "adopted": "a source that was read says the country adopts this code",
    "same_form": "a source that was read gives the same equations under a national number",
    "written": "equations were read in published sources and written here",
    "unconfirmed": "written or chosen from general engineering knowledge; no source was read",
}
_EC = lambda n, t="national": (
    ("EC3", f"{n} EN 1993-1-1", t, "national annex values"),
    ("EC2", f"{n} EN 1992-1-1", t, "national annex values"),
)
# country: (steel set, national standard, tier, still to confirm), (concrete set, ...)
BASIS = {
    "US": (
        ("AISC360", "AISC 360", "national", "state amendments"),
        ("ACI318", "ACI 318", "national", "state amendments"),
    ),
    "IN": (("IS800", "IS 800:2007", "national", "amendments"), ("IS456", "IS 456:2000", "national", "amendments")),
    "UK": _EC("BS"),
    "DE": _EC("DIN"),
    "FR": _EC("NF"),
    "IT": _EC("UNI"),
    "ES": _EC("UNE"),
    "PT": _EC("NP"),
    "SG": _EC("SS"),
    "CA": (
        ("CSAS16", "CSA S16", "national", "provincial amendments"),
        ("CSAA23", "CSA A23.3", "national", "provincial amendments"),
    ),
    "AU": (("AS4100", "AS 4100", "national", "amendments"), ("AS3600", "AS 3600", "national", "amendments")),
    "CN": (
        ("GB50017", "GB 50017", "national", "local regulations"),
        ("GB50010", "GB 50010", "national", "local regulations"),
    ),
    "MY": _EC("MS", "adopted"),
    "ID": (
        ("AISC360", "SNI 1729:2020", "adopted", "seismic rules in SNI 7860"),
        ("ACI318", "SNI 2847:2019", "unconfirmed", "relation to the ACI 318 edition"),
    ),
    "PK": (
        ("AISC360", "Building Code of Pakistan 2021", "adopted", "edition named by the code"),
        ("ACI318", "Building Code of Pakistan 2021", "adopted", "edition named by the code"),
    ),
    "AE": (
        ("AISC360", "Dubai Building Code", "adopted", "rules of the other emirates"),
        ("ACI318", "Dubai Building Code", "adopted", "rules of the other emirates"),
    ),
    "NZ": (
        ("AS4100", "NZS 3404", "same_form", "current NZS 3404 revision and member categories"),
        ("NZS3101", "NZS 3101", "unconfirmed", "all clauses"),
    ),
    "ZA": (
        ("CSAS16", "SANS 10162-1", "same_form", "edition differences from CSA S16"),
        ("BS8110", "SANS 10100-1", "unconfirmed", "differences from BS 8110"),
    ),
    "IR": (
        ("AISC360", "INBC Part 10", "same_form", "current edition and tension-field rules"),
        ("ACI318", "INBC Part 9", "unconfirmed", "strength-factor format of the edition"),
    ),
    "BR": (
        ("NBR8800", "ABNT NBR 8800", "written", "local-buckling rule of the 2024 edition"),
        ("NBR6118", "ABNT NBR 6118", "unconfirmed", "all clauses"),
    ),
    "TW": (
        (
            "TWLRFD",
            "Steel structure limit-state design specification",
            "written",
            "bending limits and welded box columns",
        ),
        ("ACI318", "Concrete structure design code", "unconfirmed", "edition and relation to ACI 318"),
    ),
    "RU": (
        ("SP16", "SP 16.13330", "written", "lateral-buckling factor, eccentric compression tables, 2017 edition"),
        ("SP63", "SP 63.13330", "unconfirmed", "all clauses"),
    ),
    "JP": (
        (
            "AIJ2005",
            "AIJ allowable-stress steel standard",
            "written",
            "Building Standard Law notifications and seismic route",
        ),
        ("AIJRC", "AIJ allowable-stress concrete standard", "unconfirmed", "all clauses"),
    ),
    "KR": (
        ("AISC360", "KDS 14 31", "unconfirmed", "all clauses"),
        ("ACI318", "KDS 14 20", "unconfirmed", "strength-factor format of the edition"),
    ),
    "MX": (
        ("NTCMX", "NTC Acero, Mexico City", "unconfirmed", "all clauses and the state rules"),
        ("NTCCMX", "NTC Concreto, Mexico City", "unconfirmed", "all clauses and the state rules"),
    ),
    "IL": (("EC3", "SI 1225 part 1.1", "unconfirmed", "adoption of EN 1993-1-1"), None),
}
STEEL = {c: v[0][0] for c, v in BASIS.items() if v[0]}
CONCRETE = {c: v[1][0] for c, v in BASIS.items() if v[1]}
ALLOWABLE = {"AIJ2005", "AIJRC"}


def basis(country, topic="steel_members"):
    require(country in BASIS and topic in ("steel_members", "concrete_members"), "Unknown country or topic")
    v = BASIS[country][topic == "concrete_members"]
    if not v:
        return {
            "country": country,
            "equation_set": None,
            "tier": "missing",
            "confirm": "no equations are written; SI 466 has its own strength values",
        }
    return {
        "country": country,
        "equation_set": v[0],
        "national_standard": v[1],
        "tier": v[2],
        "tier_meaning": TIERS[v[2]],
        "confirm": v[3],
        "screening_only": v[2] == "unconfirmed",
        "load_format": "allowable stress, unfactored loads" if v[0] in ALLOWABLE else "strength, factored loads",
    }


def steel_member(
    profile,
    country,
    yield_MPa,
    length_mm,
    force_N,
    moment_Nmm=(0, 0, 0),
    shear_N=(0, 0),
    effective=(1, 1),
    unbraced_mm=None,
    moment_factor=1.0,
    ultimate_MPa=None,
    duration="long",
):
    """One steel member by the national set. Tension positive; moments are torsion, major, minor."""
    b = basis(country)
    fy = number(yield_MPa, "yield", 150, 690) * 1e6
    L = number(length_mm, "length", 1, 1e5) / 1000
    u = number(unbraced_mm or length_mm, "unbraced length", 1, 1e5) / 1000
    T, My, Mz = (number(v, "moment", -1e13, 1e13) / 1000 for v in moment_Nmm)
    N = number(force_N, "force", -1e10, 1e10)
    V = [number(v, "shear", -1e10, 1e10) for v in shear_N]
    require(len(V) == 2 and len(effective) == 2, "Two shear forces and two length factors")
    kw = {"ky": effective[0], "kz": effective[1]}
    a = [N, V[0], V[1], T, My, Mz]
    require(
        duration in ("long", "short") and (duration == "long" or b["equation_set"] in ALLOWABLE),
        "Short-term loads apply to allowable-stress sets only",
    )
    if b["equation_set"] in ("AISC360", "IS800", "EC3"):
        return _pack(
            b,
            invoke(
                P + "steel_member_check",
                {
                    "profile": profile,
                    "code": b["equation_set"],
                    "fy_Pa": fy,
                    "fu_Pa": (ultimate_MPa or 1.35 * yield_MPa) * 1e6,
                    "length_m": L,
                    "actions": a,
                    **({"E_Pa": 2.1e11, "G_Pa": 2.1e11 / 2.6} if b["equation_set"] == "EC3" else {}),
                    "parameters": {**kw, "llt": u, "cb": moment_factor},
                },
            )["result"],
        )
    q = invoke(
        P + "international_steel_check",
        {
            "profile": profile,
            "code": b["equation_set"],
            "fy_Pa": fy,
            "length_m": L,
            "actions": a,
            "llt_m": u,
            "moment_factor": moment_factor,
            "duration": duration,
            **kw,
            **({"fu_Pa": ultimate_MPa * 1e6} if ultimate_MPa else {}),
        },
    )["result"]
    return _pack(b, q)


def _pack(b, q):
    require("utilization" in q, q.get("reason", "This section is not covered by the national set"))
    return {
        "basis": b,
        "passes": q["utilization"] <= 1,
        "utilisation": q["utilization"],
        "checks": q.get("checks"),
        "capacity_N_Nm": q.get("capacity"),
        "notes": q.get("notes", []),
        "notice": q.get("notice"),
        "release_authorized": False,
    }


def concrete_beam(country, width_mm, depth_mm, cover_mm, moment_Nmm, shear_N, concrete_MPa, steel_MPa, duration="long"):
    """Rectangular beam reinforcement by the national set. Concrete strength is cylinder, or cube for IS 456, BS 8110, GB 50010 and SP 63."""
    b = basis(country, "concrete_members")
    c = b["equation_set"]
    require(c is not None, f"No concrete equations are written for {country}: {b['confirm']}")
    w, h, cv = (
        number(v, k, 10, 1e4) / 1000 for v, k in ((width_mm, "width"), (depth_mm, "depth"), (cover_mm, "cover"))
    )
    M = abs(number(moment_Nmm, "moment", -1e13, 1e13)) / 1000
    V = abs(number(shear_N, "shear", -1e10, 1e10))
    f = number(concrete_MPa, "concrete strength", 15, 80) * 1e6
    fy = number(steel_MPa, "steel yield", 200, 600) * 1e6
    require(
        duration == "long" or duration == "short" and c in ALLOWABLE,
        "Short-term loads apply to allowable-stress sets only",
    )
    if c in ("ACI318", "IS456", "EC2"):
        q = invoke(
            P + "rc_beam_design",
            {
                "b_m": w,
                "h_m": h,
                "cover_m": cv,
                "moments": {"sagging_Nm": M, "hogging_Nm": 0.0},
                "V_N": V,
                "T_Nm": 0.0,
                "fck_Pa": f,
                "fy_Pa": fy,
                "code": c,
            },
        )["result"]
    else:
        q = invoke(
            P + "international_beam_design",
            {
                "b_m": w,
                "h_m": h,
                "cover_m": cv,
                "moment_Nm": M,
                "shear_N": V,
                "fc_Pa": f,
                "fy_Pa": fy,
                "code": c,
                "duration": duration,
            },
        )["result"]
    return {
        "basis": b,
        "strength_kind": "cube" if c in ("IS456", "BS8110", "GB50010", "SP63") else "cylinder",
        "passes": q.get("status") == "PASS",
        "result": q,
        "release_authorized": False,
    }


def country_table():
    """Equation set, support and open points for every country."""
    r = [{"country": c, "steel": basis(c), "concrete": basis(c, "concrete_members")} for c in BASIS]
    n = lambda k, t: sum(x[k]["tier"] == t for x in r)
    return {
        "countries": r,
        "steel_by_tier": {t: n("steel", t) for t in (*TIERS, "missing")},
        "concrete_by_tier": {t: n("concrete", t) for t in (*TIERS, "missing")},
        "scope": "equations only; no statutory conformity is stated",
        "release_authorized": False,
    }
