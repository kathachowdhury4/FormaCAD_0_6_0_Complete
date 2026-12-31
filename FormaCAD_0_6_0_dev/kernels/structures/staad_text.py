"""Strict original reader/writer for a limited documented STAAD text subset.

Unknown commands are rejected instead of silently dropped. Orientation-sensitive
sections and local loads are outside this deliberately narrow exchange profile.
Global force and moment load syntax follows the public TR.32.2 technical reference;
no Bentley runtime comparison is claimed.
"""

import typing as _sl_typing

import math
from kernels.structures.schema import require
from kernels.structures.advanced_frame import extended_model

G0 = 9.80665
DOF = ["FX", "FY", "FZ", "MX", "MY", "MZ"]
LENGTH = {"METER": 1.0, "METERS": 1.0, "MMS": 0.001, "MM": 0.001, "CM": 0.01, "FEET": 0.3048, "INCH": 0.0254}
FORCE = {"KN": 1000.0, "NEWTON": 1.0, "N": 1.0, "KIP": 4448.2216152605, "POUND": 4.4482216152605}


def _id(v: "_sl_typing.Any") -> "int":
    require(v.isdigit() and 0 < int(v) <= 10**9, "Positive bounded integer ID required")
    return int(v)


def _num(v: "_sl_typing.Any") -> "_sl_typing.Any":
    x = float(v.replace("D", "E"))
    require(math.isfinite(x), "Nonfinite value")
    return x


def _list(ts: "_sl_typing.Any", available: "_sl_typing.Any") -> "_sl_typing.Any":
    if ts == ["ALL"]:
        return list(available)
    out = []
    i = 0
    while i < len(ts):
        a = _id(ts[i])
        i += 1
        if i < len(ts) and ts[i] == "TO":
            require(i + 1 < len(ts), "Range endpoint missing")
            b = _id(ts[i + 1])
            require(a <= b and b - a <= 4000, "Range bound")
            out.extend(range(a, b + 1))
            i += 2
        else:
            out.append(a)
    require(out and len(set(out)) == len(out) and set(out) <= set(available), "Unknown or duplicated ID list")
    return out


def _pairs(ts: "_sl_typing.Any", allowed: "_sl_typing.Any") -> "_sl_typing.Any":
    require(len(ts) % 2 == 0, "Keyword/value pairs needed")
    d = {}
    for k, v in zip(ts[::2], ts[1::2], strict=False):
        require(k in allowed and k not in d, "Unsupported or duplicate keyword " + k)
        d[k] = _num(v)
    return d


def staad_text_import(text: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(text, str) and len(text) <= 1_500_000, "Text size limit")
    ns = {}
    mb = {}
    secs = {}
    constants = {}
    cases = {}
    comb = {}
    releases = {}
    supported = set()
    state = None
    current = None
    L = F = None
    start = False
    finish = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("*"):
            continue
        for segment in raw.split(";"):
            tok = segment.upper().split()
            if not tok:
                continue
            try:
                require(not finish, "Unexpected text after FINISH")
                if not start:
                    require(tok[:2] == ["STAAD", "SPACE"], "Only STAAD SPACE supported")
                    start = True
                    continue
                if tok[0] == "UNIT":
                    require(
                        len(tok) == 3 and tok[1] in LENGTH and tok[2] in FORCE,
                        "Explicit supported length and force units",
                    )
                    L = LENGTH[tok[1]]
                    F = FORCE[tok[2]]
                    continue
                require(L is not None, "UNIT required")
                if tok == ["JOINT", "COORDINATES"]:
                    state = "nodes"
                    continue
                if tok == ["MEMBER", "INCIDENCES"]:
                    state = "members"
                    continue
                if tok[:2] == ["MEMBER", "PROPERTY"] and len(tok) <= 3:
                    state = "properties"
                    continue
                if tok == ["CONSTANTS"]:
                    state = "constants"
                    continue
                if tok == ["SUPPORTS"]:
                    state = "supports"
                    continue
                if tok == ["MEMBER", "RELEASES"]:
                    state = "releases"
                    continue
                if tok[:2] == ["LOAD", "COMB"]:
                    i = _id(tok[2])
                    require(i not in cases and i not in comb, "Duplicate combination")
                    comb[i] = {}
                    current = i
                    state = "comb"
                    continue
                if tok[0] == "LOAD":
                    i = _id(tok[1])
                    require(i not in cases and i not in comb, "Duplicate case")
                    cases[i] = {
                        "id": "L" + str(i),
                        "nodal": [],
                        "uniform": [],
                        "line": [],
                        "point": [],
                        "gravity": [0.0, 0.0, 0.0],
                    }
                    current = i
                    state = "loads"
                    continue
                if tok == ["JOINT", "LOAD"]:
                    require(current in cases, "No current case")
                    state = "nodal"
                    continue
                if tok == ["MEMBER", "LOAD"]:
                    require(current in cases, "No current case")
                    state = "uniform"
                    continue
                if tok[:1] == ["SELFWEIGHT"]:
                    require(
                        current in cases and len(tok) == 3 and tok[1] in ("X", "Y", "Z"),
                        "Unsupported selfweight",
                    )
                    cases[current]["gravity"]["XYZ".index(tok[1])] += _num(tok[2]) * G0
                    continue
                if tok == ["PERFORM", "ANALYSIS"]:
                    state = None
                    continue
                if tok == ["FINISH"]:
                    finish = True
                    continue
                if state == "nodes":
                    require(len(tok) == 4, "Coordinate record length")
                    i = _id(tok[0])
                    require(i not in ns, "Duplicate node")
                    ns[i] = {"id": "N" + str(i), "xyz": [_num(x) * L for x in tok[1:]], "fix": [False] * 6}
                elif state == "members":
                    require(len(tok) == 3, "Incidence record")
                    i = _id(tok[0])
                    require(i not in mb, "Duplicate member")
                    mb[i] = (_id(tok[1]), _id(tok[2]))
                    constants[i] = {}
                    releases[i] = set()
                elif state == "properties":
                    j = tok.index("PRIS")
                    ids = _list(tok[:j], mb)
                    p = _pairs(tok[j + 1 :], {"AX", "IX", "IY", "IZ", "YD", "ZD"})
                    require({"AX", "IX", "IY", "IZ"} <= set(p), "Explicit prismatic stiffness properties required")
                    require(
                        abs(p["IY"] - p["IZ"]) <= 1e-9 * max(p["IY"], p["IZ"]),
                        "Orientation-sensitive bending section rejected",
                    )
                    s = {"A": p["AX"] * L**2, "J": p["IX"] * L**4, "Iy": p["IY"] * L**4, "Iz": p["IZ"] * L**4}
                    if "YD" in p or "ZD" in p:
                        require("YD" in p and "ZD" in p, "Both section depths required")
                        s.update(cy=p["YD"] * L / 2, cz=p["ZD"] * L / 2)
                    for i in ids:
                        require(i not in secs, "Repeated property")
                        secs[i] = s
                elif state == "constants":
                    k = tok[0]
                    require(k in ("E", "POISSON", "DENSITY", "ALPHA"), "Unsupported constant")
                    v = _num(tok[1])
                    lst = tok[2:]
                    lst = lst[1:] if lst and lst[0] == "MEMB" else lst
                    for i in _list(lst, mb):
                        constants[i][k] = v * (F / L**2 if k == "E" else F / L**3 / G0 if k == "DENSITY" else 1.0)
                elif state == "supports":
                    j = next(i for i, x in enumerate(tok) if x in ("FIXED", "PINNED"))
                    ids = _list(tok[:j], ns)
                    v = tok[j:]
                    spring = [0.0] * 6
                    if v == ["FIXED"]:
                        f = [True] * 6
                    elif v == ["PINNED"]:
                        f = [True] * 3 + [False] * 3
                    else:
                        require(v[:2] == ["FIXED", "BUT"], "Unsupported support")
                        f = [True] * 6
                        seen = set()
                        j = 2
                        while j < len(v):
                            token = v[j]
                            key = token[1:] if token.startswith("K") else token
                            require(key in DOF and key not in seen, "Unknown or repeated support coordinate")
                            seen.add(key)
                            d = DOF.index(key)
                            f[d] = False
                            j += 1
                            if token.startswith("K"):
                                require(j < len(v), "Missing spring value")
                                spring[d] = _num(v[j]) * F * (L if d >= 3 else 1 / L)
                                require(spring[d] > 0, "Positive spring stiffness required")
                                j += 1
                    for i in ids:
                        require(i not in supported, "Repeated support")
                        supported.add(i)
                        ns[i]["fix"] = f.copy()
                        ns[i]["spring"] = spring.copy()
                elif state == "releases":
                    j = next(i for i, x in enumerate(tok) if x in ("START", "END", "BOTH"))
                    ids = _list(tok[:j], mb)
                    end = tok[j]
                    dofs = tok[j + 1 :]
                    require(
                        dofs and len(set(dofs)) == len(dofs) and set(dofs) <= set(DOF),
                        "Only full local-coordinate releases supported",
                    )
                    indices = {
                        DOF.index(k) + offset
                        for k in dofs
                        for offset in ((0, 6) if end == "BOTH" else (0,) if end == "START" else (6,))
                    }
                    # Restrict bending releases to orientation-independent paired y/z when not aligned.
                    for i in ids:
                        # Local X matches member direction; convention of transverse axes
                        # differs across tools. Accept transverse releases only for the pair.
                        for offset in (0, 6):
                            require(
                                ((offset + 1 in indices) == (offset + 2 in indices))
                                and ((offset + 4 in indices) == (offset + 5 in indices)),
                                "Transverse releases must be paired to avoid local-axis ambiguity",
                            )
                        require(not releases[i] & indices, "Repeated release coordinate")
                        releases[i].update(indices)
                elif state == "nodal":
                    j = next(i for i, x in enumerate(tok) if x in DOF)
                    ids = _list(tok[:j], ns)
                    p = _pairs(tok[j:], set(DOF))
                    for i in ids:
                        cases[current]["nodal"].append(
                            {
                                "node": "N" + str(i),
                                "f": [p.get(k, 0.0) * F * (L if j >= 3 else 1.0) for j, k in enumerate(DOF)],
                            }
                        )
                elif state == "uniform":
                    j = next(i for i, x in enumerate(tok) if x in ("UNI", "CON", "CMOM", "TRAP"))
                    ids = _list(tok[:j], mb)
                    cmd = tok[j]
                    require(tok[j + 1] in ("GX", "GY", "GZ"), "Only global member loads supported")
                    axis = "XYZ".index(tok[j + 1][-1])
                    args = [_num(v) for v in tok[j + 2 :]]
                    for i in ids:
                        u, v = mb[i]
                        length = math.dist(ns[u]["xyz"], ns[v]["xyz"])
                        require(length > 0, "Zero length member")
                        base = {"member": "M" + str(i), "system": "global"}
                        if cmd in ("CON", "CMOM"):
                            require(
                                len(args) in (1, 2),
                                "Concentrated force/moment requires value and optional distance; offsets unsupported",
                            )
                            t = args[1] * L / length if len(args) == 2 else 0.5
                            require(-1e-10 <= t <= 1 + 1e-10, "Point outside member")
                            t = min(1.0, max(0.0, t))
                            f = [0.0] * 6
                            f[axis + (3 if cmd == "CMOM" else 0)] = args[0] * F * (L if cmd == "CMOM" else 1.0)
                            cases[current]["point"].append({**base, "t": t, "f": f})
                        else:
                            values = 1 if cmd == "UNI" else 2
                            require(
                                len(args) in (values, values + 2),
                                "Distributed load requires magnitude(s) and optional two distances; offsets unsupported",
                            )
                            qa = [0.0] * 3
                            qb = [0.0] * 3
                            qa[axis] = args[0] * F / L
                            qb[axis] = args[values - 1] * F / L
                            if len(args) == values and cmd == "UNI":
                                cases[current]["uniform"].append({**base, "q": qa})
                                continue
                            a, b = (
                                (args[-2] * L / length, args[-1] * L / length)
                                if len(args) == values + 2
                                else (0.0, 1.0)
                            )
                            require(-1e-10 <= a < b <= 1 + 1e-10, "Invalid distributed load interval")
                            a = max(0.0, a)
                            b = min(1.0, b)
                            cases[current]["line"].append({**base, "a": a, "b": b, "qa": qa, "qb": qb})
                elif state == "comb":
                    require(len(tok) % 2 == 0, "Combination factors")
                    for i, v in zip(tok[::2], tok[1::2], strict=False):
                        i = _id(i)
                        require(i in cases and i not in comb[current], "Unknown or repeated combination case")
                        comb[current][i] = _num(v)
                else:
                    raise ValueError("Unsupported input record")
            except (ValueError, KeyError, IndexError, StopIteration) as e:
                raise ValueError("STAAD subset line " + str(lineno) + ": " + str(e)) from e
    require(
        start and finish and ns and mb and cases and set(secs) == set(mb),
        "Complete supported project required",
    )
    materials = []
    sections = []
    members = []
    matmap = {}
    secmap = {}
    for i, (a, b) in mb.items():
        v = constants[i]
        require({"E", "POISSON", "DENSITY"} <= set(v), "Explicit E, Poisson and density required")
        E = v["E"]
        nu = v["POISSON"]
        require(-0.99 < nu < 0.5, "Invalid Poisson ratio")
        material = {"E": E, "G": E / (2 * (1 + nu)), "rho": v["DENSITY"], "alpha": v.get("ALPHA", 0.0)}
        mk = tuple(sorted(material.items()))
        sk = tuple(sorted(secs[i].items()))
        if mk not in matmap:
            matmap[mk] = "MAT" + str(len(materials) + 1)
            materials.append({"id": matmap[mk], **material})
        if sk not in secmap:
            secmap[sk] = "SEC" + str(len(sections) + 1)
            sections.append({"id": secmap[sk], **secs[i]})
        members.append(
            {
                "id": "M" + str(i),
                "i": "N" + str(a),
                "j": "N" + str(b),
                "material": matmap[mk],
                "section": secmap[sk],
                "kind": "frame",
                "release": sorted(releases[i]),
            }
        )
    model = extended_model(
        {
            "name": "Imported structural text subset",
            "units": "SI",
            "nodes": list(ns.values()),
            "members": members,
            "materials": materials,
            "sections": sections,
            "cases": list(cases.values()),
            "combinations": [
                {"id": "C" + str(k), "factors": {"L" + str(i): v for i, v in a.items()}} for k, a in comb.items()
            ],
        }
    )
    return {
        "model": model,
        "scope": "Strict STAAD SPACE prismatic symmetric bending property subset, global joint, partial uniform, trapezoidal, point force/moment loads, linear springs and paired full member releases, explicit constants, selfweight and linear combinations. No unsupported records are silently ignored. No vendor runtime conformance or design-code transfer.",
    }


def staad_text_export(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    nd = {r["id"]: i + 1 for i, r in enumerate(m["nodes"])}
    mb = {r["id"]: i + 1 for i, r in enumerate(m["members"])}
    mt = {r["id"]: r for r in m["materials"]}
    se = {r["id"]: r for r in m["sections"]}
    cs = {r["id"]: i + 1 for i, r in enumerate(m["cases"])}
    require(all(not r["mass_kg"] for r in m["nodes"]), "Unsupported nodal mass")
    require(all(r["kind"] == "frame" and "ref" not in r for r in m["members"]), "Default orientation frame only")
    fmt = lambda x: format(x, ".15g")
    rows = ["STAAD SPACE", "UNIT METER KN", "JOINT COORDINATES"]
    for r in m["nodes"]:
        rows.append(str(nd[r["id"]]) + " " + " ".join(map(fmt, r["xyz"])))
    rows.append("MEMBER INCIDENCES")
    for r in m["members"]:
        rows.append(f"{mb[r['id']]} {nd[r['i']]} {nd[r['j']]}")
    rows.append("MEMBER PROPERTY")
    for r in m["members"]:
        s = se[r["section"]]
        require(
            abs(s["Iy"] - s["Iz"]) <= 1e-9 * max(s["Iy"], s["Iz"]),
            "Orientation-sensitive section not supported",
        )
        p = {"AX": s["A"], "IX": s["J"], "IY": s["Iy"], "IZ": s["Iz"]}
        p.update({"YD": 2 * s["cy"], "ZD": 2 * s["cz"]} if "cy" in s else {})
        rows.append(str(mb[r["id"]]) + " PRIS " + " ".join(k + " " + fmt(v) for k, v in p.items()))
    rows.append("CONSTANTS")
    for r in m["members"]:
        a = mt[r["material"]]
        i = mb[r["id"]]
        for k, v in [
            ("E", a["E"] / 1000),
            ("POISSON", a["E"] / (2 * a["G"]) - 1),
            ("DENSITY", a["rho"] * G0 / 1000),
            ("ALPHA", a["alpha"]),
        ]:
            rows.append(k + " " + fmt(v) + " MEMB " + str(i))
    if any(r["release"] for r in m["members"]):
        rows.append("MEMBER RELEASES")
        for r in m["members"]:
            for offset, end in ((0, "START"), (6, "END")):
                q = {i - offset for i in r["release"] if offset <= i < offset + 6}
                require(
                    (1 in q) == (2 in q) and (4 in q) == (5 in q),
                    "Transverse releases must be paired to avoid local-axis ambiguity",
                )
                if q:
                    rows.append(f"{mb[r['id']]} {end} " + " ".join(DOF[i] for i in sorted(q)))
    rows.append("SUPPORTS")
    for r in m["nodes"]:
        if any(r["fix"]) or any(r["spring"]):
            if all(r["fix"]):
                text = "FIXED"
            else:
                freed = [k for k, v, s in zip(DOF, r["fix"], r["spring"], strict=False) if not v and not s]
                springs = ["K" + k + " " + fmt(s / 1000) for k, s in zip(DOF, r["spring"], strict=False) if s]
                text = "FIXED BUT " + " ".join(freed + springs)
            rows.append(str(nd[r["id"]]) + " " + text)
    xyz = {n["id"]: n["xyz"] for n in m["nodes"]}
    lengths = {e["id"]: math.dist(xyz[e["i"]], xyz[e["j"]]) for e in m["members"]}
    for c in m["cases"]:
        require(
            not any(c[k] for k in ("thermal", "settlement"))
            and all(r["system"] == "global" for k in ("uniform", "line", "point") for r in c[k]),
            "Unsupported load type, no silent loss",
        )
        rows.append("LOAD " + str(cs[c["id"]]))
        for k, v in zip("XYZ", c["gravity"], strict=False):
            if v:
                rows.append("SELFWEIGHT " + k + " " + fmt(v / G0))
        if c["nodal"]:
            rows.append("JOINT LOAD")
            for r in c["nodal"]:
                rows.append(
                    str(nd[r["node"]])
                    + " "
                    + " ".join(k + " " + fmt(v / 1000) for k, v in zip(DOF, r["f"], strict=False))
                )
        if any(c[k] for k in ("uniform", "line", "point")):
            rows.append("MEMBER LOAD")
            for r in c["uniform"]:
                for k, v in zip("XYZ", r["q"], strict=False):
                    if v:
                        rows.append(f"{mb[r['member']]} UNI G{k} " + fmt(v / 1000))
            for r in c["line"]:
                l = lengths[r["member"]]
                for k, qa, qb in zip("XYZ", r["qa"], r["qb"], strict=False):
                    if qa or qb:
                        prefix = f"{mb[r['member']]} "
                        d = fmt(l * r["a"]) + " " + fmt(l * r["b"])
                        rows.append(
                            prefix
                            + (
                                "UNI G" + k + " " + fmt(qa / 1000)
                                if qa == qb
                                else "TRAP G" + k + " " + fmt(qa / 1000) + " " + fmt(qb / 1000)
                            )
                            + " "
                            + d
                        )
            for r in c["point"]:
                l = lengths[r["member"]]
                for i, v in enumerate(r["f"]):
                    if v:
                        rows.append(
                            f"{mb[r['member']]} "
                            + ("CON" if i < 3 else "CMOM")
                            + " G"
                            + "XYZ"[i % 3]
                            + " "
                            + fmt(v / 1000)
                            + " "
                            + fmt(l * r["t"])
                        )
    for i, c in enumerate(m["combinations"], len(cs) + 1):
        rows.extend(["LOAD COMB " + str(i), " ".join(str(cs[k]) + " " + fmt(v) for k, v in c["factors"].items())])
    rows.extend(["PERFORM ANALYSIS", "FINISH"])
    return {
        "std_text": "\n".join(rows) + "\n",
        "node_ids": nd,
        "member_ids": mb,
        "case_ids": cs,
        "scope": "Documented limited STAAD syntax for symmetric flexural prismatic frames, global static loads, linear support springs, paired full member releases and linear combinations. No external STAAD solver round-trip verification, unsupported features rejected.",
    }
