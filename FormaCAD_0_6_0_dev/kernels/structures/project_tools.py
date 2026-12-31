"""Model diagnostics, quantities, deterministic generator and open data exchange.
Simple analytical line geometry, not BIM or native CAD semantic interoperability."""

import typing as _sl_typing

import csv
import io
import itertools
import numpy as np
from kernels.structures.schema import require, num, integer, index_hash, vector, rectangle
from kernels.structures.advanced_frame import extended_model
from kernels.structures.engine import plain, solve_model
from scipy.spatial import cKDTree


def audit(model: "_sl_typing.Any", tolerance: "float | int" = 1e-5) -> "_sl_typing.Any":
    m = extended_model(model)
    tol = num(tolerance, "coincidence tolerance", 1e-9, 0.1)
    nodes = m["nodes"]
    nd = {a["id"]: i for i, a in enumerate(nodes)}
    xyz = np.array([n["xyz"] for n in nodes])
    near = sorted(cKDTree(xyz).query_pairs(tol))
    edges = {}
    adj = [set() for _ in nodes]
    findings = []

    def add(
        code: "_sl_typing.Any",
        severity: "_sl_typing.Any",
        entities: "_sl_typing.Any",
        message: "_sl_typing.Any",
    ) -> "None":
        findings.append({"code": code, "severity": severity, "entities": entities, "message": message})

    for i, j in near:
        add(
            "COINCIDENT_NODES",
            "warning",
            [nodes[i]["id"], nodes[j]["id"]],
            "Distinct nodes within tolerance; review intentional separation",
        )
    for b in m["members"]:
        i, j = nd[b["i"]], nd[b["j"]]
        adj[i].add(j)
        adj[j].add(i)
        key = tuple(sorted((i, j)))
        edges.setdefault(key, []).append(b["id"])
    for ids in edges.values():
        if len(ids) > 1:
            add(
                "PARALLEL_DUPLICATE_CONNECTIVITY",
                "warning",
                ids,
                "Parallel members share both endpoints; verify physical intent",
            )
    unseen = set(range(len(nodes)))
    components = []
    while unseen:
        i = min(unseen)
        part = {i}
        todo = [i]
        unseen.remove(i)
        while todo:
            j = todo.pop()
            for k in adj[j] & unseen:
                unseen.remove(k)
                part.add(k)
                todo.append(k)
        names = [nodes[k]["id"] for k in sorted(part)]
        components.append(names)
        if not any(any(nodes[x]["fix"]) or any(nodes[x]["spring"]) for x in part):
            add(
                "UNGROUNDED_COMPONENT",
                "error",
                names,
                "Connected component has no ground restraint or stiffness",
            )
    for c in m["cases"]:
        if not any(
            [
                c["nodal"],
                c["uniform"],
                c["thermal"],
                c["point"],
                c["line"],
                c["settlement"],
                any(c["gravity"]),
            ]
        ):
            add("EMPTY_LOAD_CASE", "info", [c["id"]], "No explicitly assigned actions")
    for key, ref in (("materials", "material"), ("sections", "section")):
        used = {b[ref] for b in m["members"]}
        for a in m[key]:
            if a["id"] not in used:
                add("UNUSED_" + ref.upper(), "info", [a["id"]], "Definition is not assigned to a member")
    return plain(
        {
            "model_sha256": index_hash(m),
            "findings": findings,
            "components": components,
            "counts": {"nodes": len(nodes), "members": len(m["members"]), "components": len(components)},
            "bounds_m": {"min": xyz.min(0), "max": xyz.max(0)},
            "scope": "Diagnostic flags do not establish structural stability or safety; no automatic repair",
        }
    )


def quantities(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    nd = {a["id"]: np.array(a["xyz"]) for a in m["nodes"]}
    mt = {a["id"]: a for a in m["materials"]}
    se = {a["id"]: a for a in m["sections"]}
    rows = []
    groups = {}
    for b in m["members"]:
        L = float(np.linalg.norm(nd[b["i"]] - nd[b["j"]]))
        v = L * se[b["section"]]["A"]
        mass = v * mt[b["material"]]["rho"]
        k = (b["material"], b["section"])
        g = groups.setdefault(
            k,
            {
                "material": k[0],
                "section": k[1],
                "count": 0,
                "length_m": 0.0,
                "untrimmed_volume_m3": 0.0,
                "mass_kg": 0.0,
            },
        )
        g["count"] += 1
        g["length_m"] += L
        g["untrimmed_volume_m3"] += v
        g["mass_kg"] += mass
        rows.append(
            {
                "id": b["id"],
                "material": k[0],
                "section": k[1],
                "length_m": L,
                "untrimmed_volume_m3": v,
                "mass_kg": mass,
            }
        )
    return {
        "model_sha256": index_hash(m),
        "members": rows,
        "groups": list(groups.values()),
        "total_member_mass_kg": sum(x["mass_kg"] for x in rows),
        "total_joint_mass_kg": sum(x["mass_kg"] for x in m["nodes"]),
        "scope": "Analytical centreline takeoff only; no connection, cut, stock, rebar or overlap allowances",
    }


def diff(before: "_sl_typing.Any", after: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    a = extended_model(before)
    b = extended_model(after)
    out = {}
    for key in ("nodes", "members", "materials", "sections", "cases", "combinations"):
        x = {i["id"]: i for i in a[key]}
        y = {i["id"]: i for i in b[key]}
        out[key] = {
            "added": sorted(y.keys() - x.keys()),
            "removed": sorted(x.keys() - y.keys()),
            "changed": [
                {
                    "id": i,
                    "fields": sorted(k for k in x[i].keys() | y[i].keys() if x[i].get(k) != y[i].get(k)),
                }
                for i in sorted(x.keys() & y.keys())
                if x[i] != y[i]
            ],
        }
    return {
        "before_sha256": index_hash(a),
        "after_sha256": index_hash(b),
        "name_changed": a["name"] != b["name"],
        "changes": out,
    }


def export_tables(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)

    def encode(head: "_sl_typing.Any", rows: "_sl_typing.Any") -> "_sl_typing.Any":
        f = io.StringIO(newline="")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
        return f.getvalue()

    return {
        "nodes_csv": encode(
            [
                "id",
                "x_m",
                "y_m",
                "z_m",
                "ux",
                "uy",
                "uz",
                "rx",
                "ry",
                "rz",
                "mass_kg",
                "kx",
                "ky",
                "kz",
                "krx",
                "kry",
                "krz",
            ],
            ([n["id"], *n["xyz"], *[int(f) for f in n["fix"]], n["mass_kg"], *n["spring"]] for n in m["nodes"]),
        ),
        "members_csv": encode(
            ["id", "i", "j", "material", "section", "kind", "release_indexes"],
            (
                [
                    v["id"],
                    v["i"],
                    v["j"],
                    v["material"],
                    v["section"],
                    v["kind"],
                    ";".join(map(str, v["release"])),
                ]
                for v in m["members"]
            ),
        ),
        "scope": "SI analytical node and member tables only; not full model round-trip",
    }


def export_dxf(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    nd = {n["id"]: n["xyz"] for n in m["nodes"]}
    lines = []

    def pair(k: "_sl_typing.Any", v: "_sl_typing.Any") -> "None":
        lines.extend((str(k), str(v)))

    pair(0, "SECTION")
    pair(2, "HEADER")
    pair(9, "$ACADVER")
    pair(1, "AC1015")
    pair(9, "$INSUNITS")
    pair(70, 6)
    pair(0, "ENDSEC")
    pair(0, "SECTION")
    pair(2, "ENTITIES")
    for e in m["members"]:
        pair(0, "LINE")
        pair(8, "0")
        for code, v in zip((10, 20, 30), nd[e["i"]], strict=False):
            pair(code, format(v, ".15g"))
        for code, v in zip((11, 21, 31), nd[e["j"]], strict=False):
            pair(code, format(v, ".15g"))
    pair(0, "ENDSEC")
    pair(0, "EOF")
    return {
        "dxf": "\n".join(lines) + "\n",
        "entities": len(m["members"]),
        "scope": "DXF LINE entities in metres; no loads, releases, materials, solids or verified external CAD round-trip",
    }


def grid_frame(
    nx: "int",
    ny: "int",
    nz: "int",
    bay_x: "float | int",
    bay_y: "float | int",
    storey: "float | int",
    section_b: "int | float" = 0.3,
    section_h: "int | float" = 0.4,
    E: "float | int" = 2e11,
    nu: "float | int" = 0.3,
    rho: "float | int" = 7850,
    dead_n: "float | int" = -10000,
) -> "_sl_typing.Any":
    nx = integer(nx, "x bays", 1, 25)
    ny = integer(ny, "y bays", 1, 25)
    nz = integer(nz, "stories", 1, 30)
    bx = num(bay_x, "bay x", 0.1, 100)
    by = num(bay_y, "bay y", 0.1, 100)
    h = num(storey, "storey", 0.1, 30)
    E = num(E, "E", 1e4, 1e13)
    nu = num(nu, "nu", -0.99, 0.499)
    rho = num(rho, "rho", 0, 1e5)
    dead_n = num(dead_n, "joint action", -1e9, 1e9)
    require((nx + 1) * (ny + 1) * (nz + 1) <= 2000, "Grid node bound")

    def name(i: "_sl_typing.Any", j: "_sl_typing.Any", k: "_sl_typing.Any") -> "_sl_typing.Any":
        return f"N{i}_{j}_{k}"

    nodes = [
        {"id": name(i, j, k), "xyz": [i * bx, j * by, k * h], "fix": [k == 0] * 6}
        for i in range(nx + 1)
        for j in range(ny + 1)
        for k in range(nz + 1)
    ]
    mem = []

    def member(a: "_sl_typing.Any", b: "_sl_typing.Any") -> "None":
        mem.append({"id": f"M{len(mem) + 1}", "i": a, "j": b, "section": "S", "material": "M"})

    for i, j, k in itertools.product(range(nx + 1), range(ny + 1), range(1, nz + 1)):
        member(name(i, j, k - 1), name(i, j, k))
        if i < nx:
            member(name(i, j, k), name(i + 1, j, k))
        if j < ny:
            member(name(i, j, k), name(i, j + 1, k))
    m = {
        "name": "Generated regular 3D frame",
        "units": "SI",
        "nodes": nodes,
        "members": mem,
        "materials": [{"id": "M", "E": E, "G": E / (2 * (1 + nu)), "rho": rho}],
        "sections": [rectangle("S", section_b, section_h)],
        "cases": [
            {
                "id": "DEAD",
                "nodal": [{"node": n["id"], "f": [0, 0, dead_n, 0, 0, 0]} for n in nodes if not all(n["fix"])],
            }
        ],
    }
    return extended_model(m)


def serviceability_screen(
    model: "_sl_typing.Any",
    translation_limit_m: "float | int",
    normal_stress_limit_pa: "float | int",
    theory: "str" = "euler",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    dl = num(translation_limit_m, "user translation limit", 0, 100, True)
    sl = num(normal_stress_limit_pa, "user normal stress limit", 0, 1e13, True)
    a = solve_model(model, theory=theory)
    checks = []
    for cid, c in a["results"].items():
        for e in c["members"]:
            stress = e["normal_stress_bound_pa"]
            checks.append(
                {
                    "case": cid,
                    "member": e["id"],
                    "translation_ratio": e["peak_translation_m"] / dl,
                    "normal_stress_ratio": None if stress is None else stress / sl,
                    "status": (
                        "not_evaluable"
                        if stress is None
                        else (
                            "within_user_limits"
                            if e["peak_translation_m"] <= dl and stress <= sl
                            else "exceeds_user_limits"
                        )
                    ),
                }
            )
    return {
        "model_sha256": a["model_sha256"],
        "checks": checks,
        "all_within_user_limits": all(c["status"] == "within_user_limits" for c in checks),
        "scope": "User-defined absolute translation and elastic normal stress screening only; not member relative deflection, yielding/buckling/strength interaction or code compliance",
    }


def import_tables(
    nodes_csv: "_sl_typing.Any",
    members_csv: "_sl_typing.Any",
    materials: "_sl_typing.Any",
    sections: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    name: "str" = "Imported analytical tables",
    combinations: "_sl_typing.Any" = None,
) -> "_sl_typing.Any":
    """Full roundtrip of node/member geometry tables only; other semantic records
    must be explicitly supplied by caller. Do not infer material or loading."""

    def rows(
        value: "_sl_typing.Any", header: "_sl_typing.Any", label: "_sl_typing.Any", maxrows: "_sl_typing.Any"
    ) -> "_sl_typing.Any":
        require(isinstance(value, str) and 0 < len(value) <= 1_000_000, f"{label} size limit")
        f = io.StringIO(value, newline="")
        reader = csv.DictReader(f)
        require(reader.fieldnames == header, f"{label} header mismatch")
        result = []
        for r in reader:
            require(None not in r and all(v is not None for v in r.values()), f"Malformed {label} row")
            result.append(r)
            require(len(result) <= maxrows, f"{label} row limit")
        return result

    nh = [
        "id",
        "x_m",
        "y_m",
        "z_m",
        "ux",
        "uy",
        "uz",
        "rx",
        "ry",
        "rz",
        "mass_kg",
        "kx",
        "ky",
        "kz",
        "krx",
        "kry",
        "krz",
    ]
    mh = ["id", "i", "j", "material", "section", "kind", "release_indexes"]
    nodes = []
    for r in rows(nodes_csv, nh, "nodes", 2000):
        require(all(r[k] in ("0", "1") for k in nh[4:10]), "Fixity must be 0 or 1")
        try:
            nodes.append(
                {
                    "id": r["id"],
                    "xyz": [float(r[k]) for k in nh[1:4]],
                    "fix": [r[k] == "1" for k in nh[4:10]],
                    "mass_kg": float(r["mass_kg"]),
                    "spring": [float(r[k]) for k in nh[11:]],
                }
            )
        except (TypeError, ValueError) as e:
            raise ValueError("Invalid numeric node table field") from e
    members = []
    for r in rows(members_csv, mh, "members", 4000):
        try:
            members.append(
                {
                    **{k: r[k] for k in mh[:6]},
                    "release": ([] if not r["release_indexes"] else [int(v) for v in r["release_indexes"].split(";")]),
                }
            )
        except ValueError as e:
            raise ValueError("Invalid member release table field") from e
    return extended_model(
        {
            "name": name,
            "units": "SI",
            "nodes": nodes,
            "members": members,
            "materials": materials,
            "sections": sections,
            "cases": cases,
            "combinations": combinations or [],
        }
    )


def import_dxf_lines(
    dxf: "_sl_typing.Any",
    material: "_sl_typing.Any",
    section: "_sl_typing.Any",
    tolerance: "float | int" = 1e-7,
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """Restricted ASCII DXF LINE geometry. Unsupported entities cause rejection.
    Explicit metre-unit header and caller-provided properties required."""
    require(isinstance(dxf, str) and 0 < len(dxf) <= 1_000_000, "DXF size limit")
    tol = num(tolerance, "merge tolerance", 1e-9, 0.01)
    raw = dxf.splitlines()
    require(len(raw) % 2 == 0, "DXF group-code pairs incomplete")
    try:
        pairs = [(int(raw[i].strip()), raw[i + 1].strip()) for i in range(0, len(raw), 2)]
    except ValueError as e:
        raise ValueError("Invalid DXF group code") from e
    require((0, "EOF") in pairs, "DXF EOF missing")
    units = [pairs[i + 1] for i, p in enumerate(pairs[:-1]) if p == (9, "$INSUNITS")]
    require(units == [(70, "6")], "DXF must explicitly specify metre units")
    start = [i + 2 for i in range(len(pairs) - 1) if pairs[i] == (0, "SECTION") and pairs[i + 1] == (2, "ENTITIES")]
    require(len(start) == 1, "Expected exactly one ENTITIES section")
    i = start[0]
    segments = []
    while i < len(pairs) and pairs[i] != (0, "ENDSEC"):
        require(pairs[i] == (0, "LINE"), "Only DXF LINE entities are supported")
        i += 1
        coords = {}
        while i < len(pairs) and pairs[i][0] != 0:
            k, v = pairs[i]
            if k in (10, 20, 30, 11, 21, 31):
                require(k not in coords, "Repeated DXF coordinate")
                try:
                    coords[k] = float(v)
                except ValueError as e:
                    raise ValueError("Invalid DXF coordinate") from e
            i += 1
        require(set(coords) == {10, 20, 30, 11, 21, 31}, "Incomplete DXF LINE coordinates")
        segments.append(
            (
                vector([coords[k] for k in (10, 20, 30)], 3, "start", -1e5, 1e5),
                vector([coords[k] for k in (11, 21, 31)], 3, "end", -1e5, 1e5),
            )
        )
        require(len(segments) <= 4000, "DXF member limit")
    require(segments and i < len(pairs) and pairs[i] == (0, "ENDSEC"), "Missing or unterminated DXF entities")
    points = []
    nodes = []
    members = []

    def point(v: "_sl_typing.Any") -> "_sl_typing.Any":
        for j, x in enumerate(points):
            if np.linalg.norm(x - v) <= tol:
                return nodes[j]["id"]
        require(len(nodes) < 2000, "DXF node limit")
        nid = f"N{len(nodes) + 1}"
        points.append(np.array(v))
        nodes.append({"id": nid, "xyz": v, "fix": [False] * 6})
        return nid

    for a, b in segments:
        members.append(
            {
                "id": f"M{len(members) + 1}",
                "i": point(a),
                "j": point(b),
                "material": material["id"],
                "section": section["id"],
            }
        )
    project = extended_model(
        {
            "name": "Imported DXF analytical lines",
            "units": "SI",
            "nodes": nodes,
            "members": members,
            "materials": [material],
            "sections": [section],
            "cases": [{"id": "EMPTY"}],
        }
    )
    return {
        "model": project,
        "scope": "LINE geometry only; merged coincident endpoints; no material/load/restraint semantics inferred; all supports unset",
    }
