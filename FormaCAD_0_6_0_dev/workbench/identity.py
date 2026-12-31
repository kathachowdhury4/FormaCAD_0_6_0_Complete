"""Provenance-based persistent face, edge and vertex naming with revision resolution.

Every face receives the name of the feature and the role that created it. Names
follow the kernel's own Boolean, blend, shell and transform history, so moved,
curved, split and trimmed faces keep their identity. Geometry is only used to
separate several fragments of one name, and an undecidable pairing is reported
as ambiguous instead of being guessed.
"""

from __future__ import annotations
import math
import numpy as np
import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet, BRepFilletAPI_MakeChamfer
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
from OCP.BRepOffset import BRepOffset_Skin
from OCP.GeomAbs import GeomAbs_Arc
from OCP.TopTools import TopTools_ListOfShape, TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopExp import TopExp
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.gp import gp_Trsf, gp_Vec, gp_Ax1, gp_Ax2, gp_Pnt, gp_Dir
from .core import require, number, vector, integer, digest, InputError
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from .cad import measured_volume, primitive, resolve_parameters, shape_of, dim, default_x, plane_transform, LIMIT


def _faces(shape):
    return shape.Faces()


def _center(f):
    return np.array(f.Center().toTuple())


def _signature(f):
    b = f.BoundingBox()
    return {
        "type": f.geomType(),
        "area_mm2": f.Area(),
        "centroid_mm": _center(f).tolist(),
        "size_mm": [b.xlen, b.ylen, b.zlen],
    }


def _roles(shape):
    """Stable role of each face of a primitive, before any placement."""
    rows = []
    used = {}
    for f in _faces(shape):
        kind = f.geomType()
        if kind == "PLANE":
            n = np.array(f.normalAt().toTuple())
            k = int(np.argmax(np.abs(n)))
            role = "xyz"[k] + ("+" if n[k] > 0 else "-") if abs(n[k]) > 1 - 1e-9 else "plane"
        else:
            role = kind.lower()
        rows.append((role, tuple(np.round(_center(f), 7)), f))
    rows.sort(key=lambda r: (r[0], r[1]))
    out = []
    total = {r: sum(q[0] == r for q in rows) for r, _, _ in rows}
    for role, _, f in rows:
        used[role] = used.get(role, 0) + 1
        out.append((role if total[role] == 1 else f"{role}{used[role]}", f))
    return out


class NamedSolid:
    """A solid together with name -> faces, updated through kernel history."""

    def __init__(self, shape, names):
        self.shape = shape
        self.names = {k: list(v) for k, v in names.items() if v}
        self.tools = {}
        self.history = []

    @classmethod
    def primitive(cls, key, row):
        """Roles are read in the local position, so they do not change with the sketch plane."""
        if "plane" in row:
            return cls.primitive(key, {k: v for k, v in row.items() if k != "plane"}).transform(
                plane_transform(row["plane"])
            )
        s = primitive(row)
        if row["type"] == "sheet_metal" and not any(row.get("at", ())):
            from .sheet_metal import face_roles

            return cls(s, {f"{key}/{role}": [f] for role, f in face_roles(row, s)})
        return cls(s, {f"{key}/{role}": [f] for role, f in _roles(s)})

    def _follow(self, maker, names):
        present = _faces(cq.Shape.cast(maker.Shape()))
        out = {}
        for name, faces in names.items():
            got = []
            for f in faces:
                mod = [cq.Shape.cast(m) for m in maker.Modified(f.wrapped)]
                if not mod and not maker.IsDeleted(f.wrapped):
                    mod = [f]
                for m in mod:
                    if (
                        m.wrapped.ShapeType() == TopAbs_FACE
                        and any(m.wrapped.IsSame(p.wrapped) for p in present)
                        and not any(m.wrapped.IsSame(p.wrapped) for p in got)
                    ):
                        got.append(next(p for p in present if p.wrapped.IsSame(m.wrapped)))
            if got:
                out[name] = got
        return out

    def boolean(self, tool, mode):
        # Same volume balance as cad.checked_boolean: a kernel can drop material without an error.
        single = len(tool.shape.Solids()) == 1 and mode != "intersect"
        want = None
        if single:
            va, vb = measured_volume(self.shape), measured_volume(tool.shape)
            common = measured_volume(self.shape.intersect(tool.shape))
            want = va - common if mode == "cut" else va + vb - common
        for fuzzy in (0, 1e-6, 1e-5):
            maker = {"cut": BRepAlgoAPI_Cut, "add": BRepAlgoAPI_Fuse, "intersect": BRepAlgoAPI_Common}[mode]()
            a = TopTools_ListOfShape()
            a.Append(self.shape.wrapped)
            b = TopTools_ListOfShape()
            b.Append(tool.shape.wrapped)
            maker.SetArguments(a)
            maker.SetTools(b)
            if fuzzy:
                maker.SetFuzzyValue(fuzzy)
            maker.Build()
            require(maker.IsDone(), "Boolean operation failed")
            if not single or abs(measured_volume(cq.Shape.cast(maker.Shape())) - want) <= 1e-6 * max(va, vb):
                break
        else:
            raise InputError("Boolean result has the wrong volume; move the touching faces slightly")
        names = self._follow(maker, self.names)
        for k, v in self._follow(maker, tool.names).items():
            names.setdefault(k, []).extend(
                f for f in v if not any(f.wrapped.IsSame(q.wrapped) for q in names.get(k, []))
            )
        return NamedSolid(shape_of(cq.Shape.cast(maker.Shape())), names)

    def transform(self, trsf):
        maker = BRepBuilderAPI_Transform(self.shape.wrapped, trsf, True)
        moved = shape_of(cq.Shape.cast(maker.Shape()))
        # ModifiedShape forgets which side of a face is outside, so the face of the moved solid is taken
        present = _faces(moved)
        same = lambda f: next((p for p in present if p.wrapped.IsSame(f)), cq.Shape.cast(f))
        return NamedSolid(moved, {k: [same(maker.ModifiedShape(f.wrapped)) for f in v] for k, v in self.names.items()})

    def prefixed(self, text):
        return NamedSolid(self.shape, {f"{text}{k}": v for k, v in self.names.items()})

    def owner(self, face):
        return sorted(k for k, v in self.names.items() if any(f.wrapped.IsSame(face.wrapped) for f in v))

    def edges(self):
        """Edge name = the sorted names of the faces that meet there."""
        table = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(self.shape.wrapped, TopAbs_EDGE, TopAbs_FACE, table)
        rows = []
        for i in range(1, table.Extent() + 1):
            faces = [cq.Shape.cast(f) for f in table.FindFromIndex(i)]
            owners = []
            for f in faces:
                owners += self.owner(f)[:1] or ["?"]
            edge = cq.Shape.cast(table.FindKey(i))
            rows.append(
                ("|".join(sorted(set(owners)) if len(set(owners)) > 1 else sorted(set(owners)) + ["seam"]), edge)
            )
        return rows

    def blend(self, key, op, row):
        size = dim(row, "radius" if op == "fillet" else "distance")
        table = self.edges()
        if "edges" in row:
            require(isinstance(row["edges"], list) and row["edges"], "Edge reference list")
            chosen = []
            for ref in row["edges"]:
                want = "|".join(sorted(ref))
                hit = [(n, e) for n, e in table if n == want]
                require(bool(hit), f"Unresolved edge reference {want}")
                chosen += hit
        else:
            picked = cq.Workplane(obj=self.shape).edges(row.get("selector", "|Z")).vals()
            chosen = [(n, e) for n, e in table if any(e.wrapped.IsSame(p.wrapped) for p in picked)]
        require(bool(chosen), "No edge selected")
        maker = (BRepFilletAPI_MakeFillet if op == "fillet" else BRepFilletAPI_MakeChamfer)(self.shape.wrapped)
        for _, e in chosen:
            maker.Add(size, e.wrapped)
        try:
            maker.Build()
            ok = maker.IsDone()
        except Exception:
            ok = False
        require(ok, "Blend construction failed; size too large for the selected edges")
        names = self._follow(maker, self.names)
        for n, e in chosen:
            made = [cq.Shape.cast(g) for g in maker.Generated(e.wrapped)]
            made = [g for g in made if g.wrapped.ShapeType() == TopAbs_FACE]
            if made:
                names.setdefault(f"{key}/{op}({n})", []).extend(made)
        return NamedSolid(shape_of(cq.Shape.cast(maker.Shape())), names)

    def shell(self, key, row):
        if "open_faces" in row:
            removed = []
            for r in row["open_faces"]:
                require(r in self.names, f"Unresolved face reference {r}")
                removed += self.names[r]
        else:
            removed = cq.Workplane(obj=self.shape).faces(row.get("selector", ">Z")).vals()
        lst = TopTools_ListOfShape()
        for f in removed:
            lst.Append(f.wrapped)
        maker = BRepOffsetAPI_MakeThickSolid()
        maker.MakeThickSolidByJoin(
            self.shape.wrapped, lst, -dim(row, "thickness"), 1e-4, BRepOffset_Skin, False, False, GeomAbs_Arc, True
        )
        maker.Build()
        require(maker.IsDone(), "Shell construction failed")
        result = shape_of(cq.Shape.cast(maker.Shape()))
        names = self._follow(maker, self.names)
        faces = _faces(result)
        for n, v in self.names.items():
            for f in v:
                for g in maker.Generated(f.wrapped):
                    hit = [q for q in faces if q.wrapped.IsSame(g)]
                    if hit:
                        names.setdefault(f"{key}/offset({n})", []).extend(hit)
        return NamedSolid(result, names)

    def plane_of(self, name):
        """Sketch plane on a named flat face: outward normal, origin below the world origin, horizontal x."""
        require(name in self.names, f"Unresolved face reference {name}")
        f = self.names[name][0]
        require(f.geomType() == "PLANE", f"Face {name} is not flat")
        n = np.array(f.normalAt().toTuple())
        c = _center(f)
        o = n * (c @ n)
        x = default_x(n)
        return {"origin": [float(v) for v in o], "normal": [float(v) for v in n], "x": [float(v) for v in x]}

    def push_pull(self, key, row):
        """Move a flat face along its outward normal; the moved face keeps its name."""
        name = row.get("face")
        plane = self.plane_of(name)
        d = number(row["distance"], "push/pull distance", -1e4, 1e4)
        require(abs(d) > 1e-6, "Push/pull distance is zero")
        step = cq.Vector(*plane["normal"]).multiply(d)
        s = self
        before = self.shape.Volume()
        area = 0
        for f in list(self.names[name]):
            area += f.Area()
            solid = cq.Solid.extrudeLinear(f.outerWire(), f.innerWires(), step)
            names = {}
            for role, g in _roles(solid):
                n = np.array(g.normalAt().toTuple())
                far = (
                    g.geomType() == "PLANE"
                    and abs(abs(n @ np.array(plane["normal"])) - 1) < 1e-9
                    and (_center(g) - np.array(plane["origin"])) @ np.array(plane["normal"]) * np.sign(d) > abs(d) / 2
                )
                names.setdefault(name if far else f"{key}/{role}", []).append(g)
            s = s.boolean(NamedSolid(shape_of(solid), names), "add" if d > 0 else "cut")
        change = s.shape.Volume() - before
        require(change * d > 1e-9, "The face cannot move that far")
        return s.unify(key)

    def unify(self, key):
        """Join neighbouring pieces of one surface; the older name wins."""
        tool = ShapeUpgrade_UnifySameDomain(self.shape.wrapped, True, True, False)
        tool.Build()
        result = shape_of(cq.Shape.cast(tool.Shape()))
        history = tool.History()
        present = _faces(result)
        names = {}
        for own in (False, True):
            for name, faces in self.names.items():
                if name.startswith(key + "/") != own:
                    continue
                for f in faces:
                    new = [cq.Shape.cast(m) for m in history.Modified(f.wrapped)] or (
                        [] if history.IsRemoved(f.wrapped) else [f]
                    )
                    for m in new:
                        hit = next((p for p in present if p.wrapped.IsSame(m.wrapped)), None)
                        if hit is None or any(q.wrapped.IsSame(hit.wrapped) for q in names.get(name, [])):
                            continue
                        if own and any(q.wrapped.IsSame(hit.wrapped) for v in names.values() for q in v):
                            continue
                        names.setdefault(name, []).append(hit)
        return NamedSolid(result, names)

    def complete(self, key):
        """Name every remaining face after the feature that produced it."""
        missing = [f for f in _faces(self.shape) if not self.owner(f)]
        for i, f in enumerate(sorted(missing, key=lambda q: tuple(np.round(_center(q), 7)))):
            self.names[f"{key}/new{i + 1}"] = [f]
        return self


def _move(delta):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*map(float, delta)))
    return t


def _turn(origin, axis, deg):
    require(np.linalg.norm(axis) > 1e-9, "Zero rotation axis")
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, axis))), math.radians(deg))
    return t


def named_build(document):
    """Regenerate a feature document with persistent names for all faces."""
    features = resolve_parameters(document["features"], document.get("parameters"))
    require(isinstance(features, list) and 1 <= len(features) <= LIMIT, "Feature count")
    s = None
    tools = {}
    history = []
    seen = set()
    for i, f in enumerate(features):
        require(isinstance(f, dict), "Feature must be object")
        key = f.get("id", f"F{i + 1}")
        require(isinstance(key, str) and len(key) <= 80 and key not in seen, "Feature ID conflict")
        seen.add(key)
        require(type(f.get("suppressed", False)) is bool, "Boolean suppression required")
        try:
            s = _apply(s, tools, key, f)
            row = {"id": key, "op": f.get("op"), "volume_mm3": s.shape.Volume(), "solid_count": len(s.shape.Solids())}
            history.append({**row, "suppressed": True} if f.get("suppressed", False) else row)
        except InputError as exc:
            raise type(exc)(f"Step {key}: {exc}") from exc
        except (KeyError, TypeError) as exc:
            raise InputError(f"Step {key}: missing or wrong value {str(exc)[:80]}") from exc
        except Exception as exc:
            raise InputError(f"Step {key}: the geometry cannot be built with these values") from exc
    s.tools = tools
    s.history = history
    return s


def _apply(s, tools, key, f):
    """One feature step on the named solid."""
    op = f.get("op")
    if f.get("suppressed", False):
        require(s is not None and op != "base", "Cannot suppress base")
        return s
    if op in ("base", "add", "cut", "intersect"):
        row = f["shape"]
        plane = row.get("plane")
        if isinstance(plane, dict) and "face" in plane:
            require(s is not None, "Base required")
            row = {**row, "plane": s.plane_of(plane["face"])}
        t = NamedSolid.primitive(key, row)
        require((s is None) == (op == "base"), "Base must be first and only base")
        s = t if op == "base" else s.boolean(t, op)
        if op in ("add", "cut"):
            tools[key] = (t, op)
    elif op in ("translate", "rotate"):
        tr = (
            _move(vector(f["delta"], 3, "translation"))
            if op == "translate"
            else _turn((0, 0, 0), vector(f["axis"], 3, "axis"), number(f["angle"], "angle", -360, 360))
        )
        s = s.transform(tr)
        tools.update({k: (t.transform(tr), m) for k, (t, m) in tools.items()})
    elif op in ("fillet", "chamfer"):
        s = s.blend(key, op, f)
    elif op == "shell":
        s = s.shell(key, f)
    elif op == "push_pull":
        s = s.push_pull(key, f)
    elif op == "feature_pattern":
        from .patterns import placements

        src = f.get("source_feature")
        require((src is None) == ("shape" in f), "Supply a tool shape or earlier feature reference")
        if src is not None:
            require(src in tools, "Source must be an active earlier add/cut feature")
            tool, mode = tools[src]
        else:
            tool, mode = NamedSolid.primitive(key, f["shape"]), "cut"
        mode = f.get("combine", mode)
        copies = []
        for idx, tr in placements(f, tools_axis=lambda k: feature_axis(tools, k)):
            c = tool.transform(tr).prefixed(f"{key}[{idx}]:")
            copies.append(c)
            s = s.boolean(c, mode)
        if copies:
            joined = copies[0]
            for c in copies[1:]:
                joined = (
                    joined.boolean(c, "add")
                    if _touch(joined, c)
                    else NamedSolid(
                        cq.Compound.makeCompound(joined.shape.Solids() + c.shape.Solids()), {**joined.names, **c.names}
                    )
                )
            tools[key] = (joined, mode)
    elif op in ("pattern", "mirror"):
        if op == "pattern":
            base = s
            delta = np.array(vector(f["delta"], 3, "pitch"))
            for n in range(1, integer(f["count"], "pattern count", 2, 40)):
                s = s.boolean(base.transform(_move(delta * n)).prefixed(f"{key}[{n}]:"), "add")
        else:
            plane = f.get("plane", "YZ")
            require(plane in ("XY", "YZ", "XZ"), "Mirror plane")
            t = gp_Trsf()
            at = number(f.get("at", 0), "mirror position", -1e6, 1e6)
            foot = gp_Pnt(*(at if k not in plane else 0.0 for k in "XYZ"))
            t.SetMirror(gp_Ax2(foot, gp_Dir(*{"XY": (0, 0, 1), "YZ": (1, 0, 0), "XZ": (0, 1, 0)}[plane])))
            m = s.transform(t).prefixed(f"{key}:")
            s = s.boolean(m, "add") if f.get("combine", True) else m
        tools.clear()
    else:
        raise InputError(f"Unsupported feature {op}")
    s.complete(key)
    return s


def _touch(a, b):
    p, q = a.shape.BoundingBox(), b.shape.BoundingBox()
    return (
        p.xmin <= q.xmax
        and q.xmin <= p.xmax
        and p.ymin <= q.ymax
        and q.ymin <= p.ymax
        and p.zmin <= q.zmax
        and q.zmin <= p.zmax
    )


def feature_axis(tools, key):
    """Axis of the first cylindrical face of an earlier add/cut feature."""
    require(key in tools, "Axis reference must name an active earlier add/cut feature")
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    tool = tools[key][0]
    shape = tool.shape if isinstance(tool, NamedSolid) else tool
    for f in shape.Faces():
        if f.geomType() == "CYLINDER":
            ax = BRepAdaptor_Surface(f.wrapped).Cylinder().Axis()
            p, d = ax.Location(), ax.Direction()
            return [p.X(), p.Y(), p.Z()], [d.X(), d.Y(), d.Z()]
    raise InputError("Referenced feature has no cylindrical axis")


def _adjacent(s):
    """name -> per face fragment, the set of neighbouring names."""
    out = {}
    for n, e in s.edges():
        parts = n.split("|")
        if len(parts) == 2 and parts[1] != "seam":
            for a, b in (parts, parts[::-1]):
                for i, f in enumerate(s.names.get(a, [])):
                    if any(q.wrapped.IsSame(e.wrapped) for q in f.Edges()):
                        out.setdefault((a, i), set()).add(b)
    return out


def face_names(document):
    s = named_build(document)
    adj = _adjacent(s)
    return {
        "faces": [
            {
                "name": k,
                "fragments": [{**_signature(f), "neighbours": sorted(adj.get((k, i), ()))} for i, f in enumerate(v)],
            }
            for k, v in sorted(s.names.items())
        ],
        "edges": sorted({n for n, _ in s.edges()}),
        "volume_mm3": s.shape.Volume(),
        "document_sha256": digest(document),
        "scope": "names come from feature provenance and kernel history, not from face order",
    }


def resolve_references(before, after, references=None, tolerance_mm=1e-6):
    """Map names of an old revision to the new one; undecidable pairings stay unresolved."""
    tol = number(tolerance_mm, "tolerance", 1e-9, 10)
    a, b = named_build(before), named_build(after)
    aa, ab = _adjacent(a), _adjacent(b)
    if references is None:
        references = sorted(a.names)
    require(
        isinstance(references, list) and len(references) <= 5000 and all(isinstance(r, str) for r in references),
        "Reference list",
    )
    shared = {}
    for n, v in b.names.items():
        for f in v:
            k = next((q for q in shared if q.IsSame(f.wrapped)), None)
            if k is None:
                shared[f.wrapped] = [n]
            else:
                shared[k].append(n)
    rows = []
    for r in references:
        old, new = a.names.get(r), b.names.get(r)
        if old is None:
            rows.append({"reference": r, "status": "unknown_in_original"})
            continue
        if new is None:
            rows.append({"reference": r, "status": "removed"})
            continue
        same = lambda f, g: (
            abs(f.Area() - g.Area()) <= max(tol, 1e-9 * f.Area())
            and np.linalg.norm(_center(f) - _center(g)) <= tol
            and f.geomType() == g.geomType()
        )
        row = {"reference": r, "fragments_before": len(old), "fragments_after": len(new)}
        owners = sorted({n for f in new for k, v in shared.items() if k.IsSame(f.wrapped) for n in v} - {r})
        if owners:
            row["shared_with"] = owners
        if len(old) == len(new) == 1:
            row["status"] = "unchanged" if same(old[0], new[0]) else "modified"
        elif len(old) == 1:
            row["status"] = "split"
        elif len(new) == 1:
            row["status"] = "merged"
        else:
            pairs = {}
            amb = False
            for i, f in enumerate(old):
                exact = [j for j, g in enumerate(new) if same(f, g)]
                cand = exact or [j for j, _ in enumerate(new) if aa.get((r, i), set()) == ab.get((r, j), set())]
                if len(cand) == 1:
                    pairs[i] = cand[0]
                else:
                    amb = True
            if len(set(pairs.values())) < len(pairs):
                amb = True
            row["status"] = (
                "ambiguous"
                if amb or len(old) != len(new)
                else ("unchanged" if all(same(old[i], new[j]) for i, j in pairs.items()) else "modified")
            )
            row["pairs"] = [[i, j] for i, j in sorted(pairs.items())]
        row["after"] = [_signature(f) for f in new]
        rows.append(row)
    count = {
        k: sum(q["status"] == k for q in rows)
        for k in ("unchanged", "modified", "split", "merged", "removed", "ambiguous", "unknown_in_original")
    }
    return {
        "references": rows,
        "summary": count,
        "new_faces": sorted(set(b.names) - set(a.names)),
        "automatically_usable": [q["reference"] for q in rows if q["status"] == "unchanged"],
        "requires_review": [q["reference"] for q in rows if q["status"] != "unchanged"],
        "before_sha256": digest(before),
        "after_sha256": digest(after),
    }
