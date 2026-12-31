"""CAD and shared functions of release 0.3: exact results, negative cases and changed-data tests."""

import base64, copy, math, tempfile, unittest
import numpy as np
from workbench import operations as ops
from workbench.core import InputError, ConflictError, clean
from workbench.gap_operations import (
    _part,
    _items,
    _flanges,
    _FR,
    _ME,
    _harness,
    _PMI,
    _ASM,
    _sketch,
    _graph,
    _cloud,
    _dome,
    _grid,
)


class Registry(unittest.TestCase):
    def test_every_new_example_runs(self):
        from workbench.gap_operations import ROWS

        for i, _, products, *_r in ROWS:
            with self.subTest(i):
                self.assertIsInstance(ops.execute(products[0], i, ops.example(products[0], i)), dict)

    def test_gap_register_points_to_existing_workflows(self):
        from workbench.competitive_gaps import GAPS

        self.assertEqual(len(GAPS), 38)
        for k, p, _, status, w, rest in GAPS:
            self.assertIn(status, ("software_complete", "partial", "external"))
            self.assertTrue(rest)
            for q in w.split(";"):
                self.assertIn(q, ops.BY_ID, k)
        self.assertEqual({g[0] for g in GAPS if g[3] != "software_complete"}, {"S01", "S02"})


class Dependencies(unittest.TestCase):
    def test_minimal_rebuild_equals_full_rebuild(self):
        from workbench.dependency_graph import evaluate_graph

        g = _graph()["parts"]
        a = evaluate_graph(g)
        b = copy.deepcopy(g)
        b[1]["dimensions"]["play"]["value"] = 1
        r = evaluate_graph(
            b,
            a,
            [
                {"id": "j1", "part": "lid", "body_key": a["bodies"]["lid"]["key"]},
                {"id": "j2", "part": "plate", "body_key": a["bodies"]["plate"]["key"]},
            ],
        )
        self.assertEqual(r["rebuilt"], ["lid"])
        self.assertEqual(r["reused"], ["plate"])
        self.assertEqual(r["bodies"], evaluate_graph(b)["bodies"])
        self.assertEqual(r["invalid_cam_artifacts"], ["j1"])
        self.assertAlmostEqual(r["dimensions"]["lid.W"]["value"], 48)

    def test_units_and_cycles(self):
        from workbench.dependency_graph import evaluate_graph

        for bad, text in (
            ({"expr": "plate.t+2*deg"}, "units"),
            ({"expr": "lid.size"}, "Cyclic"),
            ({"expr": "plate.t*plate.t", "unit": "mm"}, "unit"),
            ({"expr": "nope.x"}, "missing"),
            ({"expr": "__import__('os')"}, ""),
        ):
            g = _graph()["parts"]
            g[0]["dimensions"]["w"] = bad
            with self.assertRaisesRegex(InputError, text):
                evaluate_graph(g)

    def test_mixed_units(self):
        from workbench.dependency_graph import evaluate_graph

        g = _graph()["parts"]
        g[0]["dimensions"]["w"] = {"value": 2, "unit": "inch"}
        self.assertAlmostEqual(evaluate_graph(g)["dimensions"]["lid.size"]["value"], 50.8, places=9)


class Sketching(unittest.TestCase):
    def test_curvature_join_is_exact(self):
        from workbench.sketch_solver import solve_sketch

        q = _sketch()
        r = clean(solve_sketch(**q))
        self.assertEqual(r["status"], "underconstrained")
        self.assertLess(r["max_residual"], 1e-9)
        s = next(e for e in r["entities"] if e["id"] == "s")["controls"]
        self.assertTrue(all(abs(p[0] - 10) < 1e-7 for p in s[:3]))

    def test_freedom_redundancy_and_conflict(self):
        from workbench.sketch_solver import solve_sketch

        q = _sketch()
        r = solve_sketch(q["entities"], q["constraints"] + [{"id": "dup", "kind": "vertical", "entity": "b"}])
        self.assertEqual(r["redundant_constraints"], ["dup"])
        self.assertEqual(r["degrees_of_freedom"], solve_sketch(**q)["degrees_of_freedom"])
        r = clean(
            solve_sketch(q["entities"], q["constraints"] + [{"id": "bad", "kind": "length", "entity": "b", "value": 9}])
        )
        self.assertFalse(r["committed"])
        self.assertEqual(set(r["conflicts"][0]), {"K6", "bad"})
        self.assertEqual(r["entities"][0]["end"], [9, 1])

    def test_drag_keeps_constraints(self):
        from workbench.sketch_solver import solve_sketch

        r = clean(
            solve_sketch(
                [{"id": "l", "kind": "line", "start": [0, 0], "end": [5, 0]}],
                [
                    {"kind": "fix", "a": {"entity": "l", "point": "start"}, "value": [0, 0]},
                    {"kind": "length", "entity": "l", "value": 5},
                ],
                drag={"point": {"entity": "l", "point": "end"}, "to": [0, 9]},
            )
        )
        e = r["entities"][0]["end"]
        self.assertAlmostEqual(math.hypot(*e), 5, places=7)
        self.assertGreater(e[1], 4.9)

    def test_symmetry_and_ellipse(self):
        from workbench.sketch_solver import solve_sketch

        r = clean(
            solve_sketch(
                [
                    {"id": "m", "kind": "line", "start": [0, 0], "end": [0, 5]},
                    {"id": "p", "kind": "point", "at": [3, 1]},
                    {"id": "q", "kind": "point", "at": [-2, 2]},
                    {"id": "e", "kind": "ellipse", "center": [0, 0], "major": 4, "minor": 2},
                ],
                [
                    {"kind": "fix", "a": {"entity": "m", "point": "start"}, "value": [0, 0]},
                    {"kind": "fix", "a": {"entity": "m", "point": "end"}, "value": [0, 5]},
                    {"kind": "symmetric", "a": {"entity": "p"}, "b": {"entity": "q"}, "axis": "m"},
                    {"kind": "point_on_ellipse", "a": {"entity": "p"}, "b": "e"},
                ],
            )
        )
        p, q, e = (next(x for x in r["entities"] if x["id"] == k) for k in "pqe")
        self.assertAlmostEqual(p["at"][0], -q["at"][0], places=8)
        self.assertAlmostEqual(p["at"][1], q["at"][1], places=8)


class Teamwork(unittest.TestCase):
    def setUp(self):
        from workbench.collaboration import Collaboration

        self.d = tempfile.mkdtemp()
        self.c = c = Collaboration(self.d + "/c.db")
        c.bootstrap("root", "longpassword1")
        self.t = {"root": c.login("root", "longpassword1")["token"]}
        for u, r in (
            ("ann", "designer"),
            ("bob", "designer"),
            ("rev1", "reviewer"),
            ("rev2", "reviewer"),
            ("eve", None),
        ):
            c.add_user(self.t["root"], u, u + "-password-1")
            self.t[u] = c.login(u, u + "-password-1")["token"]
            if r:
                c.set_role(self.t["root"], "acme", "p1", u, r)
        self.p = ("acme", "p1", "plate")

    def test_access(self):
        from workbench.collaboration import AccessDenied

        c, t = self.c, self.t
        v = c.save(t["ann"], *self.p, _part())["id"]
        for f in (
            lambda: c.load(t["eve"], *self.p),
            lambda: c.save(t["rev1"], *self.p, _part(), expected=v),
            lambda: c.set_role(t["ann"], "acme", "p1", "eve", "admin"),
            lambda: c.add_user(t["ann"], "x", "1234567890"),
        ):
            with self.assertRaises(AccessDenied):
                f()
        with self.assertRaises(InputError):
            c.load("guess", *self.p)
        with self.assertRaises(ConflictError):
            c.save(t["bob"], *self.p, _part(25))
        with self.assertRaises(InputError):
            c.login("ann", "wrong-password")
        c.lock_user(t["root"], "ann")
        with self.assertRaises(InputError):
            c.load(t["ann"], *self.p)
        self.assertTrue(c.audit()["valid"])

    def test_merge_and_conflict(self):
        c, t = self.c, self.t
        v = c.save(t["ann"], *self.p, _part())["id"]
        c.branch(t["bob"], *self.p, "bob")
        c.save(t["bob"], *self.p, _part(25), "bob", v)
        c.save(t["ann"], *self.p, _part(20, 70), expected=v)
        m = c.merge(t["ann"], *self.p, "bob")
        self.assertEqual(m["status"], "merged")
        d = c.load(t["ann"], *self.p)["data"]["features"]
        self.assertEqual((d[0]["shape"]["width"], d[1]["shape"]["at"][0]), (70, 25))
        from workbench.collaboration import merge_documents

        r = merge_documents(_part(), _part(22), _part(25))
        self.assertFalse(r["clean"])
        self.assertIsNone(r["merged"])
        self.assertIn("/features/H/shape/at", r["conflicts"][0]["path"])

    def test_release_needs_two_other_people(self):
        c, t = self.c, self.t
        v = c.save(t["ann"], *self.p, _part())["id"]
        c.set_role(t["root"], "acme", "p1", "ann", "admin")
        with self.assertRaises(InputError):
            c.approve(t["ann"], "acme", "p1", v, "approve", "a" * 64)
        c.approve(t["rev1"], "acme", "p1", v, "approve", "a" * 64)
        with self.assertRaises(InputError):
            c.release(t["rev1"], *self.p, v)
        c.approve(t["rev2"], "acme", "p1", v, "approve", "a" * 64)
        self.assertEqual(c.release(t["rev1"], *self.p, v)["release"], 1)
        with self.assertRaises(InputError):
            c.release(t["rev1"], *self.p, v)

    def test_backup_package_and_tamper(self):
        from workbench.collaboration import Collaboration, read_plm_package
        import sqlite3

        c, t = self.c, self.t
        v = c.save(t["ann"], *self.p, _part())["id"]
        k = c.plm_package(t["ann"], *self.p, v)
        self.assertEqual(len(read_plm_package(k["base64"], k["sha256"])["items"]), 1)
        with self.assertRaises(InputError):
            read_plm_package(k["base64"], "0" * 64)
        b = c.backup(t["root"], self.d + "/b.db")
        self.assertEqual(
            Collaboration.restore(self.d + "/b.db", b["sha256"], self.d + "/r.db").load(t["ann"], *self.p)["id"], v
        )
        with sqlite3.connect(self.d + "/c.db") as d:
            d.execute("UPDATE access SET event=? WHERE seq=2", (b"{}",))
        with self.assertRaises(InputError):
            c.audit()

    def test_api(self):
        import os
        from fastapi.testclient import TestClient
        from workbench.api import application

        old = os.environ.get("CADCAM_DATA_DIR")
        os.environ["CADCAM_DATA_DIR"] = tempfile.mkdtemp()
        try:
            a = TestClient(application("cam"))
            self.assertEqual(a.post("/api/team/load", json={}).status_code, 422)
            a.post("/api/team/bootstrap", json={"user": "root", "password": "longpassword1"})
            tok = {u: None for u in ("root", "op", "ins", "qa")}

            def login(u, p):
                return {
                    "Authorization": "Bearer "
                    + a.post("/api/team/login", json={"user": u, "password": p}).json()["token"]
                }

            tok["root"] = login("root", "longpassword1")
            for u, r in (("op", "operator"), ("ins", "inspector"), ("qa", "quality")):
                self.assertEqual(
                    a.post(
                        "/api/team/add_user", json={"name": u, "password": u + "-password-1"}, headers=tok["root"]
                    ).status_code,
                    200,
                )
                a.post(
                    "/api/team/set_role",
                    json={"tenant": "t", "project": "p", "name": u, "role": r},
                    headers=tok["root"],
                )
                tok[u] = login(u, u + "-password-1")
            self.assertEqual(
                a.post(
                    "/api/team/add_user", json={"name": "zz", "password": "1234567890"}, headers=tok["op"]
                ).status_code,
                403,
            )
            self.assertEqual(a.post("/api/team/_db", json={}, headers=tok["root"]).status_code, 422)
            from workbench.gap_operations import _WF

            P = {"tenant": "t", "project": "p"}
            self.assertEqual(
                a.post("/api/shopfloor/publish", json={**P, "template": _WF}, headers=tok["op"]).status_code, 422
            )
            self.assertEqual(
                a.post("/api/shopfloor/publish", json={**P, "template": _WF}, headers=tok["qa"]).status_code, 200
            )
            O = {**P, "order": "o1"}
            self.assertEqual(
                a.post(
                    "/api/shopfloor/start",
                    json={**O, "template": "mill", "serial": "1", "inputs": {"material": "x"}},
                    headers=tok["op"],
                ).status_code,
                200,
            )
            self.assertEqual(
                a.post(
                    "/api/shopfloor/begin",
                    json={**O, "step": "cut", "program_sha256": "a" * 64, "roles": ["operator"]},
                    headers=tok["ins"],
                ).status_code,
                422,
            )
            self.assertEqual(
                a.post(
                    "/api/shopfloor/begin", json={**O, "step": "cut", "program_sha256": "a" * 64}, headers=tok["op"]
                ).status_code,
                200,
            )
            self.assertTrue(a.post("/api/shopfloor/history", json=O, headers=tok["op"]).json()["valid"])
        finally:
            if old is None:
                os.environ.pop("CADCAM_DATA_DIR")
            else:
                os.environ["CADCAM_DATA_DIR"] = old


class Names(unittest.TestCase):
    def test_patterns_and_references(self):
        from workbench.cad import build

        d = _part()
        d["features"].append(
            {
                "id": "N",
                "op": "feature_pattern",
                "source_feature": "H",
                "layout": "rectangular",
                "pitch": [10, 0, 0],
                "count": 3,
                "pitch2": [0, 8, 0],
                "count2": 2,
            }
        )
        s, _ = build(d["features"], None)
        self.assertAlmostEqual(s.Volume(), 60 * 40 * 20 - 6 * math.pi * 16 * 20, places=5)
        r = ops.execute("cad", "cad.resolve_references", {"before": _part(), "after": _part(25)})
        st = {q["reference"]: q["status"] for q in r["references"]}
        self.assertEqual(st["H/cylinder"], "modified")
        self.assertEqual(st["B/x+"], "unchanged")


class Layout(unittest.TestCase):
    def test_pipe_avoids_boxes(self):
        from workbench.routing_networks import pipe_network, _clear, _bend_points

        p = ops.example("cad", "cad.pipe_network")
        r = pipe_network(**p)
        self.assertEqual(r["status"], "routed")
        bx = [(np.array(a), np.array(b)) for a, b in p["obstacles"]]
        for q in r["runs"]:
            self.assertGreaterEqual(_clear(_bend_points([np.array(x) for x in q["points"]], 75), bx, 25 + 20), -1e-9)
        self.assertGreater(r["pressure_loss_Pa"]["T1"], r["pressure_loss_Pa"]["T2"])
        P = 2 * 50 / (2 * (138 + 2 * 0.4)) / 0.875
        self.assertAlmostEqual(r["pressure_check"]["required_straight_mm"], P, places=9)
        q = pipe_network(
            **{
                **p,
                "obstacles": p["obstacles"] + [[[700, -300, -300], [850, 300, 300]]],
                "bounds": [[-100, -260, -260], [1100, 560, 260]],
            }
        )
        self.assertIn(q["status"], ("routed", "no_route"))

    def test_closed_box_has_no_route(self):
        from workbench.routing_networks import pipe_network

        wall = [[[200, -500, -500], [210, 500, 500]]]
        r = pipe_network(
            [0, 0, 0], [{"id": "T", "at": [400, 0, 0]}], 20, 2, 30, wall, 5, [[-100, -400, -400], [500, 400, 400]], 50
        )
        self.assertEqual(r["status"], "no_route")

    def test_harness_faults(self):
        from workbench.routing_networks import harness

        h = _harness()
        self.assertTrue(harness(**h)["ok"])
        r = harness(**h)
        w = r["wires"][0]
        self.assertAlmostEqual(w["drop_V"], 8 * 13.3 / 1e6 * 700 * (1 + 0.00393 * 85), places=12)
        b = copy.deepcopy(h)
        b["wires"][1]["from"] = ["X1", 1]
        self.assertTrue(any("short" in i["issue"] for i in harness(**b)["issues"]))
        b = copy.deepcopy(h)
        b["wires"][0]["current_A"] = 19
        self.assertTrue(any("current" in i["issue"] for i in harness(**b)["issues"]))
        b = copy.deepcopy(h)
        b["wires"].pop()
        self.assertTrue(any("open" in i["issue"] for i in harness(**b)["issues"]))
        f = r["flat_layout"]
        self.assertAlmostEqual(math.dist(f["J"], f["B"]), 400, places=9)


class Rules(unittest.TestCase):
    def test_witness_and_rule_text(self):
        from workbench.design_rules import run_rules

        d = {
            "features": [
                {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 20}},
                {
                    "id": "K",
                    "op": "cut",
                    "shape": {"type": "box", "width": 56, "depth": 36, "height": 20, "at": [2, 2, 3]},
                },
            ]
        }
        R = lambda t: {"owner": "a", "version": "1", "rules": [{"id": "r", "require": t}]}
        r = run_rules(d, R("min_wall_mm>=2.5"))
        self.assertFalse(r["accepted"])
        self.assertAlmostEqual(r["rules"][0]["measured"]["min_wall_mm"], 2, places=6)
        self.assertTrue(run_rules(d, R("min_wall_mm>=2 and undercut_count==0"))["accepted"])
        for bad in ("nothing>1", "__import__('os').system('x')", "min_wall_mm.__class__"):
            with self.assertRaises(InputError):
                run_rules(d, R(bad))

    def test_gdt(self):
        from workbench.design_rules import check_gdt

        q = {k: copy.deepcopy(_PMI[k]) for k in ("document", "datums", "tolerances")}
        self.assertTrue(check_gdt(**q)["valid"])
        for change in ({"datums": []}, {"datums": ["Z"]}, {"value_mm": -1}, {"face": "gone"}):
            b = copy.deepcopy(q)
            b["tolerances"][0].update(change)
            self.assertFalse(check_gdt(**b)["valid"], change)


class Structure(unittest.TestCase):
    def test_variants(self):
        from workbench.product_structure import explode, reconcile, erp_export

        b = explode(_items(), "unit", {"drive": "electric"}, quantity=10)
        self.assertEqual(b["totals"], {"unit": 10, "motor": 20, "bolt": 110})
        self.assertAlmostEqual(b["unit_mass_kg"], 80.11)
        self.assertEqual(b["purchase_list"][0]["order_quantity"], 150)
        self.assertTrue(reconcile(b, b)["match"])
        self.assertFalse(reconcile(b, explode(_items(), "unit", {"drive": "petrol"}, quantity=10))["match"])
        loop = _items()
        loop[2]["children"].append({"id": "unit", "quantity": 1})
        with self.assertRaisesRegex(InputError, "loop"):
            explode(loop, "unit", {"drive": "electric"})
        bad = _items()
        bad[4]["state"] = "draft"
        x = explode(bad, "unit", {"drive": "electric"})
        self.assertFalse(x["complete"])
        with self.assertRaises(InputError):
            erp_export(x, bad, "P", "A")
        f = _items()
        f[4]["description"] = "=1+1"
        self.assertIn("'=1+1", erp_export(explode(f, "unit", {"drive": "electric"}), f, "P", "A")["material_csv"])


class Scan(unittest.TestCase):
    def test_alignment_and_symmetry(self):
        from workbench.scan_global import register_global
        from workbench.machine_twin import _rot

        r = register_global(_cloud(700, 1), _cloud(1800, 2, True), 0.02, trials=2500)
        self.assertEqual(r["status"], "aligned")
        R = _rot(np.array([0.36, 0.48, 0.8]), 1.1)
        self.assertLess(np.abs(r["rotation"] - R).max(), 0.004)
        c = np.array([30, 20, 12.0])
        self.assertLess(np.linalg.norm(r["rotation"] @ c + r["translation"] - (R @ c + [15, -7, 30])), 0.08)
        g = np.random.default_rng(0)

        def tube(n):
            a = g.random(n) * 2 * np.pi
            return np.stack([10 * np.cos(a), 10 * np.sin(a), 40 * g.random(n)], 1).tolist()

        self.assertNotEqual(register_global(tube(600), tube(1500), 0.02, trials=1500)["status"], "aligned")

    def test_charts(self):
        from workbench.scan_global import segment_and_flatten

        d = _dome()
        r = segment_and_flatten(**d)
        self.assertEqual(r["covered_faces"], len(d["faces"]))
        self.assertLess(r["max_stretch"], 1.5)
        self.assertEqual(r["open_edges"], 0)
        for c in r["charts"]:
            t = c["uv"][c["triangles"]]
            x, y = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            self.assertTrue(np.all(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0] > 0))


class Surfaces(unittest.TestCase):
    def test_joins(self):
        from workbench.surface_fairing import fair_patches, inspect_joins

        r = fair_patches(**_grid())
        self.assertTrue(r["curvature_continuous"])
        self.assertLess(r["max_deviation_mm"], 0.01)
        P = r["patches"].copy()
        P[1, 0, 1] += [0, 0, 0.2]
        q = inspect_joins(P)
        self.assertFalse(q["curvature_continuous"])
        self.assertGreater(q["join_angle_deg"], 0.1)
        self.assertGreater(fair_patches(**_grid(), continuity=1)["join_curvature_jump_per_mm"], 1e-6)

    def test_plane_reproduced(self):
        from workbench.surface_fairing import fair_patches

        self.assertLess(
            fair_patches(
                [[[float(i), float(j), 0.5 * i - 0.2 * j] for j in range(9)] for i in range(9)], 2, 2, fairness=1
            )["max_deviation_mm"],
            1e-7,
        )


class Sheet(unittest.TestCase):
    def test_flat_size_and_folding(self):
        from workbench.sheet_network import sheet_network, bend_sequence

        f = [
            {
                "id": "a",
                "parent": "base",
                "edge": "x+",
                "length_mm": 30,
                "radius_mm": 2,
                "angle_deg": 90,
                "k_factor": 0.44,
            }
        ]
        r = sheet_network([80, 60], 1.5, f)
        ba = math.pi / 2 * (2 + 0.44 * 1.5)
        self.assertAlmostEqual(r["flat_size_mm"][0], 110 + ba, places=9)
        self.assertAlmostEqual(r["flat_area_mm2"], 60 * (110 + ba), places=6)
        self.assertAlmostEqual(r["folded_bodies"]["a"].max(0)[0], 83.5, places=9)
        g = _flanges()
        g[2]["length_mm"] = 60
        g.append({"id": "e", "parent": "b", "edge": "y+", "length_mm": 60, "radius_mm": 2, "angle_deg": 90})
        self.assertEqual(sheet_network([80, 60], 1.5, g)["folded_collisions"], [["c", "e"]])
        self.assertFalse(bend_sequence([80, 60], 1.5, g)["found"])
        self.assertTrue(bend_sequence([80, 60], 1.5, _flanges())["found"])
        h = [
            {"id": k, "parent": "base", "edge": e, "length_mm": 30, "radius_mm": 2, "angle_deg": 90}
            for k, e in (("a", "x+"),)
        ] + [
            {"id": "b", "parent": "a", "edge": "x+", "length_mm": 50, "radius_mm": 2, "angle_deg": 90},
            {
                "id": "c",
                "parent": "base",
                "edge": "y+",
                "length_mm": 50,
                "radius_mm": 2,
                "angle_deg": 90,
                "offset_mm": 0,
                "width_mm": 40,
            },
            {"id": "d", "parent": "c", "edge": "x-", "length_mm": 40, "radius_mm": 2, "angle_deg": 90},
        ]
        self.assertEqual(sheet_network([80, 60], 1.5, h)["flat_overlaps"][0]["between"], ["b", "d"])


class Frames(unittest.TestCase):
    def test_mitre_and_stock(self):
        from workbench.frame_detailing import detail_frame, cut_stock, weld_size, section_search

        r = detail_frame(
            _FR,
            _ME,
            [
                {"node": 2, "kind": "mitre", "members": ["c1", "b1"]},
                {"node": 3, "kind": "mitre", "members": ["b1", "c2"]},
            ],
        )
        self.assertEqual(r["clashes"], [])
        b = r["members"][1]
        self.assertAlmostEqual(b["start"]["angle_deg"], 45, places=6)
        self.assertAlmostEqual(b["cut_length_mm"], 4190, places=4)
        self.assertTrue(detail_frame(_FR, _ME)["clashes"])
        q = cut_stock(
            [
                {"id": "a", "section": "X", "cut_length_mm": 3000, "quantity": 3},
                {"id": "b", "section": "X", "cut_length_mm": 2000, "quantity": 4},
            ],
            6010,
        )["groups"]["X|None"]
        self.assertEqual(q["bar_count"], 3)
        self.assertTrue(q["optimal"])
        with self.assertRaises(InputError):
            cut_stock([{"id": "a", "section": "X", "cut_length_mm": 7000}], 6000)
        w = weld_size(100, [80000, 0, 0], 360, 10)
        a = 80000 * math.sqrt(3) / (2 * (100 - 2 * w["throat_mm"]) * 360 / (0.9 * 1.25))
        self.assertLessEqual(a, w["throat_mm"])
        self.assertGreater(section_search(limit=1)["library_size"], 1500)

    def test_national_checks(self):
        from workbench.engineering_bridge import check_frame

        p = ops.example("cad", "cad.frame_code_check")
        weak = copy.deepcopy(p)
        weak["members"][1]["section"] = "IPE120"
        r = check_frame(**weak)
        self.assertFalse(r["passes"])
        self.assertTrue(check_frame(**weak, resize=True)["passes"])
        with self.assertRaisesRegex(InputError, "allowable stresses"):
            check_frame(**{**p, "country": "JP"})
        j = [
            {"id": "L", "factors": {"G": 1}, "limit_state": "allowable", "duration": "long"},
            {"id": "S", "factors": {"G": 1, "W": 1}, "limit_state": "allowable", "duration": "short"},
        ]
        b = check_frame(**{**p, "country": "JP", "combinations": j})
        self.assertTrue(b["passes"])
        self.assertEqual({m["combination"] for m in b["members"]} <= {"L", "S"}, True)
        r = check_frame(**{**p, "country": "RU", "material": {"young_MPa": 206000, "yield_MPa": 245}})
        self.assertEqual((r["equation_set"], r["basis"]["tier"], r["not_checked"]), ("SP16", "written", []))


class NamedEdges(unittest.TestCase):
    def test_all_builders_agree(self):
        """0.3.0 ignored named edges in the plain builder and rounded the vertical edges instead."""
        from workbench.cad import build
        from workbench.identity import named_build

        box = {"id": "B", "op": "base", "shape": {"type": "box", "width": 60, "depth": 40, "height": 20}}
        for f, v in (
            (
                {"id": "R", "op": "fillet", "radius": 5, "edges": [["B/x+", "B/z+"]]},
                48000 - (1 - math.pi / 4) * 25 * 40,
            ),
            ({"id": "R", "op": "chamfer", "distance": 4, "edges": [["B/x+", "B/z+"]]}, 48000 - 8 * 40),
            ({"id": "S", "op": "shell", "thickness": 2, "open_faces": ["B/x+"]}, 48000 - 58 * 36 * 16),
        ):
            a = build([box, f])[0] if isinstance(build([box, f]), tuple) else build([box, f])
            n = named_build({"features": [box, f]}).shape
            V = a.Volume() if hasattr(a, "Volume") else a["shape"].Volume()
            self.assertAlmostEqual(V, v, delta=1e-3 * v)
            self.assertAlmostEqual(n.Volume(), V, places=5)
        with self.assertRaises(InputError):
            build([box, {"op": "fillet", "radius": 5, "edges": [["B/x+", "B/none"]]}])


class Exchange(unittest.TestCase):
    def test_step(self):
        from workbench.neutral_exchange import export_assembly, import_assembly, export_pmi, import_pmi, format_matrix

        a = export_assembly(**_ASM)
        self.assertTrue(a["round_trip_ok"])
        i = import_assembly(a["step_base64"])["instances"]
        self.assertEqual({tuple(q["path"]) for q in i}, {("base",), ("group1", "pin1")})
        c = next(q for q in i if q["part"] == "pin")["center"]
        self.assertAlmostEqual(c[0], 100, places=5)
        self.assertAlmostEqual(c[1], 5, places=5)
        p = export_pmi(**_PMI)
        self.assertTrue(p["round_trip_ok"])
        self.assertIn(b"AP242_MANAGED", base64.b64decode(p["step_base64"])[:3000])
        r = import_pmi(p["step_base64"], _PMI["document"])
        t = next(q for q in r["tolerances"] if q["kind"] == "position")
        self.assertEqual((t["face"], t["datums"], t["modifier"]), ("H/cylinder", ["A", "B"], "M"))
        self.assertTrue(any(q["face"] == "not found" for q in import_pmi(p["step_base64"], _part(30))["tolerances"]))
        self.assertFalse(format_matrix("CATIA")["supported"])


class Dynamics(unittest.TestCase):
    def test_pendulum_and_gears(self):
        from workbench.multibody import simulate_multibody

        I = [[100, 0, 0], [0, 100, 0], [0, 0, 100]]
        a = 0.05
        r = simulate_multibody(
            [{"id": "p", "mass_kg": 1, "inertia_kg_mm2": I, "center": [100 * math.sin(a), 0, -100 * math.cos(a)]}],
            [{"id": "j", "kind": "revolute", "a": None, "b": "p", "point": [0, 0, 0], "axis": [0, 1, 0]}],
            1.0,
            0.002,
        )
        x = np.array([math.atan2(q["position"][0][0], -q["position"][0][2]) for q in r["records"]])
        c = np.where(np.diff(np.sign(x)))[0]
        T = 2 * np.mean(np.diff([i + x[i] / (x[i] - x[i + 1]) for i in c])) * 0.002
        self.assertAlmostEqual(T / (2 * math.pi * math.sqrt(10100 / 980665) * (1 + a * a / 16)), 1, places=3)
        self.assertLess(abs(r["energy_balance_error_J"]), 1e-6)
        g = ops.execute("cad", "cad.multibody_dynamics", {**ops.example("cad", "cad.multibody_dynamics"), "stops": []})
        j = g["records"][-1]["joint"]
        self.assertAlmostEqual(j["a"], math.degrees(0.5 * 50 * 0.05**2), places=6)
        self.assertAlmostEqual(j["a"], -2 * j["b"], places=6)
        with self.assertRaises(InputError):
            simulate_multibody(
                [{"id": "p", "mass_kg": 1, "inertia_kg_mm2": [[1, 0, 0], [0, 1, 0], [0, 0, 9]], "center": [0, 0, 0]}],
                [],
                0.1,
                0.01,
            )

    def test_stop_and_bounce(self):
        from workbench.multibody import simulate_multibody

        r = simulate_multibody(
            [
                {
                    "id": "b",
                    "mass_kg": 1,
                    "inertia_kg_mm2": [[100, 0, 0], [0, 100, 0], [0, 0, 100]],
                    "center": [0, 0, 100],
                }
            ],
            [],
            0.3,
            0.001,
            contacts=[
                {"body": "b", "radius_mm": 10, "plane_normal": [0, 0, 1], "plane_offset_mm": 0, "restitution": 0.5}
            ],
        )
        z = [q["position"][0][2] for q in r["records"]]
        self.assertGreater(min(z), 9.8)
        self.assertAlmostEqual(max(z[150:]), 10 + 90 * 0.25, delta=0.7)


class Contact(unittest.TestCase):
    def test_friction_laws(self):
        from workbench.multibody import simulate_multibody
        from workbench.gap_operations import _cube

        run = lambda b, p, t, **k: simulate_multibody(b, [], t, 0.001, contact_pairs=p, **k)["records"][-1]["position"]
        g = 9806.65
        ground = [{"a": "a", "b": None, "friction": 0.3}]
        self.assertAlmostEqual(
            run([_cube("a", [0, 0, 10], [500, 0, 0])], ground, 0.2)[0][0], 500**2 / (2 * 0.3 * g), places=3
        )
        for deg in (15, 20):
            a = math.radians(deg)
            w = [g * math.sin(a), 0, -g * math.cos(a)]
            self.assertAlmostEqual(
                run([_cube("a", [0, 0, 10])], ground, 0.1, gravity=w)[0][0],
                max(0, 0.5 * (w[0] + 0.3 * w[2]) * 0.01),
                places=4,
            )
        s = run(
            [_cube("a", [0, 0, 10]), _cube("b", [3, 0, 30])],
            [{"a": "a", "b": None, "friction": 0.5}, {"a": "b", "b": "a", "friction": 0.5}],
            0.1,
        )
        self.assertTrue(np.allclose(s, [[0, 0, 10], [3, 0, 30]], atol=1e-3))
        q = run(
            [_cube("a", [0, 0, 0], [1000, 0, 0]), _cube("b", [40, 0, 0])],
            [{"a": "a", "b": "b", "restitution": 1}],
            0.06,
            gravity=[0, 0, 0],
        )
        self.assertAlmostEqual(q[1][0], 80, delta=1.1)
        self.assertAlmostEqual(q[0][0], 20, delta=1.1)


class Fill(unittest.TestCase):
    def test_smooth_fill_and_seams(self):
        from workbench.surface_fill import fill_region
        from workbench.gap_operations import _rounded

        r = fill_region(_rounded(), ["R/fillet(B/x+|B/z+)"], "G1")
        self.assertTrue(r["accepted"])
        self.assertEqual(r["smooth_edges"], 2)
        self.assertLess(r["max_angle_deg"], 1)
        self.assertAlmostEqual(r["volume_mm3"] / (24000 - 30 * (1 - math.pi / 4) * 36), 1, delta=0.003)
        from workbench.scan_global import segment_and_flatten, fit_charts

        d = _dome()
        g = segment_and_flatten(**d)
        a = fit_charts(d["vertices"], g, controls=6, sharp_edge_deg=60, join=False)
        b = fit_charts(d["vertices"], g, controls=6, sharp_edge_deg=60)
        self.assertTrue(b["tangent_seams"])
        self.assertLess(b["max_seam_gap_mm"], 0.1 * a["max_seam_gap_mm"] + 1e-4)
        self.assertGreater(a["max_seam_normal_angle_deg"], b["max_seam_normal_angle_deg"])


class Physics(unittest.TestCase):
    def test_orders_and_energy(self):
        from workbench.coupled_physics import convergence_study

        self.assertGreater(convergence_study(divisions=(4, 8))["observed_order"][0], 1.6)
        r = ops.execute("cad", "science.large_motion", ops.example("cad", "science.large_motion"))
        self.assertLess(abs(r["energy_change_J"] / r["energy_start_J"]), 1e-7)
        self.assertLess(max(map(abs, r["angular_momentum_change"])), 1e-9)

    def test_contact_heat_flow(self):
        from workbench.coupled_physics import box_mesh, thermomechanical_transient

        g = clean(box_mesh([0.1, 0.02, 0.02], [5, 1, 1]))
        X = g["nodes"]
        n = len(X)
        N = X + [[p[0] + 0.1, p[1], p[2]] for p in X]
        E = g["elements"] + [[i + n for i in e] for e in g["elements"]]
        L = [i for i, p in enumerate(X) if p[0] < 1e-9]
        R = [i for i, p in enumerate(X) if p[0] > 0.1 - 1e-9]
        r = thermomechanical_transient(
            N,
            E,
            {
                "conductivity": 50.0,
                "young_Pa": 2e11,
                "poisson": 0.0,
                "expansion": 1e-5,
                "density": 7800.0,
                "heat_capacity": 500.0,
            },
            1e5,
            20,
            300.0,
            [[i, 400.0] for i in L] + [[n + i, 300.0] for i in R],
            contact_pairs=[
                {
                    "a": a,
                    "b": n + b,
                    "area_m2": 1e-4,
                    "normal": [1, 0, 0],
                    "h0_W_m2K": 100.0,
                    "h_per_Pa": 1e-4,
                    "stiffness_N_m3": 1e15,
                }
                for a, b in zip(R, L)
            ],
            fixed_displacement=[[i, 0, 0.0] for i in L]
            + [[n + i, 0, 0.0] for i in R]
            + [[i, 1, 0.0] for i, p in enumerate(N) if p[1] < 1e-9]
            + [[i, 2, 0.0] for i, p in enumerate(N) if p[2] < 1e-9],
        )
        p = np.mean(r["contact_pressure_Pa"])
        self.assertAlmostEqual(p / 1e8, 1, delta=0.002)
        T = r["temperature_K"]
        self.assertAlmostEqual(
            50 * (400 - T[R].mean()) / 0.1 / (100 / (0.2 / 50 + 1 / (100 + 1e-4 * p))), 1, delta=0.001
        )
        self.assertLess(r["energy_balance_relative"], 1e-8)

    def test_multigrid_restart_and_refusals(self):
        from workbench.coupled_physics import box_mesh, Mesh
        from workbench.scalable_solvers import solve_pcg
        import scipy.sparse as sp

        it = []
        for k in (8, 14):
            g = box_mesh([1, 1, 1], [k] * 3)
            M = Mesh(g["nodes"], g["elements"])
            K = M.elastic(1.0, 0.3)
            f = np.where(np.repeat(M.x[:, 2] > 1e-9, 3))[0]
            A = K[f][:, f]
            b = np.tile([0, 0, 1.0], len(f) // 3)
            r = solve_pcg(A, b, 1e-8, nullspace=M.rigid()[f], block=3)
            it.append(r["iterations"])
            j = solve_pcg(A, b, 1e-8, preconditioner="jacobi")
            self.assertLess(np.abs(r["x"] - j["x"]).max(), 1e-5 * np.abs(j["x"]).max())
        self.assertLess(it[1], it[0] + 8)
        self.assertLess(it[1], j["iterations"] / 3)
        c = tempfile.mkdtemp() + "/s.npz"
        s = solve_pcg(A, b, 1e-8, preconditioner="jacobi", checkpoint=c, checkpoint_every=10, stop_after=30)
        self.assertEqual(s["status"], "stopped")
        q = solve_pcg(A, b, 1e-8, preconditioner="jacobi", checkpoint=c)
        self.assertTrue(q["resumed"])
        self.assertEqual(q["status"], "converged")
        self.assertEqual(q["iterations"], j["iterations"])
        with self.assertRaises(InputError):
            solve_pcg(A, b * 2, preconditioner="jacobi", checkpoint=c)
        with self.assertRaises(InputError):
            solve_pcg(sp.csr_matrix([[1.0, 2], [0, 1]]), np.ones(2))

    def test_flow_cases(self):
        from workbench.engineering_bridge import run_flow_case

        r = run_flow_case("power_law_pipe")["result"]
        self.assertAlmostEqual(r["flow"] / r["exact_flow"], 1, delta=0.001)
        self.assertLess(run_flow_case("flow_on_frame")["result"]["structural_equilibrium"], 1e-9)
        with self.assertRaises(InputError):
            run_flow_case("unknown")


class Assurance(unittest.TestCase):
    def test_countries_and_fits(self):
        from workbench.assurance import applicability, iso286, verification_plan

        a = applicability()
        self.assertEqual(
            [a["matrix"][c]["steel_members"]["status"] for c in ("JP", "MX")],
            ["equations_available", "equations_unconfirmed"],
        )
        self.assertEqual(a["matrix"]["IL"]["concrete_members"]["status"], "blocked")
        self.assertTrue(all(r["machine_safety"]["status"] == "blocked" for r in a["matrix"].values()))
        self.assertEqual(
            (iso286(25, "H7")["upper_um"], iso286(25, "g6")["lower_um"], iso286(60, "h6")["lower_um"]), (21, -20, -19)
        )
        with self.assertRaises(InputError):
            iso286(25, "p6")
        e = [
            {
                "claim": "c",
                "kind": k,
                "sha256": "a" * 64,
                **({"by": "lab", "signature": "AAAA"} if k in ("independent_software", "physical_test") else {}),
            }
            for k in ("analytical", "regression", "independent_software", "physical_test")
        ]
        self.assertFalse(verification_plan("medium", [{"id": "c", "metric": "m", "acceptance": "a"}], e)["closed"])

    def test_models(self):
        from workbench.assurance import governed_model, ModelRegistry

        q = ops.example("cad", "ai.governed_model")
        r = governed_model(**q)
        self.assertTrue(r["usable"])
        self.assertIsNone(r["predictions"][1]["prediction"])
        i = r["predictions"][0]
        self.assertTrue(i["interval"][0] < 0.49 < i["interval"][1])
        leak = copy.deepcopy(q)
        leak["features"] = [[a, y] for (a, _), y in zip(q["features"], q["target"])]
        self.assertFalse(governed_model(**leak)["usable"])
        noise = copy.deepcopy(q)
        noise["target"] = np.random.default_rng(1).normal(size=80).tolist()
        self.assertFalse(governed_model(**noise)["usable"])
        with self.assertRaises(InputError):
            governed_model(**{**q, "source": {**q["source"], "consent": False}})
        m = ModelRegistry(tempfile.mkdtemp() + "/m.jsonl")
        c = clean(r["model_card"])
        m.register("feed", c, "ann")
        with self.assertRaises(InputError):
            m.approve("feed", 1, "ann", "plan")
        self.assertIsNone(m.active("feed", "plan"))
        m.approve("feed", 1, "bob", "plan")
        self.assertEqual(m.active("feed", "plan"), 1)
        m.retire("feed", 1, "drift")
        self.assertIsNone(m.active("feed", "plan"))
        m.path.write_text(m.path.read_text().replace("ann", "eve"))
        with self.assertRaises(InputError):
            m.active("feed", "plan")


if __name__ == "__main__":
    unittest.main()
