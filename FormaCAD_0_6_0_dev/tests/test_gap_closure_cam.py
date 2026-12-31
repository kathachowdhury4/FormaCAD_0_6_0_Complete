"""CAM functions of release 0.3: exact results, negative cases and seeded faults."""

import copy, math, tempfile, unittest
import numpy as np
from workbench import operations as ops
from workbench.core import InputError, clean
from workbench.gap_operations import (
    _part,
    _twin,
    _nc,
    _lib,
    _force_tests,
    _FC,
    _assoc,
    _RL,
    _robot,
    _calrobot,
    _kerf,
    _cubes,
    _WF,
    _probe,
    _DAT,
)


class Trajectory(unittest.TestCase):
    def test_straight_line_is_exact(self):
        from workbench.trajectory_filter import plan_trajectory

        r = plan_trajectory([[0, 0], [100, 0]], 6000, 2000, 40000, 0.02)
        self.assertAlmostEqual(r["duration_s"], 1 + 0.05 + 0.05, places=3)

    def test_limits_hold_on_random_paths(self):
        from workbench.trajectory_filter import plan_trajectory

        g = np.random.default_rng(0)
        for k in range(4):
            P = np.cumsum(g.normal(0, 8, (25, 3)), 0).tolist()
            r = plan_trajectory(
                P,
                8000,
                [1500, 2000, 900],
                [30000, 40000, 20000],
                0.03,
                lookahead_blocks=None if k % 2 else 4,
                sample_ms=0.5,
            )
            self.assertEqual(r["status"], "planned")
            self.assertTrue(
                np.all(np.array(r["max_axis_acceleration_mm_s2"]) <= np.array([1500, 2000, 900]) * 1.000001)
            )
            self.assertTrue(np.all(np.array(r["max_axis_jerk_mm_s3"]) <= np.array([30000, 40000, 20000]) * 1.000001))
            self.assertLessEqual(r["max_corner_deviation_mm"], 0.03)
            x = r["samples"]["position"]
            a = np.diff(x, 2, axis=0) / 0.0005**2
            self.assertTrue(np.all(np.abs(a).max(0) <= np.array([1500, 2000, 900]) * 1.01))
            self.assertLess(np.linalg.norm(r["end_position"] - np.array(P[-1])), 1e-8)
            W = np.array(P)
            D = np.diff(W, axis=0)
            u = np.clip(np.einsum("kij,ij->ki", x[:, None] - W[None, :-1], D) / (D**2).sum(1), 0, 1)
            self.assertLessEqual(
                np.linalg.norm(x[:, None] - W[None, :-1] - u[..., None] * D, axis=2).min(1).max(), 0.0301
            )


class Twin(unittest.TestCase):
    def test_convex_distance(self):
        from workbench.machine_twin import convex_distance

        g = np.random.default_rng(0)
        cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        for _ in range(60):
            t = g.uniform(-4, 4, 3)
            lo, hi, *_ = convex_distance(cube, cube + t)
            self.assertAlmostEqual(hi, np.linalg.norm(np.maximum(np.abs(t) - 1, 0)), places=6)
            self.assertLessEqual(lo, hi + 1e-12)

    def test_speed_bound_is_safe(self):
        from workbench.machine_twin import Machine

        q = _twin()
        ax = q["axes"] + [
            {"id": "A", "parent": "C", "kind": "rotary", "axis": [1, 0, 0], "origin": [10, 5, 0], "limits": [-180, 180]}
        ]
        M = Machine(ax, q["bodies"] + [{"id": "arm", "on": "A", "vertices": [[20, 30, 40], [5, -6, 7]]}])
        g = np.random.default_rng(1)
        for _ in range(60):
            a, b = ({k: float(g.uniform(-100, 100)) for k in M.axes} for _ in range(2))
            at = lambda s: {k: a[k] + s * (b[k] - a[k]) for k in a}
            for p in M.pairs:
                L = M.lipschitz(*p, a, b)
                s = g.random()
                d = [M.distance(*p, at(z))[1] for z in (s, s + 0.001)]
                self.assertLessEqual(abs(d[1] - d[0]), L * 0.001 + 1e-6)

    def test_seeded_collisions(self):
        from workbench.machine_twin import check_motion

        q = _twin()
        self.assertEqual(check_motion(**q)["status"], "clear")
        b = copy.deepcopy(q)
        b["positions"] = [{**p, "Z": 0} for p in q["positions"]]
        r = check_motion(**b)
        self.assertEqual(r["status"], "collision")
        self.assertEqual(r["collisions"][0]["pair"], ["part", "tool"])
        # both ends are free; the crash happens only in between
        ends = [check_motion(**{**b, "positions": [p, p]})["status"] for p in b["positions"][:2]]
        self.assertEqual(ends, ["clear", "clear"])
        self.assertEqual(check_motion(**{**q, "expected_bodies": ["holder"]})["status"], "incomplete_geometry")
        self.assertEqual(
            check_motion(**{**q, "positions": [{"X": 0, "C": 0, "Z": 20}, {"X": 900, "C": 0, "Z": 20}]})["status"],
            "axis_limit",
        )
        self.assertNotEqual(check_motion(**{**q, "uncertainty_mm": 6})["status"], "clear")


class FiveAxis(unittest.TestCase):
    def test_inverse_of_all_machines(self):
        from workbench.five_axis import KINEMATICS, inverse, forward

        g = np.random.default_rng(1)
        for k, v in KINEMATICS.items():
            n = 0
            for _ in range(80):
                a = g.normal(size=3)
                a /= np.linalg.norm(a)
                for x, y, _s in inverse(a, v):
                    self.assertLess(np.linalg.norm(forward(x, y, v) - a), 1e-12)
                    n += 1
            self.assertGreater(n, 50, k)

    def test_neighbour_wall_blocks(self):
        from workbench.five_axis import plan_surface

        d = {
            "features": [
                {"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 30, "height": 10}},
                {
                    "id": "W",
                    "op": "add",
                    "shape": {"type": "box", "width": 10, "depth": 30, "height": 20, "at": [0, 0, 10]},
                },
            ]
        }
        r = plan_surface(d, "B/z+", 3, 60, 2.5, step_mm=5, stepover_mm=10, tilts_deg=(0, 20), max_rotary_step_deg=180)
        self.assertEqual(r["status"], "partial")
        self.assertTrue(all(q["point"][0] < 13.01 for q in r["blocked"]))
        self.assertGreaterEqual(r["worst_mid_step_gouge_mm"], -0.0051)
        for p in r["passes"]:
            for q in p:
                self.assertGreaterEqual(q["contact"][0], 13 - 0.01)


class Posts(unittest.TestCase):
    def test_all_controllers_and_every_changed_number(self):
        from workbench.controller_posts import KITS, post_and_check, decode, compare_events, _events, _check

        for k in KITS:
            r = post_and_check(**_nc(k))
            self.assertTrue(r["trace_matches"], k)
            E = _events(_check(_nc(k)["operations"]))
            L = r["program"].splitlines()
            n = 0
            for i, l in enumerate(L):
                for a in ("50.000", "-12.000", "1.2500", "600.00", "187.50"):
                    if a in l and "SET-UP" not in l:
                        m = L.copy()
                        v = float(a)
                        m[i] = l.replace(a, f"{v + math.copysign(1, v):.{len(a.split('.')[1])}f}", 1)
                        n += 1
                        try:
                            bad = compare_events(E, decode("\n".join(m), k))
                        except InputError:
                            bad = [1]
                        self.assertTrue(bad, (k, m[i]))
            self.assertGreater(n, 3)

    def test_refusals(self):
        from workbench.controller_posts import post_and_check, decode

        q = _nc("fanuc_31i")
        for i, o in ((2, {"op": "rapid", "to": [0, 0, 1]}),):
            b = copy.deepcopy(q)
            b["operations"][i] = o
            with self.assertRaises(InputError):
                post_and_check(**b)
        b = copy.deepcopy(q)
        b["operations"].pop()
        with self.assertRaises(InputError):
            post_and_check(**b)
        b = copy.deepcopy(q)
        b["operations"][10]["center"] = [51, 10]
        with self.assertRaises(InputError):
            post_and_check(**b)
        with self.assertRaises(InputError):
            decode("G1 X1 G68.2\nM30", "fanuc_31i")
        with self.assertRaises(InputError):
            post_and_check(
                [
                    {"op": "tool", "number": 1, "radius_mm": 3, "length_mm": 50},
                    {"op": "spindle", "rpm": 1000},
                    {"op": "rapid", "to": [0, 0, 9]},
                    {"op": "tcp", "on": True},
                    {"op": "tcp", "on": False},
                    {"op": "end"},
                ],
                "linuxcnc",
            )

    def test_cycle_motion(self):
        from workbench.controller_posts import _expand_cycle

        e = _expand_cycle({"kind": "peck", "points": [(0, 0)], "r": 2, "z": -10, "q": 5, "f": 100, "z0": 20})
        self.assertEqual([x[1][2] for x in e if x[0] == "feed"], [-3, -8, -10])
        self.assertEqual([x[1][2] for x in e if x[0] == "rapid"], [20, 2, 2, -2.5, 2, -7.5, 2, 20])


class Library(unittest.TestCase):
    def test_compatibility_and_clamping(self):
        from workbench.tool_library import build_library, setup_robustness

        p = ops.example("cam", "cam.tool_assembly")
        self.assertTrue(ops.execute("cam", "cam.tool_assembly", p)["compatible"])
        for c in (
            {"machine": {"interface": "HSK63", "max_rpm": 12000}},
            {"stickout_mm": 70},
            {"material": "Ti"},
            {"rpm": 15000},
            {"depth_mm": 30},
        ):
            self.assertFalse(ops.execute("cam", "cam.tool_assembly", {**p, **c})["compatible"], c)
        t = copy.deepcopy(p)
        t["library"]["items"][0]["data"]["diameter_mm"] = 12
        with self.assertRaises(InputError):
            ops.execute("cam", "cam.tool_assembly", t)
        b = _lib()
        b.append(copy.deepcopy(b[0]))
        with self.assertRaises(InputError):
            build_library(b)
        C = [
            {"point": [0, 0, 0], "normal": [1, 0, 0], "friction": 0.2},
            {"point": [100, 0, 0], "normal": [-1, 0, 0], "friction": 0.2, "clamp_force_N": 1000},
        ]
        r = setup_robustness(C, [{"force": [0, 0, -390], "at": [50, 0, 0]}], facets=32)["cases"][0]
        self.assertAlmostEqual(r["nominal_factor"], 400 / 390, delta=0.01)
        self.assertAlmostEqual(r["worst_factor"], 400 / 390 * 0.9 * 0.8, delta=0.01)


class Associative(unittest.TestCase):
    def test_update(self):
        from workbench.associative_cam import update_operations, regenerate_holes

        q = _assoc()
        r = update_operations(**q, released_program_sha256="a" * 64)
        a = {o["id"]: o["action"] for o in r["operations"]}
        self.assertEqual(a, {"face": "regenerate", "hole": "regenerate", "side": "reuse"})
        self.assertFalse(r["released_program_valid"])
        h = regenerate_holes(q["after"], [{"id": "hole", "strategy": "drill", "faces": ["H/cylinder"]}], r)[
            "operations"
        ][0]["holes"][0]
        self.assertAlmostEqual(h["center"][0], 25)
        self.assertAlmostEqual(h["diameter_mm"], 8)
        s = update_operations(**{**q, "after": _part()}, released_program_sha256="a" * 64)
        self.assertTrue(s["released_program_valid"])
        f = update_operations(**{**q, "after": _part(), "fixtures": [1]}, released_program_sha256="a" * 64)
        self.assertFalse(f["released_program_valid"])
        g = copy.deepcopy(_part())
        g["features"].pop()
        r = update_operations(**{**q, "after": g})
        self.assertEqual({o["id"]: o["action"] for o in r["operations"]}["hole"], "blocked")


class Roughing(unittest.TestCase):
    def test_rest(self):
        r = ops.execute("cam", "cam.rest_machining", ops.example("cam", "cam.rest_machining"))
        self.assertEqual(r["gouge_mm"], 0)
        a, b = r["tools"]
        self.assertGreater(a["left_mm3"], b["left_mm3"])
        self.assertGreater(b["regions"], 1)
        self.assertLess(b["cutting_length_mm"], a["cutting_length_mm"])
        from workbench.residual_stock import rest_machining

        P = np.array(ops.example("cam", "cam.rest_machining")["part"])
        S = np.array(r["stock"])
        self.assertTrue((S >= P - 1e-9).all())
        q = rest_machining(P.tolist(), S.tolist(), [{"id": "D4", "radius_mm": 2}], step_down_mm=5, cell_mm=1)
        self.assertEqual(q["tools"][0]["cutting_length_mm"], 0)
        with self.assertRaises(InputError):
            rest_machining(P.tolist(), (P - 1).tolist(), [{"radius_mm": 2}])

    def test_engagement_checked_independently(self):
        """replay of the path with exact polygons: engagement and wall distance"""
        from shapely.geometry import Polygon, Point, LineString
        from shapely.ops import unary_union

        p = ops.example("cam", "cam.adaptive_clearing")
        r = ops.execute("cam", "cam.adaptive_clearing", p)
        self.assertTrue(r["complete"])
        pocket = Polygon(p["boundary"], p["islands"])
        sw = unary_union(
            [LineString(q).buffer(4.0001) for q in r["paths"]]
            + [Point(e["center"]).buffer(e["radius_mm"] + 4) for e in r["entries"]]
        )
        self.assertLess(sw.difference(pocket.buffer(0.002)).area, 5e-3)
        reach = pocket.buffer(-4).buffer(4)
        self.assertLess(reach.difference(sw).area, 0.02 * reach.area)
        done = unary_union([Point(e["center"]).buffer(e["radius_mm"] + 4, quad_segs=32) for e in r["entries"]])
        worst = 0
        n = 0
        for q in r["paths"][:3]:
            for a in q[1:]:
                c = Point(a).buffer(4, quad_segs=32)
                arc = c.exterior.intersection(pocket.difference(done).buffer(-0.12))
                worst = max(worst, math.degrees(arc.length / 4))
                done = done.union(c)
                n += 1
        self.assertGreater(n, 50)
        self.assertLess(worst, r["engagement_limit_deg"] + 8)


class Levels(unittest.TestCase):
    def test_solid_replay(self):
        """subtract the swept tool from the stock and compare with the part"""
        from workbench.adaptive_clearing import adaptive_levels
        from shapely.geometry import Polygon, LineString, Point
        from shapely.ops import unary_union

        D = {
            "features": [
                {"id": "B", "op": "base", "shape": {"type": "box", "width": 40, "depth": 30, "height": 10}},
                {"id": "C", "op": "add", "shape": {"type": "cylinder", "radius": 7, "height": 8, "at": [20, 15, 10]}},
            ]
        }
        S = {
            "features": [
                {
                    "id": "S",
                    "op": "base",
                    "shape": {"type": "box", "width": 44, "depth": 34, "height": 18, "at": [-2, -2, 0]},
                }
            ]
        }
        r = adaptive_levels(D, S, 4, 5)
        self.assertTrue(r["complete"])
        z = [q["z_mm"] for q in r["levels"]]
        self.assertIn(10, [round(v, 6) for v in z])
        part = Polygon([(0, 0), (40, 0), (40, 30), (0, 30)])
        boss = Point(20, 15).buffer(7, quad_segs=64)
        for q in r["levels"]:
            sw = unary_union([LineString(p).buffer(4, quad_segs=16) for p in q["paths"]])
            self.assertLess(sw.intersection(boss if q["z_mm"] > 9.99 else part).area, 1e-3)
            if q["z_mm"] > 9.99:
                self.assertLess(
                    Polygon([(-2, -2), (42, -2), (42, 32), (-2, 32)]).difference(boss).difference(sw).area, 2
                )


class Forces(unittest.TestCase):
    def test_recovers_coefficients_and_refuses_outside(self):
        from workbench.force_calibration import calibrate_forces, feed_schedule, cut_state, tool_deflection

        c = calibrate_forces(**_force_tests())
        self.assertAlmostEqual(c["coefficients"]["ktc"] / _FC["ktc"], 1, delta=0.02)
        self.assertLess(c["holdout_error_ratio"], 0.03)
        s = cut_state(_FC, 0.1, 4, [90, 180], 4, 10, 4775)
        b = __import__("workbench.force_calibration", fromlist=["x"])._basis(
            {"flutes": 4, "axial_depth_mm": 4, "feed_per_tooth_mm": 0.1, "engagement_deg": [90, 180]}
        ) @ list(_FC.values())
        self.assertTrue(np.allclose(s["mean_N"], b, rtol=0.02, atol=2))
        self.assertAlmostEqual(
            tool_deflection(100, [{"length_mm": 30, "diameter_mm": 10}], 600)[0],
            100 * 27000 / (3 * 6e5 * math.pi * 1e4 / 64),
            places=9,
        )
        same = [
            t for t in _force_tests()["tests"] if t["feed_per_tooth_mm"] == 0.04 and t["engagement_deg"][0] == 0
        ] * 8
        self.assertEqual(calibrate_forces(same)["status"], "not_identifiable")
        q = ops.example("cam", "cam.feed_schedule")
        r = feed_schedule(**q)["segments"]
        self.assertLess(r[1]["feed_mm_min"], r[0]["feed_mm_min"] + 1e-9)
        for v in r:
            self.assertLessEqual(v["values"]["deflection_mm"], 0.06 + 1e-9)
        q["segments"][0]["axial_depth_mm"] = 9.0
        self.assertEqual(feed_schedule(**q)["segments"][0]["status"], "outside_calibration")


class Inspection(unittest.TestCase):
    def test_probing_and_alignment(self):
        r = ops.execute("cam", "cam.probing_result", ops.example("cam", "cam.probing_result"))
        self.assertAlmostEqual(r["center"][0], 10.1, places=9)
        self.assertAlmostEqual(r["diameter_mm"], 30, places=9)
        self.assertAlmostEqual(r["diameter_uncertainty_k2_mm"], 0.004, places=9)
        from workbench.inspection_depth import probing_cycle, align_datums, deviation_map, position_tolerance
        from workbench.machine_twin import _rot

        self.assertTrue(probing_cycle(**_probe(), obstacles=[[[20, 18, -8], [22, 22, 0]]])["obstacle_contacts"])
        R = _rot(np.array([0.6, 0, 0.8]), 0.1)
        t = np.array([5, 6, 7.0])
        a = align_datums(_DAT, {k: (np.array(v) @ R.T + t).tolist() for k, v in _DAT.items()}, 0.003, 500)
        self.assertLess(np.abs(a["rotation"] - R).max(), 1e-12)
        with self.assertRaises(InputError):
            align_datums(
                {**_DAT, "primary": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]},
                {**_DAT, "primary": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]},
                0.003,
            )
        m = deviation_map(
            _part(), [[50, 30, 20.05], [50, 30, 19.9], [50, 30, 20.0995]], uncertainty_mm=0.002, tolerance_mm=0.1
        )["points"]
        self.assertEqual([round(q["deviation_mm"], 4) for q in m], [0.05, -0.1, 0.0995])
        self.assertEqual([q["decision"] for q in m], ["conforms", "undecided", "undecided"])
        p = position_tolerance([10, 10], [[10.05, 10, 0], [10.08, 10.06, 20]], 0.1, 10.15, [10, 10.2])
        self.assertEqual(p["decision"], "does_not_conform")


class Finishing(unittest.TestCase):
    def test_scallop(self):
        from workbench.scallop_paths import iso_scallop

        r = iso_scallop(_part(), "B/z+", {"kind": "ball", "radius_mm": 5}, 0.01, step_mm=10)
        self.assertAlmostEqual(r["stepover_range_mm"][0], 2 * math.sqrt(2 * 5 * 0.01 - 0.0001), delta=0.001)
        self.assertTrue(r["within_tolerance"])
        b = iso_scallop(
            _part(), "B/z+", {"kind": "barrel", "barrel_radius_mm": 200, "shank_radius_mm": 5}, 0.01, step_mm=10
        )
        self.assertGreater(r["pass_count"], 5 * b["pass_count"])
        with self.assertRaises(InputError):
            iso_scallop(
                _part(),
                "B/z+",
                {"kind": "barrel", "barrel_radius_mm": 200, "shank_radius_mm": 5, "side_tilt_deg": 20},
                0.01,
            )


class Turning(unittest.TestCase):
    def test_profile_thread_transfer(self):
        from workbench.turning_tools import turn_profile, thread_program, spindle_transfer

        t = {"shape": "D", "nose_radius_mm": 0.8, "cutting_edge_angle_deg": 93}
        r = turn_profile([[0, 10], [-20, 10], [-25, 15], [-40, 15]], 20, t, 2, 0.2)
        self.assertTrue(r["profile_complete"])
        self.assertTrue(any(abs(c[1] - 10.8) < 1e-3 for c in r["finish_center_path"]))
        q = turn_profile(
            [[0, 10], [-20, 10], [-25, 15], [-40, 15], [-42, 10], [-60, 10], [-60, 25]],
            26,
            {**t, "shape": "C", "cutting_edge_angle_deg": 95},
            2,
            0.2,
        )
        self.assertFalse(q["profile_complete"])
        self.assertTrue(q["unreachable_areas"])
        h = thread_program(10, 1.5, 20, 1000, 0.25)
        self.assertAlmostEqual(h["thread_depth_mm"], 17 / 24 * 1.5 / (2 * math.tan(math.radians(30))), places=9)
        self.assertGreater(h["run_in_mm"], (25**2) / 2000)
        self.assertTrue(all(a["depth_mm"] <= b["depth_mm"] for a, b in zip(h["passes"], h["passes"][1:])))
        from workbench.turning_tools import bore_profile, turning_post, decode_turning

        b = ops.example("cam", "cam.bore_profile")
        q = bore_profile(**b)
        self.assertTrue(q["profile_complete"] and q["bar_fits"])
        self.assertTrue(any(abs(c[1] - 19.6) < 1e-3 for c in q["finish_center_path"]))
        self.assertFalse(bore_profile(**{**b, "bar_diameter_mm": 20})["bar_fits"])
        from workbench.gap_operations import _LATHE

        for c in ("fanuc_t", "siemens_t"):
            r = turning_post(_LATHE, c)
            self.assertTrue(r["trace_matches"])
            self.assertIn("X36.000", r["program"])
            self.assertNotEqual(
                decode_turning(r["program"].replace("X36.000", "X36.100"), c), decode_turning(r["program"], c)
            )
        with self.assertRaises(InputError):
            turning_post(
                [
                    {"op": "tool", "number": 1},
                    {"op": "speed", "vc_m_min": 100},
                    {"op": "rapid", "to": [10, 2]},
                    {"op": "thread", "to": [10, -5], "lead": 1},
                    {"op": "end"},
                ]
            )
        self.assertTrue(spindle_transfer(1500, 300, 10, 200, 300, 50, 2000)["synchronised"])


class Sheet(unittest.TestCase):
    def test_kerf_and_program(self):
        from workbench.thin_cutting import calibrate_kerf, predict_kerf, cutting_program

        c = clean(calibrate_kerf(_kerf()))
        self.assertAlmostEqual(
            predict_kerf(c, {"speed_mm_min": 180.0, "thickness_mm": 12.0})["kerf_mm"], 0.288, places=6
        )
        with self.assertRaises(InputError):
            predict_kerf(c, {"speed_mm_min": 300.0, "thickness_mm": 12.0})
        r = cutting_program(**ops.example("cam", "cam.cutting_program"))
        self.assertTrue(r["complete"])
        self.assertLess(r["part_overlap_mm2"], 1e-4)
        self.assertEqual(r["contours"][0]["contour"], "hole")
        x = [m["to"][0] for m in r["contours"][0]["passes"][-1]["moves"]]
        self.assertAlmostEqual(min(x), 10.15, places=9)
        s = copy.deepcopy(ops.example("cam", "cam.cutting_program"))
        s["parts"][0]["holes"] = [[[10, 5], [10.2, 5], [10.2, 15], [10, 15]]]
        self.assertFalse(cutting_program(**s)["complete"])

    def test_nesting_checked_with_polygons(self):
        from workbench.thin_cutting import nest_parts
        from shapely.geometry import Polygon, box
        import itertools

        P = [
            {"id": "L", "outline": [[0, 0], [60, 0], [60, 20], [20, 20], [20, 60], [0, 60]], "quantity": 5},
            {
                "id": "F",
                "outline": [[0, 0], [80, 0], [80, 80], [0, 80]],
                "holes": [[[10, 10], [70, 10], [70, 70], [10, 70]]],
                "quantity": 1,
            },
            {"id": "T", "outline": [[0, 0], [30, 0], [15, 25]], "quantity": 5, "rotations": [0]},
        ]
        r = nest_parts(P, {"width_mm": 260, "height_mm": 130}, kerf_mm=1, gap_mm=1, iterations=6)
        self.assertTrue(r["valid"])
        n = 0
        for s in r["sheets"]:
            Q = [Polygon(q["outline"], q["holes"]) for q in s["placements"]]
            n += len(Q)
            self.assertTrue(all(box(0, 0, 260, 130).buffer(1e-6).covers(q) for q in Q))
            self.assertTrue(all(q["rotation_deg"] == 0 for q in s["placements"] if q["part"] == "T"))
            for a, b in itertools.combinations(Q, 2):
                self.assertGreaterEqual(a.distance(b), 2 - 1e-3)
                self.assertLess(a.intersection(b).area, 1e-9)
        self.assertEqual(n + len(r["not_placed"]), 11)
        self.assertEqual(r["not_placed"], [])


class Robots(unittest.TestCase):
    def test_torque_is_energy_consistent(self):
        from workbench.robot_cell import Robot

        R = Robot(_RL)
        g = np.random.default_rng(0)
        q, v, a = (g.normal(size=6) for _ in range(3))

        def E(q, v):
            F = R.frames(q)
            e = 0
            for i, l in enumerate(_RL):
                c = (F[i + 1][:3, 3] + F[i + 1][:3, :3] @ np.array(l["com_mm"], float)) / 1000
                w = sum(np.cross(F[k][:3, 2], c - F[k][:3, 3] / 1000) * v[k] for k in range(i + 1))
                e += l["mass_kg"] * (0.5 * w @ w + 9.80665 * c[2])
            return e

        h = 1e-5
        self.assertAlmostEqual(
            R.torque(q, v, a) @ v, (E(q + h * v, v + h * a) - E(q - h * v, v - h * a)) / 2 / h, places=4
        )

    def test_program_calibration(self):
        from workbench.robot_cell import robot_program, calibrate_robot, Robot

        r = robot_program(**_robot())
        self.assertEqual(r["status"], "ok")
        R = Robot(_RL)
        for q, p in zip(r["joints_deg"], _robot()["poses"]):
            M = R.tcp(np.radians(q))
            self.assertLess(np.linalg.norm(M[:3, 3] - p["position"]), 1e-3)
            self.assertLess(M[2, 2], -1 + 1e-9)
        b = _robot()
        b["scene"][0]["vertices"] = [[x, y, z + 140] for x, y, z in b["scene"][0]["vertices"]]
        self.assertEqual(robot_program(**b)["status"], "rejected")
        f = _robot()
        f["poses"][3]["position"] = [2500, 0, 300]
        self.assertEqual(robot_program(**f)["status"], "unreachable_or_singular")
        self.assertEqual(robot_program(**{**_robot(), "bodies": []})["status"], "not_collision_checked")
        c = calibrate_robot(**_calrobot())
        self.assertLess(c["holdout_max_mm"], 0.15 * c["holdout_max_before_mm"])


class Additive(unittest.TestCase):
    def test_functions(self):
        from workbench.powder_bed import support_plan, layer_distortion, process_window, scan_layer
        from workbench.gap_operations import _tshape

        s = support_plan(_tshape(), cell_mm=1.0, layer_mm=1.0)
        self.assertAlmostEqual(s["support_envelope_mm3"], 4000, delta=250)
        self.assertEqual(s["supports"], 1)
        up = {"features": [{"id": "B", "op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 20}}]}
        self.assertEqual(support_plan(up, cell_mm=1.0, layer_mm=1.0)["support_envelope_mm3"], 0)
        r = layer_distortion(100, 0.05, 10, 0.05, -0.002, 200000, 200000)
        self.assertAlmostEqual(-r["curvature_with_plate_per_mm"] / 6e-6, 1, delta=0.02)
        self.assertLess(abs(r["force_residual_N_mm"]), 1e-8)
        w = process_window(_cubes(), {"power_W": 240.0, "speed_mm_s": 1000.0, "hatch_mm": 0.1, "layer_mm": 0.04})
        self.assertTrue(w["accepted"])
        self.assertFalse(
            process_window(_cubes(), {"power_W": 400.0, "speed_mm_s": 1000.0, "hatch_mm": 0.1, "layer_mm": 0.04})[
                "accepted"
            ]
        )
        for k in ("stripes", "checkerboard", "meander"):
            q = scan_layer([[0, 0], [20, 0], [20, 12], [0, 12]], [[[5, 5], [8, 5], [8, 8], [5, 8]]], 3, 0.1, strategy=k)
            self.assertTrue(q["all_vectors_inside"])
            self.assertAlmostEqual(q["area_per_hatch_ratio"], 1, delta=0.05)


class Shop(unittest.TestCase):
    def setUp(self):
        from workbench.shop_workflow import ShopFloor

        self.path = tempfile.mkdtemp() + "/s.db"
        self.f = ShopFloor(self.path)
        self.k = b"k" * 32
        self.f.publish(_WF)
        self.f.start("o", "mill", "1", {"material": "x"}, self.k)

    def test_gates(self):
        f, k = self.f, self.k
        with self.assertRaisesRegex(InputError, "released program"):
            f.begin("o", "cut", "a", ["operator"], k, "b" * 64)
        with self.assertRaisesRegex(InputError, "Role"):
            f.begin("o", "cut", "a", ["inspector"], k, "a" * 64)
        with self.assertRaisesRegex(InputError, "waiting"):
            f.begin("o", "check", "i", ["inspector"], k)
        f.begin("o", "cut", "a", ["operator"], k, "a" * 64)
        f.finish("o", "cut", "a", ["operator"], {}, k)
        f.begin("o", "check", "i", ["inspector"], k)
        r = f.finish("o", "check", "i", ["inspector"], {"dia": 10.5}, k)
        self.assertEqual(r["steps"]["check"], "hold")
        self.assertEqual(r["next"], [])
        f.disposition("o", "check", "q", ["quality"], "rework", "second measurement", k)
        f.begin("o", "check", "i", ["inspector"], k)
        r = f.finish("o", "check", "i", ["inspector"], {"dia": 10.015}, k)
        self.assertEqual(r["next"], ["deburr"])
        f.begin("o", "deburr", "a", ["operator"], k)
        f.finish("o", "deburr", "a", ["operator"], {}, k)
        f.begin("o", "release", "a", ["quality"], k)
        with self.assertRaisesRegex(InputError, "took part"):
            f.finish("o", "release", "a", ["quality"], {}, k, "approve")
        self.assertEqual(f.finish("o", "release", "q2", ["quality"], {}, k, "approve")["state"], "complete")
        self.assertTrue(f.history("o", k)["valid"])
        import sqlite3

        with sqlite3.connect(self.path) as d:
            d.execute("UPDATE events SET body=replace(body,'10.5','10.0')")
        with self.assertRaises(InputError):
            f.history("o", k)

    def test_messages_and_templates(self):
        from workbench.shop_workflow import check_template, machine_observations

        m = {
            "message_id": "12345678",
            "type": "begin",
            "payload": {"order": "o", "step": "cut", "user": "a", "roles": ["operator"], "program_sha256": "a" * 64},
        }
        self.assertTrue(self.f.mes_message(m, self.k)["accepted"])
        self.assertTrue(self.f.mes_message(m, self.k)["repeated"])
        with self.assertRaises(InputError):
            self.f.mes_message({**m, "type": "status"}, self.k)
        t = copy.deepcopy(_WF)
        t["steps"][0]["after"] = ["release"]
        with self.assertRaisesRegex(InputError, "wait for each other"):
            check_template(t)
        t = copy.deepcopy(_WF)
        t["steps"][2]["when"] = "weight>1"
        with self.assertRaises(InputError):
            check_template(t)
        with self.assertRaises(InputError):
            machine_observations('<!DOCTYPE a [<!ENTITY b "c">]><MTConnectStreams/>')


class LongParts(unittest.TestCase):
    """0.3.0 cut sections with a plane whose two sizes were swapped, so long parts lost their ends."""

    def test_sections_and_supports(self):
        from workbench.cad import build
        from workbench.powder_bed import section_polygons, support_plan

        for w, d in ((100, 12), (12, 100)):
            s, _ = build([{"op": "base", "shape": {"type": "box", "width": w, "depth": d, "height": 9}}])
            self.assertAlmostEqual(sum(p.area for p in section_polygons(s, 4.0, 1.0)), w * d, places=6)
        q = support_plan(
            {
                "features": [
                    {"op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 20}},
                    {"op": "add", "shape": {"type": "box", "width": 60, "depth": 10, "height": 5, "at": [0, 0, 20]}},
                ]
            },
            cell_mm=1.0,
            layer_mm=1.0,
        )
        self.assertAlmostEqual(q["supported_area_mm2"], 500, delta=12)

    def test_roughing_keeps_the_ends(self):
        from workbench.adaptive_clearing import adaptive_levels

        b = lambda w, d, h, a=None: {
            "features": [
                {
                    "op": "base",
                    "shape": {"type": "box", "width": w, "depth": d, "height": h, **({"at": a} if a else {})},
                }
            ]
        }
        r = adaptive_levels(b(70, 16, 8), b(76, 22, 10, [-3, -3, 0]), 4, 5)
        self.assertTrue(r["complete"])
        low = [l for l in r["levels"] if l["z_mm"] < 7.9]
        self.assertTrue(low)
        for l in low:
            for p in l["paths"]:
                for x, y in p:
                    self.assertGreaterEqual(math.hypot(max(-x, x - 70, 0), max(-y, y - 16, 0)), 4 - 0.02)


if __name__ == "__main__":
    unittest.main()
