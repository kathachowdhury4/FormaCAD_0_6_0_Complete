import math
import unittest
import numpy as np
from workbench import sector_physics as sp, production_screen as ps
from workbench.core import InputError
from workbench.operations import example, execute
from workbench.sector_execution import capabilities, execute as sector_run


class Physics(unittest.TestCase):
    def test_laminate(self):
        p = dict(E1_pa=100e9, E2_pa=100e9, G12_pa=100e9 / 2.6, nu12=0.3, thickness_m=0.001, angle_deg=0)
        r = sp.laminate([p, p], [2000, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(r["midplane_strain"][0], 1e-5)
        self.assertAlmostEqual(r["midplane_strain"][1], -3e-6)
        self.assertTrue(np.allclose(r["B"], 0))
        self.assertLess(r["relative_residual"], 1e-12)

    def test_buckling(self):
        r = sp.plate_buckling(200e9, 0.3, 0.001, 1, 1, 1e6)
        self.assertEqual(r["mode"], [1, 1])
        self.assertAlmostEqual(r["critical_stress_pa"], 4 * math.pi**2 * 200e9 * 0.001**2 / (12 * (1 - 0.3**2)))
        with self.assertRaises(InputError):
            sp.plate_buckling(1e9, 0.3, 0.1, 1, 1, 1e6)

    def test_fatigue(self):
        r = sp.fatigue([{"amplitude_pa": 100, "cycles": 100}], [[10, 10000], [100, 1000]])
        self.assertAlmostEqual(r["damage"], 0.1)
        with self.assertRaises(InputError):
            sp.fatigue([{"amplitude_pa": 101, "cycles": 100}], [[10, 10000], [100, 1000]])

    def test_contact(self):
        r = sp.contact_spheres(0.05, 0.05, 200e9, 200e9, 0.3, 0.3, 100)
        a = r["contact_radius_m"]
        self.assertAlmostEqual(2 * math.pi * a * a * r["peak_pressure_pa"] / 3, 100)
        with self.assertRaises(InputError):
            sp.contact_spheres(0.001, 0.001, 1e5, 1e5, 0.3, 0.3, 1e5)

    def test_heat(self):
        r = sp.heat_wall([{"thickness_m": 0.1, "conductivity_w_mk": 1}], 1, 400, 300, 10, 10)
        self.assertAlmostEqual(r["heat_rate_w"], 100 / 0.3)
        self.assertLess(r["closure_k"], 1e-10)

    def test_pipe(self):
        r = sp.pipe_flow(1, 0.01, 0, 1000, 0.001, 1e-6)
        self.assertEqual(r["regime"], "laminar")
        self.assertAlmostEqual(r["pressure_drop_pa"], 128 * 0.001 * 1e-6 / (math.pi * 0.01**4))
        r = sp.pipe_flow(10, 0.05, 0.00001, 1000, 0.001, 0.001)
        self.assertEqual(r["regime"], "turbulent")
        self.assertLess(r["colebrook_residual"], 1e-9)
        with self.assertRaises(InputError):
            sp.pipe_flow(1, 0.01, 0, 1000, 0.001, 3000 * math.pi * 0.01 * 0.001 / (4 * 1000))

    def test_expansion(self):
        r = sp.thermal_expansion(2, 1e-5, 100, 200e9, 1)
        self.assertAlmostEqual(r["free_change_m"], 0.002)
        self.assertEqual(r["restrained_change_m"], 0)
        self.assertAlmostEqual(r["stress_pa"], -200e6)

    def test_oscillator(self):
        r = sp.oscillator(1, 100, 2, 5, [0, 10 / (2 * math.pi)])
        self.assertAlmostEqual(r["response"][0]["displacement_amplitude_m"], 0.05)
        self.assertAlmostEqual(r["response"][1]["displacement_amplitude_m"], 0.25)


class Production(unittest.TestCase):
    def test_mesh(self):
        doc = {"features": [{"op": "base", "shape": {"type": "box", "width": 10, "depth": 10, "height": 10}}]}
        r = ps.topology_audit(doc)
        self.assertTrue(r["mesh_screen_pass"])
        self.assertAlmostEqual(r["brep_volume_mm3"], 1000)
        self.assertLess(r["relative_mesh_volume_error"], 1e-10)
        self.assertFalse(r["release_authorized"])

    def test_turning(self):
        r = ps.turning_stock(20, [{"z_start_mm": 0, "z_end_mm": 10, "diameter_mm": 10}], 2)
        self.assertEqual(r["sections"][0]["radial_stages_diameter_mm"], [16, 12, 10])
        self.assertAlmostEqual(r["removed_volume_mm3"], 750 * math.pi)
        with self.assertRaises(InputError):
            ps.turning_stock(20, [{"z_start_mm": 0, "z_end_mm": 10, "diameter_mm": 21}], 2)

    def test_nesting(self):
        r = ps.sheet_nesting([100, 60], [{"id": "a", "size_mm": [30, 20], "quantity": 4, "allow_rotate": True}], 2, 2)
        self.assertTrue(r["all_placed"])
        for i, a in enumerate(r["placements"]):
            self.assertGreaterEqual(a["x_mm"], 2)
            self.assertLessEqual(a["x_mm"] + a["width_mm"], 98)
            for b in r["placements"][i + 1 :]:
                self.assertTrue(
                    a["x_mm"] + a["width_mm"] + 2 <= b["x_mm"]
                    or b["x_mm"] + b["width_mm"] + 2 <= a["x_mm"]
                    or a["y_mm"] + a["height_mm"] + 2 <= b["y_mm"]
                    or b["y_mm"] + b["height_mm"] + 2 <= a["y_mm"]
                )
        r = ps.sheet_nesting([30, 10], [{"id": "a", "size_mm": [9, 20], "quantity": 1}], 0, 0)
        self.assertFalse(r["all_placed"])


class Sector(unittest.TestCase):
    def test_all_profiles(self):
        for p in ("cad", "cam"):
            for i in range(1, 52):
                r = capabilities(p, i)
                self.assertGreaterEqual(len(r["routes"]), 3)
                self.assertFalse(r["official_standards_qualified"])
                self.assertTrue(r["remaining_specialist_scope"])
                for op in r["routes"]:
                    self.assertIsInstance(example(p, op["id"]), dict)

    def test_scope_execution(self):
        r = sector_run("cad", 1, "science.laminate", example("cad", "science.laminate"))
        self.assertFalse(r["release_authorized"])
        with self.assertRaises(InputError):
            sector_run("cad", 1, "science.pipe_flow", example("cad", "science.pipe_flow"))

    def test_all_new_routes(self):
        for op in [
            "science.laminate",
            "science.plate_buckling",
            "science.fatigue",
            "science.hertz",
            "science.heat_wall",
            "science.pipe_flow",
            "science.thermal_expansion",
            "science.oscillator",
            "cad.topology_audit",
            "cam.turning_stock",
            "cam.sheet_nesting",
        ]:
            self.assertFalse(execute("cam", op, example("cam", op))["release_authorized"])

    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        for product in ("cad", "cam"):
            client = TestClient(application(product))
            r = client.get("/api/sector-execution/1")
            self.assertEqual(r.status_code, 200)
            r = client.post("/api/sector-execution/1/science.laminate", json=example(product, "science.laminate"))
            self.assertEqual(r.status_code, 200)
            self.assertEqual(
                client.post(
                    "/api/sector-execution/1/science.pipe_flow", json=example(product, "science.pipe_flow")
                ).status_code,
                422,
            )


class NCIntegrity(unittest.TestCase):
    def test_speed_change_preserved(self):
        from workbench import nc

        p = nc.post(
            [
                {"end": [1, 0, 0, 0, 0, 0], "tool": 1, "rpm": 1000, "kind": "feed", "feed": 100},
                {"end": [2, 0, 0, 0, 0, 0], "tool": 1, "rpm": 2000, "kind": "feed", "feed": 100},
            ]
        )
        self.assertEqual([m["spindle_rpm"] for m in nc.interpret(p)["motions"]], [1000, 2000])

    def test_limits_and_tool_change(self):
        from workbench import nc

        p = "G21 G90 G94\nT1 M6 S2000 M3\nG1 X1 F500\nM5 M30"
        r = nc.verify(
            p,
            {"xyz": [[-10, -10, -10], [10, 10, 10]], "rpm_max": 1500, "feed_max_mm_min": 400},
            tools={"1": {"radius_mm": 1, "length_mm": 5, "rpm_max": 1200, "feed_max_mm_min": 300}},
        )
        self.assertEqual(
            {i["code"] for i in r["issues"]},
            {"machine_spindle_limit", "machine_feed_limit", "tool_spindle_limit", "tool_feed_limit"},
        )
        self.assertFalse(r["screen_pass"])
        with self.assertRaises(InputError):
            nc.interpret("T1 M6 S1000 M3\nT2 M6\nG0 X1\nM30")
        with self.assertRaises(InputError):
            nc.interpret("T1 M6 G0 X1\nM30")
