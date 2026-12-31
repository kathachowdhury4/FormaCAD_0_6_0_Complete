import math
import unittest
import numpy as np
from workbench import industrial_geometry as ig, solid_solver as ss
from workbench.cad import build
from workbench.core import InputError
from workbench.operations import example, execute


class IndustrialGeometry(unittest.TestCase):
    def test_native_edit(self):
        p = example("cad", "cad.native_document")
        r = ig.native_document(**p)
        doc = r["document"]
        original = build(doc["features"])[0].Volume()
        doc["features"].append({"op": "cut", "shape": {"type": "cylinder", "radius": 1, "height": 5, "at": [5, 5, 0]}})
        edited = build(doc["features"])[0].Volume()
        self.assertAlmostEqual(original - edited, 5 * math.pi)
        p["sha256"] = "0" * 64
        with self.assertRaises(InputError):
            ig.native_document(**p)

    def test_native_roundtrip(self):
        p = example("cad", "cad.exchange_roundtrip")
        for fmt in ("BREP", "STEP"):
            r = ig.roundtrip(p["document"], fmt)
            self.assertTrue(r["pass"])
            self.assertLess(r["relative_volume_error"], 1e-7)

    def test_plane_spline(self):
        p = example("cad", "cad.nurbs_surface")
        r = ig.nurbs_surface(**p)
        self.assertTrue(np.allclose(r["samples"][0]["point_mm"], [0.5, 0.5, 0]))
        self.assertAlmostEqual(r["samples"][0]["gaussian_curvature_per_mm2"], 0)

    def test_rational_quarter_cylinder(self):
        p = [[[1, 0, 0], [1, 0, 2]], [[1, 1, 0], [1, 1, 2]], [[0, 1, 0], [0, 1, 2]]]
        r = ig.nurbs_surface(
            p, [[1, 1], [2**-0.5, 2**-0.5], [1, 1]], [0, 0, 0, 1, 1, 1], [0, 0, 1, 1], 2, 1, [[0.5, 0.5]]
        )["samples"][0]
        self.assertTrue(np.allclose(r["point_mm"], [2**-0.5, 2**-0.5, 1]))
        self.assertAlmostEqual(abs(r["mean_curvature_per_mm"]), 0.5)
        self.assertAlmostEqual(r["gaussian_curvature_per_mm2"], 0)

    def test_invalid_knots(self):
        p = example("cad", "cad.nurbs_surface")
        p["u_knots"] = [0, 1, 0, 1]
        with self.assertRaises(InputError):
            ig.nurbs_surface(**p)


class SolidSolver(unittest.TestCase):
    def test_affine_patch(self):
        p = example("cad", "science.hex8")
        r = ss.hexahedral(**p)
        self.assertAlmostEqual(r["elements"][0]["volume_m3"], 1)
        stress = 200e9 * 0.0001 / (1 - 2 * 0.3)
        for g in r["elements"][0]["gauss_points"]:
            self.assertTrue(np.allclose(g["stress_pa"], [stress] * 3 + [0] * 3, atol=1e-6))
        self.assertTrue(np.allclose(r["equilibrated_force_N"], 0, atol=1e-6))

    def test_two_material_patch(self):
        nodes = [[x, y, z] for x in range(3) for y in range(2) for z in range(2)]
        lookup = {tuple(v): i for i, v in enumerate(nodes)}
        offsets = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        elements = [{"nodes": [lookup[(i + x, y, z)] for x, y, z in offsets], "material": str(i)} for i in range(2)]
        materials = {"0": {"E_pa": 1e9, "nu": 0}, "1": {"E_pa": 2e9, "nu": 0}}
        fixed = [{"node": i, "component": j} for i, p in enumerate(nodes) for j in range(3) if j in (1, 2) or p[0] == 0]
        loads = [{"node": i, "force_N": [250, 0, 0]} for i, p in enumerate(nodes) if p[0] == 2]
        r = ss.hexahedral(nodes, elements, materials, fixed, loads)
        self.assertTrue(
            np.allclose([r["displacements_m"][i][0] for i, p in enumerate(nodes) if p[0] == 2], 1.5e-6, atol=1e-12)
        )
        self.assertLess(r["free_residual_N"], 1e-6)
        self.assertGreater(r["scaled_stiffness_condition_estimate"], 1)

    def test_thermal_free_expansion(self):
        p = example("cad", "science.hex8")
        p["materials"]["steel"]["alpha_per_K"] = 1e-5
        p["temperature_K"] = [393.15] * 8
        p["fixed"] = [
            {"node": i, "component": j, "value": v[j] * 0.001} for i, v in enumerate(p["nodes"]) for j in range(3)
        ]
        r = ss.hexahedral(**p)
        self.assertLess(max(abs(x) for x in r["elements"][0]["gauss_points"][0]["stress_pa"]), 1e-5)

    def test_inversion_and_mechanism(self):
        p = example("cad", "science.hex8")
        p["elements"][0]["nodes"] = [1, 0, 3, 2, 5, 4, 7, 6]
        with self.assertRaises(InputError):
            ss.hexahedral(**p)
        p = example("cad", "science.hex8")
        p["fixed"] = [{"node": 0, "component": 0}]
        with self.assertRaises(InputError):
            ss.hexahedral(**p)

    def test_registry(self):
        for p in ("cad", "cam"):
            for op in ("cad.native_document", "cad.exchange_roundtrip", "cad.nurbs_surface", "science.hex8"):
                self.assertIsInstance(execute(p, op, example(p, op)), dict)
