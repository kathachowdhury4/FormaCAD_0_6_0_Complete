import copy
import math
import unittest
import numpy as np
from workbench.advanced_brep import trimmed_patch, patch_intersection, sew_patches, boolean_partition
from workbench.adaptive_stock import swept_ball_stock
from workbench.contact_material import elastic_plane_contact, j2_material_history
from workbench.operations import example, execute
from workbench.industrial_geometry import decode_native
from workbench.core import InputError


class BrepStockMaterial(unittest.TestCase):
    def test_trim_hole_and_area(self):
        p = example("cad", "cad.trimmed_patch")
        r = trimmed_patch(**p)
        self.assertAlmostEqual(r["area_mm2"], 48)
        self.assertEqual(r["wire_count"], 2)
        self.assertTrue(r["valid"])

    def test_trim_rational_cylinder(self):
        s = {
            "control_points": [[[1, 0, 0], [1, 0, 2]], [[1, 1, 0], [1, 1, 2]], [[0, 1, 0], [0, 1, 2]]],
            "weights": [[1, 1], [math.sqrt(0.5)] * 2, [1, 1]],
            "u_knots": [0, 0, 0, 1, 1, 1],
            "v_knots": [0, 0, 1, 1],
            "u_degree": 2,
            "v_degree": 1,
        }
        self.assertAlmostEqual(trimmed_patch(s)["area_mm2"], math.pi, places=5)

    def test_invalid_trims(self):
        p = example("cad", "cad.trimmed_patch")["surface"]
        p["holes_uv"] = [[[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]]]
        with self.assertRaises(InputError):
            trimmed_patch(p)
        p = example("cad", "cad.trimmed_patch")["surface"]
        p["holes_uv"] *= 2
        with self.assertRaises(InputError):
            trimmed_patch(p)
        p = example("cad", "cad.trimmed_patch")["surface"]
        p["outer_uv"] = [[0, 0], [1, 1], [0, 1], [1, 0]]
        with self.assertRaises(InputError):
            trimmed_patch(p)

    def test_section_hits_hole(self):
        r = patch_intersection(**example("cad", "cad.patch_intersection"))
        self.assertEqual(len(r["curves"]), 2)
        self.assertAlmostEqual(sum(c["length_mm"] for c in r["curves"]), 4)
        self.assertTrue(r["sample_residual_pass"])

    def test_section_disjoint_and_coincident(self):
        p = example("cad", "cad.trimmed_patch")["surface"]
        q = copy.deepcopy(p)
        for row in q["control_points"]:
            for v in row:
                v[2] += 1
        self.assertEqual(patch_intersection(p, q)["status"], "no_section_curve")
        self.assertEqual(patch_intersection(p, p)["status"], "area_overlap_review")

    def test_sew_cube_and_open_shell(self):
        p = example("cad", "cad.sew_patches")["patches"]
        r = sew_patches(p)
        self.assertTrue(r["closed_solid"])
        self.assertAlmostEqual(r["volume_mm3"], 1000)
        native = r["native_solid"]
        self.assertAlmostEqual(decode_native(**native).Volume(), 1000)
        r = sew_patches(p[:-1])
        self.assertFalse(r["closed_solid"])
        self.assertEqual(r["free_edges"], 4)

    def test_partition_conservation_and_disjoint(self):
        p = example("cad", "cad.boolean_partition")
        r = boolean_partition(**p)
        self.assertTrue(r["partition_pass"])
        np.testing.assert_allclose([x["volume_mm3"] for x in r["regions"]], [500] * 3)
        p["right"]["features"][0]["shape"]["at"] = [30, 0, 0]
        r = boolean_partition(**p)
        self.assertTrue(r["partition_pass"])
        self.assertEqual(r["regions"][1]["volume_mm3"], 0)

    def test_adaptive_sphere_bounds(self):
        args = ([[-2, -2, -2], [2, 2, 2]], [[0, 0, 0]], 1)
        a = swept_ball_stock(*args, 0.01, 8, 1000)
        b = swept_ball_stock(*args, 0.01, 8, 12000)
        exact = 4 * math.pi / 3
        self.assertLessEqual(a["removed_volume_lower_mm3"], b["removed_volume_lower_mm3"])
        self.assertLessEqual(b["removed_volume_upper_mm3"], a["removed_volume_upper_mm3"])
        self.assertLessEqual(b["removed_volume_lower_mm3"], exact)
        self.assertGreaterEqual(b["removed_volume_upper_mm3"], exact)
        self.assertFalse(b["tolerance_met"])

    def test_capsule_bounds_and_remote(self):
        args = ([[-3, -3, -3], [3, 3, 3]], [[-1, 0, 0], [1, 0, 0]], 0.5)
        r = swept_ball_stock(*args, 0.2, 8, 12000)
        exact = math.pi * 0.5**2 * 2 + 4 * math.pi * 0.5**3 / 3
        self.assertLessEqual(r["removed_volume_lower_mm3"], exact)
        self.assertGreaterEqual(r["removed_volume_upper_mm3"], exact)
        self.assertEqual(swept_ball_stock([[0, 0, 0], [1, 1, 1]], [[10, 10, 10]], 1)["removed_volume_upper_mm3"], 0)
        self.assertAlmostEqual(
            swept_ball_stock([[0, 0, 0], [1, 1, 1]], [[0.5, 0.5, 0.5]], 2)["removed_volume_lower_mm3"], 1
        )

    def test_contact_open_closed(self):
        r = elastic_plane_contact(**example("cad", "science.elastic_contact"))
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["contact_force_N"][0], 10)
        self.assertAlmostEqual(r["displacement_m"][1], -0.1)
        r = elastic_plane_contact([[100]], [5], [{"normal_dof": [1], "gap_m": 0.1}])
        self.assertTrue(r["converged"])
        self.assertEqual(r["contact_force_N"][0], 0)

    def test_contact_coupled(self):
        r = elastic_plane_contact(
            [[100, 20], [20, 100]], [-10, -30], [{"normal_dof": [1, 0], "gap_m": 0}, {"normal_dof": [0, 1], "gap_m": 0}]
        )
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["contact_force_N"], [10, 30], rtol=1e-6)
        with self.assertRaises(InputError):
            elastic_plane_contact([[1, 2], [2, 1]], [-1, -1], [{"normal_dof": [1, 0], "gap_m": 0}])

    def test_j2_hydrostatic_and_shear(self):
        E = 200e9
        nu = 0.3
        Y = 250e6
        mu = E / (2 * (1 + nu))
        r = j2_material_history(E, nu, Y, 0, [[0.001, 0.001, 0.001, 0, 0, 0], [0, 0, 0, 0.003, 0, 0]])
        self.assertAlmostEqual(r["history"][0]["von_mises_pa"], 0)
        self.assertAlmostEqual(r["history"][1]["von_mises_pa"] / Y, 1)
        self.assertAlmostEqual(r["history"][1]["stress_pa"][3] / Y, 1 / math.sqrt(3))
        self.assertAlmostEqual(
            r["history"][1]["equivalent_plastic_strain"], (2 * math.sqrt(3) * mu * 0.003 - Y) / (3 * mu)
        )

    def test_j2_unload_and_hardening(self):
        r = j2_material_history(**example("cad", "science.j2_material"))
        a, b, c = r["history"]
        self.assertEqual(a["equivalent_plastic_strain"], 0)
        self.assertGreater(b["equivalent_plastic_strain"], 0)
        self.assertEqual(c["equivalent_plastic_strain"], b["equivalent_plastic_strain"])
        self.assertEqual(c["dissipation_J_m3"], b["dissipation_J_m3"])
        self.assertLess(r["max_yield_excess_pa"], 1e-5)

    def test_registered(self):
        for sku in ("cad", "cam"):
            for op in (
                "cad.trimmed_patch",
                "cad.patch_intersection",
                "cad.sew_patches",
                "cad.boolean_partition",
                "science.elastic_contact",
                "science.j2_material",
            ):
                self.assertIsInstance(execute(sku, op, example(sku, op)), dict)
        self.assertIsInstance(execute("cam", "cam.adaptive_stock", example("cam", "cam.adaptive_stock")), dict)
