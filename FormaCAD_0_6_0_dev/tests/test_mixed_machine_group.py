import unittest
from collections import Counter
from itertools import combinations
import numpy as np
from workbench.core import InputError
from workbench.mixed_fem import mixed_structure
from workbench.tet_refinement import refine_tetrahedra
from workbench.channel_schedule import synchronized_channels
from workbench.sparse_compute import sparse_spd
from workbench.kinematic_joints import joint_motion
from workbench.mesh_contact import node_triangle_contact
from workbench.axis_optimization import collision_aware_ac
from workbench.operations import example, execute


class MixedMachineGroup(unittest.TestCase):
    def test_frame_reference(self):
        p = example("cad", "science.mixed_structure")
        r = mixed_structure(**p)
        self.assertAlmostEqual(r["displacement_m"][1, 1], 1000 / (3 * 200e9 * 1e-6))
        self.assertAlmostEqual(r["rotation_rad"]["1"][2], 1000 / (2 * 200e9 * 1e-6))
        self.assertAlmostEqual(r["reaction_force_N"][0, 1], -1000)
        self.assertAlmostEqual(r["reaction_moment_Nm"]["0"][2], -1000)
        p["elements"][0]["material"]["shear_area_y_m2"] = 0.001
        r = mixed_structure(**p)
        self.assertAlmostEqual(r["displacement_m"][1, 1], 1000 / (3 * 200e9 * 1e-6) + 1000 / (80e9 * 0.001))

    def test_mixed_frame_tet_translation(self):
        p = example("cad", "science.mixed_structure")
        p["nodes"] += [[2, 0, 0], [1, 1, 0], [1, 0, 1]]
        p["elements"].append({"kind": "tet", "nodes": [1, 2, 3, 4], "material": {"E_pa": 100e9, "nu": 0.25}})
        p["fixed"] += [{"node": i, "component": j} for i in (2, 3, 4) for j in range(3)]
        p["fixed"] += [{"node": 1, "component": j} for j in (1, 2, 3, 4, 5)]
        p["loads"] = [{"node": 1, "component": 0, "value": 1000}]
        r = mixed_structure(**p)
        # 3D tet node 1 gradient (-1,-1,-1), D11=120GPa, G=40GPa.
        self.assertAlmostEqual(r["displacement_m"][1, 0], 1000 / (2e9 + 200e9 / 6), places=14)
        self.assertLess(r["free_residual"], 1e-8)
        self.assertAlmostEqual(sum(e["strain_energy_J"] for e in r["element_results"]), r["strain_energy_J"])

    def test_membrane_affine_patch(self):
        p = {
            "nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "elements": [
                {"kind": "membrane", "nodes": [0, 1, 2], "material": {"E_pa": 100e9, "nu": 0.25, "thickness_m": 0.01}}
            ],
            "fixed": [
                {"node": i, "component": j, "value": 0.001 if i == 1 and j == 0 else 0}
                for i in range(3)
                for j in range(3)
            ],
            "loads": [],
        }
        r = mixed_structure(**p)
        s = r["element_results"][0]["stress_pa"]
        np.testing.assert_allclose(s, [100e9 * 0.001 / (1 - 0.25**2), 0.25 * 100e9 * 0.001 / (1 - 0.25**2), 0])

    def test_frame_mechanism_rejected(self):
        p = example("cad", "science.mixed_structure")
        p["fixed"] = p["fixed"][:1]
        with self.assertRaises(InputError):
            mixed_structure(**p)

    def test_tet_conforming_and_fields(self):
        p = example("cad", "science.tet_refinement")
        r = refine_tetrahedra(**p)
        self.assertTrue(r["all_marks_refined"])
        self.assertEqual(len(r["elements"]), 4)
        self.assertEqual(len(r["inserted_midpoints"]), 1)
        m = r["inserted_midpoints"][0]
        a, b = m["edge"]
        np.testing.assert_allclose(
            r["nodal_fields"]["temperature"][m["node"]],
            (np.array(p["nodal_fields"]["temperature"][a]) + p["nodal_fields"]["temperature"][b]) / 2,
        )
        counts = Counter(tuple(sorted(face)) for t in r["elements"] for face in combinations(t, 3))
        self.assertEqual(sum(n == 2 for n in counts.values()), 4)
        self.assertLess(r["max_relative_reference_volume_error"], 1e-12)

    def test_tet_budget_inversion(self):
        p = example("cad", "science.tet_refinement")
        r = refine_tetrahedra(**p, max_elements=2)
        self.assertFalse(r["all_marks_refined"])
        self.assertEqual(len(r["elements"]), 2)
        p["displacement_m"] = [[0, 0, 0] for _ in p["nodes"]]
        p["displacement_m"][3] = [0, 0, -2]
        with self.assertRaises(InputError):
            refine_tetrahedra(**p)

    def test_barrier_and_resource(self):
        p = example("cam", "cam.channel_sync")
        r = synchronized_channels(**p)
        rows = {x["id"]: x for x in r["operations"]}
        self.assertEqual(rows["sync1"]["start_s"], 3)
        self.assertEqual(rows["sync2"]["start_s"], 3)
        self.assertEqual(r["makespan_s"], 5)
        r = synchronized_channels(
            [
                {"id": "A", "operations": [{"id": "a", "duration_s": 2, "resources": ["shared"]}]},
                {"id": "B", "operations": [{"id": "b", "duration_s": 3, "resources": ["shared"]}]},
            ]
        )
        self.assertEqual(r["makespan_s"], 5)

    def test_channel_deadlock_and_conflict(self):
        with self.assertRaises(InputError):
            synchronized_channels(
                [
                    {
                        "id": "A",
                        "operations": [{"id": "a", "duration_s": 1, "after": ["b"]}, {"id": "b", "duration_s": 1}],
                    }
                ]
            )
        with self.assertRaises(InputError):
            synchronized_channels(
                [
                    {
                        "id": ch,
                        "operations": [{"id": ch, "duration_s": 1, "resources": ["spindle"], "start_group": "g"}],
                    }
                    for ch in ("A", "B")
                ]
            )

    def test_sparse_reference_and_budget(self):
        n = 200
        entries = [[i, i, 4] for i in range(n)]
        for i in range(n - 1):
            entries.extend([[i, i + 1, -1], [i + 1, i, -1]])
        rhs = [3] + [2] * (n - 2) + [3]
        r = sparse_spd(n, entries, rhs)
        self.assertTrue(r["converged"])
        np.testing.assert_allclose(r["solution"], np.ones(n), atol=1e-8)
        with self.assertRaises(InputError):
            sparse_spd(2, [[0, 0, 1], [1, 1, 1], [0, 1, 2], [1, 0, 2]], [1, 1])

    def test_gpu_explicit_backend(self):
        try:
            import cupy as cp

            available = cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            available = False
        if available:
            r = sparse_spd(2, [[0, 0, 2], [1, 1, 2]], [2, 4], backend="gpu")
            self.assertEqual(r["backend_executed"], "gpu")
            np.testing.assert_allclose(r["solution"], [1, 2])
        else:
            with self.assertRaises(InputError):
                sparse_spd(2, [[0, 0, 2], [1, 1, 2]], [2, 4], backend="gpu")

    def test_joint_loop(self):
        p = example("cad", "cad.joint_motion")
        r = joint_motion(**p)
        self.assertTrue(r["all_closures_pass"])
        self.assertAlmostEqual(r["positions"][1]["joint_coordinates"]["follow"], 10)
        self.assertEqual(r["positions"][1]["remaining_passive_dof"], 0)
        p["joints"][1]["limits"] = [0, 4]
        r = joint_motion(**p)
        self.assertFalse(r["all_closures_pass"])

    def test_joint_rotation_composition(self):
        p = {
            "joints": [
                {
                    "id": "r",
                    "parent": "ground",
                    "child": "arm",
                    "kind": "revolute",
                    "axis": [0, 0, 1],
                    "limits": [-180, 180],
                    "child_frame": {"translation_mm": [-5, 0, 0]},
                }
            ],
            "closure_constraints": [],
            "driver_history": [{"r": 90}],
        }
        r = joint_motion(**p)
        np.testing.assert_allclose(r["positions"][0]["body_frames"]["arm"][:3, 3], [0, 5, 0], atol=1e-12)

    def test_contact_force_moment(self):
        r = node_triangle_contact(**example("cad", "science.node_triangle_contact"))
        np.testing.assert_allclose(r["slave_forces_N"], [[0, 0, 10], [0, 0, 0]])
        np.testing.assert_allclose(r["master_forces_N"][:, 2], [-6, -2, -2])
        self.assertLess(r["net_force_error_N"], 1e-10)
        self.assertLess(r["net_moment_error_Nm"], 1e-10)

    def test_contact_edge_unresolved(self):
        p = example("cad", "science.node_triangle_contact")
        p["slave_points"] = [[0.5, 0.5, -0.01], [2, 2, -0.01]]
        r = node_triangle_contact(**p)
        self.assertEqual(r["unresolved_count"], 2)
        np.testing.assert_allclose(r["slave_forces_N"], 0)

    def test_axis_alternate_and_blocked(self):
        p = example("cam", "cam.collision_aware_ac")
        r = collision_aware_ac(**p)
        self.assertTrue(r["feasible"])
        self.assertEqual(r["candidate_indices"], [1, 1])
        self.assertGreater(r["rejected_edges"], 0)
        for w in p["waypoints"]:
            w["candidates_deg"] = [[0, 0]]
        self.assertFalse(collision_aware_ac(**p)["feasible"])

    def test_registered(self):
        for sku in ("cad", "cam"):
            names = [
                "science.mixed_structure",
                "science.tet_refinement",
                "science.sparse_spd",
                "science.node_triangle_contact",
            ]
            names += ["cad.joint_motion"] if sku == "cad" else ["cam.channel_sync", "cam.collision_aware_ac"]
            for op in names:
                self.assertIsInstance(execute(sku, op, example(sku, op)), dict)
