"""Analytic and adverse-input regression coverage of advanced workbench commands."""

import copy
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workbench import design, direct, fabrication, fea, intelligence, manufacturing, nc, operations
from workbench.core import InputError, ConflictError
from workbench.pdm import PDM


class Workflows(unittest.TestCase):
    def test_all_registered_examples(self):
        for operation in operations.OPS:
            with self.subTest(operation=operation.id):
                product = operation.products[0]
                self.assertIsInstance(
                    operations.execute(product, operation.id, operations.example(product, operation.id)), dict
                )

    def test_product_scope(self):
        with self.assertRaises(InputError):
            operations.example("cad", "cam.nc_parse")
        with self.assertRaises(InputError):
            operations.execute("cad", "cad.sheet_bend", {"unexpected": 1})


class NC(unittest.TestCase):
    def test_units_and_incremental(self):
        p = "G20 G90 G17 G94\nT1 M6 S1200 M3\nG0 X1 Z1\nG91 G1 X.5 F2\nM5 M30"
        result = nc.interpret(p)
        self.assertAlmostEqual(result["final"][0], 38.1)
        self.assertAlmostEqual(result["motions"][-1]["feed_mm_min"], 50.8)

    def test_arc(self):
        result = nc.interpret(operations._nc())
        arc = [m for m in result["motions"] if m["arc_error_bound_mm"]]
        self.assertGreater(len(arc), 4)
        length = sum(math.dist(m["start"][:3], m["end"][:3]) for m in arc)
        self.assertAlmostEqual(length, 5 * math.pi, delta=0.05)
        with self.assertRaises(InputError):
            nc.interpret("G81 X10\nM30")
        with self.assertRaises(InputError):
            nc.interpret("G90 G91 G0 X10\nM30")

    def test_fixture_and_unknown_tool(self):
        params = operations.example("cam", "cam.nc_verify")
        params["fixtures"] = [[[9, -1, 0], [11, 1, 4]]]
        self.assertFalse(nc.verify(**params)["screen_pass"])
        params["tools"] = {}
        self.assertIn("unknown_tool_envelope", {v["code"] for v in nc.verify(**params)["issues"]})


class Geometry(unittest.TestCase):
    def test_direct_edit_holes(self):
        params = operations.example("cad", "cad.pushpull")
        result = direct.move_planar_face(**params)
        self.assertAlmostEqual(result["edited_volume_mm3"], 1400, places=5)
        holes = direct.recognize_holes(document=operations._bored())["holes"]
        self.assertEqual(len(holes), 1)
        self.assertAlmostEqual(holes[0]["diameter_mm"], 4)

    def test_bend_allowance(self):
        out = design.single_bend(20, 30, 40, 2, 3, k_factor=0.33)
        self.assertAlmostEqual(out["flat_length_mm"], 70 + math.pi / 2 * 3.66)
        with self.assertRaises(InputError):
            design.single_bend(20, 30, 40, -2, 3)

    def test_partial_mates(self):
        out = design.constrained_assembly(**operations.example("cad", "cad.assembly_mates"))
        self.assertTrue(out["mate_pass"])
        self.assertEqual(out["remaining_dof"], 3)
        self.assertTrue(out["clearance_pass"])

    def test_fabrication_volume(self):
        out = fabrication.slice_model(operations._bored(), 1, 0.5)
        self.assertEqual(out["layer_count"], 5)
        self.assertLess(out["relative_volume_error"], 0.002)
        self.assertFalse(out["qualified_for_machine"])

    def test_stock_reproducibility(self):
        args = operations._exact()
        out = manufacturing.exact_stock(**args)
        self.assertTrue(out["overcut_pass"])
        altered = copy.deepcopy(args)
        # Replace the digest independently of motion-vector representation.
        altered["plan"]["job_sha256"] = "f" * 64
        with self.assertRaises(InputError):
            manufacturing.exact_stock(**altered)

    def test_kinematics_and_registration(self):
        out = manufacturing.indexed_kinematics(
            [{"tcp": [1, 2, 3], "axis": [0, 1, 0]}], 40, {"A": [-10, 10], "C": [-360, 360]}
        )
        self.assertFalse(out["feasible"])
        out = manufacturing.probing([[0, 0, 0], [10, 0, 0], [0, 10, 0]], [[1, 2, 3], [11, 2, 3], [1, 12, 3]])
        np.testing.assert_allclose(out["translation_mm"], [1, 2, 3], atol=1e-10)
        self.assertLess(out["rms_mm"], 1e-10)


class FiniteElements(unittest.TestCase):
    def test_linear_displacement(self):
        args = operations._fea()
        result = fea.linear(**args)
        E = args["E"]
        nu = args["nu"]
        modulus = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
        self.assertAlmostEqual(result["displacement_m"][1][0], 6000 / modulus, places=15)
        self.assertLess(result["equilibrium_residual_N"], 1e-9)
        nl = fea.nonlinear(**args, steps=2)
        self.assertTrue(nl["converged"])
        np.testing.assert_allclose(nl["displacement_m"], result["displacement_m"], rtol=1e-5, atol=1e-13)

    def test_heat_patch(self):
        out = fea.thermal(**operations._thermal())
        np.testing.assert_allclose(out["heat_flux_W_m2"], [[-100, 0, 0]], atol=1e-8)

    def test_transient_and_modes(self):
        args = operations._thermal()
        args.update(
            fixed=[{"node": 0, "value": 400}, {"node": 2, "value": 300}, {"node": 3, "value": 300}],
            capacity=1,
            initial=[300] * 4,
            dt=0.1,
            steps=10,
        )
        out = fea.thermal(**args)
        self.assertGreater(out["temperature_K"][1], 300)
        self.assertLess(out["temperature_K"][1], 400)
        args = operations._fea()
        out = fea.linear(**args, density=7850, modes=1)
        self.assertGreater(out["frequencies_Hz"][0], 0)

    def test_invalid_mesh(self):
        args = operations._fea()
        args["elements"] = [[0, 1, 2, 2]]
        with self.assertRaises(InputError):
            fea.linear(**args)


class Intelligence(unittest.TestCase):
    def test_layer_specific_training(self):
        for layer in intelligence.LAYERS:
            with self.subTest(layer=layer.id):
                rows = []
                for i in range(60):
                    row = {k: float(i + j) for j, k in enumerate(layer.features)}
                    row[layer.target] = float(2 * i + 1) if layer.task == "regression" else str(i % 2)
                    rows.append(row)
                args = dict(
                    layer=layer.id,
                    observations=rows,
                    queries=[rows[14]],
                    provenance="synthetic analytic test data",
                    validation="chronological",
                    algorithm="ridge" if layer.task == "regression" else "logistic",
                )
                self.assertFalse(intelligence.predict(**args)["used_ml"])
                result = intelligence.predict(**args, consent=True)
                self.assertFalse(result["promoted"])
                self.assertEqual(result["holdout_rows"], 15)
                self.assertEqual(len(result["predictions"]), 1)
                self.assertTrue(intelligence.anomaly(layer.id, rows, [rows[14]], "synthetic test", True)["used_ml"])

    def test_group_validation(self):
        args = operations._ml()
        args.update(consent=True, validation="grouped", groups=[1] * 40)
        with self.assertRaises(InputError):
            intelligence.predict(**args)


class Lifecycle(unittest.TestCase):
    def test_immutable_revision_and_release(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CADCAM_REVIEW_TOKEN": "test-token"}):
            store = PDM(os.path.join(tmp, "pdm.sqlite"))
            a = store.new_revision("cad", {"size": 1})
            dep = {k: a[k] for k in ("id", "revision", "sha256")}
            b = store.new_revision("cam", {"operation": 1}, [dep])
            store.transition(b["id"], 1, "review")
            with self.assertRaises(InputError):
                store.transition(b["id"], 1, "released", "test-token", "a" * 64)
            store.transition(a["id"], 1, "review")
            with self.assertRaises(InputError):
                store.transition(a["id"], 1, "released", "wrong", "a" * 64)
            store.transition(a["id"], 1, "released", "test-token", "a" * 64)
            store.transition(b["id"], 1, "released", "test-token", "b" * 64)
            self.assertEqual(len(store.impact(a["id"], 1)), 1)
            store.new_revision("cad", {"size": 2}, artifact_id=a["id"], expected=1)
            self.assertEqual(store.get(a["id"], 1)["data"]["size"], 1)
            with self.assertRaises(ConflictError):
                store.new_revision("cad", {}, artifact_id=a["id"], expected=1)
            self.assertTrue(store.audit_check()["valid"])


class API(unittest.TestCase):
    def test_workflow_http_and_lifecycle(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CADCAM_DATA_DIR": tmp}):
            client = TestClient(application("cad"))
            self.assertGreaterEqual(len(client.get("/api/workflows").json()), 10)
            p = client.get("/api/workflows/cad.sheet_bend/example").json()
            self.assertEqual(client.post("/api/workflows/cad.sheet_bend", json=p).status_code, 200)
            self.assertEqual(client.post("/api/workflows/cam.nc_parse", json={}).status_code, 422)
            self.assertEqual(len(client.get("/api/ai/layers").json()), 14)
            self.assertEqual(
                client.post("/api/pdm/revision", json={"kind": "cad", "data": operations._box()}).status_code, 200
            )
            self.assertTrue(client.get("/api/pdm/audit").json()["valid"])


class ProductionAndMetrology(unittest.TestCase):
    def test_jobshop_exact(self):
        from workbench.planning import job_shop

        p = operations.example("cam", "or.job_shop")
        result = job_shop(**p)
        self.assertTrue(result["feasible"])
        self.assertAlmostEqual(result["makespan_h"], 3)
        result = job_shop(**p, machine_calendars={"M1": [[0, 3]]})
        self.assertTrue(result["feasible"])
        self.assertGreaterEqual(result["makespan_h"], 6)

    def test_blend(self):
        from workbench.planning import material_blend

        p = operations.example("cam", "or.material_blend")
        result = material_blend(**p)
        self.assertTrue(result["optimal"])
        self.assertAlmostEqual(result["cost"], 150)
        self.assertAlmostEqual(result["composition"]["X"], 0.5)

    def test_exact_cylinder(self):
        from workbench.metrology import cylinder_fit

        out = cylinder_fit(**operations.example("cam", "quality.cylinder"))
        self.assertAlmostEqual(out["diameter_mm"], 10, places=8)
        self.assertLess(out["rms_mm"], 1e-8)

    def test_stack(self):
        from workbench.metrology import tolerance_stack

        p = operations.example("cam", "quality.tolerance_stack")
        p["correlation"] = [[1, 1], [1, 1]]
        out = tolerance_stack(**p)
        self.assertAlmostEqual(out["rss_correlated_sigma"], 0, places=8)
        self.assertTrue(out["worst_case_pass"])


class MeshAndDynamics(unittest.TestCase):
    def test_block_volume_boundary_pressure(self):
        from workbench.meshing import block_mesh, boundary_facets, surface_load

        mesh = block_mesh(operations._box(), [2, 3, 4])
        self.assertEqual(mesh["element_count"], 144)
        b = boundary_facets(mesh["nodes"], mesh["elements"])
        self.assertAlmostEqual(b["volume_m3"], 1000e-9, places=16)
        self.assertAlmostEqual(b["surface_area_m2"], 700e-6, places=14)
        r = surface_load(mesh["nodes"], mesh["elements"], mesh["boundaries"]["xmax"], pressure_pa=1e6)
        np.testing.assert_allclose(r["total_force_N"], [-50, 0, 0], atol=1e-8)
        with self.assertRaises(InputError):
            block_mesh(operations._bored(), [2, 2, 2])

    def test_transient_energy(self):
        from workbench.dynamics import transient

        p = operations.example("cad", "science.transient")
        p["loads"] = []
        p["initial_displacement"] = [[0, 0, 0], [1e-6, 0, 0], [0, 0, 0], [0, 0, 0]]
        r = transient(**p)
        e = r["history"][0]["total_mechanical_energy_J"]
        self.assertGreater(e, 0)
        self.assertLess(max(abs(h["energy_balance_error_J"]) for h in r["history"]) / e, 1e-8)


class StoredModels(unittest.TestCase):
    def test_industrial_bio_model_and_refusal(self):
        from workbench.science import invoke

        self.assertEqual(invoke("models.solve", {"model_id": "BIO-17401"})["result"]["model"]["id"], "BIO-17401")
        with self.assertRaises(InputError):
            invoke("models.solve", {"model_id": "BIO-00001"})
        with self.assertRaises(InputError):
            invoke("models.solve", {"model_id": "BIO-17401", "upgraded": True})

    def test_analytic_values(self):
        from workbench.science import invoke
        from workbench.route_examples import ROUTE_EXAMPLES

        r = invoke("engineering.weld_cooling", ROUTE_EXAMPLES["engineering.weld_cooling"][1])
        self.assertAlmostEqual(r["result"]["t85"], 1e6 / (2 * math.pi * 40) * (1 / 480 - 1 / 780))
        r = invoke("engineering.viscoelastic", ROUTE_EXAMPLES["engineering.viscoelastic"][1])
        self.assertAlmostEqual(r["result"][0], 3e6)
        self.assertGreater(r["result"][0], r["result"][-1])


class ProjectionAndGouge(unittest.TestCase):
    def test_orthographic_exact_extents(self):
        from workbench.projection import project, drawing_sheet
        import base64, io, ezdxf

        out = project(operations._box(), ["front", "top", "right"])
        dims = {v["name"]: v["dimensions_mm"] for v in out["views"]}
        self.assertAlmostEqual(dims["front"]["width"], 20)
        self.assertAlmostEqual(dims["front"]["height"], 5)
        self.assertAlmostEqual(dims["top"]["height"], 10)
        data = drawing_sheet(operations._bored(), ["top", "front"])
        doc = ezdxf.read(io.StringIO(base64.b64decode(data["dxf_base64"]).decode()))
        self.assertGreater(len(doc.modelspace()), 10)

    def test_continuous_pocket_boundary(self):
        from workbench.cam import verify_pocket_segment

        poly = [(0, 0), (10, 0), (10, 10), (5.01, 10), (5.01, 4), (4.99, 4), (4.99, 10), (0, 10)]
        self.assertFalse(verify_pocket_segment((2, 8), (8, 8), poly, 0.1))
        self.assertTrue(verify_pocket_segment((2, 2), (8, 2), poly, 0.1))

    def test_ball_segment_gouge(self):
        from workbench.gouge import ball_gouge

        r = ball_gouge(operations._box(), [[-5, 5, 4], [25, 5, 4]], 1)
        self.assertEqual(r["gouge_segments"], 1)
        r = ball_gouge(operations._box(), [[0, 5, 8], [20, 5, 8]], 2)
        self.assertTrue(r["separation_screen_pass"])


class EntitySketch(unittest.TestCase):
    def test_circle_and_profile(self):
        from workbench.sketch import solve, extrude_profile

        p = operations.example("cad", "cad.entity_sketch")
        r = solve(**p)
        self.assertEqual(r["remaining_dof"], 0)
        self.assertTrue(r["constraint_pass"])
        self.assertAlmostEqual(r["entities"][0]["radius"], 4)
        out = extrude_profile(**operations.example("cad", "cad.sketch_extrusion"))
        self.assertAlmostEqual(out["properties"]["volume_mm3"], math.pi * (25 - 4) * 10, places=8)

    def test_arc_coincident_and_tangency(self):
        from workbench.sketch import solve

        entities = [
            {"id": "a", "kind": "arc", "center": [0, 0], "radius": 5, "start_deg": 0, "sweep_deg": 90},
            {"id": "l", "kind": "line", "start": [5, 0], "end": [5, 3]},
        ]
        constraints = [
            {"kind": "fix_point", "a": {"entity": "a", "point": "center"}, "value": [0, 0]},
            {"kind": "radius", "entity": "a", "value": 5},
            {"kind": "coincident", "a": {"entity": "a", "point": "start"}, "b": {"entity": "l", "point": "start"}},
            {"kind": "vertical", "entity": "l"},
            {"kind": "length", "entity": "l", "value": 3},
            {"kind": "line_tangent", "line": "l", "circle": "a", "side": 1},
        ]
        self.assertTrue(solve(entities, constraints)["constraint_pass"])


class NamedRoutes(unittest.TestCase):
    def test_every_example(self):
        from workbench.route_examples import ROUTE_EXAMPLES
        from workbench.science import invoke

        for key, (_, params) in ROUTE_EXAMPLES.items():
            with self.subTest(route=key):
                result = invoke(key, params)
                self.assertEqual(result["route"], key)
                self.assertEqual(len(result["source_sha256"]), 64)
                self.assertTrue(result["research_only"])


class CandidateDesign(unittest.TestCase):
    def test_default_and_pareto_country_guard(self):
        from workbench.optimization import design_space

        p = operations.example("cad", "or.design_space")
        default = design_space(**p)
        self.assertEqual(default["status"], "conventional_default")
        p["consent"] = True
        result = design_space(**p)
        self.assertGreater(result["feasible_count"], 0)
        self.assertTrue(all(not x["all_country_reviews_pass"] and not x["promoted"] for x in result["pareto"]))
        self.assertFalse(result["promoted"])


if __name__ == "__main__":
    unittest.main()
