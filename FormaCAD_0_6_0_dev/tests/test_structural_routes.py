import unittest
from workbench.science import invoke, ROUTES
from workbench.structural_routes import IDS, PREFIX
from workbench.core import InputError


class StructuralTransfer(unittest.TestCase):
    def test_registry(self):
        self.assertGreaterEqual(len(IDS), 150)
        self.assertEqual(len(IDS), len(set(IDS)))
        self.assertTrue(all(PREFIX + k in ROUTES for k in IDS))
        self.assertNotIn(PREFIX + "upgrade_pipeline", ROUTES)
        result = invoke("structures.catalogue", {})["result"]
        self.assertEqual(len(result), len(IDS))

    def test_representative_nonlinear_and_continuum(self):
        for key in (
            "isoparametric",
            "nonlinear_mixed_structure",
            "hencky_material_path",
            "frictional_edge_contact",
            "finite_strain_phasefield",
        ):
            route = PREFIX + key
            params = invoke("structures.example", {"route": route})["result"]
            r = invoke(route, params)
            self.assertTrue(r["research_only"])
            self.assertEqual(len(r["source_sha256"]), 64)
            self.assertIsNotNone(r["result"])

    def test_api_both(self):
        from fastapi.testclient import TestClient
        from workbench.api import application

        route = PREFIX + "precision_solve"
        for product in ("cad", "cam"):
            client = TestClient(application(product))
            self.assertIn(route, client.get("/api/product").json()["source_routes"])
            ex = client.get("/api/solve/example/" + route)
            self.assertEqual(ex.status_code, 200)
            r = client.post("/api/solve", json={"route": route, "params": ex.json()})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["research_only"])
        with self.assertRaises(InputError):
            invoke(PREFIX + "upgrade_pipeline", {})


class EveryRoute(unittest.TestCase):
    def test_every_route_runs(self):
        """Each listed route runs with its own example, in this process, and returns plain data."""
        import contextlib, io
        from workbench.core import clean
        from workbench.structural_routes import entry

        slow = {"pinn_beam", "ifc_building_import"}
        for key in IDS:
            if key in slow or key == "local_genai":
                continue
            fn, _, _, _, example = entry(key)
            with self.subTest(key), contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNotNone(clean(fn(**(example or {}))))

    def test_missing_component_is_named(self):
        from importlib.util import find_spec
        from workbench.failures import OptionalComponentMissing

        if find_spec("transformers") is None:
            with self.assertRaisesRegex(OptionalComponentMissing, "transformers"):
                invoke(PREFIX + "local_genai", {"prompt": "Explain support reactions."})
