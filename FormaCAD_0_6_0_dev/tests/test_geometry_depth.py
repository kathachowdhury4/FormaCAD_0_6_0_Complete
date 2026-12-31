import unittest
from workbench.operations import example, execute
from workbench.geometry_depth import face_correspondence, polygon_nesting
from workbench.core import InputError


class GeometryDepth(unittest.TestCase):
    def test_identical_correspondence(self):
        p = example("cad", "cad.face_correspondence")["before"]
        r = face_correspondence(p, p)
        self.assertTrue(r["all_resolved"])
        self.assertEqual(len(r["matches"]), 6)
        self.assertTrue(all(x["exact_signature"] for x in r["matches"]))

    def test_changed_correspondence(self):
        r = execute("cad", "cad.face_correspondence", example("cad", "cad.face_correspondence"))
        self.assertFalse(r["all_resolved"])
        self.assertTrue(r["unmatched_after"])

    def test_flat_surface(self):
        r = execute("cam", "cam.surface_ball_raster", example("cam", "cam.surface_ball_raster"))
        self.assertTrue(r["local_sample_screen_pass"])
        self.assertFalse(r["release_authorized"])
        self.assertEqual(len(r["passes"]), 5)
        for line in r["passes"]:
            for p in line:
                self.assertAlmostEqual(p["ball_center_mm"][2], 1)

    def test_polygon_nesting(self):
        r = execute("cam", "cam.polygon_nesting", example("cam", "cam.polygon_nesting"))
        self.assertTrue(r["all_placed"])
        self.assertEqual(len(r["placements"]), 3)
        self.assertAlmostEqual(r["utilization"], 3 * 80 / 1600)
        from cadquery import Face, Wire, Vector

        faces = [
            Face.makeFromWires(Wire.makePolygon([Vector(x, y, 0) for x, y in p["outline_mm"]], close=True))
            for p in r["placements"]
        ]
        for i, a in enumerate(faces):
            for b in faces[i + 1 :]:
                self.assertGreaterEqual(a.distance(b), 1 - 1e-7)
                self.assertLessEqual(a.intersect(b).Area(), 1e-8)

    def test_invalid_polygon(self):
        with self.assertRaises(InputError):
            polygon_nesting([20, 20], [{"id": "a", "polygon": [[0, 0], [5, 5], [0, 5], [5, 0]]}], 1, 1)
