"""The product is sold on its own: all model code is inside, and no other product is named or needed."""

import ast
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OTHER = re.compile(
    r"structuralab|biolife|mselect|cfd_engg|cfd_v169|\bvendor/|from vendor|other product|sister product", re.I
)
OWN = {"kernels", "workbench", "main"}


class Independence(unittest.TestCase):
    def test_no_other_product_is_named(self):
        for folder, pattern in (("kernels", "*.py"), ("workbench", "*.py"), ("ui/src", "*.jsx"), ("docs", "*.md")):
            for path in (ROOT / folder).rglob(pattern):
                hit = OTHER.search(path.read_text(encoding="utf-8"))
                self.assertIsNone(hit, f"{path.relative_to(ROOT)}: {hit and hit.group()}")

    def test_no_bundled_product_folder(self):
        self.assertFalse((ROOT / "vendor").exists())

    def test_every_import_is_own_code_or_a_declared_library(self):
        declared = re.findall(r"^([A-Za-z0-9_-]+)", (ROOT / "requirements.txt").read_text(), re.M)
        names = {
            "scikit-learn": "sklearn",
            "opencv-python": "cv2",
            "cadquery-ocp": "OCP",
            "pynacl": "nacl",
            "pillow": "PIL",
        }
        allowed = (
            OWN
            | set(sys.stdlib_module_names)
            | {names.get(d.lower(), d.lower().replace("-", "_")) for d in declared}
            | {"OCP"}
        )
        # used only when the user has installed them; each has a clear refusal
        optional = {
            "torch",
            "xgboost",
            "lightgbm",
            "catboost",
            "transformers",
            "mpi4py",
            "openseespy",
            "cupy",
            "cupyx",
            "ifcopenshell",
        }
        missing = {}
        for path in [*(ROOT / "kernels").rglob("*.py"), *(ROOT / "workbench").rglob("*.py")]:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                found = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module]
                    if isinstance(node, ast.ImportFrom) and not node.level
                    else []
                )
                for name in found:
                    top = name.split(".")[0]
                    if top not in allowed and top not in optional:
                        missing.setdefault(top, path.name)
        self.assertEqual(missing, {})

    def test_worker_starts_from_an_empty_folder(self):
        code = "import sys;sys.path.insert(0,sys.argv[1]);from workbench.science import invoke;print(invoke('models.solve',{'model_id':'MATH-001-01'})['result']['core']['verified'])"
        done = subprocess.run(
            [sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, cwd="/", timeout=120
        )
        self.assertEqual(done.stdout.strip(), "True", done.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
