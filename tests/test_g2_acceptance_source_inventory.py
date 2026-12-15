"""Source enumeration regression with the installed torch runtime namespaces."""
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_g2_acceptance_replay_v2 as runner  # noqa: E402
import torch  # noqa: E402


class SourceInventoryContracts(unittest.TestCase):
    def config(self):
        return runner.read(runner.CONFIG)

    def test_actual_installed_torch_inventory_freezes_only_real_files(self):
        self.assertIs(sys.modules["torch.ops"], torch.ops)
        self.assertIs(sys.modules["torch.classes"], torch.classes)
        for name, filename in runner.TORCH_RUNTIME_PSEUDO_FILES.items():
            module = sys.modules[name]
            self.assertEqual(module.__file__, filename)
            self.assertIsNone(getattr(getattr(module, "__spec__", None), "origin", None))
        paths = runner.source_paths(self.config())
        self.assertTrue(all(path.is_file() and path.is_relative_to(ROOT) for path in paths))
        self.assertNotIn(ROOT / "_classes.py", paths)
        self.assertNotIn(ROOT / "_ops.py", paths)
        self.assertIn(Path(runner.__file__).resolve(), paths)
        self.assertIn(Path(__file__).resolve(), paths)
        print(json.dumps(dict(actual_source_count=len(paths), installed_torch_version=torch.__version__,
            skipped_runtime_pseudo_modules=runner.TORCH_RUNTIME_PSEUDO_FILES, prepare_calls=0, model_runs=0)))

    def test_unknown_missing_source_is_not_silently_ignored(self):
        missing = ROOT / "missing_unknown_source_inventory_contract.py"
        module = types.ModuleType("source_inventory_missing_contract")
        module.__file__ = str(missing)
        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaisesRegex(ValueError, "missing_unknown_source_inventory_contract"):
                runner.source_paths(self.config())

    def test_known_pseudo_module_identity_drift_is_rejected(self):
        module = types.ModuleType("torch.ops")
        module.__file__ = "unconfirmed_runtime_placeholder.py"
        with patch.dict(sys.modules, {"torch.ops": module}):
            with self.assertRaisesRegex(ValueError, "pseudo-module identity changed: torch.ops"):
                runner.source_paths(self.config())


if __name__ == "__main__":
    unittest.main(verbosity=2)
