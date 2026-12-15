"""Source review archive scope, tamper detection and immutable destinations."""

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("source_bundle", ROOT / "scripts/build_g3_source_bundle.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class SourceBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "source project"
        self.root.mkdir()
        self.put("README.md", b"local source review\n")
        self.put("scripts/example.py", b"value = 1\n")

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def build(self, name="package"):
        with patch.object(bundle, "REQUIRED", {"README.md"}), patch.object(bundle, "git_snapshot",
                return_value=dict(head="baseline", entries=[], action="mock read-only Git")):
            return bundle.build(self.root, self.base / name, "baseline")

    def test_generated_data_environments_and_unknown_files_are_not_included(self):
        self.put("data/private.json", b"not source")
        self.put("scripts/.venv/secret.py", b"not source")
        self.put("scripts/.env", b"not source")
        self.put("scripts/unapproved.bin", b"not source")
        self.put("docs/experiments/results/history.json", b"not source")
        self.put(".github/private.config", b"not source")
        files, excluded = bundle.collect(self.root)
        self.assertEqual(set(files), {"README.md", "scripts/example.py"})
        self.assertIn("data/", excluded)
        self.assertIn("scripts/.venv/", excluded)
        self.assertIn("scripts/.env", excluded)
        self.assertIn("docs/experiments/results/", excluded)
        self.assertIn(".github/private.config", excluded)

    def test_only_declared_showcase_assets_and_static_fixtures_are_kept(self):
        self.put("docs/assets/showcase/comparison.png", b"declared figure")
        self.put("docs/assets/showcase/unapproved.png", b"unknown figure")
        self.put("tests/fixtures/example.json", b"{}")
        self.put("configs/README.md", b"declared configuration notes")
        files, excluded = bundle.collect(self.root)
        self.assertIn("docs/assets/showcase/comparison.png", files)
        self.assertIn("tests/fixtures/example.json", files)
        self.assertIn("configs/README.md", files)
        self.assertIn("docs/assets/showcase/unapproved.png", excluded)

    def test_catalog_outside_reference_is_rejected_without_reading_it(self):
        self.put("examples/acceptance/catalog.json", json.dumps(dict(schema="creator-acceptance-catalog-1",
            entries=[dict(path="../../outside.review.json", sha256="0" * 64)])).encode())
        with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
            bundle.collect(self.root)

    def test_large_allowlisted_source_fails_instead_of_silent_omission(self):
        self.put("scripts/large.py", b"x" * (bundle.MAX_FILE_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "exceeds 4 MiB"):
            bundle.collect(self.root)

    def test_build_is_deterministic_and_verifies_independent_extraction(self):
        first, second = self.build(), self.build("second")
        self.assertEqual(first["source_id"], second["source_id"])
        self.assertEqual(first["archive"]["sha256"], second["archive"]["sha256"])
        extracted = self.base / "extracted"
        with zipfile.ZipFile(self.base / "package/source-review.zip") as archive:
            archive.extractall(extracted)
        result = bundle.verify(self.base / "package/source-review.manifest.json",
            first["manifest"]["sha256"], self.base / "package/source-review.zip", extracted, self.root)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked_files"], 2)
        self.put("docs/later-acceptance-report.md", b"new report outside the frozen manifest")
        result = bundle.verify(self.base / "package/source-review.manifest.json",
            first["manifest"]["sha256"], self.base / "package/source-review.zip", extracted, self.root)
        self.assertTrue(result["passed"])

    def test_existing_output_and_changed_extracted_source_are_rejected(self):
        first = self.build()
        with self.assertRaisesRegex(ValueError, "immutable output"):
            self.build()
        self.put("scripts/example.py", b"value = 2\n")
        result = bundle.verify(self.base / "package/source-review.manifest.json",
            first["manifest"]["sha256"], self.base / "package/source-review.zip", self.root)
        self.assertFalse(result["passed"])
        self.assertEqual(result["issues"], [dict(path="scripts/example.py", issue="changed")])

    def test_verify_never_follows_parent_paths_in_manifest(self):
        with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
            bundle.check_tree(self.root, {"../outside": dict(bytes=0, sha256="0" * 64)})


if __name__ == "__main__":
    unittest.main()
