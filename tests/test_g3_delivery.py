"""Reject incomplete/tampered deliverables before any preparation is possible."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("delivery_check", ROOT / "scripts/check_g3_delivery.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_zip_path_escape_rejected_even_when_hash_is_pinned(self):
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "x") as output:
            output.writestr("../outside.py", b"source")
        with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
            check.check_archive(archive, check.sha(archive), {"../outside.py": dict(sha256="0" * 64)})
        self.assertFalse((self.root.parent / "outside.py").exists())

    def test_zip_content_tamper_rejected_with_valid_outer_hash(self):
        archive = self.root / "changed.zip"
        with zipfile.ZipFile(archive, "x") as output:
            output.writestr("source.py", b"changed")
        with self.assertRaisesRegex(ValueError, "member SHA/size differs"):
            check.check_archive(archive, check.sha(archive), {
                "source.py": dict(sha256=hashlib.sha256(b"original").hexdigest())})

    def test_zip_case_collision_rejected(self):
        archive = self.root / "collision.zip"
        with zipfile.ZipFile(archive, "x") as output:
            output.writestr("source.py", b"one")
            output.writestr("Source.py", b"two")
        with self.assertRaisesRegex(ValueError, "case-colliding"):
            check.check_archive(archive, check.sha(archive), {})

    def test_zip_symlink_rejected_without_following_target(self):
        archive = self.root / "symlink.zip"
        with zipfile.ZipFile(archive, "x") as output:
            item = zipfile.ZipInfo("source.py")
            item.external_attr = 0o120777 << 16
            output.writestr(item, b"../../outside.py")
        with self.assertRaisesRegex(ValueError, "Archive symlink"):
            check.check_archive(archive, check.sha(archive), {})

    def test_missing_source_and_wrong_model_are_reported_without_repair(self):
        (self.root / "weight").write_bytes(b"wrong")
        expected = hashlib.sha256(b"right").hexdigest()
        result = check.check_files(self.root, {"bound.py": dict(sha256=expected),
            "weight": dict(bytes=5, sha256=expected)})
        self.assertEqual(result, [dict(code="missing", path="bound.py"),
            dict(code="sha_mismatch", path="weight")])
        self.assertFalse((self.root / "bound.py").exists())
        self.assertEqual((self.root / "weight").read_bytes(), b"wrong")

    def test_python_probe_is_fixed_and_rejects_wrong_upstream_commit(self):
        python = self.root / "python.exe"
        python.touch()
        value = dict(python=[3, 11, 4], pillow_available=True, pillow_version="12.3.0", da3_commit="wrong")
        with patch.object(check.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(value)
            result = check.probe_python(python, "expected")
        self.assertEqual(result["state"], "failed")
        self.assertEqual(run.call_args.args[0], [str(python), "-I", "-B", "-c", check.PYTHON_PROBE])
        self.assertNotIn("shell", run.call_args.kwargs)

    def test_bad_metadata_pin_stops_before_python_probe(self):
        manifest = self.root / "manifest.json"
        manifest.write_text("{}")
        with patch.object(check, "probe_python") as probe:
            result = check.check_delivery(bundle=self.root / "bundle.zip", manifest=manifest,
                addon=self.root / "addon.zip", addon_receipt=self.root / "receipt.json",
                project_root=self.root, python=self.root / "python.exe", bundle_sha256="0" * 64,
                manifest_sha256="0" * 64, addon_sha256="0" * 64, addon_receipt_sha256="0" * 64)
        self.assertEqual(result["state"], "failed")
        self.assertEqual(result["issues"][0]["code"], "invalid_delivery")
        probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
