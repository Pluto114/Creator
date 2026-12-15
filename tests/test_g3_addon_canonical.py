"""Canonical ZIP bytes across native and simulated Unix creator defaults."""

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("canonical_addon", ROOT / "scripts/build_g3_addon_canonical.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CanonicalAddonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def test_both_frozen_archives_match_native_and_simulated_linux_defaults(self):
        original = zipfile.ZipInfo
        for version, declaration in module.BUILDERS.items():
            for simulated in (False, True):
                with self.subTest(version=version, simulated_linux=simulated):
                    path = self.output / (version + ("-linux" if simulated else "-native") + ".zip")
                    platform = "linux" if simulated else zipfile.sys.platform
                    with patch.object(zipfile.sys, "platform", platform):
                        if simulated:
                            self.assertEqual(original("probe").create_system, 3)
                        result = module.build(version=version, examples=ROOT / "examples/acceptance", output=path)
                    self.assertEqual(result["zip_sha256"], declaration["archive_sha256"])
                    self.assertIs(zipfile.ZipInfo, original)
                    with zipfile.ZipFile(path) as archive:
                        self.assertTrue(all(item.create_system == 0 for item in archive.infolist()))
                    receipt = json.loads(path.with_suffix(".canonical.json").read_text())
                    self.assertTrue(receipt["passed"])
                    self.assertEqual(receipt["builder"]["sha256"], declaration["source_sha256"])

    def test_original_zipinfo_is_restored_when_frozen_builder_raises(self):
        original = zipfile.ZipInfo
        with self.assertRaises((OSError, ValueError)):
            module.build(version="0.4.0", examples=self.output / "missing-examples", output=self.output / "failed.zip")
        self.assertIs(zipfile.ZipInfo, original)

    def test_existing_output_is_never_replaced(self):
        path = self.output / "existing.zip"
        path.write_bytes(b"keep existing output")
        with self.assertRaisesRegex(ValueError, "immutable"):
            module.build(version="0.4.0", examples=ROOT / "examples/acceptance", output=path)
        self.assertEqual(path.read_bytes(), b"keep existing output")


if __name__ == "__main__":
    unittest.main()
