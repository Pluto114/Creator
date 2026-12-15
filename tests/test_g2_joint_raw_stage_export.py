"""Real joint-core to stage-export to JSON interface contracts."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import g2_joint_raw_stage_v2 as stage  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_joint_raw_association import IMAGE_CONFIG, fixture, hypotheses, refine  # noqa: E402


class JointRawStageExportContracts(unittest.TestCase):
    def roundtrip(self, value):
        parent = stage.ROOT / ".local/tmp"
        self.assertTrue(parent.resolve().is_relative_to(stage.ROOT.resolve()))
        with tempfile.TemporaryDirectory(dir=parent, prefix="joint-export-contract-") as temporary:
            folder = Path(temporary)
            self.assertTrue(folder.resolve().is_relative_to(parent.resolve()))
            path = folder / "artifact.json"
            exported = stage.export_diagnostics(value)
            stage.write(path, exported)
            restored = stage.read(path)
            self.assertEqual(restored, exported)
            return restored

    def test_real_converged_core_export_preserves_sources_views_lineage_and_integer_keys(self):
        source, views, observations, _ = fixture(selected=(0, 1))
        result = refine(source, views, observations)
        self.assertTrue(result["normalization_complete"])
        before = _sha256(result)
        restored = self.roundtrip(dict(refinement=result, gt_read=False))
        self.assertEqual(restored["nonfinite_diagnostic_fields"], [])
        saved = restored["refinement"]
        self.assertEqual(saved["source_sha256"], _sha256(source))
        self.assertEqual(saved["output_views_sha256"], _sha256(saved["views"]))
        self.assertEqual(saved["counts"], result["counts"])
        self.assertEqual(canonical_hash(saved["lineage"]), canonical_hash(result["lineage"]))
        for vi, original in enumerate(views):
            prefix = saved["views"][vi]["candidates"][:len(original["candidates"])]
            self.assertEqual(_sha256(prefix), saved["original_view_prefix_sha256"][vi])
            self.assertEqual(canonical_hash(prefix), canonical_hash(original["candidates"]))
        for ordinal, trajectory in enumerate(saved["trajectories"]):
            self.assertEqual(_sha256(trajectory["source_hypothesis"]), _sha256(hypotheses(source)[ordinal]))
            self.assertEqual(trajectory["terminal_state"], "fixed_point")
            last = trajectory["steps"][-1]
            self.assertEqual(last["input_raw_assignment"], last["output_raw_assignment"])
            for field in ("local_fits", "projected_lines", "projected_matches", "reprojection_residuals_px"):
                self.assertEqual(set(last[field]), {"0", "1", "2", "3"})
        self.assertEqual(_sha256(result), before)

    def test_real_fallback_and_nonfinite_diagnostic_paths_survive_actual_json_write(self):
        source, views, observations, _ = fixture()
        result = refine(source, views, observations, image_config={**IMAGE_CONFIG, "minimum_rows": 100})
        self.assertFalse(result["normalization_complete"])
        self.assertEqual(result["counts"]["fallback_reasons"], {"insufficient_support": 1})
        diagnostics = {0: dict(array=np.array([np.nan, np.inf, -np.inf, 3.]),
                               scalar=np.float64(np.nan), finite=np.float64(1.25))}
        payload = dict(refinement=result, probe=diagnostics, gt_read=False)
        restored = self.roundtrip(payload)
        saved = restored["refinement"]
        self.assertEqual(canonical_hash(saved["association"]["selected"]), canonical_hash(source["selected"]))
        self.assertEqual(canonical_hash(saved["views"]), canonical_hash(views))
        self.assertEqual(saved["source_sha256"], _sha256(source))
        self.assertEqual(saved["output_views_sha256"], _sha256(saved["views"]))
        self.assertEqual(restored["probe"]["0"], dict(array=[None, None, None, 3.], scalar=None, finite=1.25))
        self.assertEqual(restored["nonfinite_diagnostic_fields"],
                         ["$.probe.0.array[0]", "$.probe.0.array[1]", "$.probe.0.array[2]", "$.probe.0.scalar"])
        self.assertTrue(np.isnan(diagnostics[0]["array"][0]))
        self.assertTrue(np.isinf(diagnostics[0]["array"][1]))

    def test_json_key_collisions_and_unsupported_key_types_fail_without_mutation(self):
        for value in ({"nested": {0: "first", "0": "second"}}, {True: "bool"}, {(0, 1): "tuple"}):
            with self.subTest(value=value):
                before = copy.deepcopy(value)
                with self.assertRaises(ValueError):
                    stage.export_diagnostics(value)
                self.assertEqual(value, before)


if __name__ == "__main__":
    unittest.main()
