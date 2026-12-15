"""Small assembly contracts; no reconstruction, real source reads or scoring."""

import copy
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_g2_balanced_seed_axis as runner  # noqa: E402


def original():
    return dict(process_res=504, case_id="r01", variant="base", fraction=.0025,
        repeat=0, graph=dict(segments=[]), pre_unified_graph=dict(state="complete"),
        pre_admission_graph=dict(state="complete"), unified_input_binding=dict(route="passthrough"),
        unified_route="passthrough", error=None, native_segments=[], reader_elapsed_seconds=17.)


class BalancedRunnerTests(unittest.TestCase):
    def test_only_graph_and_receipt_change_and_exact_cache_still_verifies(self):
        row, cache, counts = original(), {}, Counter()
        frozen = copy.deepcopy(row)
        restored = Mock()
        restored.restore.return_value = dict(pre_admission_graph=row["pre_admission_graph"],
            seed_points=None, actual_points=None, local_context=None)
        with patch.object(runner.method, "input_binding", return_value={"new": True}), \
                patch.object(runner.method, "refine_graph", return_value={"new_graph": True}) as refine:
            first = runner.replay_row(row, "parent", "normal", restored, cache, counts)
            second = runner.replay_row(row, "strategy", "normal", restored, cache, counts)
        self.assertEqual(row, frozen)
        for output in (first, second):
            projection = {k: v for k, v in output.items() if k not in ("graph", "balanced_replay")}
            self.assertEqual(projection, {k: v for k, v in row.items() if k != "graph"})
        self.assertEqual(refine.call_count, 1)
        self.assertEqual(restored.restore.call_count, 2)
        self.assertEqual(counts["fresh_refiner_calls"], 1)
        self.assertEqual(counts["exact_same_input_reuses"], 1)
        self.assertEqual(second["balanced_replay"]["refiner_elapsed_seconds"], 0.)

    def test_failed_refiner_is_retained_and_never_retried(self):
        row, cache, counts = original(), {}, Counter()
        restored = Mock()
        restored.restore.return_value = dict(pre_admission_graph=row["pre_admission_graph"],
            seed_points=None, actual_points=None, local_context=None)
        with patch.object(runner.method, "input_binding", return_value={}), \
                patch.object(runner.method, "refine_graph", side_effect=ValueError("bad input")) as refine:
            outputs = [runner.replay_row(row, track, "normal", restored, cache, counts)
                       for track in ("parent", "strategy")]
        self.assertEqual(refine.call_count, 1)
        self.assertTrue(all(output["graph"] is None and output["error"] for output in outputs))
        self.assertEqual(counts["failed_rows"], 2)

    def test_profiler_counts_failed_call_and_restores_previous_profiler(self):
        def failed_fit():
            raise ValueError("synthetic failed fit")

        counts, previous = Counter(), sys.getprofile()
        with patch.object(runner.line_controls, "fit_line_tls", failed_fit), \
                patch.object(runner.method, "refine_graph", side_effect=lambda *a, **k: failed_fit()):
            with self.assertRaises(ValueError):
                runner.profiled_refine({}, {}, {}, counts)
        self.assertEqual(counts["tls_fit_calls"], 1)
        self.assertIs(sys.getprofile(), previous)

    def test_changed_live_inputs_after_refiner_fail_explicitly(self):
        row, cache, counts = original(), {}, Counter()
        restored = Mock()
        restored.restore.return_value = dict(pre_admission_graph=row["pre_admission_graph"],
            seed_points=None, actual_points=None, local_context=None)
        with patch.object(runner.method, "input_binding", side_effect=[{"before": True}, {"after": True}]), \
                patch.object(runner.method, "refine_graph", return_value={"new_graph": True}):
            result = runner.replay_row(row, "parent", "normal", restored, cache, counts)
        self.assertIsNone(result["graph"])
        self.assertIn("mutated", result["error"])

    def test_every_planned_failed_slot_exists(self):
        rows = [row for resolution in (504, 756) for case in runner.CASES
                for track in ("parent", "strategy")
                for row in runner.failed_rows(resolution, case, track, "unavailable")]
        keys = {(r["process_res"], r["case_id"], r["variant"], r["fraction"],
                 r["balanced_replay"]["track"]) for r in rows}
        self.assertEqual(len(rows), 240)
        self.assertEqual(len(keys), 240)
        self.assertTrue(all(r["graph"] is None and r["error"] for r in rows))

    def test_guard_blocks_targets_scores_and_native_payload(self):
        for path in ("data/eval_gt/a.json", "data/evaluation/a.json", "data/a/evaluation.json",
                     "data/a/generation-checks.json", "data/a/native-flow.json",
                     "data/a/native-flow.json.gz", "data/rendered-rgb/pic.png"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                runner.normal_guard("open", (str(ROOT / path), "r", 0))
        for path in ("context.json", "rgb.json", "native-inputs.json", "depth/prediction.npz"):
            runner.normal_guard("open", (str(ROOT / path), "r", 0))

    def test_output_binding_detects_tamper(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            folder = Path(temporary)
            for name in ("normal.json", "case-evidence.json"):
                runner.write(folder / name, {"state": "complete"})
            binding = runner.bind_output_files(folder)
            self.assertTrue(runner.verify_output_binding(folder, binding))
            (folder / "normal.json").write_text(json.dumps({"state": "changed"}))
            with self.assertRaises(ValueError):
                runner.verify_output_binding(folder, binding)

    def test_fixed_configuration_rejects_changed_source_repeat(self):
        config = runner.read(runner.CONFIG)
        runner.validate_config(config)
        config["source_runs"][0]["repeat"] = 1
        with self.assertRaises(ValueError):
            runner.validate_config(config)


if __name__ == "__main__":
    unittest.main()
