"""Seven small G2 batch contracts; no model, GPU, truth read or experiment run."""

import copy
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_g2_resolution_batch as runner  # noqa: E402


class ResolutionBatchContracts(unittest.TestCase):
    def test_execution_and_scoring_protocol_drift_is_rejected(self):
        protocol = runner.read(ROOT / "configs/g2_resolution_dev_v1.json")
        runner.validate_protocol(protocol)
        changes = (
            (("process_res_candidate",), 504),
            (("reference_repeat",), 1),
            (("seed",), 9),
            (("process_res_method",), "upper_bound_crop"),
            (("infer_gs",), True),
            (("model_revision",), "different-model"),
            (("physical_policy", "curve_tolerance_m"), 0.05),
            (("comparison_policy", "expected_rows"), 24),
            (("cost_policy", "automatic_retry"), True),
            (("cost_policy", "fallback_resolution"), 504),
        )
        for keys, value in changes:
            changed = copy.deepcopy(protocol)
            target = changed
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            with self.subTest(field=".".join(keys)), self.assertRaises(ValueError):
                runner.validate_protocol(changed)

    def test_full_inventory_keeps_failed_case_and_rejects_missing_or_duplicate_rows(self):
        rows = runner.inventory((504,))
        failures = runner.failed_rows("chair01", dict(stage="inference", reason="timeout"))
        rows += failures
        rows += [row for row in runner.inventory((756,)) if row["case_id"] == "aframe01"]
        runner.validate_rows(rows)
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(failures), 12)
        self.assertEqual(len({runner.row_key(row) for row in rows}), 48)
        self.assertTrue(all(row["graph"]["state"] == row["native_state"] == "error"
                            and row["process_res"] == 756 and not row["cached_control"]
                            and row["reader_elapsed_seconds"] is None for row in failures))
        for changed in (rows[:-1], rows[:-1] + [rows[0]], rows + [rows[0]]):
            with self.subTest(row_count=len(changed)), self.assertRaises(ValueError):
                runner.validate_rows(changed)

    def test_cached_reference_uses_repeat_zero_without_mutating_or_substituting(self):
        source = dict(rows=[dict(row, repeat=repeat, graph=dict(segments=[repeat]))
                           for repeat in (0, 1) for row in runner.inventory((504,))])
        original = copy.deepcopy(source)
        rows = runner.select_cached_rows(source, "fixed-504-reference", "reference-normal-sha")
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(row["repeat"] == row["source_repeat"] == 0
                            and row["source_run_id"] == "fixed-504-reference"
                            and row["source_normal_sha256"] == "reference-normal-sha"
                            and row["cached_control"] for row in rows))
        rows[0]["graph"]["segments"].append("changed-copy")
        self.assertEqual(source, original)
        for changed in (source["rows"][1:], source["rows"] + [source["rows"][0]]):
            with self.subTest(row_count=len(changed)), self.assertRaises(ValueError):
                runner.select_cached_rows(dict(rows=changed), "fixed-504-reference", "reference-normal-sha")

    def test_normal_cli_installs_truth_guard_before_dispatch(self):
        hook = runner.upstream.rgb.block_truth
        argv = ["run_g2_resolution_batch.py", "normal", "--run-id", "g2-contract-only"]
        with patch.object(runner.sys, "argv", argv), \
                patch.object(runner.sys, "addaudithook") as install, \
                patch.object(runner, "normal") as normal:
            normal.side_effect = lambda unused_run: install.assert_called_once_with(hook)
            runner.main()
            normal.assert_called_once()
        forbidden = (ROOT / "data/eval_gt/mock/manifest.json",
                     ROOT / "docs/experiments/results/mock.json",
                     ROOT / ".runtime/experiments/mock/evaluation.json")
        for path in forbidden:
            with self.subTest(path=str(path)), self.assertRaises(PermissionError):
                hook("open", (str(path), "r", 0))
        hook("open", (str(ROOT / "data/inputs/mock/view_00.png"), "r", 0))

    def test_false_length_distinguishes_complete_empty_output_from_failure(self):
        empty = dict(total_length_m=0.0, precision_fraction=None)
        valid = dict(total_length_m=2.0, precision_fraction=0.75)
        self.assertEqual(runner.false_predicted_length("complete", empty), 0.0)
        self.assertIsNone(runner.false_predicted_length("error", empty))
        self.assertIsNone(runner.false_predicted_length("complete", None))
        self.assertIsNone(runner.false_predicted_length(
            "complete", dict(total_length_m=1.0, precision_fraction=None)))
        self.assertEqual(runner.false_predicted_length("complete", valid), 0.5)

    def test_timeout_terminates_only_owned_worker_tree_and_never_retries(self):
        command = [sys.executable, "-B", "worker.py", "--process-res", "756"]
        process = Mock(pid=7319, returncode=-9)
        process.wait.side_effect = [subprocess.TimeoutExpired(command, 0.1), -9]
        stdout, stderr = io.BytesIO(), io.BytesIO()
        with patch.object(runner.subprocess, "Popen", return_value=process) as launch, \
                patch.object(runner.subprocess, "run", return_value=Mock(returncode=0)) as terminate:
            result = runner.dispatch_worker(command, stdout, stderr, 0.1)
        launch.assert_called_once_with(command, cwd=runner.ROOT, stdout=stdout, stderr=stderr)
        self.assertEqual(result["pid"], 7319)
        self.assertEqual(result["exit_code"], -9)
        self.assertTrue(result["timed_out"])
        self.assertGreaterEqual(result["elapsed_seconds"], 0)
        self.assertEqual(process.wait.call_args_list[0], call(timeout=0.1))
        self.assertEqual(process.wait.call_count, 2)
        if sys.platform == "win32":
            terminate.assert_called_once()
            self.assertEqual(terminate.call_args.args[0], ["taskkill", "/PID", "7319", "/T", "/F"])
            self.assertNotIn("/IM", terminate.call_args.args[0])
        else:
            terminate.assert_not_called()
            process.kill.assert_called_once_with()

    def test_incomplete_normal_is_rejected_before_any_truth_access(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name) / "g2-contract-only"
            documents = {
                run / "manifest.json": dict(state="normal_complete", normal_sha256="normal-sha",
                                             plan_sha256="plan-sha"),
                run / "normal.json": dict(gt_read=False, rows=runner.inventory()[:-1]),
            }

            def only_normal_documents(path):
                if path not in documents:
                    raise AssertionError("Unexpected access before full inventory: " + str(path))
                return documents[path]

            with patch.object(runner, "frozen_plan", return_value=({}, {}, dict(plan_sha256="plan-sha"))), \
                    patch.object(runner, "read", side_effect=only_normal_documents) as read, \
                    patch.object(runner, "digest", return_value="normal-sha"), \
                    patch.object(runner.upstream, "verify_hashes") as verify, \
                    self.assertRaisesRegex(ValueError, "Complete unique"):
                runner.evaluate(run)
            self.assertEqual([item.args[0] for item in read.call_args_list], list(documents))
            verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
