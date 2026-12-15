"""Lifecycle contracts for the small stdlib host bridge, without bpy imports."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "blender_addon/creator_recon/bridge"
package = types.ModuleType("controller_contract_bridge")
package.__path__ = [str(BRIDGE)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".job_controller", BRIDGE / "job_controller.py")
controller_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller_module)


class FakeProcess:
    """Only the nonblocking methods permitted inside Blender polling."""

    def __init__(self, args, *, cwd, log_path):
        self.args, self.cwd, self.log_path = args, cwd, log_path
        self.code, self.closed = None, False

    def poll(self):
        if self.closed:
            raise AssertionError("Polling closed handle")
        return self.code

    def close(self):
        self.closed = True


class HostControllerContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        (self.project / "scripts").mkdir(parents=True)
        (self.project / "scripts/run_offline_seed_job.py").touch()
        self.python = self.root / "python.exe"
        self.python.touch()
        self.controller = controller_module.JobController()
        self.addCleanup(self.controller.shutdown)
        self.mock = patch.object(controller_module, "OwnedProcess", side_effect=FakeProcess).start()
        self.addCleanup(patch.stopall)

    def prepare(self, name="job"):
        folder = self.root / name
        folder.mkdir()
        (folder / "request.json").write_text("not read by host")
        self.metadata = dict(schema="creator-offline-host-1", document_id="document", job_id=name,
                             request_sha256="a" * 64)
        (folder / "host-request.json").write_text(json.dumps(self.metadata))
        return folder

    def start(self, folder):
        self.controller.start(folder, python=self.python, project_root=self.project,
                              document_id="document", context_token=("session", "scene"))
        return self.controller._process

    def completion(self, folder, **updates):
        value = dict(state="complete", job_id=self.controller.job_id,
                     document_id="document", request_sha256="a"*64, exit_code=0, error=None,
                     result_sha256="b"*64, review_sha256="c"*64)
        value.update(updates)
        (folder / "completion.json").write_text(json.dumps(value))
        (folder / "result.json").write_text("not read by host")
        (folder / "review.json").write_text("not read by host")

    def test_host_reads_only_small_sidecar_and_status_and_fixed_argument_array(self):
        folder = self.prepare()
        original_open = Path.open
        def guarded_open(path, *args, **kwargs):
            if path.name in ("request.json", "result.json", "review.json"):
                raise AssertionError("Large artifact read in host")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", guarded_open):
            process = self.start(folder)
            self.assertEqual(self.controller.poll(("session", "scene")), "running")
        self.assertEqual(process.args, [self.python, "-B", self.project / "scripts/run_offline_seed_job.py",
            "run", folder, "--expected-sha", "a"*64])
        self.completion(folder)
        process.code = 0
        with patch.object(Path, "open", guarded_open):
            self.assertEqual(self.controller.poll(("session", "scene")), "complete")
        self.assertTrue(self.controller.ready)
        self.assertTrue(process.closed)

    def test_rejects_wrong_document_oversize_metadata_and_already_used_directories(self):
        for condition in ("wrong_document", "oversize", "started.json", "completion.json", "cancel.request"):
            with self.subTest(condition=condition):
                folder = self.prepare(condition)
                if condition == "wrong_document":
                    self.metadata["document_id"] = "other"
                    (folder / "host-request.json").write_text(json.dumps(self.metadata))
                elif condition == "oversize":
                    (folder / "host-request.json").write_bytes(b" "*(controller_module.MAX_STATUS_BYTES+1))
                else:
                    (folder / condition).touch()
                with self.assertRaises(ValueError):
                    self.start(folder)
        self.mock.assert_not_called()

    def test_duplicate_start_preserves_original_process(self):
        process = self.start(self.prepare())
        with self.assertRaises(ValueError):
            self.start(self.prepare("another"))
        self.assertIs(process, self.controller._process)
        self.assertEqual(self.mock.call_count, 1)

    def test_missing_invalid_and_inconsistent_terminal_never_becomes_ready(self):
        failures = [None, {"job_id": "other"}, {"document_id": "other"},
                    {"request_sha256": "d"*64}, {"exit_code": False}, {"state": "running"}]
        for index, updates in enumerate(failures):
            with self.subTest(updates=updates):
                folder = self.prepare(str(index))
                process = self.start(folder)
                if updates is not None:
                    self.completion(folder, **updates)
                process.code = 0
                self.assertEqual(self.controller.poll(("session", "scene")), "failed")
                self.assertFalse(self.controller.ready)
                self.assertTrue(process.closed)
                self.controller.shutdown()

    def test_cancel_waits_only_via_ticks_then_closes_owned_tree(self):
        folder = self.prepare()
        process = self.start(folder)
        with patch.object(controller_module.time, "monotonic", return_value=10):
            self.assertEqual(self.controller.cancel(), "cancelling")
        self.assertTrue((folder / "cancel.request").exists())
        self.assertFalse(process.closed)
        with patch.object(controller_module.time, "monotonic", return_value=11):
            self.assertEqual(self.controller.poll(("session", "scene")), "cancelling")
        with patch.object(controller_module.time, "monotonic", return_value=12.1):
            self.assertEqual(self.controller.poll(("session", "scene")), "cancelled")
        self.assertTrue(process.closed)
        self.assertFalse(self.controller.ready)

    def test_completion_racing_cancel_does_not_write_late_cancel_marker(self):
        folder = self.prepare()
        process = self.start(folder)
        self.completion(folder)
        self.controller.cancel()  # final manifest published, process still exiting
        self.assertFalse((folder / "cancel.request").exists())
        process.code = 0
        self.assertEqual(self.controller.cancel(), "complete")
        self.assertTrue(self.controller.ready)
        self.assertFalse((folder / "cancel.request").exists())
        # A complete status cached by an earlier tick cannot authorize another
        # valid task later substituted into the same directory/document.
        self.completion(folder, job_id="replacement-task")
        self.assertEqual(self.controller.poll(("session", "scene")), "failed")
        self.assertFalse(self.controller.ready)
        self.controller.shutdown()
        folder = self.prepare("cancel-during-final-verification")
        process = self.start(folder)
        (folder / "cancel.request").touch()
        self.completion(folder)
        process.code = 0
        self.assertEqual(self.controller.poll(("session", "scene")), "failed")
        self.assertFalse(self.controller.ready)

    def test_context_change_detaches_running_and_finished_jobs(self):
        for finished in (False, True):
            with self.subTest(finished=finished):
                folder = self.prepare(str(finished))
                process = self.start(folder)
                if finished:
                    self.completion(folder)
                    process.code = 0
                    self.controller.poll(("session", "scene"))
                    self.assertTrue(self.controller.ready)
                self.assertEqual(self.controller.poll(("new-session", "scene")), "detached")
                self.assertTrue(process.closed)
                self.assertFalse(self.controller.ready)
                self.assertEqual((folder / "cancel.request").exists(), not finished)
                self.controller.shutdown()

    def test_shutdown_cleans_even_if_cancel_write_fails_and_launch_failure_is_not_ready(self):
        process = self.start(self.prepare())
        with patch.object(self.controller, "_request_cancel", side_effect=PermissionError("read only")):
            self.controller.shutdown()
        self.assertTrue(process.closed)
        self.assertEqual(self.controller.status, "idle")
        self.assertIsNone(self.controller.folder)
        self.mock.side_effect = OSError("cannot launch")
        with self.assertRaises(OSError):
            self.start(self.prepare("launch-failure"))
        self.assertEqual(self.controller.status, "failed")
        self.assertFalse(self.controller.ready)
        self.assertIsNone(self.controller._process)

    def test_valid_cancelled_failed_terminals_and_vendor_copy(self):
        for state, code in (("cancelled", 2), ("failed", 1)):
            with self.subTest(state=state):
                folder = self.prepare(state)
                process = self.start(folder)
                self.completion(folder, state=state, exit_code=1, error="worker ended")
                process.code = code
                self.assertEqual(self.controller.poll(("session", "scene")), state)
                self.assertFalse(self.controller.ready)
                self.controller.shutdown()
        self.assertEqual((BRIDGE / "owned_process.py").read_bytes(),
                         (ROOT / "reconstruction/src/creator_recon/infrastructure/process_supervisor.py").read_bytes())

    def test_unified_schema_selects_only_fixed_axis_runner_and_unknown_schema_rejects(self):
        (self.project / "scripts/run_offline_axis_job.py").touch()
        folder = self.prepare("axis")
        self.metadata.update(schema="creator-offline-axis-host-1", runner="C:/unexpected.py")
        (folder / "host-request.json").write_text(json.dumps(self.metadata))
        process = self.start(folder)
        self.assertEqual(process.args[2], self.project / "scripts/run_offline_axis_job.py")
        self.assertNotIn("C:/unexpected.py", process.args)
        self.controller.shutdown()
        folder = self.prepare("unknown")
        self.metadata["schema"] = "../../unexpected.py"
        (folder / "host-request.json").write_text(json.dumps(self.metadata))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.start(folder)
        self.assertEqual(self.mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
