"""Desktop preparation ownership, fixed launch and process-local cache boundary."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "blender_addon_versions/0.4.0/creator_recon/bridge"
package = types.ModuleType("desktop_prepare_test_bridge")
package.__path__ = [str(BRIDGE)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".photo_prepare", BRIDGE / "photo_prepare.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
spec = importlib.util.spec_from_file_location("desktop_prepare_helper", ROOT / "scripts/prepare_photo_from_host.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class FakeProcess:
    def __init__(self, args, **kwargs):
        self.args, self.code, self.closed = args, None, False

    def poll(self):
        return self.code

    def close(self):
        self.closed = True


class DesktopPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "data/inputs/demo/manifest.json"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text("{}")
        self.python = self.root / "python.exe"
        self.python.write_bytes(b"fixture executable")
        (self.root / "scripts").mkdir()
        (self.root / module.HELPER).write_text("fixture helper")
        self.controller = module.PrepareController()
        self.addCleanup(self.controller.shutdown)

    def start(self):
        with patch.object(module, "OwnedProcess", FakeProcess):
            self.controller.start(self.manifest, python=self.python, project_root=self.root,
                document_id="doc", context_token="session")

    def test_preparation_publication_keeps_compute_separate(self):
        self.start()
        process = self.controller._process
        self.assertEqual(process.args[3], "prepare")
        folder = self.controller.task_folder
        folder.mkdir(parents=True)
        module.write(folder / "desktop-preparation.json", {"fixture": True})
        host = dict(schema="creator-photo-host-1", document_id="doc", job_id="job", request_sha256="a" * 64)
        module.write(folder / "host-request.json", host)
        module.write(self.controller.folder / "completion.json", dict(schema="creator-desktop-prepared-1",
            operation_id=self.controller._request["operation_id"], document_id="doc",
            preparation_sha256=self.controller._request_sha, task_folder=str(folder), state="complete",
            error=None, job_id="job", request_sha256="a" * 64,
            sidecar_sha256=module.sha(folder / "desktop-preparation.json")))
        process.code = 0
        self.assertEqual(self.controller.poll("session"), "complete")
        self.assertTrue(self.controller.ready)
        self.assertTrue(process.closed)
        self.assertFalse((folder / "started.json").exists())

    def test_cancel_reserves_destination_and_context_switch_detaches(self):
        self.start()
        process = self.controller._process
        folder = self.controller.task_folder
        self.assertFalse(folder.exists())
        self.assertEqual(self.controller.poll("different-document"), "detached")
        self.assertTrue(process.closed)
        self.assertTrue((folder / "cancel.request").exists())
        self.assertFalse(self.controller.ready)

    def test_changed_terminal_never_publishes(self):
        self.start()
        module.write(self.controller.folder / "completion.json", dict(schema="creator-desktop-prepared-1",
            operation_id="different", document_id="doc", state="complete"))
        self.controller._process.code = 0
        self.assertEqual(self.controller.poll("session"), "failed")
        self.assertFalse(self.controller.ready)

    def test_fixed_photo_runner_only_and_provenance_changes_refused(self):
        folder = self.root / ".runtime/jobs/task"
        folder.mkdir(parents=True)
        (folder / "request.json").write_text("{}")
        args = [self.python, "-B", self.root / "scripts/run_photo_job.py", "run", folder,
            "--expected-sha", module.sha(folder / "request.json")]
        with patch.object(module.OwnedProcess, "__init__", return_value=None) as constructor:
            module.DesktopOwnedProcess(args, cwd=self.root, log_path=folder / "host.log")
            self.assertEqual(constructor.call_args.args[0][2], self.root / module.HELPER)
            self.assertEqual(constructor.call_args.args[0][3:], args[3:])
        module.write(folder / "desktop-preparation.json", dict(schema="creator-desktop-preparation-provenance-1",
            request_sha256=module.sha(folder / "request.json"), helper_sha256="0" * 64,
            host_sources=module.host_sources()))
        with self.assertRaisesRegex(ValueError, "provenance"):
            module.verify_desktop_sidecar(folder, self.root)

    def test_environment_bootstrap_matches_project_cache_contract(self):
        with patch.dict(os.environ, {"PATH": "fixture"}, clear=True):
            helper.configure_environment(self.root)
            for name, relative in helper.CACHE_PATHS.items():
                self.assertEqual(Path(os.environ[name]), self.root / relative)
                self.assertTrue(Path(os.environ[name]).is_dir())
            self.assertEqual(os.environ["PYTHONHASHSEED"], "0")
            self.assertEqual(os.environ["UV_PYTHON_DOWNLOADS"], "never")


if __name__ == "__main__":
    unittest.main()
