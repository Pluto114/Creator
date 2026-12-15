"""New host boundary only: fixed runner, explicit recovery and artifact binding."""

import hashlib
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
package = types.ModuleType("photo_history_contract_bridge")
package.__path__ = [str(BRIDGE)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".job_controller", BRIDGE / "job_controller.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class PhotoHistoryContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "job"
        self.folder.mkdir()
        self.source = self.root / "method.py"
        self.source.write_text("VERSION = '1'\n")
        weights = self.root / "models/da3-base/pinned/model.safetensors"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fixture weights")
        model_file = dict(name="model.safetensors", bytes=weights.stat().st_size, sha256=sha(weights))
        (self.root / "configs").mkdir()
        dump(self.root / "configs/models.lock.json", dict(upstream_commit="commit", models=[dict(name="base",
            repo_id="DA3-BASE", revision="pinned", files=[model_file])]))
        self.request = dict(schema="creator-photo-request-1", job_id="job", document_id="doc",
            sources={"method.py": sha(self.source)}, method_version="1", model=dict(repo_id="DA3-BASE",
                revision="pinned", upstream_commit="commit", files=[dict(model_file,
                    path="models/da3-base/pinned/model.safetensors")]))
        dump(self.folder / "request.json", self.request)
        self.identity = dict(job_id="job", document_id="doc", request_sha256=sha(self.folder / "request.json"))
        dump(self.folder / "host-request.json", dict(self.identity, schema="creator-photo-host-1"))
        dump(self.folder / "result.json", dict(segments=[]))
        geometry = dict(state="empty", segments=[], geometry_sha256=digest([]))
        payload = dict(schema="creator-live-review-1", run_id="job", document_id="doc", row_key="row",
            control_label="base", gate_status="UNASSESSED", research_status="G2_NOT_ACCEPTED_RESEARCH_ONLY",
            coordinate_space="saved_method_coordinates_without_display_transform",
            source_result_sha256=sha(self.folder / "result.json"), candidate=geometry, control=geometry)
        dump(self.folder / "review.json", payload)
        self.ready = dict(self.identity, result_sha256=sha(self.folder / "result.json"),
            review_sha256=sha(self.folder / "review.json"))
        dump(self.folder / "ready.json", self.ready)
        self.completion = dict(self.ready, schema="creator-photo-completion-1", state="complete", exit_code=0,
            error=None, method_version="1", model=self.request["model"], sources_sha256=digest(self.request["sources"]))
        dump(self.folder / "completion.json", self.completion)
        self.controller = module.JobController()
        self.addCleanup(self.controller.shutdown)

    def restore(self):
        self.controller.restore(self.folder, project_root=self.root, document_id="doc", context_token="session")

    def test_recovery_is_explicit_and_never_reclaims_old_pid(self):
        dump(self.folder / "owner.json", dict(pid=1))
        with patch.object(module, "OwnedProcess", side_effect=AssertionError("Recovery started a process")):
            self.restore()
            self.controller.verify_import()
        self.assertTrue(self.controller.ready)
        self.assertIsNone(self.controller._process)
        self.assertEqual(self.controller.poll("new-document-session"), "detached")
        self.assertFalse(self.controller.ready)

    def test_terminal_identity_versions_and_cancel_must_match(self):
        for field, value in (("schema", "old"), ("document_id", "other"), ("job_id", "other"),
                ("method_version", "2"), ("model", dict(name="other")), ("sources_sha256", "0" * 64),
                ("state", "cancelled"), ("exit_code", False), ("result_sha256", "0" * 64)):
            with self.subTest(field=field):
                dump(self.folder / "completion.json", dict(self.completion, **{field: value}))
                with self.assertRaises(ValueError):
                    self.restore()
                self.assertFalse(self.controller.ready)
        dump(self.folder / "completion.json", self.completion)
        (self.folder / "cancel.request").touch()
        with self.assertRaises(ValueError):
            self.restore()

    def test_changed_sources_or_outputs_refuse_recovery_and_later_import(self):
        self.restore()
        self.source.write_text("VERSION = '2'\n")
        with self.assertRaisesRegex(ValueError, "source differs"):
            self.controller.verify_import()
        self.source.write_text("VERSION = '1'\n")
        (self.folder / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "binding differs"):
            self.controller.verify_import()

    def test_orphaned_task_remains_unfinished_and_new_schema_has_fixed_runner(self):
        (self.folder / "completion.json").unlink()
        dump(self.folder / "owner.json", dict(pid=1))
        with self.assertRaisesRegex(ValueError, "unfinished or orphaned"):
            self.restore()
        self.assertFalse(self.controller.ready)
        self.assertEqual(module.RUNNERS["creator-photo-host-1"], "scripts/run_photo_job.py")

    def test_current_model_lock_and_weight_size_are_checked_without_weight_hashing(self):
        weights = self.root / "models/da3-base/pinned/model.safetensors"
        weights.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "model file version or size"):
            self.restore()
        weights.write_bytes(b"fixture weights")
        lock_path = self.root / "configs/models.lock.json"
        lock = json.loads(lock_path.read_text())
        lock["upstream_commit"] = "changed"
        dump(lock_path, lock)
        with self.assertRaisesRegex(ValueError, "model version"):
            self.restore()


if __name__ == "__main__":
    unittest.main()
