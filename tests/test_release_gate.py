"""Evidence gates must reject changed sources, incomplete validation and invented readiness."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("release_gate", ROOT / "scripts/check_release_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class GateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "source.py").write_text("source = True\n")
        (self.source / "notes.md").write_text("Unpublished. Known limitations: unassessed research.\n")
        files = {p.name: dict(sha256=gate.digest(p), bytes=p.stat().st_size) for p in self.source.iterdir()}
        source_id = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":"),
                                             ensure_ascii=False).encode()).hexdigest()
        with zipfile.ZipFile(self.root / "source.zip", "x") as archive:
            for name in files:
                archive.write(self.source / name, name)
        self.write("exclusions.json", {"excluded": []})
        self.write("git-status.json", {"baseline": "fixture"})
        manifest = dict(schema="creator-source-review-bundle-1", provisional=False, files=files,
                        source_id=source_id, archive=dict(self.ref("source.zip"), member_count=len(files)),
                        exclusions=self.ref("exclusions.json"), git_status=self.ref("git-status.json"))
        self.write("manifest.json", manifest)
        (self.root / "addon.zip").write_bytes(b"fixture addon")
        (self.root / "reproduction.zip").write_bytes(b"fixture input")
        (self.root / "stage.log").write_text("fixture: passed\n")
        self.ci = dict(schema="creator-release-ci-1", source_id=source_id,
                       source_manifest_sha256=gate.digest(self.root / "manifest.json"), passed=True,
                       suite_completed=True, offline=True, machine_id="local-fixture", remaining_stage_ids=[],
                       stages=[dict(id="fixture", passed=True, exit_code=0, log="stage.log",
                                    log_sha256=gate.digest(self.root / "stage.log"))],
                       artifacts=[self.ref("addon.zip")])
        self.write("ci.json", self.ci)
        self.meta = dict(schema=gate.SCHEMA, version="0.4.0", source=dict(manifest=self.ref("manifest.json"),
            source_id=source_id), artifacts=[dict(role="addon", file=self.ref("addon.zip")),
            dict(role="reproduction", file=self.ref("reproduction.zip"))],
            documents=dict(release_notes=self.ref("source/notes.md"), known_limitations=self.ref("source/notes.md")),
            local_ci=self.ref("ci.json"), publication=dict(status="deferred"))

    def ref(self, name):
        path = self.root / name
        return dict(path=name, sha256=gate.digest(path), bytes=path.stat().st_size)

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def run_gate(self, mode="local"):
        self.write("release.json", self.meta)
        return gate.check_gate(self.root / "release.json", material_root=self.root, source_root=self.source, mode=mode)

    def rewrite_ci(self):
        self.write("ci.json", self.ci)
        self.meta["local_ci"] = self.ref("ci.json")

    def approve_fixture(self):
        """Synthetic evidence only; never used as actual project acceptance."""
        result = self.run_gate()
        binding = dict(schema=gate.EVIDENCE_SCHEMA, source_id=result["source_id"],
            source_manifest_sha256=result["source_manifest_sha256"], release_fingerprint=result["release_fingerprint"],
            passed=True, reviewer="test fixture", recorded_at="fixture time", scope="synthetic gate behavior only")
        target = dict(repository="https://example.test/repo", commit="a" * 40, tag="v0.4.0")
        self.meta["publication"] = dict(status="requested", target=target)
        fields = dict(licenses=dict(decision="authorize_distribution", own_code="resolved", blender_host="resolved",
            materials="resolved", model_usage="resolved", third_party_notices="resolved", license_files=[self.ref("source/notes.md")]),
            human_ux=dict(human_performed=True, full_checklist_passed=True),
            second_machine=dict(independent_device=True, full_flow_passed=True, machine_id="other-fixture"),
            target_ci=dict(target=target, target_tree_matches_source=True, run_url="https://example.test/run"),
            authorization=dict(target=target, explicit_owner_authorization=True, action="commit_tag_upload"))
        for kind, details in fields.items():
            self.write(kind + ".json", dict(binding, kind=kind, **details))
            self.meta["publication"][kind] = dict(status="approved", evidence=self.ref(kind + ".json"))

    def test_local_pass_does_not_mean_public_ready(self):
        local = self.run_gate()
        self.assertTrue(local["local_materials_valid"])
        self.assertFalse(local["public_release_ready"])
        self.assertEqual(len(local["public_blockers"]), 6)
        self.assertEqual(self.run_gate("public")["public_blockers"], local["public_blockers"])

    def test_source_change_is_rejected_before_ci(self):
        (self.source / "source.py").write_text("changed")
        self.assertFalse(self.run_gate()["local_materials_valid"])

    def test_archive_change_rejected(self):
        with (self.root / "source.zip").open("ab") as stream:
            stream.write(b"changed")
        self.assertIn("Material SHA/size", self.run_gate()["local_errors"][0])

    def test_source_companions_resolve_under_manifest_parent(self):
        folder = self.root / "bundle"
        folder.mkdir()
        for name in ("manifest.json", "source.zip", "exclusions.json", "git-status.json"):
            (self.root / name).rename(folder / name)
        self.meta["source"]["manifest"] = self.ref("bundle/manifest.json")
        self.assertTrue(self.run_gate()["local_materials_valid"])
        manifest = gate.load(folder / "manifest.json")
        manifest["archive"]["path"] = "../addon.zip"
        self.write("bundle/manifest.json", manifest)
        self.meta["source"]["manifest"] = self.ref("bundle/manifest.json")
        self.assertIn("Unsafe relative path", self.run_gate()["local_errors"][0])

    def test_receipt_source_or_incomplete_suite_rejected(self):
        for field, bad in (("source_id", "b" * 64), ("suite_completed", False), ("passed", 1),
                           ("offline", False), ("remaining_stage_ids", ["not-run"])):
            previous = self.ci[field]
            self.ci[field] = bad
            self.rewrite_ci()
            self.assertFalse(self.run_gate()["local_materials_valid"], field)
            self.ci[field] = previous

    def test_ci_log_and_build_are_pinned(self):
        (self.root / "stage.log").write_text("tampered")
        self.assertIn("CI stage log differs", self.run_gate()["local_errors"][0])

    def test_path_escape_and_duplicate_json_keys_rejected(self):
        with self.assertRaises(ValueError):
            gate.checked_ref(self.root, dict(self.ref("addon.zip"), path="../addon.zip"))
        (self.root / "duplicate.json").write_text('{"passed":false,"passed":true}')
        with self.assertRaises(ValueError):
            gate.load(self.root / "duplicate.json")

    def test_complete_synthetic_evidence_and_missing_authorization(self):
        self.approve_fixture()
        self.assertTrue(self.run_gate("public")["public_release_ready"])
        self.meta["publication"]["authorization"]["status"] = "pending"
        self.assertFalse(self.run_gate("public")["public_release_ready"])

    def test_automated_ux_same_machine_and_license_conflict_fail_closed(self):
        self.approve_fixture()
        for kind, field, bad in (("human_ux", "human_performed", False),
                                 ("second_machine", "machine_id", "local-fixture"),
                                 ("licenses", "model_usage", "conflict")):
            path = self.root / (kind + ".json")
            proof = gate.load(path)
            proof[field] = bad
            self.write(path.name, proof)
            self.meta["publication"][kind]["evidence"] = self.ref(path.name)
            self.assertFalse(self.run_gate("public")["public_release_ready"])


if __name__ == "__main__":
    unittest.main()
