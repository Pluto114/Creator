"""Real-file sidecar integrity contracts; no research inputs or scoring."""
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import evidence_sidecar_store as store  # noqa: E402


def row(receipt, *, finite=None, error=None):
    return dict(id="same-label", error=error, native_segments=[[[0, 0., -0.], [1, 2, 3]]],
        metadata={"未知": [True, None, "original", 100000000000000000001]},
        graph=dict(state="complete", multiview_evidence=dict(selection=receipt,
            finite=finite, input_binding={"content": "keep"})))


class EvidenceSidecarStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "objects"

    def test_exact_json_roundtrip_dedup_error_and_untouched_fields(self):
        receipt = {"rows": list(range(100)), "unicode": "证据", "zero": -0.0}
        rows = [row(receipt), row(copy.deepcopy(receipt), finite={"intervals": [[0., 1.]]}, error="preserve-failure"),
                {"error": "bad-source", "graph": None}, {"graph": {"multiview_evidence": {"finite": None}}}]
        before = store.canonical_bytes(rows)
        compact, manifest = store.pack_rows(rows, self.folder)
        self.assertEqual(manifest["statistics"]["receipt_references"], 3)
        self.assertEqual(manifest["statistics"]["unique_objects"], 2)
        self.assertEqual(manifest["statistics"]["new_objects"], 2)
        restored = store.unpack_rows(json.loads(json.dumps(compact)), self.folder, json.loads(json.dumps(manifest)))
        self.assertEqual(store.canonical_bytes(restored), before)
        self.assertEqual(store.canonical_bytes(rows), before)
        self.assertNotIn("rows", compact[0]["graph"]["multiview_evidence"]["selection"])
        self.assertEqual(restored[1]["error"], "preserve-failure")

    def test_shared_store_manifest_is_batch_local_and_existing_bytes_unchanged(self):
        first, manifest1 = store.pack_rows([row({"a": 1})], self.folder)
        files = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        second, manifest2 = store.pack_rows([row({"a": 1}), row({"b": 2})], self.folder)
        self.assertEqual(manifest2["statistics"]["existing_objects"], 1)
        self.assertEqual(manifest2["statistics"]["new_objects"], 1)
        for name, data in files.items():
            self.assertEqual((self.folder / name).read_bytes(), data)
        self.assertEqual(len(manifest1["objects"]), 1)
        self.assertEqual(len(store.unpack_rows(first, self.folder, manifest1)), 1)
        self.assertEqual(len(store.unpack_rows(second, self.folder, manifest2)), 2)

    def test_no_mutable_alias_or_persistent_verified_cache(self):
        compact, manifest = store.pack_rows([row({"x": [1]}), row({"x": [1]})], self.folder)
        restored = store.unpack_rows(compact, self.folder, manifest)
        restored[0]["graph"]["multiview_evidence"]["selection"]["x"].append(2)
        self.assertEqual(restored[1]["graph"]["multiview_evidence"]["selection"]["x"], [1])
        restored[0]["metadata"]["未知"].clear()
        self.assertTrue(compact[0]["metadata"]["未知"])
        digest = next(iter(manifest["objects"]))
        path = self.folder / (digest + ".json")
        path.write_bytes(path.read_bytes().replace(b"1", b"2"))
        with self.assertRaises(store.EvidenceIntegrityError):
            store.unpack_rows(compact, self.folder, manifest)
        with self.assertRaises(store.EvidenceIntegrityError):
            store.pack_rows([row({"x": [1]})], self.folder)

    def test_missing_truncated_and_changed_size_fail(self):
        compact, manifest = store.pack_rows([row({"x": [1, 2]})], self.folder)
        path = self.folder / (next(iter(manifest["objects"])) + ".json")
        original = path.read_bytes()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            store.unpack_rows(compact, self.folder, manifest)
        path.write_bytes(original[:-1])
        with self.assertRaises(store.EvidenceIntegrityError):
            store.unpack_rows(compact, self.folder, manifest)
        path.write_bytes(original)
        bad = copy.deepcopy(manifest)
        bad["objects"][next(iter(bad["objects"]))]["bytes"] += 1
        with self.assertRaises(store.EvidenceIntegrityError):
            store.unpack_rows(compact, self.folder, bad)

    def test_noncanonical_or_duplicate_key_object_rejected_even_when_hash_rebound(self):
        for payload in (b'{"x":1,"x":2}', b'{ "x": 2 }', b'{"x":NaN}', b'\xff', b'{bad}'):
            with self.subTest(payload=payload):
                compact, manifest = store.pack_rows([row({"x": 2})], self.folder)
                digest = hashlib.sha256(payload).hexdigest()
                (self.folder / (digest + ".json")).write_bytes(payload)
                compact[0]["graph"]["multiview_evidence"]["selection"] = {store.REF: digest}
                manifest["compact_rows_sha256"] = hashlib.sha256(store.canonical_bytes(compact)).hexdigest()
                manifest["objects"] = {digest: {"bytes": len(payload), "references": 1}}
                manifest["statistics"].update(referenced_bytes=len(payload), unique_bytes=len(payload))
                with self.assertRaises(store.EvidenceIntegrityError):
                    store.unpack_rows(compact, self.folder, manifest)

    def test_row_binding_inventory_and_strict_integer_contract(self):
        compact, manifest = store.pack_rows([row({"x": 1})], self.folder)
        mutated = copy.deepcopy(compact)
        mutated[0]["error"] = "erased-or-changed"
        with self.assertRaises(store.EvidenceIntegrityError):
            store.unpack_rows(mutated, self.folder, manifest)
        for field, value in (("row_count", True), ("version", "bad"), ("objects", {}), ("extra", 1)):
            bad = copy.deepcopy(manifest)
            bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                store.unpack_rows(compact, self.folder, bad)
        bad = copy.deepcopy(manifest)
        bad["objects"][next(iter(bad["objects"]))]["references"] = True
        with self.assertRaises(ValueError):
            store.unpack_rows(compact, self.folder, bad)

    def test_malicious_reference_and_source_collision_fail(self):
        for value in ("../../escape", "0" * 63, "A" * 64, True):
            compact, manifest = store.pack_rows([row({"x": 1})], self.folder)
            compact[0]["graph"]["multiview_evidence"]["selection"] = {store.REF: value}
            manifest["compact_rows_sha256"] = hashlib.sha256(store.canonical_bytes(compact)).hexdigest()
            with self.subTest(value=value), self.assertRaises(ValueError):
                store.unpack_rows(compact, self.folder, manifest)
        for value in ({store.REF: "0" * 64}, {store.REF: "x", "data": 3}):
            with self.assertRaises(ValueError):
                store.pack_rows([row(value)], self.folder)

    def test_json_validation_handles_cycles_nan_nonstring_keys_and_unknown_types(self):
        cyclic = []
        cyclic.append(cyclic)
        for payload in (float("nan"), float("inf"), {1: "key"}, (1, 2), cyclic):
            with self.subTest(kind=type(payload).__name__), self.assertRaises((ValueError, TypeError)):
                store.pack_rows([row(payload)], self.folder)
        bad = row(None)
        bad["metadata"] = float("nan")
        with self.assertRaises(ValueError):
            store.pack_rows([bad], self.folder)

    def test_exclusive_publication_race_preserves_competing_file(self):
        link = os.link
        competing = b"competing writer"

        def race(source, target):
            Path(target).write_bytes(competing)
            return link(source, target)

        with patch.object(store.os, "link", race), self.assertRaises(store.EvidenceIntegrityError):
            store.pack_rows([row({"x": 1})], self.folder)
        objects = list(self.folder.glob("*.json"))
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].read_bytes(), competing)
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_reparse_and_directory_as_object_are_rejected(self):
        compact, manifest = store.pack_rows([row({"x": 1})], self.folder)
        path = self.folder / (next(iter(manifest["objects"])) + ".json")
        path.unlink()
        path.mkdir()
        with self.assertRaises(store.EvidenceIntegrityError):
            store.unpack_rows(compact, self.folder, manifest)
        with patch.object(store, "_reparse", return_value=True), self.assertRaises(ValueError):
            store.pack_rows([], self.folder)
        with self.assertRaises(ValueError):
            store.pack_rows([], self.folder / ".." / "elsewhere")

    def test_empty_inventory_and_failed_rows_preserved(self):
        rows = [{"state": "failed", "error": "kept", "graph": None}]
        compact, manifest = store.pack_rows(rows, self.folder)
        self.assertEqual(manifest["objects"], {})
        self.assertEqual(store.unpack_rows(compact, self.folder, manifest), rows)
        empty, manifest = store.pack_rows([], self.folder)
        self.assertEqual(store.unpack_rows(empty, self.folder, manifest), [])


if __name__ == "__main__":
    unittest.main()
