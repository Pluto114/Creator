"""Small real byte streams only; no reconstruction data or models."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import diagnostic_artifact_store as store  # noqa: E402


class DiagnosticArtifactStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.source = self.folder / "original.json"
        self.archive = self.folder / "original.json.gz"
        self.payload = (json.dumps({"fallback": {"source": "原始保留", "rows": [3, 1, 2]},
                                   "unknown": None}, ensure_ascii=False).encode("utf-8")
                        + b"\r\n\x00\xff\xfe" + bytes(range(256)) * 4097)
        self.source.write_bytes(self.payload)

    def create(self, **kwargs):
        return store.archive_file(self.source, self.archive, chunk_size=4096, **kwargs)

    def assert_no_temporary(self):
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_real_stream_roundtrip_and_manifest_json_preserve_every_byte(self):
        sizes = []
        original_open = Path.open
        source = self.source

        class BoundedReader:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def fileno(self):
                return self.stream.fileno()

            def read(self, size=-1):
                if size != 4096:
                    raise AssertionError("Source read is not bounded by chunk_size")
                sizes.append(size)
                return self.stream.read(size)

        def bounded_open(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            return BoundedReader(stream) if path == source and args == ("rb",) else stream

        expected = hashlib.sha256(self.payload).hexdigest()
        with patch.object(Path, "open", bounded_open):
            manifest = self.create(expected_source_sha256=expected)
        self.assertGreater(len(sizes), 100)
        self.assertEqual(manifest["source"]["sha256"], expected)
        self.assertEqual(manifest["source"]["bytes"], len(self.payload))
        self.assertEqual(manifest["source"]["stat_before"], manifest["source"]["stat_after"])
        self.assertEqual(manifest["archive"]["sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertLess(manifest["archive_to_source_ratio"], 1)
        manifest = json.loads(json.dumps(manifest))
        result = store.verify_archive(self.archive, manifest, chunk_size=4096)
        self.assertEqual(result["source_sha256"], expected)
        self.assertFalse(result["restored_file_written"])
        restored = self.folder / "restored.bin"
        store.restore_archive(self.archive, restored, manifest, chunk_size=4096)
        self.assertEqual(restored.read_bytes(), self.payload)
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assert_no_temporary()

    def test_verify_does_not_need_original_and_restore_cannot_replace_original(self):
        manifest = self.create()
        self.source.unlink()
        self.assertEqual(store.verify_archive(self.archive, manifest)["state"], "verified")
        with self.assertRaises(ValueError):
            store.restore_archive(self.archive, self.source, manifest)
        self.assertFalse(self.source.exists())

    def test_existing_outputs_and_exclusive_publication_race_are_preserved(self):
        manifest = self.create()
        archive_bytes = self.archive.read_bytes()
        with self.assertRaises(FileExistsError):
            self.create()
        with self.assertRaises(FileExistsError):
            store.restore_archive(self.archive, self.source, manifest)
        self.assertEqual(self.archive.read_bytes(), archive_bytes)
        self.archive.unlink()
        publish = store._publish

        def competing_writer(temporary, destination):
            destination.write_bytes(b"competing-writer")
            publish(temporary, destination)

        with patch.object(store, "_publish", competing_writer), self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(self.archive.read_bytes(), b"competing-writer")
        self.assertEqual(self.source.read_bytes(), self.payload)
        self.assert_no_temporary()

    def test_corruption_and_truncation_fail_without_publishing_restored_file(self):
        manifest = self.create()
        pristine = self.archive.read_bytes()
        corrupt = bytearray(pristine)
        corrupt[-8] ^= 1
        for data in (bytes(corrupt), pristine[:-4]):
            with self.subTest(size=len(data)):
                self.archive.write_bytes(data)
                expected = copy.deepcopy(manifest)
                expected["archive"]["bytes"] = len(data)
                expected["archive"]["sha256"] = hashlib.sha256(data).hexdigest()
                restored = self.folder / "never-published.bin"
                with self.assertRaises(store.ArtifactIntegrityError):
                    store.verify_archive(self.archive, expected, chunk_size=4096)
                with self.assertRaises(store.ArtifactIntegrityError):
                    store.restore_archive(self.archive, restored, expected, chunk_size=4096)
                self.assertFalse(restored.exists())
                self.assert_no_temporary()

    def test_manifest_hash_size_and_schema_mismatches_fail(self):
        manifest = self.create()
        for section in ("source", "archive"):
            changed = copy.deepcopy(manifest)
            changed[section]["sha256"] = "0" * 64
            with self.subTest(section=section), self.assertRaises(store.ArtifactIntegrityError):
                store.verify_archive(self.archive, changed, chunk_size=4096)
        changed = copy.deepcopy(manifest)
        changed["archive"]["bytes"] += 1
        with self.assertRaises(store.ArtifactIntegrityError):
            store.verify_archive(self.archive, changed)
        changed = copy.deepcopy(manifest)
        changed["source"]["bytes"] -= 1
        changed["source"]["stat_before"]["size"] -= 1
        changed["source"]["stat_after"]["size"] -= 1
        with self.assertRaises(store.ArtifactIntegrityError):
            store.verify_archive(self.archive, changed, chunk_size=4096)
        for changed in ({}, {"version": "unsupported"}, dict(manifest, source={})):
            with self.assertRaises(ValueError):
                store.verify_archive(self.archive, changed)

    def test_source_mutation_or_known_hash_mismatch_never_publishes(self):
        unchanged = store._unchanged

        def mutate_after_read(path, stream, before):
            with path.open("ab") as target:
                target.write(b"changed")
            return unchanged(path, stream, before)

        with patch.object(store, "_unchanged", mutate_after_read), self.assertRaises(store.ArtifactIntegrityError):
            self.create()
        self.assertFalse(self.archive.exists())
        self.assert_no_temporary()
        with self.assertRaises(store.ArtifactIntegrityError):
            self.create(expected_source_sha256="0" * 64)
        self.assertFalse(self.archive.exists())
        self.assert_no_temporary()

    def test_empty_stream_and_deterministic_gzip_bytes(self):
        self.source.write_bytes(b"")
        manifest = self.create()
        self.assertIsNone(manifest["archive_to_source_ratio"])
        self.assertEqual(store.verify_archive(self.archive, manifest)["source_bytes"], 0)
        second = self.folder / "another.gz"
        store.archive_file(self.source, second)
        self.assertEqual(self.archive.read_bytes(), second.read_bytes())

    def test_resource_options_rejected_before_writes(self):
        for chunk in (True, 4095, 16777217, 1.5):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                store.archive_file(self.source, self.archive, chunk_size=chunk)
        for level in (False, -1, 10):
            with self.subTest(level=level), self.assertRaises(ValueError):
                self.create(compression_level=level)
        self.assertFalse(self.archive.exists())


if __name__ == "__main__":
    unittest.main()
