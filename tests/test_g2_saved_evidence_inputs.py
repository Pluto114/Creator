"""Evidence-only restoration and complete context fingerprints on synthetic data."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g2_saved_evidence_inputs as saved  # noqa: E402
from creator_eval.evidence_fingerprint import context_fingerprint  # noqa: E402
from creator_eval.live_seed_axis import context_digest  # noqa: E402
from test_g2_unified_seed_axis import admitted  # noqa: E402


def synthetic(folder):
    graph, pre, seeds, actual, context = admitted()
    context["association"]["chain_count"] = len(context["association"]["assignments"])
    selected = graph["selected_readout"]
    selected["support_set_sha256"] = "1"*64
    pre["selected_readout"] = copy.deepcopy(selected)
    graph["axis_admission"]["parent_selected_actual_readout"] = copy.deepcopy(selected)
    row = dict(cohort="fixture", case_id="r01", process_res=504, repeat=0, variant="baseline", fraction=.0025,
        base_snapshot_id="base", graph=graph, native_segments=graph["segments"], pre_unified_graph=graph,
        pre_admission_graph=pre, quantized_graph_sha256=saved.canonical_hash(graph), pre_admission_sha256=saved.canonical_hash(pre),
        unified_route="admitted_seed", unified_input_binding=saved.unified_seed_axis.input_binding(graph, pre, seeds, actual, context))
    scope = dict(cohort=row["cohort"], case_id=row["case_id"], process_res=row["process_res"], base_snapshot_id="base",
        native_segments_sha256=saved.canonical_hash(row["native_segments"]), voxel_size_m=graph["voxel_size"],
        support_set_sha256=selected["support_set_sha256"], actual_points_sha256=selected["actual_points_sha256"], unique_input_count=len(actual))
    source_binding = dict(context_sha256=context["sha256"])
    artifacts = {}
    arrays = {"seed-points":seeds, "actual-points":actual, "packed-seed-mask":np.packbits(np.ones(len(actual), bool), bitorder="little")}
    for name, array in arrays.items():
        path = folder / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        artifacts[name] = dict(path=saved.relative(path), file_sha256=saved.digest(path))
    receipt = dict(scope=scope, scope_sha256=saved.canonical_hash(scope), source_binding=source_binding, artifacts=artifacts,
        selected_assignments=context["association"]["assignments"],
        selected_assignments_sha256=saved.canonical_hash(context["association"]["assignments"]),
        seed_count=len(seeds), actual_point_count=len(actual), seed_points_sha256=saved.canonical_hash(seeds),
        actual_points_sha256=saved.canonical_hash(actual), support_set_sha256=scope["support_set_sha256"], gt_read=False)
    receipt_path = folder / "receipt.json"
    saved.write(receipt_path, receipt)
    row["seed_recovery"] = dict(receipt_path=saved.relative(receipt_path), receipt_sha256=saved.digest(receipt_path),
        scope_sha256=receipt["scope_sha256"], **{name:receipt[name] for name in
            ("seed_count", "actual_point_count", "seed_points_sha256", "actual_points_sha256", "support_set_sha256")})
    instance = saved.SavedEvidenceCase.__new__(saved.SavedEvidenceCase)
    instance.folder, instance.context, instance.saved = folder, context, {"source_binding":source_binding}
    instance.hashes, instance.cache, instance._files, instance._legacy_by_fingerprint = {}, {}, {}, {}
    instance.counts = dict(first_file_sha_checks=0, final_file_sha_checks=0, point_arrays_materialized=0,
        coordinate_semantic_hash_recomputations=0, legacy_context_hash_computations=0,
        context_fingerprint_calls=0, legacy_context_hash_seconds=0., context_fingerprint_seconds=0.)
    instance.output_binding = dict(files={saved.relative(p):dict(sha256=saved.digest(p), bytes=p.stat().st_size) for p in folder.iterdir()})
    instance._base_fingerprint = context_fingerprint(context)
    instance._row_hashes, instance.restore_receipts = {saved.canonical_hash(row)}, []
    return instance, row, artifacts


class EvidenceFingerprint(unittest.TestCase):
    def test_streamed_legacy_digest_exact_with_nan_unicode_numpy_and_large_chunks(self):
        value = dict(z=np.arange(20001, dtype=np.float64).reshape(3, 6667),
            flags=np.ones((7, 2001), bool), scalars=[np.float32(.1), np.int64(8), "原始", -0.],
            missing=np.array([np.nan, np.inf, -np.inf]), empty=np.empty((2, 0)), tuple_value=(1, 2))
        self.assertEqual(saved.legacy_context_digest(value), context_digest(value))

    def test_full_content_and_unknown_fields_change_fingerprint_despite_same_label(self):
        value = dict(sha256="same", views=[dict(K=np.eye(3), bands=np.array([[np.nan, 1.]]))], raw_frames=[dict(id="a")])
        original = context_fingerprint(value)
        for mutate in (lambda v: v["views"][0]["K"].__setitem__((0, 0), 2.),
                       lambda v: v["raw_frames"][0].update(id="b"), lambda v: v.update(unknown_field={"new":True}),
                       lambda v: v["views"][0]["bands"].__setitem__((0, 0), 0.)):
            changed = copy.deepcopy(value)
            mutate(changed)
            self.assertNotEqual(context_fingerprint(changed), original)

    def test_dtype_shape_nan_bytes_and_container_types_are_bound_but_layout_is_not(self):
        value = np.arange(12, dtype=np.int32).reshape(3, 4)
        self.assertNotEqual(context_fingerprint(value), context_fingerprint(value.astype(np.int64)))
        self.assertNotEqual(context_fingerprint(value), context_fingerprint(value.reshape(4, 3)))
        self.assertEqual(context_fingerprint(value.T), context_fingerprint(np.ascontiguousarray(value.T)))
        first = np.array([0x7ff8000000000001], np.uint64).view(np.float64)
        second = np.array([0x7ff8000000000002], np.uint64).view(np.float64)
        self.assertNotEqual(context_fingerprint(first), context_fingerprint(second))
        self.assertNotEqual(context_fingerprint([1, 2]), context_fingerprint((1, 2)))
        with self.assertRaises(TypeError):
            context_fingerprint(dict(unknown=object()))
        with self.assertRaises(TypeError):
            context_fingerprint(np.array([object()], object))


class EvidenceRestoration(unittest.TestCase):
    def test_artifact_sha_headers_and_old_binding_verify_without_loading_coordinates(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            instance, row, _ = synthetic(Path(temp))
            with patch.object(np, "load", side_effect=AssertionError("no coordinate materialization")), \
                 patch.object(saved.old.SavedCase, "restore", side_effect=AssertionError("old array restore forbidden")):
                restored = instance.restore(row)
                checked_files = instance.counts["first_file_sha_checks"]
                again = instance.restore(row)
                self.assertTrue(instance.verify_unchanged()["verified"])
            self.assertNotIn("seed_points", restored)
            self.assertNotIn("actual_points", restored)
            self.assertEqual(restored["evidence_binding"], again["evidence_binding"])
            self.assertEqual(instance.counts["first_file_sha_checks"], checked_files)
            self.assertEqual(instance.counts["legacy_context_hash_computations"], 1)
            self.assertFalse(restored["evidence_binding"]["coordinate_semantic_hashes_recomputed"])
            self.assertFalse(restored["evidence_binding"]["point_arrays_materialized"])
            self.assertEqual(restored["evidence_binding"]["legacy_context_content_sha256"], row["unified_input_binding"]["local_context_content_sha256"])

    def test_original_row_change_and_mutated_context_cannot_reuse_cached_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            instance, row, _ = synthetic(Path(temp))
            changed = copy.deepcopy(row)
            changed["unknown"] = 1
            with self.assertRaisesRegex(ValueError, "Full row"):
                instance.restore(changed)
            instance.restore(row)
            instance.context["row_members"][0][0, 0, 0] = False
            with self.assertRaisesRegex(ValueError, "context mutated"):
                instance.restore(row)

    def test_unused_array_mutation_is_detected_by_required_preseal_verification(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            instance, row, artifacts = synthetic(Path(temp))
            instance.restore(row)
            path = ROOT / artifacts["actual-points"]["path"]
            with path.open("r+b") as stream:
                stream.seek(-1, 2)
                original = stream.read(1)
                stream.seek(-1, 2)
                stream.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "Used source changed"):
                instance.verify_unchanged()

    def test_wrong_declared_coordinate_hash_rejected_without_recomputing_coordinates(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            instance, row, _ = synthetic(Path(temp))
            row["unified_input_binding"]["seed_points_sha256"] = "0"*64
            instance._row_hashes = {saved.canonical_hash(row)}
            with self.assertRaisesRegex(ValueError, "historical input binding"):
                instance.restore(row)

    def test_header_shape_and_case_escape_or_native_payload_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            instance, _, _ = synthetic(Path(temp))
            for path in (ROOT / "outside.npy", Path(temp) / "native-flow.json", Path(temp) / "native-flow.json.gz"):
                with self.assertRaises(ValueError):
                    instance.check(path)
            path = Path(temp) / "truncated.npy"
            np.save(path, np.ones((2, 3)))
            with path.open("ab") as stream:
                stream.write(b"extra")
            with self.assertRaisesRegex(ValueError, "payload size"):
                saved.npy_header(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
