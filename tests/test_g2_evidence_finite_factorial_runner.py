"""Non-author runner contracts with synthetic rows; no model, GT or scoring IO."""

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
import run_g2_evidence_finite_factorial as runner  # noqa: E402


def row(resolution=504, case="r01", arm="base", scale=.0025):
    return dict(process_res=resolution, case_id=case, variant=arm, fraction=scale, repeat=0,
        graph=dict(state="complete", segments=[[[0., 0., 0.], [0., 1., 0.]]], voxel_size=.1),
        pre_unified_graph=dict(state="complete"), pre_admission_graph=dict(state="complete"),
        unified_input_binding=dict(method_version="original", route="passthrough"), unified_route="passthrough",
        native_segments=[], native_state="complete", native_source_state="base", error=None, gt_read=False,
        unknown_original_field=dict(preserve=True))


def stored(original, pair=None):
    result = copy.deepcopy(original)
    result["balanced_replay"] = dict(source_row_sha256=runner.canonical_hash(original))
    result["graph"] = dict(seed_axis_selection=dict(candidates={} if pair is None else pair))
    return result


def restore_fixture():
    restored = Mock()
    restored.context = dict(sha256="same-association-label", views=[dict(value=1.)], raw_frames=[])
    restored.restore.return_value = dict(pre_admission_graph={}, seed_points=None, actual_points=None, local_context=None)
    return restored


def fake_finite(graph, *, binding, context, native_segments):
    result = copy.deepcopy(graph)
    result["finite_interval_witness"] = dict(input_binding=binding, test_receipt=True)
    return result


class FactorialRunner(unittest.TestCase):
    def test_sealed_pair_cannot_move_between_rows_or_lose_original_fields(self):
        original = row()
        original["unified_route"] = "admitted_seed"
        pair = dict(original={"id": "a"}, seed={"id": "b"})
        sealed = stored(original, pair)
        self.assertEqual(runner.candidate_pair(original, sealed), pair)
        mutations = [lambda r: r["balanced_replay"].update(source_row_sha256="0"*64),
            lambda r: r.update(case_id="r02"),
            lambda r: r["unknown_original_field"].update(preserve=False),
            lambda r: r["graph"]["seed_axis_selection"]["candidates"].pop("seed")]
        for mutate in mutations:
            broken = copy.deepcopy(sealed)
            mutate(broken)
            with self.assertRaises(ValueError):
                runner.candidate_pair(original, broken)
        self.assertIsNone(runner.candidate_pair(row(), stored(row())))

    def test_cache_binds_native_and_full_context_not_only_association_label(self):
        original, restored, cache, counts = row(), restore_fixture(), {}, Counter()
        with patch.object(runner.finite, "input_binding", return_value={"test": "binding"}), \
             patch.object(runner.finite, "refine_graph", side_effect=fake_finite) as refine:
            result, reused = runner.execute_factors(original, stored(original), restored, cache, counts, "candidate-sha")
            self.assertFalse(reused)
            _, reused = runner.execute_factors(original, stored(original), restored, cache, counts, "candidate-sha")
            self.assertTrue(reused)
            restored.context["views"][0]["value"] = 2.
            _, reused = runner.execute_factors(original, stored(original), restored, cache, counts, "candidate-sha")
            self.assertFalse(reused)
            changed_native = copy.deepcopy(original)
            changed_native["native_segments"] = [[[0., 0., 0.], [0., 2., 0.]]]
            _, reused = runner.execute_factors(changed_native, stored(changed_native), restored, cache, counts, "candidate-sha")
            self.assertFalse(reused)
            _, reused = runner.execute_factors(changed_native, stored(changed_native), restored, cache, counts, "other-candidate-sha")
            self.assertFalse(reused)
        self.assertEqual(refine.call_count, 4)
        self.assertEqual(restored.restore.call_count, 5)
        self.assertEqual(counts["fresh_factorial_input_calls"], 4)
        self.assertEqual(counts["exact_same_input_reuses"], 1)
        for factor, (graph, binding) in result.items():
            receipt = graph["evidence_finite_factorial"]
            self.assertEqual(binding["factorial_variant"], factor)
            self.assertEqual(receipt["input_binding"], binding)
            self.assertEqual(receipt["output_segments_sha256"], runner.canonical_hash(graph["segments"]))

    def test_context_mutation_during_transform_cannot_enter_success_cache(self):
        original, restored, cache = row(), restore_fixture(), {}

        def mutate(graph, **kwargs):
            kwargs["context"]["views"][0]["value"] = 9.
            return fake_finite(graph, **kwargs)

        with patch.object(runner.finite, "input_binding", return_value={}), \
             patch.object(runner.finite, "refine_graph", side_effect=mutate):
            with self.assertRaises(ValueError):
                runner.execute_factors(original, stored(original), restored, cache, Counter(), "candidate-sha")
        self.assertTrue(cache)
        self.assertTrue(all(error for _, error in cache.values()))

    def test_failed_transform_is_cached_and_all_three_rows_keep_the_error(self):
        original, restored, cache, counts = row(), restore_fixture(), {}, Counter()
        before = copy.deepcopy(original)
        with patch.object(runner.finite, "input_binding", return_value={}), \
             patch.object(runner.finite, "refine_graph", side_effect=ValueError("synthetic finite failure")) as refine:
            first = runner.replay_row(original, stored(original), "parent", "source", restored, cache, counts, "candidate")
            second = runner.replay_row(original, stored(original), "strategy", "source", restored, cache, counts, "candidate")
        self.assertEqual(refine.call_count, 1)
        self.assertEqual(original, before)
        self.assertEqual(len(first + second), 6)
        self.assertTrue(all(r["graph"] is None and r["error"] and not r["factorial_replay"]["success"] for r in first + second))
        self.assertEqual({r["factorial_variant"] for r in first}, set(runner.FACTORS))

    def test_failed_case_inventory_retains_every_one_of_720_slots(self):
        rows = [row for resolution in (504, 756) for case in runner.CASES for track in ("parent", "strategy")
            for row in runner.failed_rows(resolution, case, track, "synthetic source failure")]
        identities = {(r["process_res"], r["case_id"], r["variant"], r["fraction"], r["factorial_variant"], r["factorial_replay"]["track"]) for r in rows}
        self.assertEqual(len(rows), 720)
        self.assertEqual(len(identities), 720)
        self.assertTrue(all(r["graph"] is None and r["error"] for r in rows))

    def test_all_failed_normal_is_written_completely_and_blocks_evaluation(self):
        candidates = {field: [stored(row(res, case, arm, scale)) for res in (504, 756) for case in runner.CASES
            for arm in runner.ARMS for scale in runner.SCALES] for field in ("rows", "parent_rows")}
        hashes = {runner.relative(runner.saved.source_folder(res, case) / "normal.json"): "a"*64
            for res in (504, 756) for case in runner.CASES}
        plan = dict(environment={"synthetic": True}, direct_hashes=hashes)
        real_digest = runner.digest
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            run = Path(temporary)
            with patch.object(runner, "RUN", run), patch.object(runner, "frozen_plan", return_value=(plan, {"plan_sha256": "f"*64})), \
                 patch.object(runner, "environment", return_value=plan["environment"]), \
                 patch.object(runner, "read", return_value=candidates), \
                 patch.object(runner, "digest", side_effect=lambda p: "c"*64 if p == runner.CANDIDATES / "normal.json" else real_digest(p)), \
                 patch.object(runner.saved, "SavedCase", side_effect=ValueError("synthetic unavailable source")):
                self.assertEqual(runner.normal(), 1)
            normal = json.loads((run / "normal.json").read_text(encoding="utf-8"))
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(normal["rows"]), 360)
            self.assertEqual(len(normal["parent_rows"]), 360)
            self.assertEqual(normal["counts"]["failed_rows"], 360)
            self.assertEqual(normal["counts"]["failed_parent_rows"], 360)
            self.assertEqual(normal["counts"]["worker_failures"], 10)
            self.assertFalse(normal["evaluation_allowed"])
            self.assertFalse(normal["execution_complete"])
            self.assertEqual(manifest["state"], "normal_failed")

    def test_frozen_source_and_output_binding_detect_content_mutation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            folder = Path(temporary)
            for name in ("normal.json", "case-evidence.json"):
                runner.write(folder / name, {"state": "complete"})
            path = folder / "normal.json"
            hashes = {runner.relative(path): runner.digest(path)}
            runner.verify(hashes)
            binding = runner.bind_output_files(folder)
            self.assertTrue(runner.verify_output_binding(folder, binding))
            path.write_text('{"state":"changed"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.verify(hashes)
            with self.assertRaises(ValueError):
                runner.verify_output_binding(folder, binding)

    def test_normal_guard_rejects_truth_scores_generator_and_native_payload(self):
        for name in ("data/eval_gt/a.json", "data/evaluation/a.json", "data/a/evaluation.json",
                     "data/a/generation-checks.json", "data/a/native-flow.json.gz", "data/rendered-rgb/a.png"):
            with self.subTest(name=name), self.assertRaises(PermissionError):
                runner.normal_guard("open", (str(ROOT / name), "r", 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
