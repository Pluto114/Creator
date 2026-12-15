"""Synthetic saved-input evaluation contracts; no GT or model runs."""

import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_g2_balanced_seed_axis as quality  # noqa: E402


def normal_fixture():
    normal = dict(rows=[], parent_rows=[], gt_read=False, execution_complete=True,
        all_workers_complete=True, evaluation_allowed=True, case_evidence=[], workers=[],
        counts={name: 0 for name in ("failed_rows", "failed_parent_rows", "worker_failures", "fresh_rgb_calls",
            "fresh_da3_calls", "fresh_native_calls", "fresh_reader_calls", "fresh_association_searches")})
    for resolution in quality.RESOLUTIONS:
        for case in quality.CASES:
            normal["case_evidence"].append(dict(process_res=resolution, case_id=case,
                all_original_input_bindings_verified=True, failed_rows=0, error=None, gt_read=False))
            normal["workers"].append(dict(process_res=resolution, case_id=case, success=True,
                exit_code=0, timed_out=False, process_tree_drained=True, artifact_bindings_verified=True))
            for _, field in quality.TRACK_FIELDS:
                for arm in quality.ARMS:
                    for scale in quality.SCALES:
                        segments = [[[0., 0., 0.], [0., 1., 0.]]]
                        normal[field].append(dict(process_res=resolution, repeat=0, case_id=case,
                            variant=arm, fraction=scale, error=None, gt_read=False,
                            native_state="complete", native_source_state="base" if arm == "base" else "accepted",
                            native_segments=[] if arm == "base" else copy.deepcopy(segments),
                            graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_admission_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_unified_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            unified_route="admitted_seed", unified_input_binding=dict(original="binding"),
                            unknown_original_field=dict(preserve=True)))
    return normal


def set_score(row, recovery, *, precision=1., gap=0., length=1., output="common"):
    applicable = output == "common" or row["variant"] != "base"
    physical = dict(recovery_fraction=recovery, precision_fraction=precision, total_length_m=length,
        guarded_gap_false_length_m=gap, segment_count=1, boundary_count=2,
        boundary_bijection_state="scored", boundary_max_error_m=.01, signed_length_error_m=length-1.) if applicable else None
    row[output + "_evaluation"] = dict(applicable=applicable, physical=physical, scoring_error=None,
        state="complete", empty=not applicable or length == 0,
        false_predicted_length_m=quality.metrics.false_length(physical),
        unavailable_reason=None if applicable else "base_has_no_native_centerline")


def scored_fixture():
    normal = normal_fixture()
    for _, field in quality.TRACK_FIELDS:
        for row in normal[field]:
            recovery = .6 if row["variant"] in quality.METHODS else .2
            set_score(row, recovery)
            set_score(row, recovery, output="native")
    return normal


def changed_baseline(normal):
    return next(row for row in normal["rows"] if row["variant"] == "baseline")


class BalancedSelectorQuality(unittest.TestCase):
    def test_actual_entry_rejects_incomplete_normal_before_scores_truth_or_writes(self):
        broken = normal_fixture()
        broken["rows"].pop()
        runner = types.SimpleNamespace(RUN=quality.RUN, frozen_plan=lambda: ({}, {}))
        with patch.object(quality.importlib, "import_module", return_value=runner), \
             patch.object(quality, "read", side_effect=lambda path: broken if path.name == "normal.json" else {}) as read, \
             patch.object(quality, "load_source_normal") as source_normal, \
             patch.object(quality, "load_source_scores") as scores, patch.object(quality, "write") as write:
            with self.assertRaises(ValueError):
                quality.evaluate()
            self.assertEqual([call.args[0].name for call in read.call_args_list], ["normal.json", "manifest.json"])
            source_normal.assert_not_called()
            scores.assert_not_called()
            write.assert_not_called()

    def test_fixed_old_scores_bind_full_rows_and_never_select_repeat_one(self):
        originals, scores = normal_fixture(), scored_fixture()
        declarations, documents = [], {}
        for resolution in quality.RESOLUTIONS:
            declaration = dict(process_res=resolution, run_id=quality.SOURCE_IDS[resolution], repeat=0,
                normal_sha256="normal-" + str(resolution), plan_sha256="plan-" + str(resolution),
                evaluation_sha256="evaluation-" + str(resolution))
            declarations.append(declaration)
            evaluation = dict(run_id=declaration["run_id"], normal_sha256=declaration["normal_sha256"],
                plan_sha256=declaration["plan_sha256"], physical_policy=quality.POLICY, truth_hashes={})
            for _, field in quality.TRACK_FIELDS:
                selected = copy.deepcopy([row for row in scores[field] if row["process_res"] == resolution])
                evaluation[field] = selected
                if resolution == 504:
                    other = copy.deepcopy(selected)
                    for row in other:
                        row["repeat"] = 1
                        set_score(row, 1.)
                    evaluation[field] = selected + other
            documents[declaration["run_id"]] = evaluation
        plan = dict(config=dict(source_runs=declarations), truths={})
        with patch.object(quality, "digest", side_effect=lambda path: "evaluation-" + str(504 if path.parent.name == quality.SOURCE_IDS[504] else 756)), \
             patch.object(quality, "read", side_effect=lambda path: copy.deepcopy(documents[path.parent.name])):
            bound = quality.load_source_scores(plan, originals)
            self.assertEqual(len(bound["rows"]), 120)
            self.assertTrue(all(row["repeat"] == 0 for row in bound["rows"]))
            documents[quality.SOURCE_IDS[504]]["rows"][0]["unknown_original_field"]["preserve"] = False
            with self.assertRaisesRegex(ValueError, "detached"):
                quality.load_source_scores(plan, originals)

    def test_exact_240_inventory_requires_all_ten_cases_and_outputs(self):
        self.assertEqual(sum(len(rows) for rows in quality.verify_inventory(normal_fixture()).values()), 240)
        mutations = [lambda n: n["rows"].pop(),
            lambda n: n["rows"].__setitem__(-1, copy.deepcopy(n["rows"][0])),
            lambda n: n["case_evidence"].pop(), lambda n: n.update(evaluation_allowed=False),
            lambda n: n["parent_rows"][0].pop("unified_input_binding"),
            lambda n: n["parent_rows"][0].update(error="synthetic failure"),
            lambda n: n["case_evidence"][0].update(all_original_input_bindings_verified=False),
            lambda n: n["workers"][0].update(artifact_bindings_verified=False),
            lambda n: n["counts"].update(fresh_reader_calls=1),
            lambda n: n["rows"][0].update(repeat=True)]
        for mutate in mutations:
            value = normal_fixture()
            mutate(value)
            with self.assertRaises((ValueError, KeyError)):
                quality.verify_inventory(value)

    def test_only_graph_and_declared_replay_metadata_can_change(self):
        old, new = normal_fixture(), normal_fixture()
        new["rows"][0]["graph"]["segments"] = []
        new["rows"][0]["balanced_replay"] = dict(new=True)
        self.assertTrue(quality.compare_source_rows(new, old))
        new["rows"][0]["unknown_original_field"]["preserve"] = False
        with self.assertRaisesRegex(ValueError, "outside graph"):
            quality.compare_source_rows(new, old)
        new = normal_fixture()
        new["rows"][1]["native_source_state"] = "changed"
        with self.assertRaises(ValueError):
            quality.compare_source_rows(new, old)

    def test_complete_comparison_and_na_denominators_no_automatic_gain(self):
        current, previous = scored_fixture(), scored_fixture()
        comparisons = quality.build_comparisons(current, previous)
        self.assertEqual({k: len(v) for k, v in comparisons.items()}, dict(
            same_slot_common_comparisons=240, same_batch_common_controls=360,
            finite_output_diagnostics=240, native_exact_comparisons=240))
        report = quality.summarize(current, comparisons)
        self.assertTrue(report["old_common_protection_pass"])
        self.assertTrue(report["native_exact"])
        self.assertFalse(report["development_retention_gate_passed"])
        self.assertEqual(report["native_inapplicable"], 40)
        self.assertEqual(report["same_batch_common_controls"]["strategy"]["comparisons"], 180)
        self.assertEqual(report["same_batch_common_controls"]["parent"]["comparisons"], 180)

    def test_false_or_gap_reduction_counts_without_recall_gain(self):
        for change in ("false", "gap"):
            old, new = scored_fixture(), scored_fixture()
            a, b = changed_baseline(old), changed_baseline(new)
            if change == "false":
                set_score(a, .6, precision=.8)
                set_score(b, .6, precision=.9)
            else:
                set_score(a, .6, gap=.02)
                set_score(b, .6, gap=.01)
            result = quality.summarize(new, quality.build_comparisons(new, old))
            self.assertEqual(result["same_slot_common"]["recovery_gain"], 0)
            self.assertTrue(result["development_retention_gate_passed"])

    def test_one_parent_regression_cannot_be_averaged_away_by_strategy_gain(self):
        old, new = scored_fixture(), scored_fixture()
        set_score(changed_baseline(new), .9)
        set_score(new["parent_rows"][0], .1)
        result = quality.summarize(new, quality.build_comparisons(new, old))
        self.assertTrue(result["any_declared_improvement"])
        self.assertFalse(result["old_common_protection_pass"])
        self.assertFalse(result["development_retention_gate_passed"])

    def test_controls_and_finite_outputs_remain_separate_from_retention_gate(self):
        old, new = scored_fixture(), scored_fixture()
        for normal in (old, new):
            for row in normal["rows"]:
                if row["variant"] in quality.CONTROLS:
                    set_score(row, .9)
        candidate = changed_baseline(new)
        set_score(candidate, .7)
        candidate["common_evaluation"]["physical"].update(segment_count=2, boundary_count=4,
            boundary_bijection_state="boundary_count_mismatch", boundary_max_error_m=None)
        comparisons = quality.build_comparisons(new, old)
        result = quality.summarize(new, comparisons)
        self.assertTrue(result["development_retention_gate_passed"])
        self.assertFalse(result["same_batch_common_controls"]["strategy"]["protected"])
        diagnostic = next(d for d in comparisons["finite_output_diagnostics"] if d["row_key"] == list(quality.key(candidate)) and d["track"] == "strategy")
        self.assertTrue(diagnostic["segment_count_changed"])
        self.assertIsNone(diagnostic["endpoint_error_delta_m"])
        self.assertFalse(result["endpoint_or_component_gate_added"])

    def test_native_difference_and_scoring_failure_block_positive_common_result(self):
        old, new = scored_fixture(), scored_fixture()
        set_score(changed_baseline(new), .9)
        changed_baseline(new)["native_segments"][0][0][0] = .01
        result = quality.summarize(new, quality.build_comparisons(new, old))
        self.assertFalse(result["native_exact"])
        self.assertFalse(result["development_retention_gate_passed"])
        new = scored_fixture()
        set_score(changed_baseline(new), .9)
        new["parent_rows"][0]["common_evaluation"].update(physical=None, scoring_error="synthetic score error", false_predicted_length_m=None)
        result = quality.summarize(new, quality.build_comparisons(new, old))
        self.assertEqual(result["scoring_errors"], 1)
        self.assertFalse(result["old_common_protection_pass"])
        self.assertFalse(result["development_retention_gate_passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
