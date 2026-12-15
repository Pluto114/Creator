"""Synthetic complete-inventory and factorial comparison contracts; no truth IO."""

import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_g2_evidence_finite_factorial as quality  # noqa: E402


def original_fixture(scored=False):
    original = dict(rows=[], parent_rows=[])
    for _, field in quality.TRACK_FIELDS:
        for resolution in quality.RESOLUTIONS:
            for case in quality.CASES:
                for arm in quality.ARMS:
                    for scale in quality.SCALES:
                        segments = [[[0., 0., 0.], [0., 1., 0.]]]
                        row = dict(process_res=resolution, repeat=0, case_id=case, variant=arm, fraction=scale,
                            error=None, gt_read=False, native_state="complete",
                            native_source_state="base" if arm == "base" else "accepted",
                            native_segments=[] if arm == "base" else copy.deepcopy(segments),
                            graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_admission_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_unified_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            unified_route="admitted_seed", unified_input_binding=dict(original="binding"),
                            unknown_original_field=dict(preserve=True))
                        if scored:
                            for output in ("common", "native"):
                                set_score(row, .6 if arm in quality.METHODS else .2, output=output)
                        original[field].append(row)
    return original


def normal_fixture(scored=False):
    original = original_fixture(scored)
    normal = dict(rows=[], parent_rows=[], gt_read=False, execution_complete=True,
        all_workers_complete=True, evaluation_allowed=True, case_evidence=[], workers=[],
        counts={name: 0 for name in quality.ZERO_COUNTS})
    for resolution in quality.RESOLUTIONS:
        for case in quality.CASES:
            normal["case_evidence"].append(dict(process_res=resolution, case_id=case,
                all_original_input_bindings_verified=True, failed_rows=0, error=None, gt_read=False))
            normal["workers"].append(dict(process_res=resolution, case_id=case, success=True,
                exit_code=0, timed_out=False, process_tree_drained=True, artifact_bindings_verified=True))
    for _, field in quality.TRACK_FIELDS:
        for factor in quality.FACTORS:
            for original_row in original[field]:
                row = copy.deepcopy(original_row)
                row.update(factorial_variant=factor, factorial_replay={})
                normal[field].append(row)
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


def chosen(normal, factor="combined", field="rows", arm="baseline"):
    return next(row for row in normal[field] if row["factorial_variant"] == factor and row["variant"] == arm)


def report(normal, old=None):
    comparisons = quality.build_comparisons(normal, original_fixture(True) if old is None else old)
    return quality.summarize(normal, comparisons)


class FactorialQuality(unittest.TestCase):
    def test_actual_entry_blocks_missing_factor_before_any_scores_or_writes(self):
        broken = normal_fixture()
        broken["rows"] = [row for row in broken["rows"] if row["factorial_variant"] != "combined"]
        runner = types.SimpleNamespace(RUN=quality.RUN, frozen_plan=lambda: ({}, {}))
        with patch.object(quality.importlib, "import_module", return_value=runner), \
             patch.object(quality, "read", side_effect=lambda path: broken if path.name == "normal.json" else {}) as read, \
             patch.object(quality, "load_source_normal") as source, \
             patch.object(quality, "load_source_scores") as scores, patch.object(quality, "write") as write:
            with self.assertRaises(ValueError):
                quality.evaluate()
            self.assertEqual([call.args[0].name for call in read.call_args_list], ["normal.json", "manifest.json"])
            source.assert_not_called()
            scores.assert_not_called()
            write.assert_not_called()

    def test_exact_720_inventory_and_no_hidden_work(self):
        self.assertEqual(sum(len(rows) for rows in quality.verify_inventory(normal_fixture()).values()), 720)
        mutations = [lambda n: n["rows"].pop(),
            lambda n: n["rows"].__setitem__(-1, copy.deepcopy(n["rows"][0])),
            lambda n: n["rows"][0].update(factorial_variant="future_factor"),
            lambda n: n["rows"][0].update(repeat=True),
            lambda n: n["parent_rows"][0].update(error="synthetic failure"),
            lambda n: n["parent_rows"][0].pop("unified_input_binding"),
            lambda n: n["rows"][0].pop("factorial_replay"),
            lambda n: n["workers"].pop(), lambda n: n["case_evidence"].pop(),
            lambda n: n["workers"][0].update(artifact_bindings_verified=False),
            lambda n: n["case_evidence"][0].update(all_original_input_bindings_verified=False),
            lambda n: n.update(evaluation_allowed=False),
            lambda n: n["counts"].update(fresh_fit_calls=1),
            lambda n: n["counts"].update(fresh_reader_calls=1),
            lambda n: n["counts"].update(fresh_rgb_calls=False)]
        for mutate in mutations:
            value = normal_fixture()
            mutate(value)
            with self.assertRaises((ValueError, KeyError)):
                quality.verify_inventory(value)

    def test_original_rows_exact_except_output_and_declared_metadata(self):
        original, normal = original_fixture(), normal_fixture()
        normal["rows"][0]["graph"]["segments"] = []
        self.assertTrue(quality.compare_source_rows(normal, original))
        normal["rows"][0]["unknown_original_field"]["preserve"] = False
        with self.assertRaisesRegex(ValueError, "outside graph"):
            quality.compare_source_rows(normal, original)
        normal = normal_fixture()
        normal["rows"][0]["native_segments"] = [[[1., 1., 1.], [2., 2., 2.]]]
        with self.assertRaises(ValueError):
            quality.compare_source_rows(normal, original)

    def test_mutually_consistent_receipts_still_bind_actual_source_and_native(self):
        row = normal_fixture()["rows"][0]
        old_graph_sha = quality.canonical(row["graph"])
        binding = dict(factorial_variant=row["factorial_variant"], sealed_candidate_normal_sha256="a"*64,
            original_unified_input=copy.deepcopy(row["unified_input_binding"]), old_graph_sha256=old_graph_sha,
            native_segments_sha256=quality.canonical(row["native_segments"]))
        row["factorial_replay"].update(old_graph_sha256=old_graph_sha, input_binding=copy.deepcopy(binding))
        row["graph"]["evidence_finite_factorial"] = dict(factorial_variant=row["factorial_variant"], input_binding=copy.deepcopy(binding))
        self.assertTrue(quality.verify_factor_input_binding(row, "a"*64))
        for name, wrong in (("sealed_candidate_normal_sha256", "b"*64),
                ("original_unified_input", {"original": "wrong"}),
                ("old_graph_sha256", "b"*64), ("native_segments_sha256", "b"*64),
                ("factorial_variant", "finite_only")):
            changed = copy.deepcopy(row)
            changed["factorial_replay"]["input_binding"][name] = wrong
            changed["graph"]["evidence_finite_factorial"]["input_binding"][name] = wrong
            with self.assertRaises(ValueError):
                quality.verify_factor_input_binding(changed, "a"*64)

    def test_complete_pair_control_effect_and_na_denominators(self):
        current, old = normal_fixture(True), original_fixture(True)
        comparisons = quality.build_comparisons(current, old)
        self.assertEqual({name: len(values) for name, values in comparisons.items()}, dict(
            same_slot_common_comparisons=720, same_batch_common_controls=1080,
            finite_output_diagnostics=720, native_exact_comparisons=720,
            main_effect_comparisons=480, main_effect_finite_diagnostics=480))
        result = quality.summarize(current, comparisons)
        self.assertFalse(result["any_variant_development_retained"])
        self.assertTrue(result["complete_batch_scoring_pass"])
        for factor in quality.FACTORS:
            value = result["by_factorial_variant"][factor]
            self.assertEqual(value["total_rows"], 240)
            self.assertEqual(value["native_inapplicable"], 40)
            self.assertTrue(value["native_exact"])
            self.assertTrue(value["old_common_protection_pass"])
            for track, _ in quality.TRACK_FIELDS:
                self.assertEqual(value["same_batch_common_controls"][track]["comparisons"], 180)
        self.assertTrue(all(value["comparisons"] == 240 for value in result["main_effects"].values()))

    def test_gates_are_per_factor_and_main_effect_direction_is_combined_minus_single(self):
        normal = normal_fixture(True)
        set_score(chosen(normal, "selection_only"), .8)
        set_score(chosen(normal, "finite_only"), .7)
        set_score(chosen(normal, "combined"), .9)
        comparisons = quality.build_comparisons(normal, original_fixture(True))
        result = quality.summarize(normal, comparisons)
        self.assertTrue(all(value["development_retention_gate_passed"] for value in result["by_factorial_variant"].values()))
        for category, delta in (("combined_vs_selection_only", .1), ("combined_vs_finite_only", .2)):
            changed = [row for row in comparisons["main_effect_comparisons"] if row["category"] == category and row["recovery_gain"]]
            self.assertEqual(len(changed), 1)
            self.assertAlmostEqual(changed[0]["recovery_delta"], delta)
            self.assertEqual(changed[0]["old_row_key"][0], category.removeprefix("combined_vs_"))
            self.assertEqual(changed[0]["new_row_key"][0], "combined")
        normal = normal_fixture(True)
        set_score(chosen(normal, "selection_only"), .8)
        value = report(normal)
        self.assertTrue(value["by_factorial_variant"]["selection_only"]["development_retention_gate_passed"])
        self.assertFalse(value["by_factorial_variant"]["finite_only"]["development_retention_gate_passed"])
        self.assertFalse(value["by_factorial_variant"]["combined"]["development_retention_gate_passed"])

    def test_false_or_gap_reduction_counts_as_gain_without_recovery_gain(self):
        for metric in ("false", "gap"):
            original, normal = original_fixture(True), normal_fixture(True)
            target = chosen(normal)
            old = next(row for row in original["rows"] if quality.source_key(row) == quality.source_key(target))
            if metric == "false":
                set_score(old, .6, precision=.8)
                set_score(target, .6, precision=.9)
            else:
                set_score(old, .6, gap=.02)
                set_score(target, .6, gap=.01)
            result = report(normal, original)["by_factorial_variant"]["combined"]
            self.assertEqual(result["same_slot_common"]["recovery_gain"], 0)
            self.assertTrue(result["development_retention_gate_passed"])

    def test_parent_loss_blocks_its_factor_without_averaging_across_tracks(self):
        normal = normal_fixture(True)
        set_score(chosen(normal), .9)
        set_score(chosen(normal, field="parent_rows"), .1)
        result = report(normal)["by_factorial_variant"]["combined"]
        self.assertTrue(result["any_declared_improvement"])
        self.assertFalse(result["old_common_protection_pass"])
        self.assertFalse(result["development_retention_gate_passed"])
        self.assertEqual(result["same_slot_common"]["recovery_loss"], 1)

    def test_one_scoring_failure_blocks_all_factor_gates_and_is_retained(self):
        normal = normal_fixture(True)
        for factor in quality.FACTORS:
            set_score(chosen(normal, factor), .9)
        broken = chosen(normal, "finite_only", field="parent_rows")
        broken["common_evaluation"].update(physical=None, scoring_error="synthetic scoring failure", false_predicted_length_m=None)
        result = report(normal)
        self.assertEqual(result["scoring_errors"], 1)
        self.assertEqual(result["scoring_failures"][0]["row_key"][0], "finite_only")
        self.assertFalse(result["complete_batch_scoring_pass"])
        self.assertFalse(result["any_variant_development_retained"])

    def test_native_score_or_geometry_difference_blocks_the_factor(self):
        for mutation in ("geometry", "score"):
            normal = normal_fixture(True)
            row = chosen(normal)
            set_score(row, .9)
            if mutation == "geometry":
                row["native_segments"][0][0][0] = .01
            else:
                row["native_evaluation"]["physical"]["recovery_fraction"] = .8
            result = report(normal)["by_factorial_variant"]["combined"]
            self.assertFalse(result["native_exact"])
            self.assertFalse(result["development_retention_gate_passed"])

    def test_controls_and_finite_components_are_separate_from_old_slot_gate(self):
        original, normal = original_fixture(True), normal_fixture(True)
        for collection in (original["rows"], normal["rows"]):
            for row in collection:
                if row["variant"] in quality.CONTROLS:
                    set_score(row, .9)
        target = chosen(normal)
        set_score(target, .7)
        target["common_evaluation"]["physical"].update(segment_count=2, boundary_count=4,
            boundary_bijection_state="boundary_count_mismatch", boundary_max_error_m=None)
        comparisons = quality.build_comparisons(normal, original)
        result = quality.summarize(normal, comparisons)
        selected = result["by_factorial_variant"]["combined"]
        self.assertTrue(selected["development_retention_gate_passed"])
        self.assertFalse(selected["same_batch_common_controls"]["strategy"]["protected"])
        finite = next(row for row in comparisons["finite_output_diagnostics"]
            if row["row_key"] == list(quality.key(target)) and row["track"] == "strategy")
        self.assertTrue(finite["segment_count_changed"])
        self.assertIsNone(finite["endpoint_error_delta_m"])
        self.assertFalse(result["endpoint_or_component_gate_added"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
