"""Synthetic single-repeat gate and fixed-504 resource-comparison contracts."""

import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_g2_acceptance_756 as quality  # noqa: E402


def normal_fixture(resolution=756, repeats=(0,)):
    normal = dict(rows=[], parent_rows=[], workers=[], repeatability_cases=[], gt_read=False,
        execution_complete=True, all_workers_complete=True, evaluation_allowed=True,
        counts=dict(failed_rows=0, failed_parent_rows=0, worker_failures=0,
            fresh_rgb_completed=5*len(repeats), fresh_da3_completed=5*len(repeats), fresh_base_snapshots=5*len(repeats)))
    for repeat in repeats:
        for case in quality.CASES:
            normal["workers"].append(dict(repeat=repeat, case_id=case, exit_code=0, timed_out=False,
                process_tree_drained=True, success=True, artifact_bindings_verified=True))
            normal["repeatability_cases"].append(dict(repeat=repeat, case_id=case,
                environment_semantics=dict(torch="frozen", tf32=True, threads=8),
                input_semantics=dict(case=case, process_res=resolution, model="large", seeds=dict(seed=0),
                    source_hashes={"same_algorithm.py": "a"*64}, arbitrary_input=dict(must_remain=True))))
            for field in ("rows", "parent_rows"):
                for arm in quality.ARMS:
                    for fraction in quality.SCALES:
                        segments = [[[0., 0., 0.], [0., 1., 0.]]]
                        normal[field].append(dict(repeat=repeat, case_id=case, variant=arm, fraction=fraction,
                            process_res=resolution, native_state="complete", native_source_state="base" if arm == "base" else "accepted",
                            native_segments=[] if arm == "base" else copy.deepcopy(segments), error=None, gt_read=False,
                            graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_admission_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            pre_unified_graph=dict(state="complete", segments=copy.deepcopy(segments)),
                            unified_route="passthrough", unified_input_binding=dict(hash="f"*64),
                            base_snapshot_id="b"*64, context_sha256="c"*64, unknown=dict(retain=True)))
    return normal


def set_score(row, recovery, *, precision=1., length=1., output=None, gap=0.):
    for name in (output,) if output else ("common", "native"):
        applicable = name == "common" or row["variant"] != "base"
        physical = dict(segment_count=1, total_length_m=length, truth_length_m=1., signed_length_error_m=length-1.,
            boundary_count=2, boundary_bijection_state="scored", boundary_max_error_m=.01,
            recovery_fraction=recovery, precision_fraction=precision, truth_to_prediction_p95_m=.01,
            prediction_to_truth_p95_m=.01, guarded_gap_false_length_m=gap, guarded_gap_length_m=0.) if applicable else None
        row[name + "_evaluation"] = dict(applicable=applicable, physical=physical, scoring_error=None,
            state="complete", empty=length == 0 if applicable else True,
            false_predicted_length_m=quality.metrics.false_length(physical),
            unavailable_reason=None if applicable else "base_has_no_native_centerline")


def scored_fixture(resolution=756, repeats=(0,)):
    result = normal_fixture(resolution, repeats)
    for row in result["rows"] + result["parent_rows"]:
        set_score(row, .6 if row["variant"] in quality.METHODS else .2)
    return result


def plan_fixture(resolution):
    return dict(process_res=resolution, cases=list(quality.CASES), direct_hashes=dict(rgb="a"*64),
        method=dict(radius=.1), method_sha256="d"*64, cad=dict(fixed=True), anchors=dict(mark=[1, 2]),
        local_model=dict(repo_id="large", revision="frozen"), environment=dict(tf32=True, threads=8),
        source_hashes={"algorithm.py": "f"*64, f"runner{resolution}.py": "b"*64})


class SingleRepeatQuality(unittest.TestCase):
    def test_single_repeat_120_passes_without_old_240_gate(self):
        normal = normal_fixture()
        verified = quality.verify_inventory(normal)
        self.assertEqual(sum(len(rows) for rows in verified.values()), 120)
        with self.assertRaises(ValueError):
            quality.verify_inventory(normal_fixture(756, (0, 1)))
        before = (quality.metrics.RUN, quality.metrics.ROOT, quality.metrics.runner)
        quality.verify_inventory(normal)
        self.assertEqual(before, (quality.metrics.RUN, quality.metrics.ROOT, quality.metrics.runner))

    def test_missing_duplicate_failed_or_mixed_base_inventory_blocks(self):
        mutations = [lambda n: n["rows"].pop(), lambda n: n["rows"].__setitem__(-1, copy.deepcopy(n["rows"][0])),
            lambda n: n["workers"].__setitem__(-1, copy.deepcopy(n["workers"][0])),
            lambda n: n["workers"][0].update(process_tree_drained=False),
            lambda n: n["rows"][0].update(native_state="error"),
            lambda n: n["rows"][0].update(base_snapshot_id="9"*64),
            lambda n: n.update(evaluation_allowed=False),
            lambda n: n["rows"][0].pop("unified_input_binding")]
        for mutate in mutations:
            normal = normal_fixture()
            mutate(normal)
            with self.assertRaises(ValueError):
                quality.verify_inventory(normal)

    def test_actual_entry_stops_before_historical_scores_truth_or_writes(self):
        broken = normal_fixture()
        broken["rows"].pop()
        fake_runner = types.SimpleNamespace(RUN=quality.RUN, REPEATS=(0,), frozen_plan=lambda: ({}, {}))
        with patch.object(quality.importlib, "import_module", return_value=fake_runner), \
             patch.object(quality, "read", side_effect=lambda p: broken if p.name == "normal.json" else {}) as read, \
             patch.object(quality, "load_fixed_504") as historical, patch.object(quality, "write") as write:
            with self.assertRaises(ValueError):
                quality.evaluate()
            self.assertEqual([c.args[0].name for c in read.call_args_list], ["normal.json", "manifest.json"])
            historical.assert_not_called()
            write.assert_not_called()

    def test_historical_binding_selects_zero_even_when_one_is_better(self):
        normal = normal_fixture(504, (0, 1))
        evaluation = copy.deepcopy(normal)
        for row in evaluation["rows"] + evaluation["parent_rows"]:
            set_score(row, .1 if row["repeat"] == 0 else 1.)
        selected = quality.bind_scored_rows(normal, evaluation)
        self.assertEqual(len(selected["rows"]), 60)
        self.assertTrue(all(r["repeat"] == 0 and r["common_evaluation"]["physical"]["recovery_fraction"] == .1
                            for r in selected["rows"]))
        evaluation["rows"][0]["unknown"]["retain"] = False
        with self.assertRaisesRegex(ValueError, "detached"):
            quality.bind_scored_rows(normal, evaluation)
        with patch.object(quality, "digest") as digest:
            with self.assertRaisesRegex(ValueError, "repeat zero"):
                quality.load_fixed_504(dict(config=dict(baseline_504=dict(run_id=quality.OLD_RUN_ID, repeat=1))), {})
            digest.assert_not_called()

    def test_cross_plan_and_case_environment_input_binding(self):
        new, old = plan_fixture(756), plan_fixture(504)
        self.assertTrue(quality.compare_plan_conditions(new, old)["equal_shared_source_count"])
        for name in ("local_model", "environment", "direct_hashes", "method"):
            changed = copy.deepcopy(new)
            changed[name]["unexpected"] = True
            with self.assertRaises(ValueError):
                quality.compare_plan_conditions(changed, old)
        changed = copy.deepcopy(new)
        changed["source_hashes"]["algorithm.py"] = "0"*64
        with self.assertRaises(ValueError):
            quality.compare_plan_conditions(changed, old)
        current, historical = normal_fixture(), normal_fixture(504, (0, 1))
        self.assertEqual(len(quality.compare_input_conditions(current, historical)), 5)
        current["repeatability_cases"][0]["environment_semantics"]["tf32"] = False
        with self.assertRaisesRegex(ValueError, "environment"):
            quality.compare_input_conditions(current, historical)

    def test_comparison_inventory_and_native_base_na_are_explicit(self):
        current, historical = scored_fixture(), scored_fixture(504)
        before = copy.deepcopy(current)
        comparisons = quality.build_comparisons(current, historical)
        self.assertEqual({name: len(rows) for name, rows in comparisons.items()}, dict(
            relative_parent_comparisons=120, same_batch_comparisons=360, boundary_comparisons=40,
            base_gain_comparisons=40, cross_resolution_same_arm_comparisons=240, cross_resolution_control_coverage=180))
        summary = quality.summarize(current, comparisons)
        self.assertTrue(summary["development_gate_passed"])
        self.assertEqual(summary["relative_parent"]["comparisons"], 110)
        self.assertEqual(summary["same_batch_strategy_common_controls"]["comparisons"], 90)
        self.assertEqual(summary["diagnostics"]["cross_resolution_control_coverage"]["inapplicable"], 30)
        self.assertEqual(summary["diagnostics"]["cross_resolution_control_coverage"]["applicable_metrics"]["comparisons"], 150)
        self.assertTrue(all(r["control_covers_504_candidate_recovery"] is None for r in
            comparisons["cross_resolution_control_coverage"] if not r["applicable"]))
        self.assertEqual(current, before)

    def test_negative_parent_and_control_cases_cannot_average_away(self):
        current, historical = scored_fixture(), scored_fixture(504)
        victim = next(r for r in current["rows"] if r["variant"] == "baseline")
        set_score(victim, .1)
        report = quality.summarize(current, quality.build_comparisons(current, historical))
        self.assertFalse(report["development_gate_passed"])
        self.assertGreater(report["relative_parent"]["clean_recovery_loss"], 0)
        self.assertGreater(report["baseline_or_boundary_vs_base"]["recovery_gain"], 0)
        set_score(victim, 1., precision=.5)
        report = quality.summarize(current, quality.build_comparisons(current, historical))
        self.assertFalse(report["development_gate_passed"])
        self.assertGreater(report["relative_parent"]["false_length_increase"], 0)

    def test_identical_empty_has_no_quality_gain_and_errors_are_retained(self):
        current, historical = scored_fixture(), scored_fixture(504)
        for row in current["rows"] + current["parent_rows"]:
            set_score(row, 0., precision=None, length=0.)
        comparisons = quality.build_comparisons(current, historical)
        self.assertFalse(quality.summarize(current, comparisons)["development_gate_passed"])
        row = current["rows"][1]
        row["common_evaluation"]["scoring_error"] = "synthetic invalid geometry"
        self.assertEqual(quality.summarize(current, comparisons)["scoring_errors"], 1)

    def test_recovery_coverage_is_not_finite_structure_superiority(self):
        old = scored_fixture(504)["rows"]
        new = scored_fixture()["rows"]
        candidate = next(r for r in old if r["variant"] == "baseline")
        previous = next(r for r in old if r["variant"] == "depth_tls_single_span")
        control = next(r for r in new if r["variant"] == "depth_tls_single_span")
        set_score(control, .6)
        control["common_evaluation"]["physical"].update(segment_count=7, boundary_count=14,
            boundary_bijection_state="boundary_count_mismatch", boundary_max_error_m=None, total_length_m=2.)
        result = quality.control_coverage(candidate, previous, control, "common")
        self.assertTrue(result["control_covers_504_candidate_recovery"])
        self.assertTrue(result["covers_previous_504_positive_recovery_gain"])
        self.assertEqual(result["current_physical"]["segment_count"], 7)
        self.assertEqual(result["current_physical"]["boundary_bijection_state"], "boundary_count_mismatch")
        self.assertIn("not finite-structure superiority", result["coverage_scope"])
        set_score(control, .6-2e-12)
        self.assertFalse(quality.control_coverage(candidate, previous, control, "common")["control_covers_504_candidate_recovery"])
        set_score(control, .6-.5e-12)
        self.assertTrue(quality.control_coverage(candidate, previous, control, "common")["control_covers_504_candidate_recovery"])
        set_score(control, .7, gap=2e-12)
        self.assertFalse(quality.control_coverage(candidate, previous, control, "common")["control_covers_504_candidate_recovery"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
