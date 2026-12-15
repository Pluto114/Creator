"""Source-aware fallback certificates; numeric mutations are unit-only."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rod_joint_raw_association as joint  # noqa: E402
from creator_eval import rod_source_aware_identity as aware  # noqa: E402
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_evidence import DEFAULT_CONFIG  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_multiview_candidates import _project_world_line  # noqa: E402
from test_g2_joint_raw_association import fixture, refine  # noqa: E402


def mixed_family(mark_state="supported"):
    """Real finite synthetic rods; only one normalization trajectory is forced to fail."""
    source, original_views, observations, marks = fixture(selected=(0, 1))

    def projection(model, view):
        return _project_world_line(model, view) if model["anchor"][0] < .01 else np.array([1., 0., -1000.])

    with patch.object(joint, "_project_world_line", side_effect=projection):
        refinement = refine(source, original_views, observations)
    views = refinement["views"]
    bundle = build_anchor_proposals(refinement["association"], views, observations, DEFAULT_CONFIG)
    assert refinement["counts"]["converged_source_count"] == 1
    assert refinement["counts"]["fallback_source_count"] == 1
    if mark_state != "supported":
        for mark in marks:
            mark["xy"][0] -= 3.9 if mark_state == "contradicted" else 3.5
            mark["uncertainty_xy_px"] = [.05, .05] if mark_state == "contradicted" else [.5, .5]
    return dict(refinement=refinement, baseline_bundle=bundle, views=views, observations=observations,
                anchors=marks, extent_config=copy.deepcopy(DEFAULT_CONFIG), expected_source=source,
                original_views=original_views)


def audit(args):
    return aware.audit_family(**args)


def identity(args):
    return select_stroke_identity(args["baseline_bundle"], args["views"], args["observations"], args["anchors"])


def source_row(result, ordinal=1):
    return next(row for row in result["source_audit"] if row["source_ordinal"] == ordinal)


def reject_fallback(args, reason):
    """Mutate selector diagnostics only, never claim a new real geometry execution."""
    finite = args["baseline_bundle"]["proposals"][1]["finite"]
    finite.update(state="rejected", segments=np.empty((0, 2, 3)), rejection_reasons=[reason])
    finite["geometry"].update(passed=False, failures=[reason])
    return finite


class SourceAwareIdentityContracts(unittest.TestCase):
    def test_original_mark_contradiction_excludes_fallback_without_claiming_normalization(self):
        args = mixed_family("contradicted")
        before = canonical_hash(args)
        family = audit(args)
        self.assertTrue(family["source_accounting_complete"])
        self.assertFalse(family["normalization_complete"])
        self.assertEqual(source_row(family)["state"], "excluded")
        self.assertEqual(family["blocking_fallback_source_ordinals"], [])
        original = identity(args)
        self.assertEqual(original["state"], "accepted")
        result = aware.select_with_family_gate(original, family, arm_source_ordinals={0: [0], 1: [1]})
        self.assertTrue(result["source_aware_gate"]["passed"])
        self.assertEqual(result["state"], "accepted")
        self.assertEqual(canonical_hash(result["segments"]), canonical_hash(original["segments"]))
        self.assertEqual(canonical_hash(args), before)

    def test_supported_or_uncertain_fallback_blocks_even_an_accepted_compatible_decision(self):
        for state in ("supported", "unresolved"):
            with self.subTest(mark_state=state):
                args = mixed_family(state)
                family = audit(args)
                self.assertEqual(source_row(family)["state"], "blocked")
                self.assertEqual(family["blocking_fallback_source_ordinals"], [1])
                # A caller may have accepted via compatible cover. This gate must
                # still preserve the independently audited fallback competitor.
                hypothetical = identity(args)
                hypothetical.update(state="accepted", selected_ordinal=0,
                                    segments=copy.deepcopy(args["baseline_bundle"]["proposals"][0]["finite"]["segments"]))
                result = aware.select_with_family_gate(hypothetical, family, arm_source_ordinals={0: [0], 1: [1]})
                self.assertFalse(result["source_aware_gate"]["passed"])
                self.assertEqual(result["state"], "unresolved")
                self.assertIsNone(result["selected_ordinal"])
                self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))

    def test_direct_and_held_out_reprojection_need_finite_values_strictly_above_original_limit(self):
        for kind in ("direct", "held_out"):
            for value, excluded in ((2.25, True), (2., False), (None, False)):
                with self.subTest(kind=kind, value=value):
                    args = mixed_family()
                    tag = "view_reprojection:0" if kind == "direct" else "leave_one_out_reprojection:0"
                    finite = reject_fallback(args, tag)
                    if kind == "direct":
                        finite["geometry"]["per_view"][0].update(
                            maximum_reprojection_error_px=value,
                            probe_reprojection_errors_px=[value, 0., 0.], all_probes_in_front=value is not None)
                    else:
                        finite["geometry"]["leave_one_out"][0].update(
                            state="fitted", held_out_line_reprojection_max_px=value)
                    self.assertEqual(source_row(audit(args))["state"], "excluded" if excluded else "blocked")

    def test_sensitivity_unknown_budget_and_cylinder_only_failures_do_not_exclude(self):
        reasons = ("leave_one_out_angle:0", "leave_one_out_offset:0", "leave_one_out_degenerate:0",
                   "too_few_fit_views_for_leave_one_out", "insufficient_positive_extent",
                   "sampling_budget_exceeded", "final_axis_fails_cylinder_screen")
        for reason in reasons:
            with self.subTest(reason=reason):
                args = mixed_family()
                finite = reject_fallback(args, reason)
                finite["geometry"]["leave_one_out"][0].update(direction_angle_degrees=10.,
                    maximum_offset_camera_span_fraction=.5)
                if reason == "leave_one_out_degenerate:0":
                    finite["geometry"]["leave_one_out"][0]["state"] = "degenerate"
                self.assertEqual(source_row(audit(args))["state"], "blocked")

    def test_missing_failure_tag_or_unfitted_held_out_number_is_not_a_certificate(self):
        for corruption in ("missing_tag", "unfitted", "not_in_front"):
            with self.subTest(corruption=corruption):
                args = mixed_family()
                finite = reject_fallback(args, "leave_one_out_reprojection:0")
                finite["geometry"]["leave_one_out"][0]["held_out_line_reprojection_max_px"] = 20.
                if corruption == "missing_tag":
                    finite["geometry"]["failures"] = ["leave_one_out_angle:0"]
                    finite["rejection_reasons"] = ["leave_one_out_angle:0"]
                elif corruption == "unfitted":
                    finite["geometry"]["leave_one_out"][0]["state"] = "degenerate"
                else:
                    finite["geometry"]["leave_one_out"][0]["held_out_line_reprojection_max_px"] = None
                self.assertEqual(source_row(audit(args))["state"], "blocked")

    def test_detached_source_lineage_prefix_threshold_or_raw_selection_is_error(self):
        for corruption in ("source_hash", "lineage", "prefix", "threshold", "raw_selection"):
            with self.subTest(corruption=corruption):
                args = mixed_family()
                if corruption == "source_hash":
                    args["refinement"]["source_sha256"] = "0" * 64
                elif corruption == "lineage":
                    args["refinement"]["lineage"][1]["source_ordinal"] = 0
                elif corruption == "prefix":
                    args["views"][0]["candidates"][0]["intercept"] += .1
                elif corruption == "threshold":
                    args["baseline_bundle"]["proposals"][1]["finite"]["config"]["maximum_reprojection_error_px"] = 20.
                else:
                    args["baseline_bundle"]["proposals"][1]["finite"]["candidate_selection"][0]["row_matches"][0][1] = 0
                with self.assertRaises(ValueError):
                    audit(args)

    def test_selected_arm_must_map_to_converged_source_and_trim_cannot_remove_a_blocker(self):
        args = mixed_family("contradicted")
        family = audit(args)
        accepted = identity(args)
        # The same accepted arm ordinal mapped to a fallback cannot be published.
        result = aware.select_with_family_gate(accepted, family, arm_source_ordinals={0: [1]})
        self.assertFalse(result["source_aware_gate"]["passed"])
        blocked = audit(mixed_family())
        # A cylinder arm may omit fallback 1. Its absence is not an exclusion witness.
        result = aware.select_with_family_gate(accepted, blocked, arm_source_ordinals={0: [0]})
        self.assertFalse(result["source_aware_gate"]["passed"])
        with self.assertRaises(ValueError):
            aware.select_with_family_gate(accepted, family, arm_source_ordinals={0: [999]})
        altered = copy.deepcopy(blocked)
        altered["blocking_fallback_source_ordinals"] = []
        source_row(altered)["state"] = "excluded"
        with self.assertRaises(ValueError):
            aware.select_with_family_gate(accepted, altered, arm_source_ordinals={0: [0]})
        source, original_views, observations, marks = fixture(selected=(0, 2), alias=True)
        refinement = refine(source, original_views, observations)
        bundle = build_anchor_proposals(refinement["association"], refinement["views"], observations, DEFAULT_CONFIG)
        aliases = aware.audit_family(refinement, bundle, refinement["views"], observations, marks,
                                     extent_config=DEFAULT_CONFIG, expected_source=source,
                                     original_views=original_views)
        selected = select_stroke_identity(bundle, refinement["views"], observations, marks)
        with self.assertRaises(ValueError):
            aware.select_with_family_gate(selected, aliases, arm_source_ordinals={0: [0]})
        complete = aware.select_with_family_gate(selected, aliases, arm_source_ordinals={0: [0, 1]})
        self.assertTrue(complete["source_aware_gate"]["passed"])


if __name__ == "__main__":
    unittest.main()
