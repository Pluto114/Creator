"""Analytic shadow evidence, no model or geometry fitting."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_g2_rejected_marks import audit_shadow_marks  # noqa: E402


def fixture():
    views, observations, selections, marks = [], [], [], []
    for vi in range(4):
        x = 50 - vi * 10
        rows = [dict(y=y, candidates=[dict(center_x=x, left_edge={"x": x-1}, right_edge={"x": x+1})])
                for y in range(30, 71)]
        matches = [[i, 0, 0.] for i in range(len(rows))]
        camera = np.eye(4)
        camera[0, 3] = -vi * .5
        views.append(dict(view_id=str(vi), rgb_sha256=str(vi)*64, size_wh=[100, 100], y_range=[0, 99],
                          K_index=[[100, 0, 50], [0, 100, 50], [0, 0, 1]], world_to_camera_cv=camera,
                          candidates=[dict(line=[1, 0, -x], row_matches=matches)]))
        observations.append(dict(rows=rows))
        selections.append(dict(view_id=str(vi), candidate_index=0, row_matches=[m[:2] for m in matches]))
        if vi < 2:
            marks += [dict(view_id=str(vi), xy=[x, y], uncertainty_xy_px=[.5, .5], rgb_sha256=str(vi)*64)
                      for y in (35, 65)]
    finite = dict(state="rejected", segments=[], shadow_segments=[[[0, -1, 5], [0, 1, 5]]],
                  rejection_reasons=["leave_one_out_offset:0"], geometry=dict(passed=False),
                  ablations=dict(geometric_gate=True, negative_veto=False), camera_span=1.5,
                  config=dict(minimum_positive_views=3, minimum_absent_views=2, minimum_run_samples=3,
                              step_camera_span_fraction=2/3),
                  line=dict(anchor=[0, 0, 5], direction=[0, 1, 0]), shadow_parameter_intervals=[[-1, 1]],
                  candidate_selection=selections,
                  evidence=dict(view_ids=[str(i) for i in range(4)], parameters=[-1, 0, 1], step=1.,
                                view_states=[[1, 1, 1]]*4, state_codes=dict(positive=1, absent=-1),
                                positive_view_counts=[4]*3, absent_view_counts=[0]*3,
                                enough_positive=[True]*3, negative_veto_condition=[False]*3, kept_samples=[True]*3))
    proposal = dict(ordinal=7, hypothesis=dict(supporting_views=[0, 1, 2, 3],
                                            matches=[dict(candidate_index=0)]*4), finite=finite)
    return proposal, views, observations, marks


class RejectedShadowMarkTests(unittest.TestCase):
    def test_supported_shadow_does_not_change_rejection_or_publish(self):
        args = fixture()
        before = copy.deepcopy(args)
        result = audit_shadow_marks(*args)
        self.assertEqual(result["shadow_mark_relation"], "supported")
        self.assertEqual(result["original_finite_state"], "rejected")
        self.assertEqual(result["published_segment_count"], 0)
        self.assertFalse(result["publication_allowed"])
        self.assertFalse(result["source_exclusion_allowed"])
        self.assertEqual(result["original_anchor_support_calls"], 4)
        self.assertEqual(args[0], before[0])
        self.assertEqual(args[2:], before[2:])
        for a, b in zip(args[1], before[1]):
            np.testing.assert_array_equal(a["world_to_camera_cv"], b["world_to_camera_cv"])

    def test_unfit_view_stays_unknown_and_contradiction_is_diagnostic(self):
        proposal, views, observations, marks = fixture()
        proposal["hypothesis"]["supporting_views"] = [1, 2, 3]
        proposal["finite"]["candidate_selection"][0].update(candidate_index=None, row_matches=[])
        marks[0]["xy"][1] = 5  # Even outside a shadow, an unfit view remains unknown.
        result = audit_shadow_marks(proposal, views, observations, marks)
        self.assertEqual(result["shadow_mark_relation"], "unresolved")
        self.assertEqual(result["original_anchor_support_calls"], 2)
        unfit = [m for m in result["marks"] if m["conditional_shadow_check"]["view_id"] == "0"]
        self.assertTrue(all(m["conditional_shadow_check"]["reason"] == "view_not_in_original_fit_support" for m in unfit))
        marks[2]["xy"][0] += 4
        result = audit_shadow_marks(proposal, views, observations, marks)
        self.assertEqual(result["shadow_mark_relation"], "contradicted")
        self.assertFalse(result["source_exclusion_allowed"])
        self.assertEqual(proposal["finite"]["state"], "rejected")

    def test_detached_shadow_counts_or_selection_fail_closed(self):
        for mutate in (
            lambda p: p["finite"]["shadow_segments"][0][0].__setitem__(0, .1),
            lambda p: p["finite"]["evidence"]["positive_view_counts"].__setitem__(0, 3),
            lambda p: p["finite"]["candidate_selection"][0]["row_matches"].pop(),
        ):
            proposal, views, observations, marks = fixture()
            mutate(proposal)
            with self.assertRaises(ValueError):
                audit_shadow_marks(proposal, views, observations, marks)


if __name__ == "__main__":
    unittest.main()
