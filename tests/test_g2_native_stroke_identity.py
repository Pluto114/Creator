"""Eight retained-native stroke contracts using analytic fixtures only."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_stroke_identity import select_stroke_identity  # noqa: E402
from test_rod_candidate_extent import fixture as extent_fixture  # noqa: E402
from test_rod_identity_foreground import fixture as foreground_fixture  # noqa: E402


def stroke_fixture(two_rods=False, ys=(80, 100, 120)):
    bundle, views, observations, anchors = foreground_fixture(two_rods)
    marks = []
    for anchor in anchors:
        for y in ys:
            mark = copy.deepcopy(anchor)
            mark["xy"][1] = y
            marks.append(mark)
    return bundle, views, observations, marks


class NativeStrokeIdentityContracts(unittest.TestCase):
    def assert_empty(self, result, state):
        self.assertEqual(result["state"], state)
        self.assertIsNone(result["selected_ordinal"])
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))

    def test_all_marks_can_select_retained_alternative_without_moving_inputs(self):
        bundle, views, observations, marks = stroke_fixture(two_rods=True)
        for mark in marks:
            mark["xy"][0] += 12
            if mark["view_id"] == "3":
                mark["xy"][1] += 2  # Membership claims need not name the same 3D points.
        before = copy.deepcopy((bundle, views, observations, marks))
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assertEqual(result["state"], "accepted")
        self.assertEqual(result["selected_ordinal"], 1)
        expected = bundle["proposals"][1]["finite"]["segments"]
        np.testing.assert_array_equal(result["segments"], expected)
        self.assertEqual((bundle, views, observations, marks), before)
        result["segments"][0][0][0] += 1
        self.assertEqual((bundle, views, observations, marks), before)

    def test_later_mark_in_same_view_cannot_be_ignored_or_pooled_between_rods(self):
        bundle, views, observations, marks = stroke_fixture(two_rods=True)
        self.assertEqual(select_stroke_identity(bundle, views, observations, marks)["selected_ordinal"], 0)
        marks[2]["xy"][0] += 12  # First two marks still support rod 0; the last supports rod 1.
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assert_empty(result, "rejected")
        self.assertEqual([p["state"] for p in result["proposal_audit"]], ["contradicted", "contradicted"])

    def test_supported_and_unknown_rivals_both_block_uniqueness(self):
        bundle, views, observations, marks = stroke_fixture()
        rival = copy.deepcopy(bundle["proposals"][0])
        rival["ordinal"] = 4
        bundle["proposals"].append(rival)
        both = select_stroke_identity(bundle, views, observations, marks)
        self.assert_empty(both, "unresolved")
        self.assertEqual((both["supported_count"], both["possible_count"]), (2, 2))
        rival["finite"]["candidate_selection"][0]["row_matches"] = [
            pair for pair in rival["finite"]["candidate_selection"][0]["row_matches"] if pair[0] != 50
        ]
        unknown = select_stroke_identity(bundle, views, observations, marks)
        self.assert_empty(unknown, "unresolved")
        self.assertEqual((unknown["supported_count"], unknown["possible_count"]), (1, 2))
        self.assertEqual([p["state"] for p in unknown["proposal_audit"]], ["supported", "unresolved"])

    def test_missing_selected_rows_and_partial_band_overlap_are_not_support(self):
        for problem in ("missing_row", "partial_band", "outside_band"):
            with self.subTest(problem=problem):
                bundle, views, observations, marks = stroke_fixture()
                if problem == "missing_row":
                    # A plausible raw row remains present, but this proposal did not select it.
                    selection = bundle["proposals"][0]["finite"]["candidate_selection"][0]
                    selection["row_matches"] = [pair for pair in selection["row_matches"] if pair[0] != 50]
                else:
                    marks[2]["xy"][0] += 3.8 if problem == "partial_band" else 6
                result = select_stroke_identity(bundle, views, observations, marks)
                self.assert_empty(result, "rejected" if problem == "outside_band" else "unresolved")
                self.assertEqual(result["supported_count"], 0)

    def test_real_finite_leave_one_out_rejection_cannot_be_rescued_by_marks(self):
        association, views, observations = extent_fixture(support_views=3)
        association.update(search_complete=True, alternatives=[])
        for index, view in enumerate(views):
            view["rgb_sha256"] = str(index) * 64
        marks = []
        for vi in (0, 3):
            for ri in (100, 300):
                row = observations[vi]["rows"][ri]
                marks.append(dict(view_id=views[vi]["view_id"],
                    xy=[row["candidates"][1]["center_x"], row["y"]],
                    uncertainty_xy_px=[.25, .25], rgb_sha256=views[vi]["rgb_sha256"]))
        bundle = build_anchor_proposals(association, views, observations, None, {})
        finite = bundle["proposals"][0]["finite"]
        self.assertIn("too_few_fit_views_for_leave_one_out", finite["rejection_reasons"])
        self.assertFalse(finite["final_cylinder_screen"]["applied"])
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assert_empty(result, "rejected")
        self.assertEqual(result["proposal_audit"][0]["state"], "geometric_rejection")
        # The selector also respects a final cylinder gate's rejection receipt.
        bundle, views, observations, marks = stroke_fixture()
        finite = bundle["proposals"][0]["finite"]
        finite.update(state="rejected", rejection_reasons=["final_axis_fails_cylinder_screen"])
        self.assert_empty(select_stroke_identity(bundle, views, observations, marks), "rejected")

    def test_incomplete_search_and_empty_retained_set_cannot_become_unique(self):
        bundle, views, observations, marks = stroke_fixture()
        bundle["search_complete"] = False
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assert_empty(result, "unresolved")
        self.assertEqual(result["supported_count"], 1)
        self.assertEqual(result["reason"], "incomplete_retained_candidate_search")
        bundle["proposals"] = []
        self.assert_empty(select_stroke_identity(bundle, views, observations, marks), "unresolved")
        bundle["search_complete"] = True
        self.assert_empty(select_stroke_identity(bundle, views, observations, marks), "rejected")
        bundle["search_complete"] = 1
        with self.assertRaises(ValueError):
            select_stroke_identity(bundle, views, observations, marks)

    def test_duplicate_or_invalid_marks_cannot_synthesize_independent_evidence(self):
        for problem in ("duplicate", "same_rows", "one_view", "empty", "hash", "nan",
                        "negative_uncertainty", "bounds", "unknown_view", "same_camera"):
            with self.subTest(problem=problem):
                bundle, views, observations, marks = stroke_fixture()
                if problem == "duplicate":
                    duplicate = copy.deepcopy(marks[0])
                    duplicate["uncertainty_xy_px"] = [.25, .25]
                    marks.append(duplicate)
                elif problem == "same_rows":
                    for index in range(3):
                        marks[index]["xy"] = [marks[index]["xy"][0] + index / 10, 100]
                elif problem == "one_view":
                    marks = marks[:3]
                elif problem == "empty":
                    marks = []
                elif problem == "hash":
                    marks[2]["rgb_sha256"] = "f" * 64
                elif problem == "nan":
                    marks[2]["xy"][0] = float("nan")
                elif problem == "negative_uncertainty":
                    marks[2]["uncertainty_xy_px"][0] = -1
                elif problem == "bounds":
                    marks[2]["xy"][0] = -.5
                elif problem == "unknown_view":
                    marks[2]["view_id"] = "missing"
                elif problem == "same_camera":
                    views[3]["world_to_camera_cv"] = copy.deepcopy(views[0]["world_to_camera_cv"])
                with self.assertRaises(ValueError):
                    select_stroke_identity(bundle, views, observations, marks)

    def test_finite_endpoints_and_positive_gap_are_preserved_not_interpolated(self):
        bundle, views, observations, marks = stroke_fixture(ys=(80, 120))
        segments = [[[0, -1.5, 5], [0, -.3, 5]], [[0, .3, 5], [0, 1.5, 5]]]
        bundle["proposals"][0]["finite"]["segments"] = copy.deepcopy(segments)
        result = select_stroke_identity(bundle, views, observations, marks)
        self.assertEqual(result["state"], "accepted")
        np.testing.assert_array_equal(result["segments"], segments)
        self.assertGreater(result["segments"][1][0][1], result["segments"][0][1][1])
        for y, expected in ((100, "rejected"), (70, "unresolved"), (69, "rejected")):
            marks[0]["xy"][1] = y
            self.assert_empty(select_stroke_identity(bundle, views, observations, marks), expected)
            self.assertEqual(bundle["proposals"][0]["finite"]["segments"], segments)


if __name__ == "__main__":
    unittest.main()
