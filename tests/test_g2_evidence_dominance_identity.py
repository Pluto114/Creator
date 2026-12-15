"""Eight analytic contracts for strict raw-evidence dominance decisions."""

import copy
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval.rod_evidence_dominance_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402
from creator_eval.rod_stroke_identity import (
    select_stroke_identity as original_identity,  # noqa: E402
)
from test_g2_all_assignment_identity import overlapping_finite_fixture  # noqa: E402
from test_g2_native_stroke_identity import stroke_fixture  # noqa: E402
from test_rod_candidate_association import canonical  # noqa: E402
from test_rod_candidate_extent import fixture as extent_fixture  # noqa: E402


def hypothesis(views, candidate, support=None):
    return dict(supporting_views=list(range(len(views))) if support is None else support,
        matches=[dict(candidate_index=candidate) for _ in views])


def real_subset_fixture():
    """Build real five/four-view finite fits; the partial fit lacks marked view 3."""
    views, observations, marks = overlapping_finite_fixture()
    extra_view, extra_raw = copy.deepcopy(views[-1]), copy.deepcopy(observations[-1])
    extra_view.update(view_id="4", rgb_sha256="4" * 64)
    extra_view["world_to_camera_cv"][0][3] = -1.5
    views.append(extra_view)
    observations.append(extra_raw)
    for view, raw in zip(views, observations):
        cx = -view["world_to_camera_cv"][0][3]
        for ci, world_x in enumerate((0., .02)):
            image_x = 100 + 20 * (world_x - cx)
            view["candidates"][ci] = dict(line=[1., 0., -image_x],
                row_matches=[[ri, ci, 0.] for ri in range(61)])
            for row in raw["rows"]:
                row["guide_x"] = image_x
                row["candidates"][ci] = dict(center_x=image_x, width=8.,
                    left_edge={"x": image_x - 4.}, right_edge={"x": image_x + 4.})
    association = dict(state="ambiguous", search_complete=True,
        selected=hypothesis(views, 0), alternatives=[hypothesis(views, 0, [0, 1, 2, 4])])
    return build_anchor_proposals(association, views, observations, None), views, observations, marks


def with_partial(bundle, *, missing_view=None, missing_row=20):
    partial = copy.deepcopy(bundle["proposals"][0])
    partial["ordinal"] = 1
    selections = partial["finite"]["candidate_selection"]
    if missing_view is not None:
        selections[missing_view]["row_matches"] = []
    else:
        selections[1]["row_matches"] = [p for p in selections[1]["row_matches"] if p[0] != missing_row]
    bundle["proposals"].append(partial)
    return partial


class EvidenceDominanceIdentityContracts(unittest.TestCase):
    def assert_empty(self, result, state="unresolved"):
        self.assertEqual(result["state"], state)
        self.assertIsNone(result["selected_ordinal"])
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))

    def assert_original_audit(self, result, original):
        self.assertEqual(canonical(result["proposal_audit"]), canonical(original["proposal_audit"]))
        for key in ("supported_count", "possible_count"):
            self.assertEqual(result[key], original[key])

    def test_real_dropped_marked_view_is_covered_without_filling_its_unknown_rows(self):
        bundle, views, raw, marks = real_subset_fixture()
        self.assertEqual([p["finite"]["state"] for p in bundle["proposals"]], ["accepted", "accepted"])
        before = canonical((bundle, views, raw, marks))
        original = original_identity(bundle, views, raw, marks)
        self.assert_empty(original)
        self.assertEqual([a["state"] for a in original["proposal_audit"]], ["supported", "unresolved"])
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assertEqual((result["state"], result["selected_ordinal"]), ("accepted", 0))
        self.assertEqual(result["maximal_ordinals"], [0])
        self.assertEqual(result["dominated_ordinals"], [1])
        self.assertEqual((result["maximal_supported_count"], result["maximal_possible_count"]), (1, 1))
        audit = {a["ordinal"]: a for a in result["evidence_dominance_audit"]}
        self.assertEqual((audit[0]["raw_atom_count"], audit[1]["raw_atom_count"]), (305, 244))
        self.assertEqual(audit[1]["strict_superset_ordinals"], [0])
        self.assertEqual(audit[1]["maximal_covering_ordinals"], [0])
        missing = [a for a in result["proposal_audit"][1]["anchors"] if a["view_id"] == "3"]
        self.assertTrue(missing)
        self.assertTrue(all(a["state"] == "unresolved" and a["finite_interval_fully_supported"] for a in missing))
        self.assertTrue(all(r["reason"] == "no_selected_measured_row" for a in missing for r in a["rows"]))
        np.testing.assert_array_equal(result["segments"], bundle["proposals"][0]["finite"]["segments"])
        self.assert_original_audit(result, original)
        self.assertEqual(canonical((bundle, views, raw, marks)), before)

    def test_real_nearby_rods_sharing_rows_but_not_raw_pairs_remain_competitors(self):
        views, raw, marks = overlapping_finite_fixture()
        association = dict(state="ambiguous", search_complete=True,
            selected=hypothesis(views, 0), alternatives=[hypothesis(views, 1)])
        bundle = build_anchor_proposals(association, views, raw, None)
        self.assertEqual([p["finite"]["state"] for p in bundle["proposals"]], ["accepted", "accepted"])
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(result["supported_count"], 2)
        self.assertEqual(set(result["maximal_ordinals"]), {0, 1})
        self.assertEqual(result["dominated_ordinals"], [])
        self.assertTrue(all(a["strict_superset_ordinals"] == [] for a in result["evidence_dominance_audit"]))

    def test_partial_bridge_cannot_transitively_merge_conflicting_maxima(self):
        bundle, views, raw, marks = stroke_fixture(two_rods=True)
        first = bundle["proposals"][0]
        bundle["proposals"] = [first]
        partial = with_partial(bundle)
        rival = copy.deepcopy(first)
        rival["ordinal"] = 2
        rival["finite"]["candidate_selection"][1]["row_matches"][20][1] = 1
        # The partial shares all remaining evidence with both maxima; they choose
        # different raw pairs at the same unmarked row, even if geometry is equal.
        for order in itertools.permutations([first, partial, rival]):
            with self.subTest(order=[p["ordinal"] for p in order]):
                bundle["proposals"] = list(order)
                result = select_stroke_identity(bundle, views, raw, marks)
                self.assert_empty(result)
                self.assertEqual((result["supported_count"], result["possible_count"]), (3, 3))
                self.assertEqual(set(result["maximal_ordinals"]), {0, 2})
                self.assertEqual(result["dominated_ordinals"], [1])
                middle = next(a for a in result["evidence_dominance_audit"] if a["ordinal"] == 1)
                self.assertEqual(set(middle["strict_superset_ordinals"]), {0, 2})
                self.assertEqual(set(middle["maximal_covering_ordinals"]), {0, 2})

    def test_equal_tokens_never_collapse_equal_or_different_geometries(self):
        for shifted in (False, True):
            with self.subTest(shifted=shifted):
                bundle, views, raw, marks = stroke_fixture()
                rival = copy.deepcopy(bundle["proposals"][0])
                rival["ordinal"] = 7
                if shifted:
                    for point in rival["finite"]["segments"][0]:
                        point[0] += .001
                bundle["proposals"].append(rival)
                result = select_stroke_identity(bundle, views, raw, marks)
                self.assert_empty(result)
                self.assertEqual(set(result["maximal_ordinals"]), {0, 7})
                self.assertEqual(result["dominated_ordinals"], [])
                self.assertEqual(result["maximal_supported_count"], 2)
                audits = result["evidence_dominance_audit"]
                self.assertEqual(audits[0]["raw_atom_count"], audits[1]["raw_atom_count"])

    def test_unknown_maximum_blocks_but_contradicted_or_real_finite_rejections_do_not(self):
        bundle, views, raw, marks = stroke_fixture(two_rods=True)
        bundle["proposals"] = [bundle["proposals"][0]]
        rival = with_partial(bundle, missing_view=3)
        rival["finite"]["candidate_selection"][1]["row_matches"][20][1] = 1
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(set(result["maximal_ordinals"]), {0, 1})
        self.assertEqual((result["maximal_supported_count"], result["maximal_possible_count"]), (1, 2))
        self.assertEqual(result["proposal_audit"][1]["state"], "unresolved")
        self.assert_original_audit(result, original_identity(bundle, views, raw, marks))

        bundle, views, raw, marks = stroke_fixture(two_rods=True)
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assertEqual((result["state"], result["selected_ordinal"]), ("accepted", 0))
        self.assertEqual(result["proposal_audit"][1]["state"], "contradicted")
        self.assertEqual(result["maximal_ordinals"], [0])

        association, views, raw = extent_fixture(support_views=3)
        association.update(search_complete=True, alternatives=[])
        for index, view in enumerate(views):
            view["rgb_sha256"] = str(index) * 64
        marks = []
        for vi in (0, 3):
            for ri in (100, 300):
                row = raw[vi]["rows"][ri]
                marks.append(dict(view_id=views[vi]["view_id"],
                    xy=[row["candidates"][1]["center_x"], row["y"]],
                    uncertainty_xy_px=[.25, .25], rgb_sha256=views[vi]["rgb_sha256"]))
        bundle = build_anchor_proposals(association, views, raw, None, {})
        self.assertIn("too_few_fit_views_for_leave_one_out", bundle["proposals"][0]["finite"]["rejection_reasons"])
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result, "rejected")
        self.assertEqual(result["proposal_audit"][0]["state"], "geometric_rejection")
        self.assertEqual(result["maximal_ordinals"], [])

    def test_incomplete_search_blocks_even_a_unique_supported_maximum(self):
        bundle, views, raw, marks = stroke_fixture()
        with_partial(bundle)
        bundle["search_complete"] = False
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assert_empty(result)
        self.assertEqual(result["maximal_ordinals"], [0])
        self.assertEqual(result["reason"], "incomplete_retained_candidate_search")
        bundle["proposals"] = []
        self.assert_empty(select_stroke_identity(bundle, views, raw, marks))
        bundle["search_complete"] = True
        self.assert_empty(select_stroke_identity(bundle, views, raw, marks), "rejected")

    def test_unique_maximum_preserves_endpoints_gap_and_all_input_audits(self):
        bundle, views, raw, marks = stroke_fixture(ys=(80, 120))
        segments = [[[0, -1.5, 5], [0, -.3, 5]], [[0, .3, 5], [0, 1.5, 5]]]
        bundle["proposals"][0]["finite"]["segments"] = copy.deepcopy(segments)
        partial = with_partial(bundle)
        partial["finite"]["segments"][0][0][1] += .01
        before = canonical((bundle, views, raw, marks))
        original = original_identity(bundle, views, raw, marks)
        result = select_stroke_identity(bundle, views, raw, marks)
        self.assertEqual((result["state"], result["selected_ordinal"]), ("accepted", 0))
        np.testing.assert_array_equal(result["segments"], segments)
        self.assertGreater(result["segments"][1][0][1], result["segments"][0][1][1])
        self.assert_original_audit(result, original)
        self.assertEqual(canonical((bundle, views, raw, marks)), before)
        result["segments"][0][0][0] += 1
        self.assertEqual(canonical((bundle, views, raw, marks)), before)

    def test_invalid_duplicate_or_out_of_range_raw_tokens_fail_in_unmarked_views(self):
        problems = ("duplicate", "conflicting_duplicate", "negative_row", "row_oob", "pair_oob",
                    "bool_index", "float_index", "arity", "view_order", "noninteger_y",
                    "duplicate_y", "bad_band")
        for problem in problems:
            with self.subTest(problem=problem):
                bundle, views, raw, marks = stroke_fixture(two_rods=True)
                bundle["proposals"] = [bundle["proposals"][0]]
                selections = bundle["proposals"][0]["finite"]["candidate_selection"]
                selected = selections[1]  # No mark here: token validation must still run.
                pairs = selected["row_matches"]
                if problem == "duplicate":
                    pairs.append(copy.deepcopy(pairs[0]))
                elif problem == "conflicting_duplicate":
                    pairs.append([0, 1])
                elif problem == "negative_row":
                    pairs[0][0] = -1
                elif problem == "row_oob":
                    pairs[0][0] = len(raw[1]["rows"])
                elif problem == "pair_oob":
                    pairs[0][1] = len(raw[1]["rows"][0]["candidates"])
                elif problem == "bool_index":
                    pairs[0][0] = True
                elif problem == "float_index":
                    pairs[0][1] = 0.0
                elif problem == "arity":
                    pairs[0].append(0.)
                elif problem == "view_order":
                    selected["view_id"] = "2"
                elif problem == "noninteger_y":
                    raw[1]["rows"][0]["y"] = 70.5
                elif problem == "duplicate_y":
                    raw[1]["rows"][1]["y"] = raw[1]["rows"][0]["y"]
                elif problem == "bad_band":
                    pair = raw[1]["rows"][0]["candidates"][0]
                    pair["right_edge"]["x"] = pair["left_edge"]["x"]
                with self.assertRaises(ValueError):
                    select_stroke_identity(bundle, views, raw, marks)


if __name__ == "__main__":
    unittest.main()
