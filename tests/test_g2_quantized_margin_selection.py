"""Synthetic saved-candidate margin ranking and finite-guard counterexamples."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import quantized_margin_selection as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def bands():
    return [dict(view_id=view, row=0., left=-1., right=1., projection=np.c_[np.eye(3), np.zeros(3)],
        quantization_half_width_px=.5, raw_row_index=0, raw_candidate_indices=[0], rgb_sha256="1"*64,
        candidate_kinds=["resolved_double_edge"]) for view in ("a", "b")]


def graph(x, intervals, measured):
    segments = np.array([[[x, a, 1.], [x, b, 1.]] for a, b in intervals], float)
    model = dict(centroid=[x, 0., 1.], direction=[0., 1., 0.], perpendicular_rmse=.01)
    selected = dict(graph=dict(model=model), rgb_cell_clip=dict(segments=segments.copy()))
    audit = method.admission.axis_band_audit(model, measured)
    return dict(state="complete", segments=segments, voxel_size=1., origin=[0., 0., 0.], selected_readout=selected,
        axis_admission=dict(policy=method.admission.POLICY, accepted=True, status="admitted", band_audit=audit,
            parent_segments_sha256=canonical_hash(segments), parent_selected_actual_readout=copy.deepcopy(selected)))


def summary(value):
    rank = method.legacy.rank(value)
    return dict(full_graph_sha256=canonical_hash(value), segments=copy.deepcopy(value["segments"]),
        prebridge_segments=copy.deepcopy(value["selected_readout"]["rgb_cell_clip"]["segments"]),
        model=copy.deepcopy(value["selected_readout"]["graph"]["model"]), rank=(rank[0], rank[1], 999., rank[2], rank[4]))


def fixture(original_x=.8, seed_x=0., original_intervals=((0., 10.),), seed_intervals=((.1, 9.9),), legacy_choice="original", measured=None):
    measured = bands() if measured is None else measured
    parent, seeded = graph(original_x, original_intervals, measured), graph(seed_x, seed_intervals, measured)
    pair = dict(original=summary(parent), seed=summary(seeded))
    old = copy.deepcopy(parent if legacy_choice == "original" else seeded)
    old["seed_axis_selection"] = dict(policy=copy.deepcopy(method.legacy.POLICY), selected_candidate=legacy_choice)
    old["unknown_original_metadata"] = dict(preserve=True)
    return parent, pair, measured, old


class QuantizedMarginSelection(unittest.TestCase):
    def test_centered_seed_can_beat_longer_original_and_new_metadata_is_bound(self):
        args = fixture()
        before = canonical_hash(args)
        result = method.select_saved(*args)
        receipt = result["quantized_margin_selection"]
        self.assertEqual(receipt["selected_candidate"], "seed")
        self.assertTrue(receipt["finite_guard"]["passed"])
        self.assertEqual(receipt["fresh_fit_calls"], 0)
        np.testing.assert_array_equal(result["segments"], args[1]["seed"]["segments"])
        self.assertEqual(result["axis_admission"]["parent_segments_sha256"], canonical_hash(result["segments"]))
        self.assertEqual(canonical_hash(result["axis_admission"]["parent_selected_actual_readout"]), canonical_hash(result["selected_readout"]))
        self.assertEqual(canonical_hash(args), before)

    def test_centered_original_beats_seed_and_training_rmse_is_not_a_rank_key(self):
        args = fixture(original_x=0., seed_x=.8)
        args[1]["seed"]["model"]["perpendicular_rmse"] = 0.
        result = method.select_saved(*args)
        self.assertEqual(result["quantized_margin_selection"]["selected_candidate"], "original")
        self.assertFalse(method.POLICY["training_rmse_ranked"])

    def test_centered_short_fragment_cannot_replace_the_legacy_finite_output(self):
        args = fixture(seed_intervals=((4., 6.),))
        result = method.select_saved(*args)
        note = result.pop("quantized_margin_selection")
        self.assertFalse(note["finite_guard"]["passed"])
        self.assertEqual(note["status"], "finite_guard_rejected_legacy_retained")
        self.assertEqual(canonical_hash(result), canonical_hash(args[3]))

    def test_guard_failure_keeps_legacy_seed_not_unconditionally_original(self):
        args = fixture(original_x=0., seed_x=.8, original_intervals=((4., 6.),), seed_intervals=((0., 10.),), legacy_choice="seed")
        result = method.select_saved(*args)
        note = result.pop("quantized_margin_selection")
        self.assertEqual(note["selected_candidate"], "seed")
        self.assertEqual(canonical_hash(result), canonical_hash(args[3]))

    def test_split_merge_and_more_than_one_voxel_endpoint_shift_fail_guard(self):
        for intervals in (((0., 4.), (6., 10.)), ((0., 11.0001),)):
            args = fixture(seed_intervals=intervals)
            self.assertFalse(method.select_saved(*args)["quantized_margin_selection"]["finite_guard"]["passed"])
        args = fixture(seed_intervals=((0., 11.),))
        self.assertTrue(method.select_saved(*args)["quantized_margin_selection"]["finite_guard"]["passed"])

    def test_guard_component_sort_and_axis_sign_are_deterministic(self):
        args = fixture(original_intervals=((0., 3.), (6., 10.)), seed_intervals=((6.1, 9.9), (.1, 3.1)))
        a, b = args[1]["original"], args[1]["seed"]
        expected = method.finite_guard(a, b, 1.)
        a = copy.deepcopy(a)
        a["model"]["direction"] = [0., -3., 0.]
        self.assertEqual(method.finite_guard(a, b, 1.), expected)

    def test_views_are_equal_weight_even_with_different_band_counts(self):
        measured = bands()
        model = dict(centroid=[0., 0., 1.], direction=[0., 1., 0.])
        audit = method.admission.axis_band_audit(model, measured)
        audit[0]["projected_x"] = 1.5
        many = [copy.deepcopy(audit[0]) for _ in range(9)] + [audit[1]]
        result = method.margin_score(many)
        self.assertEqual(result["max_normalized_center_residual"], 1.)
        self.assertEqual(result["equal_view_center_rms"], np.sqrt(.5))
        self.assertEqual([r["view_weight"] for r in result["views"]], [.5, .5])

    def test_raw_excess_remains_ahead_of_better_normalized_margin(self):
        measured = bands()
        measured[0].update(left=-100., right=100.)
        measured[1].update(left=-2., right=.1)
        measured[1]["projection"][0] = [-.01, 0., .2, 0.]
        args = fixture(original_x=99.9, seed_x=0., seed_intervals=((0., 10.),), measured=measured)
        result = method.select_saved(*args)["quantized_margin_selection"]
        self.assertLess(result["ranks"]["seed"][2], result["ranks"]["original"][2])
        self.assertGreater(result["ranks"]["seed"][0], result["ranks"]["original"][0])
        self.assertEqual(result["selected_candidate"], "original")

    def test_exact_tie_keeps_original_and_coordinates_are_final_tie_break(self):
        args = fixture(original_x=0., seed_x=0., seed_intervals=((0., 10.),))
        self.assertEqual(method.select_saved(*args)["quantized_margin_selection"]["selected_candidate"], "original")
        args = fixture(original_x=0., seed_x=0., seed_intervals=((-1., 9.),))
        self.assertEqual(method.select_saved(*args)["quantized_margin_selection"]["selected_candidate"], "seed")

    def test_saved_binding_bands_rank_and_model_corruption_rejected(self):
        changes = [lambda a: a[1]["original"].update(full_graph_sha256="0"*64),
            lambda a: a[1]["seed"].update(rank=[9., 9., 0., 0., []]),
            lambda a: a[2][0].update(left=-2.),
            lambda a: a[1]["seed"]["model"].update(direction=[0., 0., 0.]),
            lambda a: a[1]["seed"]["segments"].__setitem__((0, 0, 0), 1.),
            lambda a: a[3]["seed_axis_selection"].update(policy={"wrong": True})]
        for change in changes:
            args = fixture()
            change(args)
            with self.assertRaises(ValueError):
                method.select_saved(*args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
