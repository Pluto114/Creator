"""Shared-support selection counterexamples and unchanged-route contracts."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import balanced_seed_axis as method  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_unified_seed_axis import admitted, rejected_values  # noqa: E402


def compute(values, binding=None):
    graph, pre, seeds, actual, context = values
    return method.refine_graph(graph, binding=binding or method.input_binding(*values),
        pre_admission_graph=pre, seed_points=seeds, actual_points=actual, local_context=context)


def candidate(actual, *, x=0., begin=0., extent=2., train_rmse=.01, excess=(0., 0.)):
    segments = np.array([[[x, begin, 0.], [x, begin+extent, 0.]]])
    model = dict(centroid=[x, 0., 0.], direction=[0., 1., 0.], perpendicular_rmse=train_rmse)
    readout = dict(source="fixed_seed_expansion", actual_point_count=len(actual),
        actual_points_sha256=canonical_hash(actual), graph=dict(model=model), rgb_cell_clip=dict(segments=segments.copy()))
    bands = [dict(view_id=f"v{i}", row=10., left=-3., right=3., excess_px=value, state="supported",
                  quantization_half_width_px=.5, quantization_source={}) for i, value in enumerate(excess)]
    return dict(state="complete", segments=segments, voxel_size=1., origin=[0., 0., 0.], selected_readout=readout,
        axis_admission=dict(policy=method.admission.POLICY, accepted=True, status="admitted",
            parent_segments_sha256=canonical_hash(segments), parent_selected_actual_readout=copy.deepcopy(readout), band_audit=bands))


def pair(seeds, actual, first=None, second=None):
    original = candidate(actual) if first is None else first
    seed = candidate(actual) if second is None else second
    seed["seed_axis"] = dict(parent_graph_sha256=canonical_hash(original), seed_axis_fit_calls=1,
        seed_points_sha256=canonical_hash(seeds), actual_points_sha256=canonical_hash(actual), status="refit_admitted")
    seed["seed_axis_bracketed"] = dict(policy=method.bracketed.POLICY)
    return original, seed


def choose(values, seeds, actual):
    return method.select_graph(*values, seed_points=seeds, actual_points=actual)


class BalancedSelection(unittest.TestCase):
    def test_hand_computed_huber_equal_strata_and_empty_extra_layer(self):
        seeds = np.array([[0., 0., 0.], [0., 2., 0.]])
        actual = np.vstack((seeds, [[.5, 0., 0.], [2., 0., 0.]]))
        layers, receipt = method.shared_support(seeds, actual, 1., [0., 0., 0.])
        model = dict(centroid=[0., 0., 0.], direction=[0., 1., 0.])
        loss = method.balanced_axis_loss(model, layers, 1.)
        # Seed layer zero; extra layer mean(.5*.5**2, 2-.5)=.8125.
        self.assertEqual(loss["value"], .40625)
        self.assertEqual([r["layer_weight"] for r in receipt["layers"]], [.5, .5])
        self.assertEqual([r["per_representative_weight"] for r in receipt["layers"]], [.25, .25])
        single, receipt = method.shared_support(seeds, seeds, 1., [0., 0., 0.])
        self.assertEqual(receipt["nonempty_layer_count"], 1)
        self.assertEqual([r["layer_weight"] for r in receipt["layers"]], [1., 0.])
        self.assertEqual(method.balanced_axis_loss(model, single, 1.)["value"], 0.)

    def test_duplicates_order_and_direction_sign_do_not_change_support_loss(self):
        seeds = np.array([[0., 0., 0.], [0., 2., 0.]])
        actual = np.vstack((seeds, [[.5, 0., 0.], [2., 0., 0.]]))
        first, a = method.shared_support(seeds, actual, 1., [0., 0., 0.])
        second, b = method.shared_support(np.repeat(seeds[::-1], 3, axis=0), np.repeat(actual[::-1], 5, axis=0), 1., [0., 0., 0.])
        self.assertEqual(a["layers"], b["layers"])
        for direction in ([0., 1., 0.], [0., -2., 0.]):
            model = dict(centroid=[0., 0., 0.], direction=direction)
            self.assertEqual(method.balanced_axis_loss(model, first, 1.)["value"],
                             method.balanced_axis_loss(model, second, 1.)["value"])

    def test_common_huber_can_beat_longer_lower_training_rmse_candidate(self):
        seeds = np.array([[0., y, 0.] for y in range(6)])
        actual = np.vstack((seeds, [[.1, y, 0.] for y in range(12)], [[10., 0., 0.]]))
        values = pair(seeds, actual, candidate(actual, x=1., extent=10., train_rmse=.0001),
                      candidate(actual, x=0., extent=2., train_rmse=999.))
        before = canonical_hash(values)
        self.assertEqual(method.legacy_selection.select_graph(*values)["seed_axis_selection"]["selected_candidate"], "original")
        result = choose(values, seeds, actual)
        self.assertEqual(result["seed_axis_selection"]["selected_candidate"], "seed")
        self.assertEqual(result["seed_axis_selection"]["shared_support_axis_score_calls"], 2)
        np.testing.assert_array_equal(result["segments"], values[1]["segments"])
        self.assertEqual(canonical_hash(values), before)

    def test_minimum_training_rmse_alone_cannot_choose_wrong_common_support_axis(self):
        seeds = np.array([[0., y, 0.] for y in range(6)])
        actual = np.vstack((seeds, [[.1, y, 0.] for y in range(12)]))
        values = pair(seeds, actual, candidate(actual, x=0., train_rmse=50.), candidate(actual, x=2., train_rmse=0.))
        self.assertEqual(choose(values, seeds, actual)["seed_axis_selection"]["selected_candidate"], "original")

    def test_original_image_excess_priority_and_identical_band_identity(self):
        seeds = np.array([[0., y, 0.] for y in range(6)])
        actual = seeds.copy()
        values = pair(seeds, actual, candidate(actual, x=0., excess=(.1, .1)), candidate(actual, x=2.))
        self.assertEqual(choose(values, seeds, actual)["seed_axis_selection"]["selected_candidate"], "seed")
        values[1]["axis_admission"]["band_audit"][0]["row"] = 11.
        with self.assertRaisesRegex(ValueError, "identical original marked bands"):
            choose(values, seeds, actual)

    def test_exact_tie_original_and_coordinate_tie_break_copy_complete_candidate(self):
        seeds = np.array([[0., y, 0.] for y in range(6)])
        actual = seeds.copy()
        values = pair(seeds, actual, candidate(actual, train_rmse=50.), candidate(actual, train_rmse=0.))
        result = choose(values, seeds, actual)
        self.assertEqual(result["seed_axis_selection"]["original_rank"], result["seed_axis_selection"]["seed_rank"])
        self.assertEqual(result["seed_axis_selection"]["selected_candidate"], "original")
        result.pop("seed_axis_selection")
        self.assertEqual(canonical_hash(result), canonical_hash(values[0]))
        values = pair(seeds, actual, candidate(actual, begin=0.), candidate(actual, begin=-1.))
        result = choose(values, seeds, actual)
        self.assertEqual(result["seed_axis_selection"]["selected_candidate"], "seed")
        np.testing.assert_array_equal(result["segments"], values[1]["segments"])

    def test_bad_support_model_and_seed_binding_rejected(self):
        seeds = np.array([[0., 0., 0.], [0., 2., 0.]])
        with self.assertRaisesRegex(ValueError, "contained"):
            method.shared_support(seeds, np.array([[1., 0., 0.]]), 1., [0., 0., 0.])
        with self.assertRaises(ValueError):
            method.shared_support(seeds, seeds, True, [0., 0., 0.])
        layers, _ = method.shared_support(seeds, seeds, 1., [0., 0., 0.])
        for direction in ([0., 0., 0.], [0., float("nan"), 1.]):
            with self.assertRaises(ValueError):
                method.balanced_axis_loss(dict(centroid=[0., 0., 0.], direction=direction), layers, 1.)
        values = pair(seeds, seeds)
        values[1]["seed_axis"]["seed_points_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "frozen support"):
            choose(values, seeds, seeds)


class BalancedRoutes(unittest.TestCase):
    def test_actual_admitted_route_fits_once_and_records_new_binding_without_mutation(self):
        values = admitted()
        before = canonical_hash(values)
        old_policy = canonical_hash([method.legacy.POLICY, method.legacy_selection.POLICY])
        result = compute(values)
        self.assertTrue(result["balanced_seed_axis"]["active"])
        self.assertEqual(result["live_seed_axis"]["seed_axis_fit_calls"], 1)
        self.assertEqual(result["balanced_seed_axis"]["shared_support_axis_score_calls"], 2)
        self.assertEqual(result["balanced_seed_axis"]["input_binding"]["method_version"], method.VERSION)
        self.assertEqual(canonical_hash(values), before)
        self.assertEqual(canonical_hash([method.legacy.POLICY, method.legacy_selection.POLICY]), old_policy)

    def test_rejected_and_passthrough_delegate_exact_old_graph_then_add_receipt(self):
        passthrough = list(admitted("full_stroke"))
        passthrough[2:] = [None, None, None]
        for values in (rejected_values(), tuple(passthrough)):
            graph, pre, seeds, actual, context = values
            expected = method.legacy.refine_graph(graph, binding=method.legacy.input_binding(*values),
                pre_admission_graph=pre, seed_points=seeds, actual_points=actual, local_context=context)
            with patch.object(method, "select_graph", side_effect=AssertionError("no new selector on delegated route")):
                result = compute(values)
            note = result.pop("balanced_seed_axis")
            self.assertFalse(note["active"])
            self.assertEqual(note["shared_support_axis_score_calls"], 0)
            self.assertEqual(canonical_hash(result), canonical_hash(expected))

    def test_old_binding_or_modified_context_rejected_before_fit_and_errors_propagate(self):
        values = admitted()
        old = method.legacy.input_binding(*values)
        with patch.object(method.anchored, "rebuild_graph", side_effect=AssertionError("must reject before fit")):
            with self.assertRaisesRegex(ValueError, "balanced input binding"):
                compute(values, old)
        binding = method.input_binding(*values)
        changed = copy.deepcopy(values)
        changed[4]["association"]["assignments"] = []
        with self.assertRaises(ValueError):
            compute(changed, binding)
        with patch.object(method, "shared_support", side_effect=OverflowError("frozen budget")):
            with self.assertRaisesRegex(OverflowError, "frozen budget"):
                compute(values)

    def test_seed_abstention_is_retained_without_inventing_a_second_score(self):
        from test_g2_live_seed_axis import fixture
        graph, seeds, actual, context = fixture(seed_x=321.25, parent_x=319.5)
        pre = copy.deepcopy(graph)
        pre.pop("axis_admission")
        result = compute((graph, pre, seeds, actual, context))
        self.assertEqual(result["seed_axis_selection"]["status"], "original_retained_seed_unavailable")
        self.assertEqual(result["seed_axis_selection"]["shared_support_axis_score_calls"], 0)
        np.testing.assert_array_equal(result["segments"], graph["segments"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
