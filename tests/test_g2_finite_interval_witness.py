"""Finite-row witness contracts using synthetic measurements, never GT."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import finite_interval_witness as finite  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def context(positive=tuple(range(1, 9)), count=3):
    views, memberships = [], []
    for index in range(count):
        left, right = np.full((12, 1), np.nan), np.full((12, 1), np.nan)
        left[list(positive)], right[list(positive)] = 4., 6.
        members = np.zeros((12, 1, 1), bool)
        members[list(positive)] = True
        views.append(dict(view_id=str(index), K_index=np.array([[1., 0., 5.], [0., 1., 0.], [0., 0., 1.]]),
            world_to_camera_cv=np.c_[np.eye(3), np.zeros(3)], left=left, right=right,
            size_wh=[12, 12]))
        memberships.append(members)
    return dict(views=views, row_members=memberships, sha256="synthetic",
        association=dict(fallback_to_raw_union=False, assignments=[[[0] for _ in range(count)]]))


def graph(intervals=((.5, 8.5),)):
    segments = np.asarray([[[0., left, 1.], [0., right, 1.]] for left, right in intervals]).reshape(-1, 2, 3)
    return dict(state="complete", segments=segments, components=len(segments),
        selected_source="full_stroke", selected_candidate=0, selected_readout={"old": True},
        axis_admission=dict(accepted=True, status="admitted", parent_segments_sha256=canonical_hash(segments),
                            parent_segment_count=len(segments)),
        live_seed_axis=dict(selected_graph_sha256="historical"),
        quantized_margin_selection=dict(selected_segments_sha256=canonical_hash(segments)))


def refine(parent, ctx, native=()):
    binding = finite.input_binding(parent, ctx, native)
    return finite.refine_graph(parent, binding=binding, context=ctx, native_segments=native)


class FiniteWitnessTests(unittest.TestCase):
    def test_half_row_outer_cells_contract_to_measurement_centers(self):
        result = refine(graph(), context())
        np.testing.assert_allclose(result["segments"], [[[0., 1., 1.], [0., 8., 1.]]], atol=1e-12, rtol=0)
        self.assertEqual(result["finite_interval_witness"]["new_axis_fits"], 0)
        self.assertEqual(result["axis_admission"]["parent_segments_sha256"], canonical_hash(result["segments"]))
        self.assertEqual(canonical_hash(result["axis_admission"]["parent_selected_actual_readout"]),
                         canonical_hash(result["selected_readout"]))
        np.testing.assert_array_equal(result["selected_readout"]["rgb_cell_clip"]["segments"], result["segments"])
        self.assertNotIn("live_seed_axis", result)
        self.assertIn("quantized_margin_selection", result["finite_interval_witness"]["upstream_receipts"])

    def test_missing_row_preserves_gap_even_with_single_native_span(self):
        result = refine(graph(), context((1, 2, 3, 5, 6, 7, 8)), [[[0., -5., 1.], [0., 20., 1.]]])
        np.testing.assert_allclose(result["segments"][:, :, 1], [[1., 3.], [5., 8.]], atol=1e-12, rtol=0)

    def test_external_row_witnesses_preserve_short_interior_segment(self):
        parent = graph(((2.2, 2.3),))
        result = refine(parent, context())
        np.testing.assert_array_equal(result["segments"], parent["segments"])
        self.assertTrue(all(v["outside_parent_positive_rows"] > 0
            for v in result["finite_interval_witness"]["segment_audit"][0]["views"]))

    def test_native_empty_short_outside_and_gap_spanning_do_not_control_output(self):
        ctx, parent = context((1, 2, 3, 5, 6, 7, 8)), graph()
        variants = [[], [[[0., 2., 1.], [0., 2.1, 1.]]],
                    [[[500., -90., 1.], [500., -80., 1.]]], [[[0., .5, 1.], [0., 8.5, 1.]]]]
        outputs = [refine(parent, ctx, native) for native in variants]
        for output in outputs[1:]:
            np.testing.assert_array_equal(output["segments"], outputs[0]["segments"])
        self.assertEqual(len({o["finite_interval_witness"]["input_binding"]["native_segments_sha256"] for o in outputs}), 4)

    def test_original_gap_is_not_joined_when_rgb_is_continuous(self):
        parent = graph(((1., 3.), (5., 8.)))
        result = refine(parent, context())
        np.testing.assert_array_equal(result["segments"], parent["segments"])
        self.assertEqual(result["components"], 2)

    def test_same_chain_votes_cannot_mix_two_insufficient_chains(self):
        ctx = context()
        ctx["association"]["assignments"] = [[[0], [0], []], [[], [0], [0]]]
        result = refine(graph(), ctx)
        self.assertEqual(len(result["segments"]), 0)
        self.assertIsNone(result["selected_readout"])
        self.assertFalse(result["axis_admission"]["accepted"])

    def test_horizontal_view_does_not_count_as_longitudinal_witness(self):
        ctx = context()
        ctx["views"][0]["world_to_camera_cv"] = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.]])
        ctx["views"][0]["K_index"][1, 2] = 5.
        result = refine(graph(), ctx)
        audit = result["finite_interval_witness"]["segment_audit"][0]
        self.assertEqual(audit["usable_longitudinal_views"], 2)
        self.assertEqual(audit["status"], "insufficient_longitudinal_views")
        self.assertEqual(result["finite_interval_witness"]["status"], "geometric_abstention")

    def test_isolated_positive_rows_do_not_invent_finite_length(self):
        result = refine(graph(), context((2, 6)))
        self.assertEqual(len(result["segments"]), 0)

    def test_original_direction_and_horizontal_padding_are_preserved(self):
        parent, ctx = graph(((8.5, .5),)), context()
        # x=3.5 is outside the measured [4,6] band, but inside unchanged 1px padding.
        parent["segments"][:, :, 0] = -1.5
        result = refine(parent, ctx)
        np.testing.assert_allclose(result["segments"][:, :, 1], [[8., 1.]], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result["segments"][:, :, 0], [[-1.5, -1.5]])

    def test_inputs_unchanged_and_bad_binding_or_context_raise(self):
        parent, ctx = graph(), context()
        old_graph, old_context = canonical_hash(parent), finite.context_digest(ctx)
        refine(parent, ctx)
        self.assertEqual(old_graph, canonical_hash(parent))
        self.assertEqual(old_context, finite.context_digest(ctx))
        binding = finite.input_binding(parent, ctx, [])
        binding["graph_sha256"] = "changed"
        with self.assertRaises(ValueError):
            finite.refine_graph(parent, binding=binding, context=ctx, native_segments=[])
        bad = copy.deepcopy(ctx)
        bad["views"][1]["view_id"] = bad["views"][0]["view_id"]
        with self.assertRaises(ValueError):
            refine(parent, bad)
        failed = dict(parent, state="unmeasurable")
        with self.assertRaises(ValueError):
            refine(failed, ctx)

    def test_analytic_sweep_counts_distinct_views_and_budget(self):
        budget = finite._Budget()
        result = finite._three_view_coverage([[[0., .7]], [[.2, 1.]], [[.4, .6]]], budget)
        self.assertEqual(result, [[.4, .6]])
        with self.assertRaises(OverflowError):
            budget.add(checks=finite.POLICY["budgets"]["maximum_membership_checks"] + 1)


if __name__ == "__main__":
    unittest.main()
