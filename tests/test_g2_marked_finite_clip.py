"""Eight finite-domain contracts on analytic RGB records, without GT or fitting."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_marked_finite_clip as finite_clip  # noqa: E402
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_mark_admission import parent_graph  # noqa: E402
from test_g2_quantized_band_admission import raw_context  # noqa: E402


def replace_row(context, view_index, y, pairs, *, state=None):
    """Keep analytic raw records and cached support-view arrays consistent."""
    row = context["raw_frames"][view_index]["observations"]["rows"][y]
    row.update(status=state or ("observed" if len(pairs) == 1 else "ambiguous"),
        candidates=[dict(left_edge={"x": left}, right_edge={"x": right},
            quantization_half_width_px=.5) for left, right in pairs])
    view = context["views"][view_index]
    for field in ("left", "right"):
        if view[field].shape[1] < len(pairs):
            extra = np.full((len(view[field]), len(pairs)-view[field].shape[1]), np.nan)
            view[field] = np.c_[view[field], extra]
        view[field][y] = np.nan
    if row["status"] in ("observed", "ambiguous"):
        for index, (left, right) in enumerate(pairs):
            view["left"][y, index], view["right"][y, index] = left, right


class MarkedFiniteClipContracts(unittest.TestCase):
    def assert_subset_receipts(self, result, parent):
        self.assertEqual(len(result["segments"]), len(result["retained_parent_intervals"]))
        for segment, receipt in zip(result["segments"], result["retained_parent_intervals"]):
            index = receipt["parent_segment_index"]
            first, last = receipt["t"]
            self.assertTrue(0. <= first < last <= 1.)
            source = np.asarray(parent[index], float)
            expected = source[0]+np.asarray([first, last])[:, None]*(source[1]-source[0])
            np.testing.assert_allclose(segment, expected, rtol=0, atol=1e-12)

    def test_fully_supported_measured_segment_is_unchanged(self):
        context = raw_context()
        parent = np.array([[[319.5, .75, 1.], [319.5, 4.25, 1.]]])
        result = finite_clip.clip_segments(parent, context)
        np.testing.assert_array_equal(result["segments"], parent)
        self.assertEqual(result["marked_view_ids"], ["0", "1"])
        self.assertEqual(result["retained_parent_intervals"], [dict(parent_segment_index=0, t=[0., 1.])])
        self.assertEqual(result["segment_audit"][0]["unsupported_length_by_view_m"], {"0": 0., "1": 0.})
        self.assert_subset_receipts(result, parent)

    def test_unmarked_view_cannot_replace_a_missing_marked_view_row(self):
        context = raw_context()
        extra_frame, extra_view = copy.deepcopy(context["raw_frames"][0]), copy.deepcopy(context["views"][0])
        extra_frame.update(view_id="2", rgb_sha256="2"*64)
        extra_view["view_id"] = "2"
        context["raw_frames"].append(extra_frame)
        context["views"].append(extra_view)
        replace_row(context, 1, 2, [], state="unknown")
        parent = np.array([[[319.5, 1.5, 1.], [319.5, 3.5, 1.]]])
        result = finite_clip.clip_segments(parent, context)
        self.assertEqual(result["marked_view_ids"], ["0", "1"])
        self.assertEqual(len(result["segments"]), 1)
        np.testing.assert_array_equal(result["segments"], [[[319.5, 2.5, 1.], [319.5, 3.5, 1.]]])
        self.assertEqual(result["segment_audit"][0]["unsupported_length_by_view_m"], {"0": 0., "1": 1.})
        self.assert_subset_receipts(result, parent)

    def test_submicron_projective_gap_and_separate_candidate_union_are_retained(self):
        context = raw_context()
        for index, view in enumerate(context["views"]):
            view["K_index"][0, 0] = 1e6
            view["K_index"][0, 2] = 100.*index
            view["world_to_camera_cv"][0, 3] = -.0001*index
            # Raw integer/half-pixel edges: q=.5 leaves a .5-pixel hole.
            replace_row(context, index, 2, [(318.5, 319.5), (321., 322.)])
        parent = np.array([[[318./1e6, 2., 1.], [322.5/1e6, 2., 1.]]])
        result = finite_clip.clip_segments(parent, context)
        self.assertEqual(len(result["segments"]), 2)
        gap = result["segments"][1, 0, 0]-result["segments"][0, 1, 0]
        self.assertAlmostEqual(gap, .5/1e6, delta=1e-12)
        self.assertGreater(gap, 0.)
        self.assertGreaterEqual(result["cell_count"], 3)
        self.assert_subset_receipts(result, parent)

    def test_unknown_absent_out_of_frame_and_nonpositive_depth_supply_no_support(self):
        for mode in ("unknown", "absent", "outside_rows", "behind_camera"):
            context = raw_context()
            parent = np.array([[[319.5, 1.6, 1.], [319.5, 2.4, 1.]]])
            if mode in ("unknown", "absent"):
                replace_row(context, 0, 2, [], state=mode)
            elif mode == "outside_rows":
                parent[:, :, 1] = [-2., -.6]
            else:
                parent[:, :, 2] = -1.
            with self.subTest(mode=mode):
                result = finite_clip.clip_segments(parent, context)
                self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
        context = raw_context()
        for index in (0, 1):
            replace_row(context, index, 2, [(637.5, 639.)])
        result = finite_clip.clip_segments(np.array([[[638.5, 2., 1.], [640., 2., 1.]]]), context)
        self.assertEqual(len(result["segments"]), 1)
        self.assertLess(result["segments"][0, 1, 0], 639.5)
        self.assertGreater(result["segments"][0, 1, 0], 639.49)
        self.assertGreater(result["trimmed_open_endpoints"], 0)

    def test_bad_quantization_on_unmarked_rows_of_a_marked_view_fails_closed(self):
        parent = np.array([[[319.5, .75, 1.], [319.5, 4.25, 1.]]])
        for value in (None, True, ".5", 0., -.5, 1., np.nan, np.inf):
            context = raw_context()
            pair = context["raw_frames"][1]["observations"]["rows"][2]["candidates"][0]
            if value is None:
                pair.pop("quantization_half_width_px")
            else:
                pair["quantization_half_width_px"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                finite_clip.clip_segments(parent, context)

    def test_clipping_only_shrinks_parent_domains_and_keeps_short_separate_fragments(self):
        context = raw_context()
        replace_row(context, 1, 2, [], state="unknown")
        parent = np.array([[[319.5, 1.5, 1.], [319.5, 2.8, 1.]],
                           [[319.5, 3.2, 1.], [319.5, 4.5, 1.]]])
        result = finite_clip.clip_segments(parent, context)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual(result["segments"][0, 0, 1], 2.5)
        self.assertEqual(result["segments"][0, 1, 1], 2.8)
        np.testing.assert_array_equal(result["segments"][1], parent[1])
        self.assertGreaterEqual(result["segments"][1, 0, 1]-result["segments"][0, 1, 1], .4-1e-12)
        self.assert_subset_receipts(result, parent)
        # The existing 4v axis eligibility is not a new per-fragment size gate.
        tiny = np.array([[[319.5, 1., 1.], [319.5, 1.+5e-9, 1.]],
                         [[319.5, 4., 1.], [319.5, 4.+5e-11, 1.]]])
        result = finite_clip.clip_segments(tiny, raw_context())
        self.assertEqual(len(result["segments"]), 1)
        np.testing.assert_array_equal(result["segments"][0], tiny[0])
        self.assertEqual(result["discarded_numerical_runs"], 1)

    def test_admitted_graph_and_inputs_remain_immutable_and_empty_skips_context(self):
        context = raw_context()
        segments = [[[319.5, .5, 1.], [319.5, 1.5, 1.]], [[319.5, 3.5, 1.], [319.5, 4.5, 1.]]]
        graph = admission.admit_graph(parent_graph(segments=segments), context)
        before = canonical_hash(dict(graph=graph, context=context))
        result = finite_clip.clip_graph(graph, context)
        self.assertEqual(result["finite_support_clip"]["status"], "retained")
        self.assertEqual(result["axis_admission"], graph["axis_admission"])
        self.assertEqual(result["selected_readout"], graph["selected_readout"])
        np.testing.assert_array_equal(result["segments"], segments)
        self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)
        result["segments"][0, 0, 1] = -999.
        self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)
        for state in ("complete", "error", "unmeasurable"):
            empty = dict(state=state, reason="old", segments=[], components=0)
            with self.subTest(state=state), \
                    patch.object(finite_clip, "_marked_views", side_effect=AssertionError("context access")) as views:
                result = finite_clip.clip_graph(empty, object())
                receipt = result.pop("finite_support_clip")
                self.assertEqual(result, empty)
                self.assertEqual(receipt["status"], "parent_empty" if state == "complete" else "parent_unavailable")
                self.assertEqual(finite_clip.clip_segments([], object())["marked_view_ids"], [])
                views.assert_not_called()

    def test_projective_nonconstant_depth_and_wrong_selected_axis_binding(self):
        context = raw_context()
        parent = np.array([[[319.5, 2., 1.], [319.5, 4., 2.]]])
        result = finite_clip.clip_segments(parent, context)
        self.assertEqual(len(result["segments"]), 1)
        expected_t = 319.5/318.-1.
        self.assertAlmostEqual(result["retained_parent_intervals"][0]["t"][1], expected_t, places=12)
        self.assert_subset_receipts(result, parent)
        for problem in ("wrong_axis", "unadmitted", "wrong_policy"):
            graph = admission.admit_graph(parent_graph(), context)
            if problem == "wrong_axis":
                graph["selected_readout"]["graph"]["model"]["centroid"][0] += .1
            elif problem == "unadmitted":
                graph["axis_admission"]["status"] = "abstained"
            else:
                graph["axis_admission"]["policy"]["version"] = "another-policy"
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                finite_clip.clip_graph(graph, context)


if __name__ == "__main__":
    unittest.main()
