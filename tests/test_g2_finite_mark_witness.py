"""Finite membership contracts on analytic segments and original-pixel bands."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import finite_mark_witness as witness  # noqa: E402
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_mark_admission import parent_graph  # noqa: E402
from test_g2_quantized_band_admission import raw_context  # noqa: E402


def band(view, row):
    # Distinct camera centers. At depth 1, image x is world x minus view.
    return dict(view_id=str(view), row=row, left=1.5-view, right=2.5-view,
        quantization_half_width_px=.5, projection=np.c_[np.eye(3), [-float(view), 0., 0.]])


def vertical(start_y, end_y, *, x=2.):
    return [[x, start_y, 1.], [x, end_y, 1.]]


class FiniteMarkWitnessContracts(unittest.TestCase):
    def test_separately_marked_broken_segments_keep_exact_gap_and_coordinates(self):
        parent = np.array([vertical(0., 3.), vertical(4., 7.)])
        bands = [band(0, 1), band(0, 6), band(1, 2), band(1, 5)]
        result = witness.witnessed_segments(parent, bands)
        self.assertEqual(result["kept_indices"], [0, 1])
        np.testing.assert_array_equal(result["segments"], parent)
        self.assertEqual(result["segments"][1, 0, 1]-result["segments"][0, 1, 1], 1.)
        for audit in result["segment_audit"]:
            self.assertEqual(audit["missing_views"], [])
            hits = {h["view_id"]: h["t"] for h in audit["witnesses"]}
            self.assertEqual(set(hits), {"0", "1"})
            self.assertNotEqual(hits["0"], hits["1"])

    def test_cross_view_witnesses_on_separate_fragments_cannot_be_pooled(self):
        parent = [vertical(.5, 1.5), vertical(3.5, 4.5)]
        result = witness.witnessed_segments(parent, [band(0, 1), band(1, 4)])
        self.assertEqual(result["kept_indices"], [])
        self.assertEqual(result["segments"].shape, (0, 2, 3))
        self.assertEqual([a["missing_views"] for a in result["segment_audit"]], [["1"], ["0"]])

    def test_true_unmarked_piece_is_removed_and_missing_last_witness_is_local(self):
        # All three pieces are stipulated target parts. Sparse marks cover two.
        parent = [vertical(0., 2.), vertical(4., 6.), vertical(8., 10.)]
        bands = [band(0, 1), band(0, 5), band(1, 1), band(1, 5)]
        original = witness.witnessed_segments(parent, bands)
        self.assertEqual(original["kept_indices"], [0, 1])
        self.assertEqual(original["segment_audit"][2]["missing_views"], ["0", "1"])
        counterfactual = witness.witnessed_segments(parent, bands[:-1])
        self.assertEqual(counterfactual["kept_indices"], [0])
        self.assertEqual(counterfactual["segment_audit"][1]["missing_views"], ["1"])

    def test_perspective_crossing_uses_world_segment_parameter_and_positive_depth(self):
        # y/z = 6t/(1+t) in camera 0, and (6t-1)/(1+t) in camera 1.
        parent = np.array([[[2., 0., 1.], [4., 6., 2.]]])
        bands = [band(0, 2), band(1, 2)]
        bands[1]["projection"][1, 3] = -1.
        for reverse in (False, True):
            segments = parent[:, ::-1] if reverse else parent
            with self.subTest(reverse=reverse):
                result = witness.witnessed_segments(segments, bands)
                np.testing.assert_array_equal(result["segments"], segments)
                hits = result["segment_audit"][0]["witnesses"]
                self.assertEqual([h["t"] for h in hits], [.5, .25 if reverse else .75])
                self.assertEqual([h["depth"] for h in hits], [1.5, 1.75])
                self.assertAlmostEqual(hits[1]["projected_x"], 10/7)
        for label, segment, row in (("behind", [[-2., 0., -1.], [-2., -4., -1.]], 1),
                ("zero_depth_crossing", [[1., 1., -1.], [1., -1., 1.]], 0),
                ("constant_row", [[1.9, 2., 1.], [2.1, 2., 1.]], 2),
                ("only_infinite_continuation", vertical(3., 4.), 1)):
            with self.subTest(label=label):
                result = witness.witnessed_segments([segment], [band(0, row), band(1, row)])
                self.assertEqual(result["segment_audit"][0]["witnesses"], [])

    def test_quantized_x_limit_and_finite_endpoint_crossings_are_closed(self):
        bands = [band(0, 1), band(1, 2)]
        for x, keep in ((1., True), (3., True), (1.-1e-7, False), (3.+1e-7, False)):
            with self.subTest(x=x):
                result = witness.witnessed_segments([vertical(1., 2., x=x)], bands)
                self.assertEqual(result["kept_indices"], [0] if keep else [])
                if keep:
                    self.assertEqual([h["t"] for h in result["segment_audit"][0]["witnesses"]], [0., 1.])

    def test_distinct_views_cannot_be_counted_twice_and_invalid_inputs_fail(self):
        segment = vertical(0., 2.)
        with self.assertRaises(ValueError):
            witness.witnessed_segments([segment], [band(0, 1), band(0, 1), band(0, 2)])
        result = witness.witnessed_segments([segment], [band(0, 1), band(0, 1), band(1, 5)])
        self.assertEqual(result["required_view_ids"], ["0", "1"])
        self.assertEqual(result["segment_audit"][0]["missing_views"], ["1"])
        for key, bad in (("quantization_half_width_px", 1.), ("row", np.nan),
                ("projection", np.full((3, 4), np.inf)), ("right", 0.)):
            values = [band(0, 1), band(1, 1)]
            values[0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                witness.witnessed_segments([segment], values)
        with self.assertRaises(ValueError):
            witness.witnessed_segments([vertical(1., 1.)], [band(0, 1), band(1, 1)])

    def test_graph_preserves_witnessed_coordinates_original_admission_and_input(self):
        segments = [vertical(.5, 1.5, x=319.5), vertical(2.25, 2.75, x=319.5), vertical(3.5, 4.5, x=319.5)]
        for compact in (False, True):
            context = raw_context()
            graph = admission.admit_graph(parent_graph(segments=segments, compact=compact), context)
            before = canonical_hash(dict(graph=graph, context=context))
            with self.subTest(compact=compact):
                result = witness.filter_graph(graph, context)
                self.assertEqual(result["axis_admission"], graph["axis_admission"])
                self.assertEqual(result["finite_mark_witness"]["kept_indices"], [0, 2])
                self.assertEqual(result["finite_mark_witness"]["removed_length_m"], .5)
                self.assertEqual(result["finite_mark_witness"]["status"], "filtered")
                np.testing.assert_array_equal(result["segments"], [segments[0], segments[2]])
                self.assertEqual(result["selected_candidate"], graph["selected_candidate"])
                result["segments"][0, 0, 0] += 1.
                self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)

    def test_graph_requires_matched_parent_axis_bands_and_handles_unavailable_without_context(self):
        source_context = raw_context()
        source = admission.admit_graph(parent_graph(), source_context)
        for problem in ("segments", "policy", "axis", "selected_index", "band", "stored_audit"):
            graph, context = copy.deepcopy(source), copy.deepcopy(source_context)
            if problem == "segments":
                graph["segments"][0][0][1] += .1
            elif problem == "policy":
                graph["axis_admission"]["policy"]["version"] = "other"
            elif problem == "axis":
                graph["selected_readout"]["graph"]["model"]["centroid"][1] += .1
            elif problem == "selected_index":
                graph["selected_candidate"] += 1
            elif problem == "band":
                context["views"][0]["left"][1, 0] = 318.
                context["raw_frames"][0]["observations"]["rows"][1]["candidates"][0]["left_edge"]["x"] = 318.
            else:
                graph["axis_admission"]["band_audit"][0]["left"] = 318.
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                witness.filter_graph(graph, context)
        for state in ("complete", "error", "unmeasurable"):
            empty = dict(state=state, segments=[], components=0, reason="old_reason")
            with self.subTest(state=state), patch.object(admission, "quantized_foreground_bands",
                    side_effect=AssertionError("unexpected context access")) as get_bands:
                result = witness.filter_graph(empty, object())
                receipt = result.pop("finite_mark_witness")
                self.assertEqual(result, empty)
                self.assertEqual(receipt["status"], "parent_empty" if state == "complete" else "parent_unavailable")
                get_bands.assert_not_called()


if __name__ == "__main__":
    unittest.main()
