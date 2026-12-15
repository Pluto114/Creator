"""Eight quantization-consistency contracts, not physical-error guarantees."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval.rgb_candidate_readout import support_views  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from creator_eval.rod_observations import extract_rod_observations  # noqa: E402
from test_g2_mark_admission import measured_context, parent_graph  # noqa: E402

PIXEL_CONVENTION = "original_RGB_integer_pixel_centers_edges_at_half_pixels"


def raw_context():
    """Analytic original-pixel measurements bound to their synthetic frame IDs."""
    context = measured_context()
    frames = []
    for index, view in enumerate(context["views"]):
        view["size_wh"] = [640, 6]
        rows = [dict(y=y, status="observed", candidates=[dict(
            left_edge={"x": 318.5}, right_edge={"x": 320.5}, quantization_half_width_px=.5)])
            for y in range(6)]
        frames.append(dict(view_id=view["view_id"], size_wh=[640, 6], rgb_sha256=str(index) * 64,
            observations=dict(rows=rows, schema_version="1.0.0", pixel_convention=PIXEL_CONVENTION)))
    for anchor in context["association"]["anchors"]:
        anchor["rgb_sha256"] = frames[int(anchor["view_id"])]["rgb_sha256"]
    context["raw_frames"] = frames
    return context


class QuantizedBandAdmissionContracts(unittest.TestCase):
    def test_each_half_pixel_boundary_is_supported_and_beyond_it_is_rejected(self):
        bands = admission.quantized_foreground_bands(raw_context())
        for boundary, direction in ((318., -1.), (321., 1.)):
            for x, expected in ((boundary, "supported"),
                    (np.nextafter(boundary, direction * np.inf), "supported"),
                    (boundary + direction * 1e-8, "contradicted")):
                with self.subTest(x=x):
                    audit = admission.axis_band_audit(dict(centroid=[x, 0., 1.], direction=[0., 1., 0.]), bands)
                    self.assertTrue(all(a["state"] == expected for a in audit))
                    self.assertTrue(all(a["unexpanded_state"] == "contradicted" for a in audit))
                    self.assertTrue(all(a["quantization_only_support"] == (expected == "supported") for a in audit))
                    self.assertTrue(all(a["left"] == 318.5 and a["right"] == 320.5 for a in audit))
        inside = admission.axis_band_audit(dict(centroid=[319.5, 0., 1.], direction=[0., 1., 0.]), bands)
        self.assertTrue(all(a["state"] == a["unexpanded_state"] == "supported" for a in inside))
        self.assertFalse(any(a["quantization_only_support"] for a in inside))

    def test_one_late_view_violation_or_unresolved_projection_never_reselects(self):
        context = raw_context()
        context["views"][1]["right"][4, 0] = 320.
        context["raw_frames"][1]["observations"]["rows"][4]["candidates"][0]["right_edge"]["x"] = 320.
        graph = parent_graph(320.75)
        graph["readouts"] = [copy.deepcopy(graph["selected_readout"]), parent_graph()["selected_readout"]]
        result = admission.admit_graph(graph, context)
        self.assertEqual(result["axis_admission"]["status"], "abstained")
        self.assertEqual(sum(a["state"] == "contradicted" for a in result["axis_admission"]["band_audit"]), 1)
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
        self.assertIsNone(result["selected_candidate"])
        self.assertEqual(result["axis_admission"]["parent_selected_actual_readout"], graph["selected_readout"])
        graph = parent_graph(segments=[[[319., 2., 1.], [320., 2., 1.]]])
        graph["selected_readout"]["graph"]["model"].update(centroid=[319.5, 2., 1.], direction=[1., 0., 0.])
        result = admission.admit_graph(graph, raw_context())
        self.assertEqual(result["axis_admission"]["status"], "abstained")
        self.assertTrue(all(a["state"] == "unresolved" for a in result["axis_admission"]["band_audit"]))

    def test_missing_invalid_or_disagreeing_duplicate_quantization_fails_closed(self):
        for value in (None, True, False, ".5", 0, -.5, .25, 1., np.nan, np.inf):
            context = raw_context()
            pair = context["raw_frames"][0]["observations"]["rows"][1]["candidates"][0]
            if value is None:
                pair.pop("quantization_half_width_px")
            else:
                pair["quantization_half_width_px"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                admission.admit_graph(parent_graph(), context)
        context = raw_context()
        row = context["raw_frames"][0]["observations"]["rows"][1]
        row["candidates"].append(copy.deepcopy(row["candidates"][0]))
        row["status"] = "ambiguous"
        bands = admission.quantized_foreground_bands(context)
        self.assertEqual(bands[0]["raw_candidate_indices"], [0, 1])
        row["candidates"][1]["quantization_half_width_px"] = 1.
        with self.assertRaises(ValueError):
            admission.quantized_foreground_bands(context)

    def test_original_narrowest_enclosing_band_is_chosen_before_expansion(self):
        context = raw_context()
        for view, frame in zip(context["views"], context["raw_frames"]):
            view["left"] = np.c_[view["left"], np.full(6, 310.5)]
            view["right"] = np.c_[view["right"], np.full(6, 330.5)]
            for row in frame["observations"]["rows"]:
                row["status"] = "ambiguous"
                row["candidates"].append(dict(left_edge={"x": 310.5}, right_edge={"x": 330.5},
                    quantization_half_width_px=.5))
        bands = admission.quantized_foreground_bands(context)
        self.assertTrue(all(a["left"] == 318.5 and a["raw_candidate_indices"] == [0] for a in bands))
        self.assertEqual(admission.admit_graph(parent_graph(321.1), context)["axis_admission"]["status"], "abstained")
        # A claim that only an expanded narrow band could enclose must instead
        # keep the originally enclosing wide band; no pre-expansion reselection.
        for anchor in context["association"]["anchors"]:
            anchor.update(xy=[320.75, anchor["xy"][1]], uncertainty_xy_px=[.1, 0.])
        bands = admission.quantized_foreground_bands(context)
        self.assertTrue(all(a["left"] == 310.5 and a["raw_candidate_indices"] == [1] for a in bands))

    def test_admitted_full_and_compact_geometry_preserves_gaps_axis_and_inputs(self):
        segments = [[[320.75, .5, 1.], [320.75, 1.5, 1.]],
                    [[320.75, 3.5, 1.], [320.75, 4.5, 1.]]]
        for compact in (False, True):
            context = raw_context()
            graph = parent_graph(320.75, compact=compact, segments=copy.deepcopy(segments))
            before = canonical_hash(dict(graph=graph, context=context))
            with self.subTest(compact=compact):
                result = admission.admit_graph(graph, context)
                receipt = result["axis_admission"]
                self.assertEqual(receipt["status"], "admitted")
                self.assertTrue(receipt["quantization_only_acceptance"])
                self.assertEqual(receipt["removed_length_m"], 0.)
                self.assertEqual(result["components"], 2)
                self.assertEqual(result["selected_candidate"], 0)
                np.testing.assert_array_equal(result["segments"], segments)
                self.assertEqual(result["segments"][1][0][1] - result["segments"][0][1][1], 2.)
                self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)
                result["segments"][0][0][0] += 1.
                self.assertEqual(canonical_hash(dict(graph=graph, context=context)), before)

    def test_empty_or_unavailable_parent_never_accesses_raw_context_or_model(self):
        for state in ("complete", "error", "unmeasurable"):
            graph = dict(state=state, reason="original_reason", segments=[], components=0,
                selected_candidate=None, selected_readout=None)
            with self.subTest(state=state), \
                    patch.object(admission, "quantized_foreground_bands", side_effect=AssertionError("context access")) as bands, \
                    patch.object(admission, "axis_band_audit", side_effect=AssertionError("model access")) as audit:
                result = admission.admit_graph(graph, object())
                receipt = result.pop("axis_admission")
                self.assertEqual(result, graph)
                self.assertEqual(receipt["status"], "parent_empty" if state == "complete" else "parent_unavailable")
                self.assertIsNone(receipt["accepted"])
                bands.assert_not_called()
                audit.assert_not_called()

    def test_original_raw_row_pair_frame_and_pixel_binding_are_required(self):
        for problem in ("edge", "missing_row", "duplicate_row", "frame_order", "pixel_convention",
                "size", "anchor_hash", "unknown_row", "bad_cardinality"):
            context = raw_context()
            frame = context["raw_frames"][0]
            rows = frame["observations"]["rows"]
            if problem == "edge":
                rows[1]["candidates"][0]["left_edge"]["x"] += .01
            elif problem == "missing_row":
                rows.pop(1)
            elif problem == "duplicate_row":
                rows.append(copy.deepcopy(rows[1]))
            elif problem == "frame_order":
                context["raw_frames"].reverse()
            elif problem == "pixel_convention":
                frame["observations"]["pixel_convention"] = "resized_pixel_coordinates"
            elif problem == "size":
                frame["size_wh"] = [320, 3]
            elif problem == "anchor_hash":
                context["association"]["anchors"][0]["rgb_sha256"] = "f" * 64
            elif problem == "unknown_row":
                rows[1]["status"] = "unknown"
            else:
                rows[1]["status"] = "ambiguous"
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                admission.quantized_foreground_bands(context)

    def test_real_narrow_detector_metadata_stays_photometric_not_resolved_width(self):
        rgb = np.zeros((8, 640, 3), dtype=np.uint8)
        rgb[:, 319] = 220
        observations = extract_rod_observations(rgb, [[319., 2.], [319., 5.]],
            dict(row_stride=1, y_window_radius=1), narrow_config={})
        self.assertEqual(observations["schema_version"], "1.1.0")
        self.assertTrue(all(len(r["candidates"]) == 1 for r in observations["rows"]))
        frames, cameras, anchors = [], [], []
        for index, view in enumerate(measured_context()["views"]):
            frames.append(dict(view_id=str(index), rgb_sha256=str(index) * 64, size_wh=[640, 8],
                observations=copy.deepcopy(observations)))
            cameras.append(dict(view_id=str(index), state="validated", K_index=view["K_index"],
                world_to_camera_cv=view["world_to_camera_cv"]))
            anchors.extend(dict(view_id=str(index), xy=[319., y], uncertainty_xy_px=[.1, 0.],
                rgb_sha256=str(index) * 64) for y in (2., 4.))
        context = dict(views=support_views(frames, cameras), raw_frames=frames,
            association=dict(anchors=anchors))
        before = copy.deepcopy(context)
        result = admission.admit_graph(parent_graph(319.75), context)
        self.assertEqual(result["axis_admission"]["status"], "admitted")
        self.assertTrue(result["axis_admission"]["quantization_only_acceptance"])
        for band in result["axis_admission"]["band_audit"]:
            self.assertEqual(band["quantization_source"]["candidate_kinds"], ["unresolved_narrow_photometric_pair"])
        self.assertTrue(all(r["candidates"][0]["physical_width_resolved"] is False for r in observations["rows"]))
        self.assertEqual(canonical_hash(context["raw_frames"]), canonical_hash(before["raw_frames"]))
        self.assertEqual(context["association"], before["association"])
        for current, original in zip(context["views"], before["views"]):
            for field in ("left", "right", "K_index", "world_to_camera_cv"):
                np.testing.assert_array_equal(current[field], original[field])


if __name__ == "__main__":
    unittest.main()
