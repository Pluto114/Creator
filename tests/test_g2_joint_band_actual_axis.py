"""Six mechanism tests with synthetic raw evidence; no GT or evaluation IO."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import joint_band_actual_axis as joint  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402


def fixture(*, midpoint=22., voxel=1., actual_x=0.):
    actual = np.c_[np.full(9, actual_x), np.arange(-4., 5.), np.ones(9)]
    segments = np.asarray([[[0., -3., 1.], [0., -1., 1.]], [[0., 1., 1.], [0., 3., 1.]]])
    graph = dict(state="complete", segments=segments, components=2, voxel_size=voxel,
        origin=[0., 0., 0.], selected_candidate=0,
        selected_readout=dict(actual_point_count=len(actual), actual_points_sha256=canonical_hash(actual)))
    intrinsic = np.asarray([[10., 0., 20.], [0., 10., 50.], [0., 0., 1.]])
    extrinsics = [np.c_[np.eye(3), np.zeros(3)],
        np.asarray([[0., 0., 1., -1.], [0., 1., 0., 0.], [-1., 0., 0., 2.]])]
    bands = []
    for index, extrinsic in enumerate(extrinsics):
        mid = midpoint if index == 0 else 20.
        for row in (30, 50, 70):
            bands.append(dict(view_id=f"v{index}", row=row, left=mid-3., right=mid+3.,
                quantization_half_width_px=.5, projection=intrinsic @ extrinsic))
    return graph, actual, bands, intrinsic, extrinsics


def run(graph, actual, bands, context=None):
    context = {} if context is None else context
    binding = joint.input_binding(graph, context, actual, [])
    with patch.object(joint.admission, "quantized_foreground_bands", return_value=bands):
        return joint.refine_graph(graph, binding=binding, context=context, actual_points=actual, native_segments=[])


class JointBandActualAxisTests(unittest.TestCase):
    def test_center_objective_moves_an_already_admitted_actual_tls_axis_and_preserves_parents(self):
        graph, actual, bands, _, _ = fixture()
        result = run(graph, actual, bands)
        note = result["joint_band_actual_axis"]
        self.assertEqual(note["status"], "candidate_accepted")
        self.assertTrue(note["band_evidence"]["parent_quantized_supported"])
        self.assertEqual(note["before_loss"]["actual_voxel_mse"], 0.)
        self.assertGreater(note["after_loss"]["actual_voxel_mse"], 0.)
        self.assertLess(note["after_loss"]["objective"], note["before_loss"]["objective"])
        self.assertEqual(result["components"], 2)
        self.assertGreater(np.linalg.norm(result["segments"][1, 0] - result["segments"][0, 1]), 1.)
        self.assertEqual([row["parent_segment_index"] for row in note["finite_guard"]["parent_endpoint_mapping"]], [0, 1])
        self.assertEqual(note["fresh_fit_calls"], 1)

    def test_duplicate_points_marks_and_view_row_counts_do_not_reweight_information(self):
        graph, actual, bands, _, _ = fixture()
        first = run(graph, actual, bands)
        repeated = np.repeat(actual, 3, axis=0)
        graph["selected_readout"].update(actual_point_count=len(repeated), actual_points_sha256=canonical_hash(repeated))
        second = run(graph, repeated, bands + bands[:3] * 5)
        np.testing.assert_array_equal(first["segments"], second["segments"])
        self.assertEqual(second["joint_band_actual_axis"]["band_evidence"]["band_count"], 6)
        # Add distinct rows to one view only. A parallel x offset has the same
        # image block mean, regardless of that view's row sample count.
        model = dict(centroid=np.asarray([0., 0., 1.]), direction=np.asarray([0., 1., 0.]))
        more = bands + [dict(bands[0], row=row) for row in (35, 40, 45, 55, 60, 65)]
        a = joint._loss(joint._residuals(model, bands, actual, 1.), len(bands))
        b = joint._loss(joint._residuals(model, more, actual, 1.), len(more))
        self.assertAlmostEqual(a["objective"], b["objective"])

    def test_missing_actual_and_changed_bound_inputs_are_explicit(self):
        graph, actual, bands, _, _ = fixture()
        result = run(graph, None, bands)
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        self.assertEqual(result["joint_band_actual_axis"]["status"], "not_applicable")
        self.assertEqual(result["joint_band_actual_axis"]["fresh_fit_calls"], 0)
        binding = joint.input_binding(graph, {}, actual, [])
        changed = copy.deepcopy(graph)
        changed["origin"][0] = 1.
        with self.assertRaisesRegex(ValueError, "binding differs"):
            joint.refine_graph(changed, binding=binding, context={}, actual_points=actual, native_segments=[])
        actual[0, 0] = .1
        with self.assertRaisesRegex(ValueError, "binding differs"):
            joint.refine_graph(graph, binding=binding, context={}, actual_points=actual, native_segments=[])
        with self.assertRaisesRegex(ValueError, "selected original support"):
            run(graph, actual, bands)

    def test_first_candidate_failing_finite_or_original_band_guard_retains_exact_parent(self):
        graph, actual, bands, _, _ = fixture(midpoint=40., voxel=.1, actual_x=2.)
        result = run(graph, actual, bands)
        note = result["joint_band_actual_axis"]
        self.assertEqual(note["status"], "guard_rejected")
        self.assertIn("endpoint_displacement_exceeds_one_voxel", note["finite_guard"]["reasons"])
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        # A dominant actual block can improve the joint loss yet violate a very
        # narrow original band. No alternative fit is searched after rejection.
        graph, actual, bands, _, _ = fixture(midpoint=20., voxel=.01, actual_x=.5)
        bands = [dict(band, left=19.9, right=20.1) for band in bands]
        result = run(graph, actual, bands)
        self.assertEqual(result["joint_band_actual_axis"]["status"], "guard_rejected")
        self.assertFalse(result["joint_band_actual_axis"]["quantized_guard"]["passed"])
        self.assertEqual(result["joint_band_actual_axis"]["fresh_fit_calls"], 1)
        np.testing.assert_array_equal(result["segments"], graph["segments"])

    def test_horizontal_projection_failed_solver_and_exact_optimum_have_explicit_states(self):
        graph, actual, bands, _, _ = fixture()
        horizontal = copy.deepcopy(bands)
        horizontal[0]["projection"] = np.asarray([[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]])
        result = run(graph, actual, horizontal)
        self.assertEqual(result["joint_band_actual_axis"]["reason"], "parent_projection_unresolved")
        with patch.object(joint, "least_squares", side_effect=RuntimeError("synthetic solver failure")):
            result = run(graph, actual, bands)
        self.assertEqual(result["joint_band_actual_axis"]["status"], "optimization_failed")
        self.assertEqual(result["joint_band_actual_axis"]["fresh_fit_calls"], 1)
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        graph, actual, bands, _, _ = fixture(midpoint=20.)
        result = run(graph, actual, bands)
        self.assertEqual(result["joint_band_actual_axis"]["reason"], "objective_not_strictly_improved")
        np.testing.assert_array_equal(result["segments"], graph["segments"])

    def test_real_raw_context_interface_binds_original_quantization_and_deduplicates_marks(self):
        graph, actual, bands, intrinsic, extrinsics = fixture()
        views, frames, anchors = [], [], []
        for index, extrinsic in enumerate(extrinsics):
            view_id, rgb_sha = f"v{index}", str(index) * 64
            left, right = np.full((100, 1), np.nan), np.full((100, 1), np.nan)
            rows = []
            for band in [item for item in bands if item["view_id"] == view_id]:
                y = band["row"]
                left[y, 0], right[y, 0] = band["left"], band["right"]
                rows.append(dict(y=y, status="observed", candidates=[dict(
                    left_edge=dict(x=band["left"]), right_edge=dict(x=band["right"]),
                    quantization_half_width_px=.5)]))
                anchors.append(dict(view_id=view_id, rgb_sha256=rgb_sha,
                    xy=[(band["left"] + band["right"]) / 2, y], uncertainty_xy_px=[0., 0.]))
            views.append(dict(view_id=view_id, K_index=intrinsic, world_to_camera_cv=extrinsic,
                left=left, right=right, size_wh=[100, 100]))
            frames.append(dict(view_id=view_id, rgb_sha256=rgb_sha, size_wh=[100, 100],
                observations=dict(pixel_convention=joint.admission.POLICY["pixel_convention"], rows=rows)))
        context = dict(views=views, raw_frames=frames, association=dict(anchors=anchors + anchors[:2]))
        binding = joint.input_binding(graph, context, actual, [])
        result = joint.refine_graph(graph, binding=binding, context=context, actual_points=actual, native_segments=[])
        note = result["joint_band_actual_axis"]
        self.assertEqual(note["status"], "candidate_accepted")
        self.assertEqual(note["band_evidence"]["band_count"], 6)
        self.assertEqual(note["output_segments_sha256"], canonical_hash(result["segments"]))
        context["raw_frames"][0]["observations"]["rows"][0]["candidates"][0]["quantization_half_width_px"] = 1.
        with self.assertRaises(ValueError):
            joint.refine_graph(graph, binding=joint.input_binding(graph, context, actual, []),
                context=context, actual_points=actual, native_segments=[])


if __name__ == "__main__":
    unittest.main()
