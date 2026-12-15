"""Three new interval-observation mechanisms; reuse the small raw fixture."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import joint_interval_seed_axis as joint  # noqa: E402
from test_g2_joint_multiview_seed_axis import fixture  # noqa: E402


def run(graph, seeds, context):
    return joint.refine_graph(graph, binding=joint.input_binding(graph, context, seeds, seeds, []),
        context=context, seed_points=seeds, actual_points=seeds, native_segments=[])


class JointIntervalSeedAxisTests(unittest.TestCase):
    def test_vector_interval_formula_inside_boundary_outside_matches_scalar_projection(self):
        projection = np.c_[np.eye(3), np.zeros(3)]
        normalized_offsets = np.asarray([-2., -1., -.5, 0., 1., 2.])
        bands = [dict(view_id="v0" if index < 4 else "v1", row=index,
            left=-2*z-1.5, right=-2*z+1.5, quantization_half_width_px=.5,
            projection=projection.copy()) for index, z in enumerate(normalized_offsets)]
        prepared = joint._prepare_bands(bands)
        model = dict(centroid=np.asarray([0., 0., 1.]), direction=np.asarray([0., 1., 0.]))
        values, active = joint._interval_values(model, prepared)
        expected = np.sign(normalized_offsets)*np.maximum(np.abs(normalized_offsets)-1, 0)*prepared["weights"]
        np.testing.assert_array_equal(values, expected)
        self.assertEqual(active, 2)
        self.assertEqual(np.count_nonzero(values[1:5]), 0)
        # Also compare nontrivial perspective projections, rows and axis tilt
        # against the prior scalar projection arithmetic followed by the hinge.
        _, _, context = fixture()
        _, raw_bands, _ = joint.previous.fixed_multiview_bands(context)
        prepared = joint._prepare_bands(raw_bands)
        direction = np.asarray([.12, 1., -.03])
        direction /= np.linalg.norm(direction)
        model = dict(centroid=np.asarray([.2, .3, 1.2]), direction=direction)
        vector, active = joint._interval_values(model, prepared)
        scalar, scalar_active = [], 0
        for index, band in enumerate(raw_bands):
            matrix = band["projection"]
            line = np.cross(matrix[:, :3] @ model["centroid"] + matrix[:, 3], matrix[:, :3] @ direction)
            x = -(line[1]*band["row"]+line[2])/line[0]
            z = (x-(band["left"]+band["right"])/2)/((band["right"]-band["left"])/2+.5)
            scalar.append(np.sign(z)*max(abs(z)-1., 0.)*prepared["weights"][index])
            scalar_active += abs(z) > 1
        np.testing.assert_allclose(vector, scalar, rtol=1e-13, atol=1e-14)
        self.assertEqual(active, scalar_active)

    def test_wide_intervals_leave_seed_axis_unpulled_by_midpoints_and_keep_finite_lengths(self):
        graph, seeds, context = fixture(marked_center=24., extra_center=17.)
        graph["segments"][:, :, 0] = .2  # Parent is offset from the original seed line.
        for view, frame in zip(context["views"], context["raw_frames"]):
            for row in frame["observations"]["rows"]:
                pair = row["candidates"][0]
                mid = (pair["left_edge"]["x"]+pair["right_edge"]["x"])/2
                pair["left_edge"]["x"], pair["right_edge"]["x"] = mid-12., mid+12.
                view["left"][row["y"], 0], view["right"][row["y"], 0] = mid-12., mid+12.
        result = run(graph, seeds, context)
        note = result["joint_interval_seed_axis"]
        self.assertEqual(note["status"], "candidate_accepted")
        self.assertEqual(note["fresh_fit_calls"], 1)
        self.assertEqual(note["before_active_interval_count"], 0)
        self.assertEqual(note["after_active_interval_count"], 0)
        self.assertEqual(note["before_loss"]["band_normalized_mse"], 0.)
        self.assertEqual(note["after_loss"]["band_normalized_mse"], 0.)
        np.testing.assert_allclose(result["model"]["centroid"], [0., 0., 1.], atol=1e-10)
        np.testing.assert_allclose(result["model"]["direction"], [0., 1., 0.], atol=1e-10)
        self.assertLess(note["after_loss"]["seed_voxel_mse"], 1e-20)
        np.testing.assert_allclose(np.linalg.norm(result["segments"][:, 1]-result["segments"][:, 0], axis=1),
            np.linalg.norm(graph["segments"][:, 1]-graph["segments"][:, 0], axis=1), rtol=1e-14)
        self.assertAlmostEqual(np.linalg.norm(result["segments"][1, 0]-result["segments"][0, 1]), 2.)

    def test_outside_intervals_move_the_fit_and_unequal_row_counts_keep_equal_view_weight(self):
        graph, seeds, context = fixture(marked_center=20., extra_center=26.)
        result = run(graph, seeds, context)
        note = result["joint_interval_seed_axis"]
        self.assertEqual(note["status"], "candidate_accepted")
        self.assertGreater(note["before_active_interval_count"], 0)
        self.assertGreater(result["model"]["centroid"][0], .1)
        self.assertLess(note["after_loss"]["band_normalized_mse"], note["before_loss"]["band_normalized_mse"])
        self.assertGreater(note["after_loss"]["seed_voxel_mse"], note["before_loss"]["seed_voxel_mse"])
        self.assertLess(note["after_loss"]["objective"], note["before_loss"]["objective"])
        varied = copy.deepcopy(context)
        view, frame, members = varied["views"][2], varied["raw_frames"][2], varied["row_members"][2]
        template = frame["observations"]["rows"][0]
        for y in (35, 40, 45, 55, 60, 65):
            row = copy.deepcopy(template)
            row["y"] = y
            frame["observations"]["rows"].append(row)
            view["left"][y, 0], view["right"][y, 0] = 23., 29.
            members[y, 0, 0] = True
        _, bands, _ = joint.previous.fixed_multiview_bands(varied)
        prepared = joint._prepare_bands(bands)
        for view_id in {band["view_id"] for band in bands}:
            mask = np.asarray([band["view_id"] == view_id for band in bands])
            self.assertAlmostEqual(float(np.sum(prepared["weights"][mask]**2)), .5/5)
        repeated_view = run(graph, seeds, varied)
        self.assertEqual(repeated_view["joint_interval_seed_axis"]["status"], "candidate_accepted")
        np.testing.assert_allclose(repeated_view["model"]["centroid"], result["model"]["centroid"], atol=1e-6)
        np.testing.assert_allclose(repeated_view["model"]["direction"], result["model"]["direction"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
