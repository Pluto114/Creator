"""Eight fixed-axis ball-support contracts; exactly one real legacy TLS call."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import actual_ball_support_clip as ball  # noqa: E402
from creator_eval import occupied_axis_readout as occupied  # noqa: E402
from creator_eval import rgb_quantized_band_admission as admission  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402
from test_g2_mark_admission import parent_graph  # noqa: E402
from test_g2_quantized_band_admission import raw_context  # noqa: E402

MODEL = dict(centroid=[0., 0., 0.], direction=[0., 1., 0.])


def admitted_fixture():
    """Unit-only bound graph metadata; the separate legacy test executes TLS."""
    points = np.array([[319.5, float(y), 1.] for y in range(6)])
    graph = admission.admit_graph(parent_graph(), raw_context())
    graph["voxel_size"] = 1.
    graph["selected_readout"].update(actual_point_count=len(points), actual_points_sha256=canonical_hash(points))
    return graph, points


class ActualBallSupportContracts(unittest.TestCase):
    def test_real_old_projection_occupancy_accepts_far_points_and_ball_clip_removes_extension(self):
        points = np.array([[0., float(y), 0.] for y in range(6)]
            + [[x, float(y), 0.] for y in (6, 7, 8) for x in (-1.25, 1.25)])
        with patch.object(occupied, "fit_line_tls", wraps=occupied.fit_line_tls) as fit:
            old = occupied.actual_axis(points, 1., np.zeros(3))
            self.assertEqual(fit.call_count, 1)
        self.assertIsNone(old["reason"])
        self.assertEqual(old["occupied_voxels"], 12)
        self.assertLess(1-old["model"]["eigen_gap_ratio"], .2)
        np.testing.assert_allclose(old["segments"], [[[0., 0., 0.], [0., 8., 0.]]], rtol=0, atol=1e-12)
        result = ball.clip_segments(old["segments"], points, old["model"], 1.)
        np.testing.assert_allclose(result["segments"], [[[0., 0., 0.], [0., 6., 0.]]], rtol=0, atol=1e-12)
        self.assertEqual(result["support"]["point_count_outside_radius"], 6)
        # The surviving y=5..6 is still the inherited numerical 1v allowance,
        # not a claim that geometric support identifies the true endpoint.

    def test_near_axis_continuous_support_never_expands_original_projection_extent(self):
        points = np.array([[.6, float(y), 0.] for y in range(5)])
        support = ball.ball_axis_intervals(points, MODEL, 1.)
        np.testing.assert_allclose(support["intervals"], [[0., 4.]], rtol=0, atol=1e-12)
        self.assertEqual(support["original_projection_bounds_m"], [0., 4.])
        parent = [[[0., -1., 0.], [0., 5., 0.]]]
        result = ball.clip_segments(parent, points, MODEL, 1.)
        np.testing.assert_array_equal(result["segments"], [[[0., 0., 0.], [0., 4., 0.]]])
        self.assertEqual(result["retained_parent_intervals"], [dict(parent_segment_index=0, t=[1/6, 5/6])])

    def test_variable_half_width_nested_intervals_use_running_union(self):
        points = np.array([[0., 2., 0.], [np.sqrt(.99), 1.4, 0.],
                           [np.sqrt(.99), 2.6, 0.], [2., 0., 0.], [2., 4., 0.]])
        for order in (np.arange(5), np.array([4, 2, 1, 3, 0])):
            with self.subTest(order=order.tolist()):
                result = ball.ball_axis_intervals(points[order], MODEL, 1.)
                self.assertEqual(result["positive_ball_intersection_count"], 3)
                np.testing.assert_allclose(result["intervals"], [[1., 3.]], rtol=0, atol=1e-12)

    def test_positive_gaps_parent_separation_and_numerical_fragment_floor(self):
        points = np.array([[0., y, 0.] for y in (0., 1., 5., 6.)])
        result = ball.clip_segments([[[0., 0., 0.], [0., 6., 0.]]], points, MODEL, 1.)
        np.testing.assert_array_equal(result["segments"], [[[0., 0., 0.], [0., 2., 0.]],
                                                          [[0., 4., 0.], [0., 6., 0.]]])
        continuous = np.array([[0., float(y), 0.] for y in range(7)])
        parent = np.array([[[0., 0., 0.], [0., .5, 0.]], [[0., .8, 0.], [0., 1.5, 0.]]])
        result = ball.clip_segments(parent, continuous, MODEL, 1.)
        np.testing.assert_array_equal(result["segments"], parent)
        self.assertEqual([r["parent_segment_index"] for r in result["retained_parent_intervals"]], [0, 1])
        tiny = np.array([[[0., .2, 0.], [0., .2+5e-9, 0.]],
                         [[0., .7, 0.], [0., .7+5e-11, 0.]]])
        result = ball.clip_segments(tiny, continuous, MODEL, 1.)
        np.testing.assert_array_equal(result["segments"], tiny[:1])
        self.assertEqual(result["discarded_numerical_runs"], 1)

    def test_surface_points_outside_radius_can_leave_a_correct_axis_unsupported(self):
        points = np.array([[x, y, z] for y in (0., 4.)
            for x, z in ((1.25, 0.), (-1.25, 0.), (0., 1.25), (0., -1.25))])
        result = ball.clip_segments([[[0., 0., 0.], [0., 4., 0.]]], points, MODEL, 1.)
        self.assertEqual(np.asarray(result["segments"]).shape, (0, 2, 3))
        self.assertEqual(result["support"]["point_count_within_radius"], 0)
        self.assertEqual(result["support"]["point_count_outside_radius"], 8)
        # This intentionally records the policy's false-negative limitation:
        # surface samples need not lie within one voxel of their center axis.

    def test_tangency_radius_boundary_and_reversed_parent_orientation(self):
        for distance, count, intervals in ((1., 2, 0),
                (np.nextafter(1., np.inf), 0, 0), (np.nextafter(1., 0.), 2, 2)):
            points = np.array([[distance, 0., 0.], [distance, 2., 0.]])
            with self.subTest(distance=distance):
                result = ball.ball_axis_intervals(points, MODEL, 1.)
                self.assertEqual(result["point_count_within_radius"], count)
                self.assertEqual(result["support_interval_count"], intervals)
        parent = np.array([[[0., 4., 0.], [0., 0., 0.]]])
        points = np.array([[0., 1., 0.], [0., 3., 0.]])
        for direction in ([0., 1., 0.], [0., -7., 0.]):
            with self.subTest(direction=direction):
                result = ball.clip_segments(parent, points, dict(MODEL, direction=direction), 1.)
                np.testing.assert_array_equal(result["segments"], [[[0., 3., 0.], [0., 1., 0.]]])
                self.assertEqual(result["retained_parent_intervals"], [dict(parent_segment_index=0, t=[.25, .75])])

    def test_graph_requires_exact_sorted_unique_points_original_axis_and_policy(self):
        for problem in ("hash", "count", "axis", "policy", "unadmitted", "unsorted", "duplicate", "voxel"):
            graph, points = admitted_fixture()
            if problem == "hash":
                points[0, 1] += .01
            elif problem == "count":
                points = points[:-1]
            elif problem == "axis":
                graph["selected_readout"]["graph"]["model"]["centroid"][0] += .1
            elif problem == "policy":
                graph["axis_admission"]["policy"]["version"] = "another-policy"
            elif problem == "unadmitted":
                graph["axis_admission"]["status"] = "abstained"
            elif problem in ("unsorted", "duplicate"):
                points = points[::-1] if problem == "unsorted" else np.vstack([points, points[-1]])
                graph["selected_readout"].update(actual_point_count=len(points), actual_points_sha256=canonical_hash(points))
            else:
                graph["voxel_size"] = 0.
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                ball.clip_graph(graph, points)

    def test_retained_graph_inputs_are_immutable_and_empty_never_reads_points(self):
        graph, points = admitted_fixture()
        graph.update(segments=[[[319.5, .5, 1.], [319.5, 1.5, 1.]],
                               [[319.5, 3.5, 1.], [319.5, 4.5, 1.]]], components=2)
        before = canonical_hash(dict(graph=graph, points=points))
        with patch.object(admission, "admit_graph", side_effect=AssertionError("readmission")) as readmission:
            result = ball.clip_graph(graph, points)
            readmission.assert_not_called()
        self.assertEqual(result["actual_support_clip"]["status"], "retained")
        self.assertEqual(result["axis_admission"], graph["axis_admission"])
        self.assertEqual(result["selected_readout"], graph["selected_readout"])
        np.testing.assert_array_equal(result["segments"], graph["segments"])
        result["segments"][0, 0, 1] = -999.
        self.assertEqual(canonical_hash(dict(graph=graph, points=points)), before)
        for state in ("complete", "error", "unmeasurable"):
            empty = dict(state=state, reason="old", segments=[], components=0)
            with self.subTest(state=state), \
                    patch.object(ball, "ball_axis_intervals", side_effect=AssertionError("point access")) as support:
                result = ball.clip_graph(empty, object())
                receipt = result.pop("actual_support_clip")
                self.assertEqual(result, empty)
                self.assertEqual(receipt["status"], "parent_empty" if state == "complete" else "parent_unavailable")
                self.assertIsNone(ball.clip_segments([], object(), object(), object())["support"])
                support.assert_not_called()


if __name__ == "__main__":
    unittest.main()
