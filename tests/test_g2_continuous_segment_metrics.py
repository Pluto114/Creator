"""Known-answer continuous lengths and invariants; all geometry is synthetic."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/src"))
from creator_eval import continuous_segment_metrics as continuous  # noqa: E402


def segment(left, right, y=0., z=0.):
    return [[left, y, z], [right, y, z]]


class ContinuousSegmentMetrics(unittest.TestCase):
    def test_identity_and_orientation_have_full_continuous_lengths(self):
        result = continuous.score_continuous([segment(2., 0.)], [segment(0., 2.)])
        self.assertEqual(result["recovery_fraction"], 1.)
        self.assertEqual(result["precision_fraction"], 1.)
        self.assertEqual(result["false_predicted_length_m"], 0.)
        self.assertEqual(result["prediction_length_m"], 2.)
        self.assertFalse(result["sampling_performed"])
        self.assertFalse(result["endpoint_metrics_computed"])
        self.assertFalse(result["distance_quantiles_computed"])
        self.assertFalse(result["legacy_gate_replaced"])

    def test_finite_endcaps_have_known_pythagorean_arc_length(self):
        # Radius .025 and transverse offset .015 leave exactly .020 axial cap.
        result = continuous.continuous_curve_metrics([segment(-1., 3., .015)], [segment(0., 2.)])
        self.assertAlmostEqual(result["prediction_to_truth"]["covered_length_m"], 2.04, places=13)
        self.assertAlmostEqual(result["false_predicted_length_m"], 1.96, places=13)
        self.assertAlmostEqual(result["precision_fraction"], .51, places=13)
        self.assertEqual(result["recovery_fraction"], 1.)

    def test_skew_perpendicular_lines_have_known_cylinder_cross_section(self):
        source = [segment(-1., 1., z=.015)]
        target = [[[0., -1., 0.], [0., 1., 0.]]]
        result = continuous.directed_coverage(source, target)
        self.assertAlmostEqual(result["covered_length_m"], .04, places=13)
        self.assertAlmostEqual(result["uncovered_length_m"], 1.96, places=13)

    def test_parallel_at_radius_is_covered_but_one_ulp_outside_is_not(self):
        radius = .025
        target = [segment(0., 1.)]
        on = continuous.directed_coverage([segment(-1., 2., radius)], target, tolerance=radius)
        outside = continuous.directed_coverage([segment(-1., 2., math.nextafter(radius, math.inf))], target, tolerance=radius)
        self.assertAlmostEqual(on["covered_length_m"], 1., places=14)
        self.assertEqual(outside["covered_length_m"], 0.)
        self.assertEqual(outside["uncovered_length_m"], 3.)

    def test_endpoint_sphere_tangent_is_zero_measure(self):
        source = [[[2., -1., 0.], [2., 1., 0.]]]
        result = continuous.directed_coverage(source, [segment(0., 1.)], tolerance=1.)
        self.assertEqual(result["covered_length_m"], 0.)
        self.assertEqual(result["uncovered_length_m"], 2.)

    def test_overlapping_and_touching_target_capsules_are_measured_once(self):
        source = [segment(-1., 3.)]
        for second, radius, expected in ((1.2, .2, 2.4), (1.5, .25, 2.5)):
            targets = [segment(0., 1.), segment(second, 2.)]
            first = continuous.directed_coverage(source, targets, tolerance=radius)
            reversed_targets = [value[::-1] for value in targets[::-1]]
            second_result = continuous.directed_coverage(source, reversed_targets, tolerance=radius)
            self.assertAlmostEqual(first["covered_length_m"], expected, places=13)
            self.assertAlmostEqual(first["covered_length_m"], second_result["covered_length_m"], places=13)
            self.assertAlmostEqual(first["uncovered_length_m"], 4. - expected, places=13)

    def test_separated_capsules_keep_the_uncovered_middle_interval(self):
        result = continuous.directed_coverage([segment(-1., 4.)],
            [segment(0., .5), segment(2., 2.5)], tolerance=.25)
        self.assertAlmostEqual(result["covered_length_m"], 2., places=13)
        self.assertAlmostEqual(result["uncovered_length_m"], 3., places=13)
        audit = result["segment_intervals"][0]
        self.assertEqual(len(audit["covered_parameter_intervals"]), 2)
        self.assertEqual(len(audit["uncovered_parameter_intervals"]), 3)

    def test_clipping_a_source_subset_cannot_increase_false_arc_length(self):
        truth = [segment(0., 1.), segment(1.5, 2.)]
        parent = continuous.directed_coverage([segment(-1., 3.)], truth, tolerance=.1)
        child = continuous.directed_coverage([segment(-.5, .8), segment(1.6, 2.6)], truth, tolerance=.1)
        self.assertAlmostEqual(parent["uncovered_length_m"], 2.1, places=13)
        self.assertAlmostEqual(child["uncovered_length_m"], .9, places=13)
        self.assertLessEqual(child["uncovered_length_m"], parent["uncovered_length_m"])
        decreasing = [continuous.directed_coverage([segment(-edge, 2. + edge)], [segment(0., 2.)])
            ["uncovered_length_m"] for edge in (.04, .031, .03, .029, .026, .025, .024)]
        self.assertTrue(all(later <= earlier + 1e-14 for earlier, later in zip(decreasing, decreasing[1:])))
        self.assertAlmostEqual(decreasing[2] - decreasing[3], .002, places=13)

    def test_subdivision_and_reparameterization_do_not_change_lengths(self):
        target = [segment(0., 2.)]
        divided_target = [segment(0., .4), segment(.4, 1.3), segment(1.3, 2.)]
        source = [segment(-1., 3., .015)]
        divided_source = [segment(-1., -.01, .015), segment(-.01, .333, .015),
            segment(.333, 1.75, .015), segment(1.75, 3., .015)]
        for predicted, truth in ((source, target), (divided_source, target), (source, divided_target),
                ([value[::-1] for value in divided_source[::-1]], divided_target)):
            result = continuous.continuous_curve_metrics(predicted, truth)
            self.assertAlmostEqual(result["prediction_to_truth"]["covered_length_m"], 2.04, places=12)
            self.assertAlmostEqual(result["false_predicted_length_m"], 1.96, places=12)
            self.assertAlmostEqual(result["precision_fraction"], .51, places=12)
            self.assertAlmostEqual(result["recovery_fraction"], 1., places=12)

    def test_uniform_scale_rigid_rotation_translation_preserve_fraction(self):
        rotation = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
        base_source, base_target = np.asarray([segment(-1., 3., .015)]), np.asarray([segment(0., 2.)])
        for scale in (1e-5, 1., 1e5):
            translation = scale * np.array([10., -20., 30.])
            source, target = [values @ rotation.T * scale + translation for values in (base_source, base_target)]
            result = continuous.continuous_curve_metrics(source, target, tolerance=.025 * scale)
            self.assertTrue(math.isclose(result["prediction_to_truth"]["covered_length_m"], 2.04 * scale, rel_tol=1e-11, abs_tol=1e-14))
            self.assertTrue(math.isclose(result["false_predicted_length_m"], 1.96 * scale, rel_tol=1e-11, abs_tol=1e-14))
            self.assertAlmostEqual(result["precision_fraction"], .51, places=11)

    def test_nearly_parallel_source_crosses_threshold_without_dropping_small_quadratic(self):
        radius, delta = .025, 2.**-40
        # The actual binary64 y offsets are exactly +delta and -2*delta.
        # Crossing t=1/3 leaves two thirds covered despite a tiny quadratic term.
        source = [[[0., radius + delta, 0.], [1., radius - 2 * delta, 0.]]]
        target = [segment(-10., 10.)]
        result = continuous.directed_coverage(source, target, tolerance=radius)
        self.assertAlmostEqual(result["covered_length_m"], 2. / 3., places=12)
        self.assertAlmostEqual(result["uncovered_length_m"], 1. / 3., places=12)

    def test_large_common_translation_uses_the_actual_quantized_input_geometry(self):
        shift = np.array([1e9, 1e9, 1e9])
        source = np.asarray([segment(-1., 3., .015)]) + shift
        target = np.asarray([segment(0., 2.)]) + shift
        actual_offset = float(source[0, 0, 1] - target[0, 0, 1])
        # Translation quantizes .015; do not demand invariance to lost input bits.
        expected = 2. + 2. * math.sqrt((.025 - actual_offset) * (.025 + actual_offset))
        result = continuous.directed_coverage(source, target)
        self.assertNotEqual(actual_offset, .015)
        self.assertAlmostEqual(result["covered_length_m"], expected, places=12)
        self.assertAlmostEqual(result["uncovered_length_m"], 4. - expected, places=12)

    def test_zero_radius_measures_collinear_overlap_not_isolated_crossings(self):
        result = continuous.directed_coverage([segment(0., 2.)], [segment(.5, 1.5)], tolerance=0.)
        self.assertEqual(result["covered_length_m"], 1.)
        crossing = continuous.directed_coverage([segment(-1., 1.)], [[[0., -1., 0.], [0., 1., 0.]]], tolerance=0.)
        self.assertEqual(crossing["covered_length_m"], 0.)

    def test_empty_collections_retain_undefined_and_zero_semantics(self):
        missed = continuous.score_continuous([], [segment(0., 1.)])
        self.assertEqual(missed["recovery_fraction"], 0.)
        self.assertIsNone(missed["precision_fraction"])
        self.assertEqual(missed["false_predicted_length_m"], 0.)
        extra = continuous.score_continuous([segment(0., 1.)], [])
        self.assertIsNone(extra["recovery_fraction"])
        self.assertEqual(extra["precision_fraction"], 0.)
        self.assertEqual(extra["false_predicted_length_m"], 1.)
        empty = continuous.score_continuous([], [])
        self.assertIsNone(empty["recovery_fraction"])
        self.assertIsNone(empty["precision_fraction"])
        self.assertIsNone(empty["guarded_gap_false_fraction"])
        json.dumps([missed, extra, empty], allow_nan=False)

    def test_declared_gap_guard_has_known_true_gap_and_bridge_lengths(self):
        truth = [segment(0., .8), segment(1.15, 2.)]
        gap = segment(.8, 1.15)
        clear = continuous.score_continuous(truth, truth, [gap])
        bridge = continuous.score_continuous([segment(0., 2.)], truth, [gap])
        self.assertAlmostEqual(clear["guarded_gap_interior_length_m"], .3, places=13)
        self.assertAlmostEqual(clear["guarded_gap_false_length_m"], 0., places=13)
        self.assertAlmostEqual(bridge["guarded_gap_false_length_m"], .3, places=13)
        self.assertAlmostEqual(bridge["guarded_gap_false_fraction"], 1., places=13)
        self.assertLessEqual(clear["guarded_gap_false_length_m"], bridge["guarded_gap_false_length_m"])

    def test_short_guarded_gap_is_unmeasurable_and_multiple_declarations_are_explicit(self):
        short = continuous.score_continuous([segment(0., 1.)], [segment(0., 1.)], [segment(.4, .44)])
        interior = short["gaps"][0]["guarded_interior"]
        self.assertIsNone(interior["covered_fraction"])
        self.assertEqual(interior["reason"], "gap_not_longer_than_two_endpoint_guards")
        doubled = continuous.score_continuous([segment(0., 2.)], [segment(0., 2.)], [segment(.8, 1.15)] * 2)
        self.assertAlmostEqual(doubled["guarded_gap_interior_length_m"], .6, places=13)
        self.assertAlmostEqual(doubled["guarded_gap_false_length_m"], .6, places=13)
        self.assertIn("no_cross_gap_union", doubled["policy"]["gap_collection_policy"])

    def test_positive_collinear_overlap_is_rejected_but_touching_and_crossing_are_valid(self):
        for overlapping in ([segment(0., 1.), segment(0., 1.)], [segment(0., 2.), segment(1., 3.)]):
            with self.assertRaisesRegex(ValueError, "overlapping_segments"):
                continuous.score_continuous(overlapping, [segment(0., 1.)])
            with self.assertRaisesRegex(ValueError, "overlapping_segments"):
                continuous.score_continuous([segment(0., 1.)], overlapping)
        touching = continuous.score_continuous([segment(0., .5), segment(.5, 1.)], [segment(0., 1.)])
        self.assertAlmostEqual(touching["prediction_length_m"], 1.)
        crossing = [segment(-1., 1.), [[0., -1., 0.], [0., 1., 0.]]]
        self.assertAlmostEqual(continuous.score_continuous(crossing, crossing)["prediction_length_m"], 4.)

    def test_invalid_or_numerically_unresolved_geometry_raises_instead_of_zero(self):
        invalid = [np.full((1, 2, 3), np.nan), np.full((1, 2, 3), np.inf),
            [segment(0., 0.)], [segment(0., 1e-13)], [[0., 1.]],
            [[[1e308, 0., 0.], [-1e308, 0., 0.]]]]
        for values in invalid:
            with self.assertRaises(ValueError):
                continuous.directed_coverage(values, [segment(0., 1.)])
            with self.assertRaises(ValueError):
                continuous.directed_coverage([], values)
        for tolerance in (-1., float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                continuous.directed_coverage([], [], tolerance=tolerance)
        with self.assertRaises(ValueError):
            continuous.continuous_gap_coverage([], [segment(0., 1.), segment(2., 3.)])
        with self.assertRaises(ValueError):
            continuous.continuous_gap_coverage([], segment(0., 1.), endpoint_guard=-.1)
        # The source gap exceeds 2*guard in its binary64 representation, but
        # both computed inner endpoints round to the same large coordinate.
        with self.assertRaises(ValueError):
            continuous.continuous_gap_coverage([], segment(1e6, 1e6 + .05))


if __name__ == "__main__":
    unittest.main(verbosity=2)
