"""Continuous finite-curve proximity lengths from analytic capsule intervals.

This is a separate binary64 diagnostic. It neither changes nor approximates the
old sampled score by a new spacing. No registration, endpoint matching, target
choice, fitting, or graph-topology inference is performed.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .line_controls import _reject_overlapping_segments, _segments

VERSION = "continuous-segment-metrics-1"
POLICY = dict(version=VERSION, curve_tolerance_m=.025, gap_endpoint_guard_m=.025,
    gap_short_interior_allowance_m=1e-12,
    coordinate_policy="declared_fixture_world_m_no_alignment",
    measurement="continuous_arc_length_of_finite_segment_capsule_union_intersections",
    numeric_policy="binary64_analytic_roots_no_geometric_epsilon_or_tolerance_inflation",
    overlap_policy="same_legacy_positive_length_collinear_overlap_rejection_within_each_collection",
    false_length_policy="direct_arc_length_of_uncovered_parameter_interval_complement",
    gap_collection_policy="sum_each_declared_guarded_gap_as_in_legacy_policy_no_cross_gap_union",
    empty_source_fraction=None, diagnostic_only=True, modifies_legacy_metric_or_gate=False)


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a finite nonnegative scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + " must be a finite nonnegative scalar") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(name + " must be a finite nonnegative scalar")
    return number


def _collection(value, name):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _segments(value, name)
            _reject_overlapping_segments(result)
        if any(not math.isfinite(math.hypot(*(end - start))) for start, end in result):
            raise ValueError(name + ": unrepresentable finite segment length")
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(name + ": unresolved numeric range") from exc
    return result


def _dot(first, second):
    try:
        result = math.fsum(float(a) * float(b) for a, b in zip(first, second))
    except (ValueError, OverflowError) as exc:
        raise ValueError("Unresolved continuous dot-product range") from exc
    if not math.isfinite(result):
        raise ValueError("Unresolved continuous dot-product range")
    return result


def _cross(first, second):
    a, b, c = (float(value) for value in first)
    x, y, z = (float(value) for value in second)
    result = [b * z - c * y, c * x - a * z, a * y - b * x]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Unresolved continuous cross-product range")
    return result


def _union(intervals):
    result = []
    for left, right in sorted(intervals):
        if right <= left:
            continue  # A tangent point has zero arc measure.
        if result and left <= result[-1][1]:
            result[-1][1] = max(result[-1][1], float(right))
        else:
            result.append([float(left), float(right)])
    return result


def _complement(intervals):
    result, previous = [], 0.
    for left, right in intervals:
        if left > previous:
            result.append([previous, left])
        previous = right
    if previous < 1.:
        result.append([previous, 1.])
    return result


def _quadratic_interval(offset, velocity, radius, left, right):
    """Intersect ||offset + t*velocity|| <= radius with one parameter cell.

Completing the nonnegative quadratic square gives the center and half-width.
The cross-product distance avoids subtracting two large squared norms. An
exactly constant quadratic is handled separately, including its boundary.
    """
    speed = math.hypot(*velocity)
    if not math.isfinite(speed):
        raise ValueError("Unresolved continuous quadratic speed")
    if speed == 0:
        return [[left, right]] if math.hypot(*offset) <= radius else []
    unit = [value / speed for value in velocity]
    along = _dot(offset, unit)
    perpendicular = math.hypot(*_cross(offset, unit))
    if not math.isfinite(perpendicular):
        raise ValueError("Unresolved continuous quadratic distance")
    if perpendicular >= radius:
        # Equality gives only a point when speed > 0, including radius zero.
        return []
    half_distance = radius if perpendicular == 0. else math.sqrt(radius - perpendicular) * math.sqrt(radius + perpendicular)
    # Subtract in spatial units before division by a possibly tiny speed. The
    # two separately divided roots' center/half-width can lose an O(1) crossing
    # fraction for near-parallel axes. With zero perpendicular distance, retain
    # radius exactly rather than perturbing it through sqrt(radius)**2.
    root_left, root_right = (-along - half_distance) / speed, (-along + half_distance) / speed
    if not math.isfinite(root_left) or not math.isfinite(root_right):
        raise ValueError("Unresolved continuous quadratic roots")
    begin, end = max(left, root_left), min(right, root_right)
    return [[begin, end]] if end > begin else []


def _capsule_intervals(source, target, radius):
    start, end = source
    target_start, target_end = target
    direction = [float(b) - float(a) for a, b in zip(start, end)]
    target_direction = [float(b) - float(a) for a, b in zip(target_start, target_end)]
    target_length = math.hypot(*target_direction)
    target_unit = [value / target_length for value in target_direction]
    relative = [float(a) - float(b) for a, b in zip(start, target_start)]
    initial, rate = _dot(relative, target_unit), _dot(direction, target_unit)
    cuts = [0., 1.]
    if rate != 0:
        for boundary in (0., target_length):
            crossing = (boundary - initial) / rate
            if 0. < crossing < 1.:
                cuts.append(crossing)
    cuts = sorted(set(cuts))
    intervals = []
    for left, right in zip(cuts[:-1], cuts[1:]):
        projection = initial + ((left + right) / 2.) * rate
        if projection < 0:
            offset, velocity = relative, direction
        elif projection > target_length:
            offset = [float(a) - float(b) for a, b in zip(start, target_end)]
            velocity = direction
        else:
            offset, velocity = _cross(relative, target_unit), _cross(direction, target_unit)
        intervals.extend(_quadratic_interval(offset, velocity, radius, left, right))
    return _union(intervals)


def _directed(source, target, radius, empty_source, empty_target):
    audits, source_lengths, covered_lengths, uncovered_lengths = [], [], [], []
    for index, segment in enumerate(source):
        extent = math.hypot(*(segment[1] - segment[0]))
        capsules = [dict(target_segment_index=target_index, intervals=_capsule_intervals(segment, other, radius))
            for target_index, other in enumerate(target)]
        covered = _union([interval for capsule in capsules for interval in capsule["intervals"]])
        uncovered = _complement(covered)
        positive = extent * math.fsum(right - left for left, right in covered)
        negative = extent * math.fsum(right - left for left, right in uncovered)
        source_lengths.append(extent)
        covered_lengths.append(positive)
        uncovered_lengths.append(negative)
        audits.append(dict(source_segment_index=index, source_length_m=extent,
            covered_length_m=positive, uncovered_length_m=negative,
            covered_parameter_intervals=covered, uncovered_parameter_intervals=uncovered,
            target_capsule_intervals=capsules))
    total, positive, negative = map(math.fsum, (source_lengths, covered_lengths, uncovered_lengths))
    if not all(math.isfinite(value) for value in (total, positive, negative)):
        raise ValueError("Unresolved continuous arc-length sum")
    return dict(source_length_m=total, covered_length_m=positive, uncovered_length_m=negative,
        covered_fraction=positive / total if total else None,
        reason=empty_source if not len(source) else empty_target if not len(target) else None,
        source_segment_count=len(source), target_segment_count=len(target), segment_intervals=audits,
        tolerance_m=radius, sampling_performed=False,
        length_partition_residual_m=math.fsum([positive, negative, -total]))


def directed_coverage(source, target, *, tolerance=POLICY["curve_tolerance_m"]):
    """Arc length on source lying in the union of finite target capsules."""
    radius = _scalar(tolerance, "tolerance")
    return _directed(_collection(source, "source"), _collection(target, "target"), radius,
        "empty_source", "empty_target")


def continuous_curve_metrics(predicted, truth, *, tolerance=POLICY["curve_tolerance_m"]):
    radius = _scalar(tolerance, "tolerance")
    prediction, target = _collection(predicted, "prediction"), _collection(truth, "truth")
    recovery = _directed(target, prediction, radius, "empty_truth", "empty_prediction")
    precision = _directed(prediction, target, radius, "empty_prediction", "empty_truth")
    return dict(recovery_fraction=recovery["covered_fraction"], precision_fraction=precision["covered_fraction"],
        false_predicted_length_m=precision["uncovered_length_m"], prediction_length_m=precision["source_length_m"],
        truth_length_m=recovery["source_length_m"], truth_to_prediction=recovery, prediction_to_truth=precision,
        tolerance_m=radius, measurement="continuous_finite_curve_arc_length", sampling_performed=False,
        overlap_policy=POLICY["overlap_policy"], distance_quantiles_computed=False,
        scope="Finite-curve proximity, not topology, endpoint accuracy, or object identity")


def continuous_gap_coverage(predicted, gap_segment, *, tolerance=POLICY["curve_tolerance_m"],
                            endpoint_guard=POLICY["gap_endpoint_guard_m"]):
    radius, guard = _scalar(tolerance, "tolerance"), _scalar(endpoint_guard, "endpoint_guard")
    prediction, gap = _collection(predicted, "prediction"), _collection(gap_segment, "gap")
    if len(gap) != 1:
        raise ValueError("Exactly one finite declared gap segment required")
    whole = _directed(gap, prediction, radius, "empty_gap", "empty_prediction")
    extent = math.hypot(*(gap[0, 1] - gap[0, 0]))
    if extent <= 2 * guard + POLICY["gap_short_interior_allowance_m"]:
        interior = _directed(np.empty((0, 2, 3)), prediction, radius,
            "gap_not_longer_than_two_endpoint_guards", "empty_prediction")
        guarded = []
    else:
        direction = (gap[0, 1] - gap[0, 0]) / extent
        guarded = np.asarray([[gap[0, 0] + guard * direction, gap[0, 1] - guard * direction]])
        guarded = _collection(guarded, "guarded_gap_interior")
        interior = _directed(guarded, prediction, radius, "empty_gap_interior", "empty_prediction")
        guarded = guarded.tolist()
    return dict(whole_gap=whole, guarded_interior=interior, guarded_segments=guarded,
        endpoint_guard_m=guard, tolerance_m=radius,
        scope="Proximity length on the guarded declared gap, not topological connectivity")


def score_continuous(predicted, truth, gaps=()):
    """Fixed 25 mm continuous diagnostic; raises on invalid/unresolved input."""
    curves = continuous_curve_metrics(predicted, truth)
    gap_rows = [continuous_gap_coverage(predicted, gap) for gap in gaps]
    interior_length = math.fsum(row["guarded_interior"]["source_length_m"] for row in gap_rows)
    gap_length = math.fsum(row["guarded_interior"]["covered_length_m"] for row in gap_rows)
    return dict(state="scored", version=VERSION, policy=copy.deepcopy(POLICY),
        recovery_fraction=curves["recovery_fraction"], precision_fraction=curves["precision_fraction"],
        false_predicted_length_m=curves["false_predicted_length_m"],
        prediction_length_m=curves["prediction_length_m"], truth_length_m=curves["truth_length_m"],
        guarded_gap_false_length_m=gap_length, guarded_gap_interior_length_m=interior_length,
        guarded_gap_false_fraction=gap_length / interior_length if interior_length else None,
        curves=curves, gaps=gap_rows, empty_prediction=curves["prediction_length_m"] == 0.,
        alignment_performed=False, geometry_modified=False, sampling_performed=False,
        distance_quantiles_computed=False, endpoint_metrics_computed=False,
        legacy_gate_replaced=False, diagnostic_only=True,
        scope="New continuous-length diagnostic alongside immutable legacy sampled metrics and gates")
