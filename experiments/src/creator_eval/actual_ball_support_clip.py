"""Finite support from the original selected points near the unchanged axis.

The old projection radius is reused numerically, but Euclidean ball support is
a NEW policy, not a calibrated uncertainty model. Surface points farther from
the axis than this radius supply no support, even when the axis is correct.
"""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import single_axis_readout as axis
from .occupied_axis_readout import NUMERICAL_LENGTH_FLOOR_M
from .rod_fixture_finite import canonical_hash

VERSION = "actual-ball-support-1"
POLICY = dict(version=VERSION, radius_voxels=axis.DEFAULTS["projection_support_radius_voxels"],
    support="union_of_selected_actual_point_ball_intersections_with_fixed_selected_axis",
    radius_scope="new_euclidean_policy_reusing_original_axial_radius_not_calibrated_uncertainty",
    point_source="exact_original_selected_actual_point_count_and_sha256",
    endpoint_policy="intersect_parent_segments_and_original_observed_projection_extent",
    numerical_length_floor_m=NUMERICAL_LENGTH_FLOOR_M,
    axis_refitted=False, alternative_axis_selected=False, bridge_holes=False,
    native_geometry_changed=False, new_annotations=0)


def _model(model):
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite original selected axis required")
    return center, direction/np.linalg.norm(direction)


def _segments(values):
    values = np.asarray(values, float)
    if not values.size:
        values = values.reshape(0, 2, 3)
    if values.ndim != 3 or values.shape[1:] != (2, 3) or not np.isfinite(values).all():
        raise ValueError("Finite Mx2x3 parent segments required")
    if len(values) and np.any(np.linalg.norm(values[:, 1]-values[:, 0], axis=1) <= 1e-12):
        raise ValueError("Nondegenerate parent segments required")
    return values


def ball_axis_intervals(points, model, radius):
    """Analytic closed-ball intersections, capped at original observed extent."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
        raise ValueError("Nonempty finite selected Nx3 actual coordinates required")
    if isinstance(radius, (bool, np.bool_)) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Positive finite fixed support radius required")
    center, direction = _model(model)
    delta = points-center
    parameters = delta @ direction
    distances = np.linalg.norm(np.cross(delta, direction), axis=1)
    within = distances <= radius
    t, d = parameters[within], distances[within]
    half = np.sqrt(np.maximum((radius-d)*(radius+d), 0.))
    lower, upper = float(parameters.min()), float(parameters.max())
    intervals = np.c_[np.maximum(t-half, lower), np.minimum(t+half, upper)]
    if not np.isfinite(intervals).all():
        raise ValueError("Finite ball-axis intervals required")
    intervals = intervals[intervals[:, 1] > intervals[:, 0]]
    merged = []
    # Variable half-widths can nest: only a running right maximum is valid.
    for left, right in sorted(intervals.tolist()):
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    merged = np.asarray(merged, float).reshape(-1, 2)
    return dict(intervals=merged, original_point_count=len(points),
        point_count_within_radius=int(within.sum()), point_count_outside_radius=int((~within).sum()),
        positive_ball_intersection_count=len(intervals), support_interval_count=len(merged),
        radius_m=float(radius), original_projection_bounds_m=[lower, upper],
        perpendicular_distance_quantiles_m=np.quantile(distances, [0., .25, .5, .75, 1.]).tolist())


def clip_segments(segments, points, model, radius):
    """Intersect every original segment independently, without gap bridging."""
    parent = _segments(segments)
    if not len(parent):
        return dict(segments=parent.copy(), retained_parent_intervals=[], support=None,
            discarded_numerical_runs=0)
    center, direction = _model(model)
    tolerance = 64*np.finfo(float).eps*max(1., float(np.abs(parent).max()), float(np.abs(center).max()))
    if np.linalg.norm(np.cross(parent-center, direction), axis=2).max() > tolerance:
        raise ValueError("Parent must lie on the recorded selected actual axis")
    support = ball_axis_intervals(points, model, radius)
    output, sources, discarded = [], [], 0
    for index, segment in enumerate(parent):
        t0, t1 = (segment-center) @ direction
        lo, hi = sorted((t0, t1))
        for left, right in support["intervals"]:
            start, end = max(lo, left), min(hi, right)
            if end <= start:
                continue
            if end-start <= NUMERICAL_LENGTH_FLOOR_M:
                discarded += 1
                continue
            parameters = np.sort(np.clip((np.array([start, end])-t0)/(t1-t0), 0., 1.))
            clipped = segment[0]+parameters[:, None]*(segment[1]-segment[0])
            if parameters[0] == 0.:
                clipped[0] = segment[0]
            if parameters[1] == 1.:
                clipped[1] = segment[1]
            output.append(clipped)
            sources.append(dict(parent_segment_index=index, t=parameters.tolist()))
    return dict(segments=np.asarray(output, float).reshape(-1, 2, 3), support=support,
        retained_parent_intervals=sources, discarded_numerical_runs=discarded)


def clip_graph(graph, points):
    """Require exact historical selected points; leave the selected fit intact."""
    parent = _segments(graph["segments"])
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_segments_sha256=canonical_hash(parent),
        parent_segment_count=len(parent), parent_state=graph["state"], removed_length_m=0.,
        status="parent_unavailable" if graph["state"] != "complete" else "parent_empty")
    result["actual_support_clip"] = receipt
    if graph["state"] != "complete" or not len(parent):
        return result
    if (graph.get("axis_admission", {}).get("policy") != admission.POLICY
            or graph["axis_admission"].get("status") != "admitted"
            or graph["axis_admission"].get("accepted") is not True):
        raise ValueError("Original quantized-admitted parent required")
    selected = graph.get("selected_candidate")
    if isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer)) or selected < 0:
        raise ValueError("Original selected actual candidate required")
    readout = graph.get("selected_readout")
    if readout is None:
        readout = graph["readouts"][selected]
    points = np.asarray(points, float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all()
            or len(points) != readout["actual_point_count"]
            or canonical_hash(points) != readout["actual_points_sha256"]):
        raise ValueError("Exact original selected actual point count and SHA required")
    if not np.array_equal(points, np.unique(points, axis=0)):
        raise ValueError("Original sorted unique selected coordinates required")
    size = graph["voxel_size"]
    if isinstance(size, (bool, np.bool_)) or not np.isfinite(size) or size <= 0:
        raise ValueError("Original positive finite voxel size required")
    clipped = clip_segments(parent, points, readout["graph"]["model"], POLICY["radius_voxels"]*size)
    output = clipped.pop("segments")
    receipt.update(clipped, selected_actual_points_sha256=readout["actual_points_sha256"],
        removed_length_m=max(0., float(np.linalg.norm(parent[:, 1]-parent[:, 0], axis=1).sum()
            -np.linalg.norm(output[:, 1]-output[:, 0], axis=1).sum())),
        status="retained" if np.array_equal(parent, output) else ("clipped" if len(output) else "abstained"))
    result.update(segments=output, components=len(output), output_support_policy=POLICY["support"])
    if not len(output):
        result.update(reason="no_selected_actual_ball_support", selected_candidate=None,
            selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
    return result
