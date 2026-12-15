"""Fit the original foreground seed axis before reading expanded occupancy.

Expanded points supply finite occupancy, but cannot rotate or translate the
axis. This does not establish physical identity of seeds or expansion points.
"""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import rgb_segment_cells as cells
from . import single_axis_readout as axis
from .finite_mark_witness import _segments
from .foreground_support import _points
from .line_controls import LineFitDegenerate, fit_line_tls
from .occupied_axis_readout import NUMERICAL_LENGTH_FLOOR_M, occupied_intervals
from .rod_fixture_finite import canonical_hash

VERSION = "seed-anchored-axis-1"
POLICY = dict(version=VERSION, eligible_source="fixed_seed_expansion",
    axis_fit="voxel_balanced_original_seed_points_only",
    occupancy="original_actual_points_on_seed_axis_with_unchanged_1v_radius",
    finite_support="original_positive_projection_union_without_gap_bridging",
    rgb_support="original_selected_assignment_projective_cells",
    admission="original_quantized_mark_bands", seed_identity_is_physical_proof=False,
    expanded_points_in_axis_fit=False, new_candidate_selection=False)


def anchored_axis(seed_points, actual_points, voxel_size, origin):
    """Change only fit support, retaining the original occupancy construction."""
    seeds, actual = _points(seed_points), _points(actual_points)
    origin = np.asarray(origin, float)
    if (origin.shape != (3,) or not np.isfinite(origin).all()
            or isinstance(voxel_size, (bool, np.bool_))
            or not np.isfinite(voxel_size) or voxel_size <= 0):
        raise ValueError("Original finite origin and positive voxel size required")
    if not len(seeds) or not len(actual):
        raise ValueError("Nonempty original seeds and actual points required")
    if not set(map(tuple, seeds)) <= set(map(tuple, actual)):
        raise ValueError("Original seeds must be contained in actual selected points")
    if len(actual) > axis.DEFAULTS["maximum_axis_samples"]:
        raise OverflowError("point_budget_exceeded")
    unique, representatives = axis.voxel_representatives(seeds, voxel_size, origin)
    graph = dict(state="complete", reason=None, model=None, segments=np.empty((0, 2, 3)),
        components=0, seed_count=len(unique), occupied_seed_voxels=len(representatives),
        actual_point_count=len(actual), axis_fit_policy=POLICY["axis_fit"],
        projection_support_radius_voxels=axis.DEFAULTS["projection_support_radius_voxels"])
    try:
        model = fit_line_tls(representatives, min_points=axis.DEFAULTS["minimum_voxels"])
    except LineFitDegenerate as exc:
        return dict(graph, reason=str(exc))
    graph["model"] = model
    if 1 - model["eigen_gap_ratio"] > axis.DEFAULTS["maximum_second_eigen_ratio"]:
        return dict(graph, reason="not_a_unique_dominant_seed_axis")
    observed = (actual - model["centroid"]) @ model["direction"]
    extent = float(np.ptp(observed))
    graph["observed_projection_extent_m"] = extent
    if extent < axis.DEFAULTS["minimum_length_voxels"] * voxel_size:
        return dict(graph, reason="below_minimum_axis_length")
    intervals = occupied_intervals(observed, axis.DEFAULTS["projection_support_radius_voxels"] * voxel_size)
    intervals = intervals[np.diff(intervals, axis=1).ravel() > NUMERICAL_LENGTH_FLOOR_M]
    segments = model["centroid"] + intervals[:, :, None] * model["direction"]
    graph.update(segments=segments, components=len(segments),
        reason=None if len(segments) else "no_finite_actual_support_run")
    return graph


def rebuild_graph(graph, seed_points=None, actual_points=None, local_context=None):
    """Caller binds original seed identity and local assignments to saved receipts."""
    parent = _segments(graph["segments"])
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_graph_sha256=canonical_hash(graph),
        parent_segment_count=len(parent), seed_axis_fit_calls=0, rgb_clip_calls=0,
        admission_calls=0)
    result["seed_axis"] = receipt
    if graph["state"] != "complete" or not len(parent):
        receipt["status"] = "parent_empty" if graph["state"] == "complete" else "parent_unavailable"
        return result
    previous = graph["axis_admission"]
    selected = graph.get("selected_candidate")
    if (previous.get("policy") != admission.POLICY or previous.get("accepted") is not True
            or previous.get("status") != "admitted"
            or previous.get("parent_segments_sha256") != canonical_hash(parent)
            or isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer))
            or selected < 0 or selected != previous.get("parent_selected_candidate")):
        raise ValueError("Original quantized-admitted parent required")
    old = graph["selected_readout"] if "selected_readout" in graph else graph["readouts"][selected]
    if (canonical_hash(old) != canonical_hash(previous["parent_selected_actual_readout"])
            or graph["selected_source"] != old["source"]):
        raise ValueError("Original selected readout binding differs")
    if old["source"] == "full_stroke":
        receipt["status"] = "full_stroke_passthrough"
        return result
    if old["source"] != POLICY["eligible_source"]:
        raise ValueError("Unrecognized selected readout source")
    actual = _points(actual_points)
    if len(actual) != old["actual_point_count"] or canonical_hash(actual) != old["actual_points_sha256"]:
        raise ValueError("Original selected actual point identity differs")
    if (local_context is None or local_context["sha256"] != graph["chain_context_sha256"]
            or local_context["association"]["fallback_to_raw_union"]):
        raise ValueError("Original complete local context required")
    candidate = anchored_axis(seed_points, actual, graph["voxel_size"], graph.get("origin", [0., 0., 0.]))
    receipt.update(seed_axis_fit_calls=1, seed_points_sha256=canonical_hash(seed_points),
        actual_points_sha256=canonical_hash(actual), support_set_sha256=old["support_set_sha256"],
        local_assignments_sha256=canonical_hash(local_context["association"]["assignments"]),
        parent_axis_admission=copy.deepcopy(previous), candidate_graph=copy.deepcopy(candidate))
    readout = copy.deepcopy(old)
    readout["graph"] = candidate
    readout["axis_fit_policy"] = POLICY["axis_fit"]
    readout["band_score"] = None
    readout.pop("rgb_cell_clip", None)
    output = candidate["segments"]
    if len(output):
        clipped = cells.clip_segments(output, local_context, NUMERICAL_LENGTH_FLOOR_M)
        output = clipped["segments"]
        readout["rgb_cell_clip"] = clipped
        receipt["rgb_clip_calls"] = 1
    result.update(segments=output, components=len(output), reason=candidate["reason"],
        selected_band_score=None, selected_readout=readout,
        output_support_policy=POLICY["finite_support"])
    if "readouts" in result:
        result["readouts"][selected] = copy.deepcopy(readout)
    receipt["pre_admission_segments_sha256"] = canonical_hash(output)
    if len(output):
        result = admission.admit_graph(result, local_context)
        receipt = result["seed_axis"]
        receipt.update(admission_calls=1,
            status="refit_admitted" if result["axis_admission"]["accepted"] else "refit_abstained")
    else:
        result = admission.admit_graph(result, local_context)
        result.update(selected_candidate=None, selected_source=None, selected_readout=None,
            reason=candidate["reason"] or "no_rgb_supported_seed_axis_segment")
        result["seed_axis"].update(status="empty_refit", admission_calls=1)
    return result
