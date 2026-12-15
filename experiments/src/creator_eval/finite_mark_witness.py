"""Retain complete parent segments witnessed by annotations in each marked view."""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from .rod_fixture_finite import canonical_hash

VERSION = "finite-mark-witness-1"
POLICY = dict(version=VERSION, unit="one_original_parent_segment",
    witness="unique_positive_depth_crossing_of_an_original_mark_row_within_its_quantized_band",
    required_views="each_distinct_marked_view", minimum_views=2,
    minimum_depth=1e-10, scope="finite_mark_coverage_on_previously_selected_geometry")
_ROUND = 64 * np.finfo(float).eps


def _segments(values):
    segments = np.asarray(values, dtype=float)
    if segments.shape == (0,):
        segments = segments.reshape(0, 2, 3)
    if segments.ndim != 3 or segments.shape[1:] != (2, 3) or not np.isfinite(segments).all():
        raise ValueError("Finite Mx2x3 parent segments required")
    if np.any(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) <= 1e-12):
        raise ValueError("Nondegenerate finite segments required")
    return segments


def _crossing(segment, projection, row, left, right):
    # Homogeneous y - row*z is affine in the original segment parameter.
    endpoints = segment @ projection[:, :3].T + projection[:, 3]
    if not np.isfinite(endpoints).all():
        raise ValueError("Nonfinite camera coordinates")
    row_depth = row * endpoints[:, 2]
    offset = endpoints[:, 1] - row_depth
    scale = np.maximum(np.abs(endpoints[:, 1]), np.abs(row_depth))
    offset[np.abs(offset) <= _ROUND * scale] = 0.
    if (offset[0] == offset[1] or np.min(offset) > 0 or np.max(offset) < 0):
        return None
    t = float(offset[0] / (offset[0] - offset[1]))
    point = (1. - t) * endpoints[0] + t * endpoints[1]
    if point[2] <= POLICY["minimum_depth"]:
        return None
    x = float(point[0] / point[2])
    tolerance = _ROUND * max(1., abs(x), abs(left), abs(right))
    if not left - tolerance <= x <= right + tolerance:
        return None
    return dict(t=t, projected_x=x, depth=float(point[2]))


def witnessed_segments(segments, bands):
    """Find per-segment witnesses. Marks in different views need no correspondence."""
    segments = _segments(segments)
    required_views = sorted({band["view_id"] for band in bands})
    if len(required_views) < POLICY["minimum_views"]:
        raise ValueError("At least two distinct original marked views required")
    measured = []
    for band in bands:
        projection = np.asarray(band["projection"], float)
        row, left, right = band["row"], band["left"], band["right"]
        q = admission._quantization(band["quantization_half_width_px"])
        if (projection.shape != (3, 4) or not np.isfinite(projection).all()
                or not np.isfinite([row, left, right]).all() or left >= right):
            raise ValueError("Original pinhole projection and measured mark band required")
        measured.append((band["view_id"], projection, row, left - q, right + q))
    audit, kept = [], []
    for index, segment in enumerate(segments):
        hits = []
        for band_index, (view_id, projection, row, left, right) in enumerate(measured):
            hit = _crossing(segment, projection, row, left, right)
            if hit is not None:
                hits.append(dict(view_id=view_id, row=row, band_index=band_index, **hit))
        missing = sorted(set(required_views) - {hit["view_id"] for hit in hits})
        if not missing:
            kept.append(index)
        audit.append(dict(parent_segment_index=index, witnesses=hits, missing_views=missing))
    return dict(segments=segments[kept].copy(), kept_indices=kept, segment_audit=audit,
        required_view_ids=required_views)


def filter_graph(graph, context):
    parent = _segments(graph["segments"])
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_segments_sha256=canonical_hash(parent),
        parent_segment_count=len(parent), kept_indices=[], segment_audit=[], removed_length_m=0.)
    result["finite_mark_witness"] = receipt
    if graph["state"] != "complete" or not len(parent):
        receipt["status"] = "parent_empty" if graph["state"] == "complete" else "parent_unavailable"
        return result
    previous = graph["axis_admission"]
    selected = graph.get("selected_candidate")
    if (previous.get("policy") != admission.POLICY or previous.get("accepted") is not True
            or previous.get("status") != "admitted" or previous.get("parent_segments_sha256") != receipt["parent_segments_sha256"]
            or isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer))
            or selected < 0 or selected != previous.get("parent_selected_candidate")):
        raise ValueError("Matched quantized-admitted parent geometry required")
    readout = graph["selected_readout"] if "selected_readout" in graph else graph["readouts"][selected]
    if canonical_hash(readout) != canonical_hash(previous["parent_selected_actual_readout"]):
        raise ValueError("Original selected axis and support record required")
    bands = admission.quantized_foreground_bands(context)
    audit = admission.axis_band_audit(readout["graph"]["model"], bands)
    if canonical_hash(audit) != canonical_hash(previous["band_audit"]):
        raise ValueError("Original admitted mark bands and projections required")
    filtered = witnessed_segments(parent, bands)
    output = filtered.pop("segments")
    discarded = np.ones(len(parent), bool)
    discarded[filtered["kept_indices"]] = False
    removed = parent[discarded]
    receipt.update(filtered, status="retained" if len(parent) == len(output) else ("filtered" if len(output) else "abstained"),
        removed_length_m=float(np.linalg.norm(removed[:, 1] - removed[:, 0], axis=1).sum()))
    result.update(segments=output, components=len(output), output_support_policy=POLICY["witness"])
    if not len(output):
        result.update(reason="no_segment_witnessed_in_each_marked_view", selected_candidate=None,
            selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
    return result
