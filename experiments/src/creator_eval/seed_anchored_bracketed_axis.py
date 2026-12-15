"""Restore the original bracketed RGB-hole policy on saved seed-only axes."""
import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import seed_anchored_axis as previous
from .bracketed_occupancy_readout import bridge_internal_holes
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "seed-anchored-bracketed-axis-1"
POLICY = dict(version=VERSION, source_version=previous.VERSION,
    rgb_hole_policy="original_bridge_internal_holes_same_occupied_component_at_most_1v",
    axis_and_occupancy="reuse_exact_frozen_seed_axis_and_actual_point_intervals",
    admission="reuse_unchanged_axis_band_audit_rebind_finite_output",
    new_fits=0, new_admission_calls=0, new_annotations=0)


def restore_graph(graph):
    parent = _segments(graph["segments"])
    seed = graph["seed_axis"]
    if seed.get("policy") != previous.POLICY:
        raise ValueError("Frozen seed-axis policy required")
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_graph_sha256=canonical_hash(graph),
        parent_segments_sha256=canonical_hash(parent), source_status=seed["status"],
        bridge_calls=0, new_axis_fits=0, new_admission_calls=0)
    result["seed_axis_bracketed"] = receipt
    if not seed["seed_axis_fit_calls"]:
        if seed["status"] not in ("full_stroke_passthrough", "parent_empty", "parent_unavailable"):
            raise ValueError("Invalid non-refit source")
        receipt["status"] = "source_passthrough"
        return result
    if seed["seed_axis_fit_calls"] != 1 or seed["status"] not in (
            "refit_admitted", "refit_abstained", "empty_refit"):
        raise ValueError("One completed original seed-axis fit required")
    result.update(axis_refitted=True, bridged_gap_count=0, bridged_length_m=0.,
        previous_rgb_clipped_components=len(parent), maximum_internal_rgb_hole_voxels=1.,
        actual_occupied_component_required=True, rgb_outer_endpoints_preserved=True,
        continuous_rgb_support_required=False,
        output_support_policy="short_rgb_holes_bracketed_within_one_actual_occupancy_component")
    if not len(parent):
        if seed["status"] == "refit_admitted":
            raise ValueError("Admitted refit must have finite output")
        receipt["status"] = "empty_refit_passthrough"
        return result
    audit = graph["axis_admission"]
    selected = graph["selected_readout"]
    if (seed["status"] != "refit_admitted" or graph["state"] != "complete"
            or audit.get("policy") != admission.POLICY or audit.get("accepted") is not True
            or audit.get("status") != "admitted"
            or audit.get("parent_segments_sha256") != canonical_hash(parent)
            or audit.get("parent_segment_count") != len(parent)
            or canonical_hash(audit["parent_selected_actual_readout"]) != canonical_hash(selected)
            or canonical_hash(seed["candidate_graph"]) != canonical_hash(selected["graph"])):
        raise ValueError("Unchanged admitted seed axis and finite output required")
    occupied = _segments(seed["candidate_graph"]["segments"])
    model = seed["candidate_graph"]["model"]
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite admitted seed axis required")
    direction = direction / np.linalg.norm(direction)
    for segments in (parent, occupied):
        tolerance = 64*np.finfo(float).eps*max(1., np.max(np.abs(segments), initial=0.), np.abs(center).max())
        if np.max(np.linalg.norm(np.cross(segments-center, direction), axis=2), initial=0.) > tolerance:
            raise ValueError("Finite output and occupancy must remain on admitted axis")
    bridged = bridge_internal_holes(parent, occupied, graph["voxel_size"])
    result.update(bridged, components=len(bridged["segments"]))
    result["axis_admission"].update(parent_segments_sha256=canonical_hash(result["segments"]),
        parent_segment_count=len(result["segments"]), cached_same_axis_admission=True)
    receipt.update(status="restored_bracketed_policy", bridge_calls=1,
        bridged_gap_count=bridged["bridged_gap_count"], bridged_length_m=bridged["bridged_length_m"],
        output_segments_sha256=canonical_hash(result["segments"]))
    return result
