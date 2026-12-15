"""Propagate original seed membership through the reader's occupied components."""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from .actual_ball_support_clip import _model
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "seeded-occupancy-components-1"
POLICY = dict(version=VERSION, eligible_source="fixed_seed_expansion",
    seed_membership="original_seed_projects_inside_original_pre_rgb_occupied_component",
    inheritance="each_final_segment_inherits_its_unique_parent_component",
    projection="original_selected_axis", tolerance_eps_factor=64)


def select_seeded_segments(segments, occupied_segments, seed_points, model):
    """Accept each original RGB child if its occupied parent contains a seed."""
    output = _segments(segments)
    occupied = _segments(occupied_segments)
    seeds = np.asarray(seed_points, float)
    if (not len(occupied) or seeds.ndim != 2 or seeds.shape[1:] != (3,)
            or not len(seeds) or not np.isfinite(seeds).all()):
        raise ValueError("Original occupied intervals and a finite nonempty seed set required")
    center, direction = _model(model)
    scale = max(1., np.abs(center).max(), np.abs(occupied).max(), np.max(np.abs(output), initial=0.))
    tolerance = POLICY["tolerance_eps_factor"] * np.finfo(float).eps * scale
    for geometry in (output, occupied):
        if np.any(np.linalg.norm(np.cross(geometry - center, direction), axis=2) > tolerance):
            raise ValueError("Geometry must lie on the recorded axis")
    bounds = np.sort((occupied - center) @ direction, axis=1)
    order = np.argsort(bounds[:, 0], kind="stable")
    left, right = bounds[order].T
    if np.any(left[1:] <= right[:-1]):
        raise ValueError("Original occupied components must be disjoint")

    def owners(low, high):
        first = np.searchsorted(right, high - tolerance, side="left")
        last = np.searchsorted(left, low + tolerance, side="right") - 1
        if np.any(first != last) or np.any(first >= len(order)) or np.any(last < 0):
            raise ValueError("Each seed or output segment requires one original occupied component")
        return order[first]

    seed_t = (seeds - center) @ direction
    counts = np.bincount(owners(seed_t, seed_t), minlength=len(occupied))
    child_low, child_high = np.sort((output - center) @ direction, axis=1).T
    child_owners = owners(child_low, child_high)
    kept = np.flatnonzero(counts[child_owners] > 0)
    children = np.bincount(child_owners, minlength=len(occupied))
    audit = [dict(component=i, axial_bounds_m=interval.tolist(), seed_count=int(counts[i]),
        child_count=int(children[i])) for i, interval in enumerate(bounds)]
    return dict(segments=output[kept].copy(), kept_indices=kept.tolist(),
        parent_component_indices=child_owners.tolist(), component_audit=audit)


def filter_graph(graph, seed_points=None):
    """The replay supplies seed coordinates verified against the historical group."""
    parent = _segments(graph["segments"])
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_segments_sha256=canonical_hash(parent),
        parent_segment_count=len(parent), removed_length_m=0., component_audit=[])
    result["seeded_occupancy"] = receipt
    if graph["state"] != "complete" or not len(parent):
        receipt["status"] = "parent_empty" if graph["state"] == "complete" else "parent_unavailable"
        receipt["kept_indices"] = []
        return result
    previous = graph["axis_admission"]
    selected = graph.get("selected_candidate")
    if (previous.get("policy") != admission.POLICY or previous.get("accepted") is not True
            or previous.get("status") != "admitted" or previous.get("parent_segments_sha256") != receipt["parent_segments_sha256"]
            or isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer))
            or selected < 0 or selected != previous.get("parent_selected_candidate")):
        raise ValueError("Original quantized-admitted parent required")
    readout = graph["selected_readout"] if "selected_readout" in graph else graph["readouts"][selected]
    if (canonical_hash(readout) != canonical_hash(previous["parent_selected_actual_readout"])
            or graph["selected_source"] != readout["source"]):
        raise ValueError("Selected source and original readout must match the admission receipt")
    if readout["source"] == "full_stroke":
        receipt.update(status="full_stroke_passthrough", kept_indices=list(range(len(parent))))
        return result
    if readout["source"] != POLICY["eligible_source"]:
        raise ValueError("Unrecognized selected readout source")
    original = readout["graph"]
    filtered = select_seeded_segments(parent, original["segments"], seed_points, original["model"])
    output = filtered.pop("segments")
    dropped = np.ones(len(parent), bool)
    dropped[filtered["kept_indices"]] = False
    receipt.update(filtered, status="retained" if len(output) == len(parent) else ("filtered" if len(output) else "abstained"),
        seed_points_sha256=canonical_hash(seed_points), support_set_sha256=readout["support_set_sha256"],
        selected_actual_points_sha256=readout["actual_points_sha256"],
        removed_length_m=float(np.linalg.norm(parent[dropped, 1] - parent[dropped, 0], axis=1).sum()))
    result.update(segments=output, components=len(output), output_support_policy=POLICY["inheritance"])
    if not len(output):
        result.update(reason="all_occupied_components_without_seed_support", selected_candidate=None,
            selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
    return result
