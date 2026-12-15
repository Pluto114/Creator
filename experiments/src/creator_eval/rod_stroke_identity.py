"""Select a retained finite native explanation using every original stroke mark.

Marks are image-membership claims, never 3D correspondences. Geometry is built
by the existing finite/leave-one-out gates before this selector sees any marks.
Uniqueness is conditional on the supplied retained proposal bundle only.
"""

import copy

import numpy as np

from .rod_foreground_identity import _anchor_support, validate_anchors

VERSION = "retained-native-stroke-identity-1"
POLICY = dict(version=VERSION, minimum_marked_views=2, minimum_distinct_rows_per_view=2,
    acceptance="one_fully_supported_finite_proposal_and_no_unresolved_rival",
    scope="stored_best_and_support_competitors_only_not_all_unique_lines_or_full_image_pool",
    finite_and_leave_one_out_gates="unchanged_before_identity_selection",
    mark_support_policy="existing_finite_projection_and_selected_measured_row_membership",
    anchors_used_as_3d_correspondences=False, geometry_changed=False)


def _validated_strokes(anchors, views):
    groups = {}
    for anchor in anchors:
        if not isinstance(anchor, dict) or "view_id" not in anchor:
            raise ValueError("Original foreground mark dictionaries required")
        groups.setdefault(anchor["view_id"], []).append(anchor)
    if len(groups) < POLICY["minimum_marked_views"]:
        raise ValueError("At least two independent marked views required")
    ordered = list(groups.values())
    normalized = []
    # Each layer uses the existing per-view RGB/bounds/camera validation. Missing
    # layers reuse a validated mark only for validation, never as extra evidence.
    for layer in range(max(map(len, ordered))):
        rows, _ = validate_anchors([items[min(layer, len(items)-1)] for items in ordered], views)
        normalized.extend(row for row, items in zip(rows, ordered) if layer < len(items))
    for items in ordered:
        coordinates = [tuple(np.asarray(a["xy"], float)) for a in items]
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("Duplicate stroke marks are not independent evidence")
        if len({xy[1] for xy in coordinates}) < POLICY["minimum_distinct_rows_per_view"]:
            raise ValueError("At least two distinct marked rows per marked view required")
    return normalized, len(groups)


def select_stroke_identity(bundle, views, observations, anchors):
    """Keep unknown rivals and original finite extents; never force a winner."""
    marks, marked_views = _validated_strokes(anchors, views)
    if len(views) != len(observations):
        raise ValueError("Original observations and views must align")
    if not isinstance(bundle.get("search_complete"), bool):
        raise ValueError("Explicit retained-search completion required")
    proposals = bundle["proposals"]
    ordinals = [p["ordinal"] for p in proposals]
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in ordinals)
            or len(set(ordinals)) != len(ordinals)):
        raise ValueError("Unique nonnegative original proposal ordinals required")
    output = dict(state="unresolved", reason="no_identity_decision", selected_ordinal=None,
        segments=np.empty((0, 2, 3)), proposal_audit=[], policy=dict(POLICY),
        scope=POLICY["scope"], search_complete=bundle["search_complete"],
        mark_count=len(marks), marked_view_count=marked_views,
        geometry_changed=False, anchors_used_as_3d_correspondences=False)
    supported, possible = [], []
    for proposal in proposals:
        finite = proposal["finite"]
        if finite["state"] != "accepted":
            output["proposal_audit"].append(dict(ordinal=proposal["ordinal"], state="geometric_rejection",
                rejection_reasons=copy.deepcopy(finite.get("rejection_reasons", []))))
            continue
        segments = np.asarray(finite["segments"], float)
        if segments.size == 0:
            segments = segments.reshape(0, 2, 3)
        if segments.ndim != 3 or segments.shape[1:] != (2, 3) or not np.isfinite(segments).all():
            raise ValueError("Finite Mx2x3 candidate geometry required")
        checks = [_anchor_support(mark, proposal, views, observations) for mark in marks]
        states = [check["state"] for check in checks]
        state = ("contradicted" if "contradicted" in states else
                 "supported" if all(s == "supported" for s in states) else "unresolved")
        output["proposal_audit"].append(dict(ordinal=proposal["ordinal"], state=state, anchors=checks))
        if state != "contradicted":
            possible.append(proposal)
        if state == "supported":
            supported.append(proposal)
    output.update(supported_count=len(supported), possible_count=len(possible))
    if not bundle["search_complete"]:
        output["reason"] = "incomplete_retained_candidate_search"
    elif len(supported) == len(possible) == 1:
        output.update(state="accepted", reason="unique_retained_finite_candidate_supports_all_stroke_marks",
            selected_ordinal=supported[0]["ordinal"],
            segments=copy.deepcopy(supported[0]["finite"]["segments"]))
    elif possible:
        output["reason"] = "competing_or_partially_supported_stroke_identity"
    else:
        output.update(state="rejected", reason="no_retained_finite_candidate_supports_all_stroke_marks")
    return output
