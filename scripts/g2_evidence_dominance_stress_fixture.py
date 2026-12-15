"""Pure-data analytic inputs for a frozen candidate-interface stress batch.

This module does not import or execute extraction, fitting, cylinder screening,
identity selection, readout, or scoring. Only preparation imports it. The normal
path reads the serialized payload; the separate truth return belongs to scoring.

Image candidates are deliberately supplied interface hypotheses. Their lines
and row matches need not be reachable from the original image-pool generator.
"""

from __future__ import annotations

import hashlib
import math

VERSION = "raw-evidence-interface-stress-1"
CAMERA_X_M = (-1.0, -0.3, 0.4, 1.0, 1.5)
RAW_Y = tuple(range(70, 131))
MARK_Y = (85, 90, 115)
REQUIRED_SPEC_KEYS = frozenset({"case_id", "delta_m", "width_px", "partial_views",
    "full_views", "partial_y_ranges", "truth_y_ranges"})


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _view_indices(value, name):
    if (not isinstance(value, list) or not value
            or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < 5 for i in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{name} requires unique original view indices 0..4")
    return list(value)


def _ranges(value, name, *, pixel_rows):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} requires a nonempty interval list")
    result = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{name} intervals require two endpoints")
        low, high = [_finite_number(x, name) for x in pair]
        if pixel_rows:
            if (any(isinstance(x, bool) or not isinstance(x, int) for x in pair)
                    or not 70 <= low <= high <= 130):
                raise ValueError("Partial row intervals must be closed integer intervals within 70..130")
        elif low >= high:
            raise ValueError("World-y intervals must have positive length")
        if result and (low <= result[-1][1] if pixel_rows else low < result[-1][1]):
            raise ValueError(f"{name} intervals must be sorted and nonoverlapping")
        result.append([int(low), int(high)] if pixel_rows else [low, high])
    return result


def _frame_binding(case_id, view_id):
    # This names a synthetic frame; it is explicitly not the digest of an image.
    identity = f"{VERSION}:synthetic-frame-binding:{case_id}:{view_id}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def build_case(spec):
    """Return (normal_payload, isolated_truth), both plain JSON-compatible data.

    Required spec keys: case_id, delta_m, width_px, partial_views, full_views,
    partial_y_ranges (closed original pixel rows), truth_y_ranges (world meters).
    Optional label is copied only to truth, never to the normal payload.

    Payload roots: views, observations, association, anchors, input_scope.
    Truth roots: case_id, target_segments, gap_segments, truth_length_m; optional
    label. Candidate A is index 0 and candidate B index 1 in every original view.
    Raw row index is y - 70 and the single original edge pair always has index 0.
    """
    if not isinstance(spec, dict) or not REQUIRED_SPEC_KEYS <= set(spec):
        raise ValueError("Complete frozen case specification required")
    if set(spec) - REQUIRED_SPEC_KEYS - {"label"}:
        raise ValueError("Unknown case specification fields")
    case_id = spec["case_id"]
    if not isinstance(case_id, str) or not case_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in case_id):
        raise ValueError("Opaque case_id must contain only letters, digits, underscores or hyphens")
    if "label" in spec and not isinstance(spec["label"], str):
        raise ValueError("Optional truth-side label must be a string")
    delta = _finite_number(spec["delta_m"], "delta_m")
    width = _finite_number(spec["width_px"], "width_px")
    if width <= 0:
        raise ValueError("Positive raw band width required")
    partial_views = _view_indices(spec["partial_views"], "partial_views")
    full_views = _view_indices(spec["full_views"], "full_views")
    partial_ranges = _ranges(spec["partial_y_ranges"], "partial_y_ranges", pixel_rows=True)
    world_ranges = _ranges(spec["truth_y_ranges"], "truth_y_ranges", pixel_rows=False)
    partial_rows = [ri for ri, y in enumerate(RAW_Y)
        if any(low <= y <= high for low, high in partial_ranges)]

    views, observations = [], []
    for vi, camera_x in enumerate(CAMERA_X_M):
        view_id = str(vi)
        center_x = 100.0 - 20.0 * camera_x
        candidates = []
        for ci, shift in enumerate((0.0, 20.0 * delta)):
            selected_rows = partial_rows if ci == 0 else range(len(RAW_Y))
            candidates.append(dict(
                line=[1.0, 0.0, -(center_x + shift)],
                row_matches=[[ri, 0, abs(shift)] for ri in selected_rows],
            ))
        views.append(dict(
            view_id=view_id,
            K_index=[[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]],
            world_to_camera_cv=[[1.0, 0.0, 0.0, -camera_x], [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            size_wh=[200, 200], y_range=[70.0, 130.0], candidates=candidates,
            rgb_sha256=_frame_binding(case_id, view_id),
        ))
        observations.append(dict(rows=[dict(
            y=y, guide_x=center_x, status="ambiguous",
            candidates=[dict(center_x=center_x, width=width,
                left_edge={"x": center_x - width / 2.0},
                right_edge={"x": center_x + width / 2.0})],
        ) for y in RAW_Y]))

    def declared_hypothesis(candidate_index, supporting_views):
        return dict(supporting_views=list(supporting_views),
            support_view_count=len(supporting_views),
            matches=[dict(candidate_index=candidate_index) for _ in views])

    association = dict(
        state="ambiguous", reason="two_explicit_interface_hypotheses_require_identity",
        selected=declared_hypothesis(0, partial_views),
        alternatives=[declared_hypothesis(1, full_views)], search_complete=True,
        scope="complete_declared_two_hypothesis_inventory_only_not_image_pool_search",
    )
    anchors = [dict(
        view_id=str(vi), xy=[100.0 - 20.0 * CAMERA_X_M[vi], float(y)],
        uncertainty_xy_px=[0.25, 0.25], rgb_sha256=views[vi]["rgb_sha256"],
    ) for vi in (0, 3) for y in MARK_Y]
    payload = dict(views=views, observations=observations, association=association,
        anchors=anchors, input_scope=dict(
            kind="analytic_candidate_interface_stress",
            actual_rgb_present=False,
            marks_source="analytic_generated_membership_claims_not_human_or_RGB_annotation",
            frame_hash_semantics="synthetic_frame_binding_not_an_RGB_file_hash",
            image_candidate_pool_source="explicit_injected_hypotheses_not_detector_or_RANSAC_output",
            search_completion_semantics="complete_declared_two_hypothesis_inventory_only",
        ))
    target_segments = [[[0.0, low, 5.0], [0.0, high, 5.0]] for low, high in world_ranges]
    gaps = [[[0.0, previous[1], 5.0], [0.0, following[0], 5.0]]
        for previous, following in zip(world_ranges, world_ranges[1:]) if previous[1] < following[0]]
    truth = dict(case_id=case_id, target_segments=target_segments, gap_segments=gaps,
        truth_length_m=sum(high - low for low, high in world_ranges))
    if "label" in spec:
        truth["label"] = spec["label"]
    return payload, truth
