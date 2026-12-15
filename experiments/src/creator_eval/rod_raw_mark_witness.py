"""Nonpublishing witnesses against explicit, selected raw image-band claims.

No finite geometry, projection, matching, refitting or shadow segments are used.
A mark can denote one point anywhere in its uncertainty box. Contradiction thus
requires every possible pixel row to have a selected band, all strictly disjoint
from the horizontal box. Missing or partial evidence stays unknown.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

VERSION = "selected-raw-mark-witness-1"
EPSILON = 1e-9
POLICY = dict(version=VERSION, pixel_cell_epsilon=EPSILON,
    scope="hypothesis_incompatible_with_explicit_selected_band_claim_only",
    witness="all_possible_mark_rows_selected_and_each_band_strictly_disjoint",
    possible_rows="all_closed_intersecting_pixel_cells_in_image_including_boundary_touch_eps_expands",
    unknown="unsupported_view_missing_selected_row_or_partial_horizontal_uncertainty",
    finite_geometry_used=False, matching_performed=False, refitting_performed=False,
    source_exclusion_allowed=False, publication_allowed=False,
    future_normalized_hypothesis_exclusion_claimed=False, physical_identity_claimed=False,
    frame_hash_scope="ordered_view_id_rgb_sha256_observations_fields_only")


def _sha(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError("Unsupported bound input type: " + type(item).__name__)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False, default=convert).encode("utf-8")).hexdigest()


def _integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(label + " must be a nonnegative integer")
    return int(value)


def _number(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
        raise ValueError(label + " must be finite numeric data")
    return float(value)


def _rgb(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Original lowercase RGB SHA256 required")
    return value


def audit_raw_marks(hypothesis, views, observation_frames, marks):
    """Check original selected bands; retain original mark order and source.

    Input hashes bind the entire hypothesis/views/marks and the explicitly
    allowed original-frame projection (view_id, rgb_sha256, observations).
    A caller must retain this input binding with its normal artifact inventory.
    """
    if len(views) != len(observation_frames) or not views:
        raise ValueError("Original views and measurement frames must align")
    if not isinstance(marks, (list, tuple)) or not marks:
        raise ValueError("At least one explicit foreground mark required")
    ids, frames, sizes, rows_by_view = {}, [], [], []
    for vi, (view, frame) in enumerate(zip(views, observation_frames)):
        name = view["view_id"]
        if not isinstance(name, str) or name in ids or name != frame["view_id"]:
            raise ValueError("Unique original view identities and ordered frames required")
        ids[name] = vi
        if _rgb(view["rgb_sha256"]) != _rgb(frame["rgb_sha256"]):
            raise ValueError("Measurement frame is detached from original RGB")
        size = view["size_wh"]
        if len(size) != 2:
            raise ValueError("Original image width and height required")
        width, height = (_integer(v, "image size") for v in size)
        if min(width, height) <= 0:
            raise ValueError("Positive image dimensions required")
        sizes.append((width, height))
        rows = frame["observations"]["rows"]
        previous = -1
        for row in rows:
            y = _number(row["y"], "pixel row")
            if y != math.floor(y) or not previous < y < height:
                raise ValueError("Original pixel rows must be integer, unique and increasing")
            previous = y
            for pair in row["candidates"]:
                left = _number(pair["left_edge"]["x"], "band left")
                right = _number(pair["right_edge"]["x"], "band right")
                if left >= right:
                    raise ValueError("Ordered positive measured band required")
        rows_by_view.append(rows)
        frames.append({k: frame[k] for k in ("view_id", "rgb_sha256", "observations")})
    supporting = [_integer(v, "supporting view") for v in hypothesis["supporting_views"]]
    if supporting != sorted(set(supporting)) or any(v >= len(views) for v in supporting):
        raise ValueError("Unique ordered supporting views required")
    if _integer(hypothesis["support_view_count"], "support view count") != len(supporting):
        raise ValueError("Supporting view inventory mismatch")
    if len(hypothesis["matches"]) != len(views):
        raise ValueError("One original match per bound view required")
    selected, assignment = {}, []
    for vi in supporting:
        ci = _integer(hypothesis["matches"][vi]["candidate_index"], "image candidate index")
        if ci >= len(views[vi]["candidates"]):
            raise ValueError("Image candidate index outside original view")
        rows, matched, pairs = rows_by_view[vi], {}, []
        for match in views[vi]["candidates"][ci]["row_matches"]:
            if len(match) != 3:
                raise ValueError("Original row/pair/residual triple required")
            ri, pi = (_integer(match[i], "raw row/pair index") for i in (0, 1))
            if ri >= len(rows) or pi >= len(rows[ri]["candidates"]):
                raise ValueError("Original selected raw index outside observations")
            if _number(match[2], "stored row residual") < 0:
                raise ValueError("Nonnegative stored residual required")
            y = int(rows[ri]["y"])
            if y in matched:
                raise ValueError("One selected pair per original pixel row required")
            pair = rows[ri]["candidates"][pi]
            matched[y] = dict(row_index=ri, pair_index=pi,
                band=[float(pair["left_edge"]["x"]), float(pair["right_edge"]["x"])])
            pairs.append((ri, pi))
        if pairs != sorted(pairs):
            raise ValueError("Selected raw rows must retain original index order")
        selected[vi] = matched
        assignment.append((vi, tuple(pairs)))
    checks = []
    for index, mark in enumerate(marks):
        if set(mark) != {"view_id", "xy", "uncertainty_xy_px", "rgb_sha256"}:
            raise ValueError("Unexpected mark fields")
        if mark["view_id"] not in ids:
            raise ValueError("Mark view is not an original bound view")
        vi = ids[mark["view_id"]]
        if _rgb(mark["rgb_sha256"]) != views[vi]["rgb_sha256"]:
            raise ValueError("Mark is detached from original RGB")
        if len(mark["xy"]) != 2 or len(mark["uncertainty_xy_px"]) != 2:
            raise ValueError("Two-dimensional mark and uncertainty required")
        xy = [_number(v, "mark pixel") for v in mark["xy"]]
        uncertainty = [_number(v, "mark uncertainty") for v in mark["uncertainty_xy_px"]]
        if min(uncertainty) < 0:
            raise ValueError("Nonnegative mark uncertainty required")
        low, high = [xy[i] - uncertainty[i] for i in (0, 1)], [xy[i] + uncertainty[i] for i in (0, 1)]
        if any(low[i] < -.5 or high[i] > sizes[vi][i] - .5 for i in (0, 1)):
            raise ValueError("Mark uncertainty outside original RGB")
        # The mark can be a single point on a shared cell boundary. Include
        # both touching cells; epsilon only enlarges the required evidence set.
        lower = max(0, math.ceil(low[1] - .5 - EPSILON))
        upper = min(sizes[vi][1] - 1, math.floor(high[1] + .5 + EPSILON))
        possible = list(range(lower, upper + 1))
        details = []
        for y in possible:
            band = selected.get(vi, {}).get(y)
            if vi not in selected:
                details.append(dict(y=y, state="unknown", reason="view_not_in_original_support"))
            elif band is None:
                details.append(dict(y=y, state="unknown", reason="no_selected_measured_row"))
            else:
                left, right = band["band"]
                state = ("strictly_disjoint" if high[0] < left - EPSILON or low[0] > right + EPSILON else
                         "contains_horizontal_uncertainty" if low[0] >= left - EPSILON and high[0] <= right + EPSILON
                         else "unknown")
                details.append(dict(y=y, **band, state=state,
                    reason="uncertainty_crosses_band_boundary" if state == "unknown" else state))
        states = [d["state"] for d in details]
        state = ("fully_witnessed_disjoint" if all(s == "strictly_disjoint" for s in states) else
                 "consistent_with_selected_bands" if all(s == "contains_horizontal_uncertainty" for s in states)
                 else "unknown")
        checks.append(dict(mark_index=index, view_id=mark["view_id"], xy=xy,
            uncertainty_xy_px=uncertainty, possible_rows=possible, rows=details, state=state))
    witnesses = [c["mark_index"] for c in checks if c["state"] == "fully_witnessed_disjoint"]
    binding = dict(hypothesis_sha256=_sha(hypothesis), views_sha256=_sha(views),
        observation_frames_sha256=_sha(frames), marks_sha256=_sha(marks),
        raw_assignment_sha256=_sha(assignment), policy_sha256=_sha(POLICY))
    binding["input_sha256"] = _sha(binding)
    return dict(version=VERSION, policy=dict(POLICY), input_binding=binding, raw_assignment=assignment,
        marks=checks, witness_mark_indices=witnesses,
        state="incompatible_with_selected_band_claim" if witnesses else "no_complete_disjoint_witness",
        source_exclusion_allowed=False, publication_allowed=False, gt_read=False,
        finite_geometry_used=False, matching_performed=False, refitting_performed=False)
