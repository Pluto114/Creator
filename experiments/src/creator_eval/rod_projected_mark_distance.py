"""Exact fixed-centerline/mark-box distances, without identity decisions.

Rationals treat supplied binary64 values as exact numbers. This is not a
camera-error envelope, an object-width estimate, or a physical identity proof.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations

import numpy as np

VERSION = "fixed-finite-mark-linf-distance-1"
DEPTH_GUARD = Fraction.from_float(1e-10)
POLICY = dict(version=VERSION, metric="L_infinity_pixels_not_Euclidean",
    arithmetic="exact_rationals_of_supplied_binary64_values",
    geometry="original_finite_segments_only_no_shadow_refit_or_gap_filling",
    depth="every_original_endpoint_camera_Z_strictly_above_binary64_1e-10",
    mark="closed_rectangle_containing_one_unknown_point",
    parameter="affine_between_projected_2D_endpoints_not_world_segment_parameter",
    aggregate="max_of_mark_minima_each_mark_may_touch_a_different_point",
    width_bound="unavailable_object_membership_always_unknown",
    proposal_hash_scope="entire_passed_proposal_may_be_extracted_summary_not_original_full_artifact",
    source_exclusion_allowed=False, publication_allowed=False,
    identity_decision_allowed=False, refitting_performed=False, matching_performed=False)


def _sha(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError("Unsupported bound input: " + type(item).__name__)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False, default=convert).encode("utf-8")).hexdigest()


def _fraction(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError("Finite binary64 numeric values required")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("Finite binary64 numeric values required") from error
    if not math.isfinite(number):
        raise ValueError("Finite binary64 numeric values required")
    return Fraction.from_float(number)


def _index(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(label + " must be a nonnegative integer")
    return int(value)


def _rgb(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Exact original RGB SHA256 required")
    return value


def _array(value, shape, label):
    array = np.asarray(value, dtype=object)
    if array.shape != shape:
        raise ValueError(label + " has invalid shape")
    result = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        result[index] = _fraction(array[index])
    return result


def _exact(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def _display(value):
    if value is None:
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _project_segments(segments, intrinsic, extrinsic):
    records, projected = [], []
    for si, segment in enumerate(segments):
        camera = [[sum(extrinsic[r, c] * point[c] for c in range(3)) + extrinsic[r, 3]
                   for r in range(3)] for point in segment]
        depths = [point[2] for point in camera]
        valid = all(z > DEPTH_GUARD for z in depths)
        pixels = None
        if valid:
            pixels = []
            for point in camera:
                q = [sum(intrinsic[r, c] * point[c] for c in range(3)) for r in range(3)]
                pixels.append([q[0] / q[2], q[1] / q[2]])
        records.append(dict(segment_index=si, state="projected" if valid else "unknown",
            camera_z_exact=[_exact(z) for z in depths],
            projected_endpoints_exact=None if pixels is None else [[_exact(v) for v in p] for p in pixels]))
        projected.append(pixels)
    return records, projected


def _segment_minimum(endpoints, low, high, segment_index):
    a, b = endpoints
    delta = [b[i] - a[i] for i in (0, 1)]
    affine = [(Fraction(0), Fraction(0)), (low[0] - a[0], -delta[0]),
              (a[0] - high[0], delta[0]), (low[1] - a[1], -delta[1]),
              (a[1] - high[1], delta[1])]
    candidates = {Fraction(0), Fraction(1)}
    for (c, slope), (other_c, other_slope) in combinations(affine, 2):
        if slope != other_slope:
            t = (other_c - c) / (slope - other_slope)
            if 0 <= t <= 1:
                candidates.add(t)
    radius, parameter = min((max(c + slope * t for c, slope in affine), t) for t in candidates)
    certificate = dict(segment_index=segment_index, image_parameter_exact=_exact(parameter),
        radius_exact=_exact(radius), radius_px=_display(radius),
        active_affine_indices=[i for i, (c, slope) in enumerate(affine) if c + slope * parameter == radius],
        candidate_parameter_count=len(candidates))
    return radius, certificate


def audit_projected_marks(proposal, views, marks):
    """Measure fixed curves only; every object/source/identity decision is withheld.

    Returned image parameters describe interpolation of projected endpoints,
    not world-segment parameters or correspondences between marks.
    """
    if not views or not marks:
        raise ValueError("Bound views and explicit marks required")
    ordinal = _index(proposal["ordinal"], "proposal ordinal")
    ids, cameras, sizes = {}, [], []
    for vi, view in enumerate(views):
        name = view["view_id"]
        if not isinstance(name, str) or name in ids:
            raise ValueError("Unique original view IDs required")
        ids[name] = vi
        _rgb(view["rgb_sha256"])
        if len(view["size_wh"]) != 2:
            raise ValueError("Original image width and height required")
        size = tuple(_index(v, "image size") for v in view["size_wh"])
        if min(size) <= 0:
            raise ValueError("Positive image dimensions required")
        intrinsic = _array(view["K_index"], (3, 3), "intrinsics")
        if list(intrinsic[2]) != [0, 0, 1] or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
            raise ValueError("Forward pinhole K with exact final row [0,0,1] required")
        if intrinsic[0, 0] * intrinsic[1, 1] == intrinsic[0, 1] * intrinsic[1, 0]:
            raise ValueError("Invertible pinhole intrinsics required")
        shape = np.asarray(view["world_to_camera_cv"], dtype=object).shape
        if shape not in ((3, 4), (4, 4)):
            raise ValueError("3x4 or 4x4 world-to-camera matrix required")
        extrinsic = _array(view["world_to_camera_cv"], shape, "extrinsics")
        if shape == (4, 4) and list(extrinsic[3]) != [0, 0, 0, 1]:
            raise ValueError("Exact affine homogeneous camera row required")
        rotation = np.asarray(extrinsic[:3, :3], float)
        if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
            raise ValueError("Proper orthonormal camera rotation required")
        cameras.append((intrinsic, extrinsic))
        sizes.append(size)
    hypothesis = proposal["hypothesis"]
    supporting = [_index(v, "supporting view") for v in hypothesis["supporting_views"]]
    if supporting != sorted(set(supporting)) or any(v >= len(views) for v in supporting):
        raise ValueError("Unique ordered supporting view indices required")
    if _index(hypothesis["support_view_count"], "support count") != len(supporting):
        raise ValueError("Original supporting view count mismatch")
    if len(hypothesis["matches"]) != len(views):
        raise ValueError("One original match slot per view required")
    for vi in supporting:
        ci = _index(hypothesis["matches"][vi]["candidate_index"], "selected image candidate")
        if ci >= len(views[vi]["candidates"]):
            raise ValueError("Original selected candidate is outside its view")
    finite = proposal["finite"]
    if not isinstance(finite["state"], str):
        raise ValueError("Explicit original finite state required")
    raw_segments = np.asarray(finite["segments"], dtype=object)
    if raw_segments.shape == (0,):
        raw_segments = raw_segments.reshape(0, 2, 3)
    if raw_segments.ndim != 3 or raw_segments.shape[1:] != (2, 3):
        raise ValueError("Original finite segments must have shape Mx2x3")
    segments = _array(raw_segments, raw_segments.shape, "segments")
    if any(all(segment[0, i] == segment[1, i] for i in range(3)) for segment in segments):
        raise ValueError("Nonzero original 3D segment length required")
    validated_marks = []
    for mark in marks:
        if set(mark) != {"view_id", "xy", "uncertainty_xy_px", "rgb_sha256"} or mark["view_id"] not in ids:
            raise ValueError("Original mark fields and known view required")
        vi = ids[mark["view_id"]]
        if _rgb(mark["rgb_sha256"]) != views[vi]["rgb_sha256"]:
            raise ValueError("Mark detached from exact original RGB")
        xy = _array(mark["xy"], (2,), "mark xy")
        uncertainty = _array(mark["uncertainty_xy_px"], (2,), "mark uncertainty")
        if any(v < 0 for v in uncertainty):
            raise ValueError("Nonnegative mark uncertainty required")
        low, high = xy - uncertainty, xy + uncertainty
        if any(low[i] < Fraction(-1, 2) or high[i] > sizes[vi][i] - Fraction(1, 2) for i in (0, 1)):
            raise ValueError("Closed mark box leaves original image")
        validated_marks.append((vi, low, high))
    components = dict(proposal_summary_sha256=_sha(proposal), views_sha256=_sha(views),
                      marks_sha256=_sha(marks), policy_sha256=_sha(POLICY))
    binding = dict(**components, input_sha256=_sha(components), proposal_hash_scope=POLICY["proposal_hash_scope"])
    projection_views, projection_cache = [], {}
    for vi in sorted({vi for vi, _, _ in validated_marks}):
        records, projected = [], []
        reason = ("original_finite_not_accepted" if finite["state"] != "accepted" else
                  "no_original_finite_segments" if not len(segments) else None)
        if reason is None:
            records, projected = _project_segments(segments, *cameras[vi])
            if any(value is None for value in projected):
                reason = "one_or_more_original_segments_not_strictly_in_front"
        projection_views.append(dict(view_index=vi, view_id=views[vi]["view_id"],
            state="computed" if reason is None else "unknown", reason=reason, segments=records))
        projection_cache[vi] = (reason, projected)
    checks, known = [], []
    for mi, (vi, low, high) in enumerate(validated_marks):
        reason, projected = projection_cache[vi]
        row = dict(mark_index=mi, view_id=views[vi]["view_id"], original_supporting_view=vi in supporting,
            state="computed" if reason is None else "unknown", reason=reason,
            box_exact=dict(low=[_exact(v) for v in low], high=[_exact(v) for v in high]),
            critical_radius_exact=None, critical_radius_px=None, segment_certificates=[],
            minimizing_segment_indices=[], object_membership_state="unknown")
        if reason is None:
            evaluated = [_segment_minimum(segment, low, high, si) for si, segment in enumerate(projected)]
            radius = min(value for value, _ in evaluated)
            row.update(critical_radius_exact=_exact(radius), critical_radius_px=_display(radius),
                segment_certificates=[certificate for _, certificate in evaluated],
                minimizing_segment_indices=[si for si, (value, _) in enumerate(evaluated) if value == radius])
            known.append(radius)
        checks.append(row)
    unknown = [row["mark_index"] for row in checks if row["state"] == "unknown"]
    partial = max(known) if known else None
    full = None if unknown else partial
    aggregate = dict(state="complete" if not unknown else "unknown", mark_count=len(checks),
        computed_mark_count=len(known), unknown_mark_indices=unknown,
        critical_radius_exact=None if full is None else _exact(full), critical_radius_px=_display(full),
        known_mark_max_exact=None if partial is None else _exact(partial), known_mark_max_px=_display(partial),
        known_mark_max_scope="partial_known_marks_only" if unknown else "all_marks")
    return dict(version=VERSION, policy=dict(POLICY), input_binding=binding, proposal_ordinal=ordinal,
        original_finite_state=finite["state"], original_supporting_views=supporting,
        projection_views=projection_views, marks=checks, aggregate=aggregate,
        object_membership_state="unknown", source_exclusion_allowed=False,
        publication_allowed=False, identity_decision_allowed=False)
