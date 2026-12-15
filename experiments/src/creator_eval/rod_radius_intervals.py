"""Necessary outer radius-squared bounds under an explicit tangent model.

No silhouette certification, fitting, matching, identity decision or publication
is performed. Nonempty outer bounds do not prove a common cylinder exists.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from .rod_projected_mark_distance import _array, _fraction, _index, _rgb, _sha

VERSION = "fixed-axis-tangent-radius-outer-interval-1"
SCALE_BITS = 96
SCALE = 1 << SCALE_BITS
POLICY = dict(version=VERSION, scale_bits=SCALE_BITS, units="input_world_units_squared",
    axis_source="original_accepted_finite_line",
    model="all_original_selected_edges_are_forward_tangents_of_one_fixed_axis_infinite_cylinder",
    x_uncertainty="original_pair_quantization_half_width_px",
    y_uncertainty="closed_plus_minus_half_pixel_additional_experimental_assumption",
    arithmetic="exact_rationals_of_binary64_inputs_with_exact_R_and_K_inverse",
    bound="affine_corner_ranges_then_interval_squares_and_positive_denominator_division",
    eligibility="D_lower_strictly_positive_and_T_lower_strictly_positive",
    rounding="floor_lower_and_ceil_upper_on_shared_dyadic_grid",
    unknown="any_required_unknown_edge_makes_full_intersection_unknown",
    radius_zero="included_as_necessary_condition_relaxation",
    nonempty="not_excluded_by_outer_bounds_never_feasibility_proof",
    frame_hash_scope="ordered_view_id_rgb_sha256_observations_fields_only",
    proposal_hash_scope="entire_passed_proposal_summary_not_original_full_native",
    silhouette_certified=False, physical_width_certified=False,
    source_exclusion_allowed=False, publication_allowed=False, identity_decision_allowed=False)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _inverse(matrix):
    cofactors = []
    for i in range(3):
        row = []
        for j in range(3):
            minor = [[matrix[r][c] for c in range(3) if c != j] for r in range(3) if r != i]
            row.append((-1) ** (i + j) * (minor[0][0] * minor[1][1] - minor[0][1] * minor[1][0]))
        cofactors.append(row)
    determinant = _dot(matrix[0], cofactors[0])
    if determinant == 0:
        raise ValueError("Exact invertible camera matrices required")
    return [[cofactors[j][i] / determinant for j in range(3)] for i in range(3)]


def _camera(view):
    intrinsic = _array(view["K_index"], (3, 3), "intrinsics").tolist()
    if intrinsic[2] != [0, 0, 1] or min(intrinsic[0][0], intrinsic[1][1]) <= 0:
        raise ValueError("Forward pinhole K with exact final row [0,0,1] required")
    shape = np.asarray(view["world_to_camera_cv"], dtype=object).shape
    if shape not in ((3, 4), (4, 4)):
        raise ValueError("Original 3x4 or 4x4 camera required")
    extrinsic = _array(view["world_to_camera_cv"], shape, "extrinsics").tolist()
    if shape == (4, 4) and extrinsic[3] != [0, 0, 0, 1]:
        raise ValueError("Exact homogeneous affine camera row required")
    rotation = [row[:3] for row in extrinsic[:3]]
    numeric = np.asarray(rotation, float)
    if (not np.allclose(numeric @ numeric.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(numeric), 1, atol=1e-5)):
        raise ValueError("Proper orthonormal camera rotation required")
    inverse_r, inverse_k = _inverse(rotation), _inverse(intrinsic)
    origin = [-_dot(row, [extrinsic[i][3] for i in range(3)]) for row in inverse_r]
    ray_map = [[_dot(row, [inverse_k[k][j] for k in range(3)]) for j in range(3)] for row in inverse_r]
    return origin, ray_map


def _affines(anchor, direction, camera):
    origin, ray_map = camera
    displacement = [a - o for a, o in zip(anchor, origin)]
    columns = [[ray_map[i][j] for i in range(3)] for j in range(3)]
    cross_columns = [_cross(direction, column) for column in columns]
    cross_components = [[cross_columns[j][i] for j in range(3)] for i in range(3)]
    numerator = [_dot(displacement, column) for column in cross_columns]
    u_squared, along = _dot(direction, direction), _dot(displacement, direction)
    forward = [u_squared * _dot(displacement, column) - along * _dot(direction, column) for column in columns]
    return numerator, cross_components, forward


def _affine_range(coefficients, low, high):
    values = [coefficients[0] * x + coefficients[1] * y + coefficients[2]
              for x in (low[0], high[0]) for y in (low[1], high[1])]
    return min(values), max(values)


def _square(interval):
    low, high = interval
    return (Fraction(0) if low <= 0 <= high else min(low * low, high * high),
            max(low * low, high * high))


def _rounded_bounds(coefficients, low, high):
    numerator, cross_components, forward = coefficients
    cross_squared = [_square(_affine_range(component, low, high)) for component in cross_components]
    d_low, d_high = (sum(interval[i] for interval in cross_squared) for i in (0, 1))
    t_low, _ = _affine_range(forward, low, high)
    if d_low <= 0:
        return None, "denominator_not_strictly_positive_over_box"
    if t_low <= 0:
        return None, "forward_parameter_not_strictly_positive_over_box"
    n_low, n_high = _square(_affine_range(numerator, low, high))
    lower, upper = (n_low / d_high) * SCALE, (n_high / d_low) * SCALE
    # Integer floor/ceil are exact, including a zero lower endpoint.
    return (lower.numerator // lower.denominator, -(-upper.numerator // upper.denominator)), None


def _intersection(edges):
    bounded = [edge for edge in edges if edge["state"] == "bounded"]
    if not bounded:
        return None
    low_source = max(bounded, key=lambda edge: (int(edge["lower_scaled"]), -edge["edge_index"]))
    high_source = min(bounded, key=lambda edge: (int(edge["upper_scaled"]), edge["edge_index"]))
    lower, upper = int(low_source["lower_scaled"]), int(high_source["upper_scaled"])
    return dict(lower_scaled=str(lower), upper_scaled=str(upper), empty=lower > upper,
                max_lower_edge_index=low_source["edge_index"], min_upper_edge_index=high_source["edge_index"])


def audit_radius_intervals(proposal, views, observation_frames):
    """Audit all original selected edges; keep unknowns and never force a radius."""
    if not views or len(views) != len(observation_frames):
        raise ValueError("Ordered original views and frames required")
    ordinal = _index(proposal["ordinal"], "proposal ordinal")
    finite = proposal["finite"]
    if not isinstance(finite["state"], str):
        raise ValueError("Explicit original finite state required")
    ids, cameras, sizes, frame_projection = set(), [], [], []
    for view, frame in zip(views, observation_frames):
        name = view["view_id"]
        if not isinstance(name, str) or name in ids or name != frame["view_id"]:
            raise ValueError("Unique original ordered view/frame IDs required")
        ids.add(name)
        if _rgb(view["rgb_sha256"]) != _rgb(frame["rgb_sha256"]):
            raise ValueError("Observation frame detached from original RGB")
        if len(view["size_wh"]) != 2:
            raise ValueError("Two original image dimensions required")
        size = tuple(_index(value, "image size") for value in view["size_wh"])
        if min(size) <= 0:
            raise ValueError("Positive original image dimensions required")
        sizes.append(size)
        cameras.append(_camera(view))
        previous = -1
        for row in frame["observations"]["rows"]:
            y = _fraction(row["y"])
            if y.denominator != 1 or not previous < y < size[1]:
                raise ValueError("Original integer rows must be unique, ordered and in image")
            previous = y
        frame_projection.append({key: frame[key] for key in ("view_id", "rgb_sha256", "observations")})
    hypothesis = proposal["hypothesis"]
    axis = None
    axis_binding = dict(axis_source=None, axis_sha256=None,
        hypothesis_model_equals_finite_line=None, hypothesis_axis_equals_finite_axis=None)
    if finite["state"] == "accepted":
        axis = {key: finite["line"][key] for key in ("anchor", "direction")}
        hypothesis_axis = {key: hypothesis["model"][key] for key in ("anchor", "direction")}
        axis_binding.update(axis_source=POLICY["axis_source"], axis_sha256=_sha(axis),
            hypothesis_model_equals_finite_line=_sha(hypothesis["model"]) == _sha(finite["line"]),
            hypothesis_axis_equals_finite_axis=_sha(hypothesis_axis) == _sha(axis))
    components = dict(proposal_summary_sha256=_sha(proposal), views_sha256=_sha(views),
                      frames_sha256=_sha(frame_projection), policy_sha256=_sha(POLICY))
    binding = dict(**components, input_sha256=_sha(components),
                   proposal_hash_scope=POLICY["proposal_hash_scope"], frame_hash_scope=POLICY["frame_hash_scope"],
                   **axis_binding)
    counts = dict(supporting_view_count=0, selected_pair_count=0, selected_edge_count=0,
                  bounded_edge_count=0, unknown_edge_count=0, edge_interval_evaluations=0)
    output = dict(version=VERSION, policy=dict(POLICY), input_binding=binding, proposal_ordinal=ordinal,
        original_finite_state=finite["state"], state="unknown", reason="original_finite_not_accepted",
        edges=[], aggregate=dict(state="unknown", edge_count=0, bounded_count=0, unknown_count=0,
            outer_intersection=None, known_outer_intersection=None, known_intersection_scope="no_computed_edges"),
        counts=counts, silhouette_certified=False, physical_width_certified=False,
        source_exclusion_allowed=False, publication_allowed=False, identity_decision_allowed=False)
    if finite["state"] != "accepted":
        return output
    anchor = _array(axis["anchor"], (3,), "axis anchor").tolist()
    direction = _array(axis["direction"], (3,), "axis direction").tolist()
    if not any(direction):
        raise ValueError("Nonzero original axis direction required")
    supporting = [_index(value, "supporting view") for value in hypothesis["supporting_views"]]
    if (supporting != sorted(set(supporting)) or any(vi >= len(views) for vi in supporting)
            or _index(hypothesis["support_view_count"], "support count") != len(supporting)
            or len(hypothesis["matches"]) != len(views)):
        raise ValueError("Original supporting view inventory mismatch")
    counts["supporting_view_count"] = len(supporting)
    edges = output["edges"]
    for vi in supporting:
        view, rows = views[vi], observation_frames[vi]["observations"]["rows"]
        ci = _index(hypothesis["matches"][vi]["candidate_index"], "selected image candidate")
        if ci >= len(view["candidates"]):
            raise ValueError("Selected image candidate outside original view")
        coefficients = _affines(anchor, direction, cameras[vi])
        previous = -1
        for match in view["candidates"][ci]["row_matches"]:
            if len(match) != 3:
                raise ValueError("Original row/pair/residual triples required")
            ri, pi = _index(match[0], "raw row"), _index(match[1], "raw pair")
            if not previous < ri < len(rows) or pi >= len(rows[ri]["candidates"]):
                raise ValueError("Selected raw rows must be ordered, unique and in bounds")
            if _fraction(match[2]) < 0:
                raise ValueError("Nonnegative original stored residual required")
            previous = ri
            row, pair = rows[ri], rows[ri]["candidates"][pi]
            y = _fraction(row["y"])
            left, right = _fraction(pair["left_edge"]["x"]), _fraction(pair["right_edge"]["x"])
            if left >= right:
                raise ValueError("Original left/right edges must be ordered")
            resolved = pair.get("physical_width_resolved", True)
            if not isinstance(resolved, (bool, np.bool_)):
                raise ValueError("Explicit width-resolution flag must be boolean")
            half_width = pair.get("quantization_half_width_px")
            if half_width is not None:
                half_width = _fraction(half_width)
                if half_width < 0:
                    raise ValueError("Nonnegative original quantization half-width required")
            width_unknown = not resolved or pair.get("candidate_kind") == "unresolved_narrow_photometric_pair"
            counts["selected_pair_count"] += 1
            for side, x in (("left", left), ("right", right)):
                reason, bounds = None, None
                if width_unknown:
                    reason = "unresolved_physical_width_or_narrow_pair"
                elif half_width is None:
                    reason = "missing_original_quantization_bound"
                else:
                    low, high = (x - half_width, y - Fraction(1, 2)), (x + half_width, y + Fraction(1, 2))
                    if any(low[i] < Fraction(-1, 2) or high[i] > sizes[vi][i] - Fraction(1, 2) for i in (0, 1)):
                        reason = "quantization_box_outside_original_image"
                    else:
                        counts["edge_interval_evaluations"] += 1
                        bounds, reason = _rounded_bounds(coefficients, low, high)
                edges.append(dict(edge_index=len(edges), view_index=vi, view_id=view["view_id"],
                    candidate_index=ci, row_index=ri, pair_index=pi, side=side,
                    state="bounded" if bounds is not None else "unknown", reason=reason,
                    lower_scaled=None if bounds is None else str(bounds[0]),
                    upper_scaled=None if bounds is None else str(bounds[1])))
    bounded_count = sum(edge["state"] == "bounded" for edge in edges)
    unknown_count = len(edges) - bounded_count
    known = _intersection(edges)
    complete = bool(edges) and unknown_count == 0
    state = ("empty_outer_intersection" if known["empty"] else "not_excluded_by_outer_bounds") if complete else "unknown"
    reason = ("all_required_edge_outer_bounds_intersected" if complete else
              "one_or_more_required_edges_unknown" if edges else "no_original_selected_edges")
    counts.update(selected_edge_count=len(edges), bounded_edge_count=bounded_count, unknown_edge_count=unknown_count)
    output.update(state=state, reason=reason, aggregate=dict(state=state, edge_count=len(edges),
        bounded_count=bounded_count, unknown_count=unknown_count,
        outer_intersection=known if complete else None, known_outer_intersection=known,
        known_intersection_scope="all_required_edges" if complete else "partial_known_edges_only"))
    return output
