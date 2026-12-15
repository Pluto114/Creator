"""Locally fit one line to fixed raw band centers and actual voxel geometry.

The midpoint of a marked photometric band is explicitly a centerline assumption,
not a calibrated silhouette or physical axis. The two dimensionless squared
information blocks have equal fixed weight. Native geometry is only bound.
"""

import copy

import numpy as np
from scipy.optimize import least_squares

from . import evidence_fingerprint as fingerprint
from . import rgb_quantized_band_admission as admission
from . import single_axis_readout as axis
from .finite_mark_witness import _segments
from .foreground_support import _points
from .rod_fixture_finite import canonical_hash

VERSION = "joint-band-actual-axis-1"
POLICY = dict(version=VERSION,
    bands="unique_original_marked_narrowest_enclosing_bands_selected_before_fit",
    centerline_assumption="original_photometric_band_midpoint_is_a_noisy_projected_axis",
    band_residual="signed_center_offset_divided_by_halfwidth_plus_declared_quantization",
    actual_residual="perpendicular_distance_divided_by_original_voxel_size",
    weighting="half_equal_views_equal_unique_bands_plus_half_equal_actual_voxel_representatives",
    actual_representatives="existing_fixed_world_voxel_mean_of_unique_coordinates",
    loss="squared_both_blocks_no_robustification",
    variables="two_direction_tangents_and_two_voxel_scaled_transverse_anchor_offsets",
    initialization="original_parent_axis_only_no_multistart",
    solver=dict(method="trf", jac="2-point", max_nfev=100,
                ftol=1e-8, xtol=1e-8, gtol=1e-8, loss="linear"),
    projection_relative_floor=1e-10, minimum_actual_voxels=axis.DEFAULTS["minimum_voxels"],
    numerical_eps_factor=admission.NUMERICAL_EPS_FACTOR,
    acceptance="converged_full_rank_strict_objective_decrease_original_quantized_admission_and_finite_guard",
    finite_mapping="orthogonal_projection_of_each_current_parent_endpoint_preserve_parent_index_and_gap_order",
    maximum_endpoint_displacement_voxels=1.,
    minimum_segment_length_m=1e-12,
    fallback="exact_original_geometry_with_explicit_status",
    malformed_or_unbound_input="raise", missing_actual="not_applicable_no_fit",
    native_geometry_changed=False, new_annotations=0, gt_used=False,
    global_optimality_claimed=False, finite_physical_identity_proven=False)


def input_binding(graph, context, actual_points, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(graph),
        context_fingerprint_version=fingerprint.VERSION,
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        native_segments_sha256=canonical_hash(_segments(native_segments)),
        actual_points_sha256=None if actual_points is None else canonical_hash(_points(actual_points)))


def _bands(context):
    # Duplicate marks or source candidates must not give a measured band weight.
    unique = {}
    for band in admission.quantized_foreground_bands(context):
        key = (band["view_id"], band["row"], band["left"], band["right"],
               band["quantization_half_width_px"])
        if key in unique and not np.array_equal(unique[key]["projection"], band["projection"]):
            raise ValueError("Identical raw band has inconsistent projection")
        unique[key] = band
    return [unique[key] for key in sorted(unique)]


def _parameterization(segments):
    center = np.mean(segments.reshape(-1, 3), axis=0)
    direction = segments[0, 1] - segments[0, 0]
    direction /= np.linalg.norm(direction)
    transverse = np.eye(3)[int(np.argmin(np.abs(direction)))]
    first = np.cross(direction, transverse)
    first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(direction, first)))
    return center, direction, basis


def _model(parameters, center, direction, basis, voxel):
    tilted = direction + basis @ parameters[:2]
    tilted /= np.linalg.norm(tilted)
    return dict(centroid=center + voxel * (basis @ parameters[2:]), direction=tilted)


def _residuals(model, bands, representatives, voxel):
    center, direction = model["centroid"], model["direction"]
    counts = {}
    for band in bands:
        counts[band["view_id"]] = counts.get(band["view_id"], 0) + 1
    image = []
    for band in bands:
        projection = np.asarray(band["projection"], float)
        line = np.cross(projection[:, :3] @ center + projection[:, 3],
                        projection[:, :3] @ direction)
        if (not np.isfinite(line).all()
                or abs(line[0]) <= POLICY["projection_relative_floor"] * np.linalg.norm(line[:2])):
            raise FloatingPointError("unresolved_x_at_original_pixel_row")
        x = -(line[1] * band["row"] + line[2]) / line[0]
        scale = (band["right"] - band["left"]) / 2 + band["quantization_half_width_px"]
        image.append((x - (band["left"] + band["right"]) / 2) / scale
                     * np.sqrt(.5 / (len(counts) * counts[band["view_id"]])))
    actual = (np.cross(representatives - center, direction) / voxel
              * np.sqrt(.5 / len(representatives))).ravel()
    values = np.r_[image, actual]
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite_joint_residual")
    return values


def _loss(values, count):
    band = float(2 * np.dot(values[:count], values[:count]))
    actual = float(2 * np.dot(values[count:], values[count:]))
    return dict(equal_view_band_mse=band, actual_voxel_mse=actual, objective=.5 * (band + actual))


def _map_endpoints(segments, model, direction, voxel):
    center, fitted = model["centroid"], model["direction"]
    coordinates = (segments - center) @ fitted
    mapped = center + coordinates[..., None] * fitted
    movement = np.linalg.norm(mapped - segments, axis=2)
    old_coordinates = (segments.reshape(-1, 3) - segments[0, 0]) @ direction
    order = np.argsort(old_coordinates, kind="stable")
    old_steps = np.diff(old_coordinates[order])
    new_steps = np.diff(coordinates.ravel()[order])
    reasons = []
    if not np.isfinite(mapped).all() or not np.isfinite(movement).all():
        raise FloatingPointError("nonfinite_projected_endpoints")
    if np.max(movement) > voxel * POLICY["maximum_endpoint_displacement_voxels"]:
        reasons.append("endpoint_displacement_exceeds_one_voxel")
    if np.any(np.linalg.norm(mapped[:, 1] - mapped[:, 0], axis=1) <= POLICY["minimum_segment_length_m"]):
        reasons.append("mapped_parent_segment_degenerate")
    if np.any(new_steps[old_steps > 0] <= 0):
        reasons.append("parent_endpoint_or_gap_order_collapsed")
    records = [dict(parent_segment_index=i, output_segment_index=i,
                    original_axis_coordinates=((segment - segments[0, 0]) @ direction).tolist(),
                    fitted_axis_coordinates=coordinates[i].tolist(),
                    endpoint_displacement_m=movement[i].tolist()) for i, segment in enumerate(segments)]
    return mapped, dict(passed=not reasons, reasons=reasons,
        maximum_endpoint_displacement_m=float(np.max(movement)), parent_endpoint_mapping=records)


def refine_graph(graph, *, binding, context, actual_points, native_segments):
    """One new local fit, followed by fixed non-GT guards; never rerank fits."""
    if binding != input_binding(graph, context, actual_points, native_segments):
        raise ValueError("Frozen joint-axis input binding differs")
    original = _segments(graph["segments"])
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        status=None, reason=None, fresh_fit_calls=0, output_segments_sha256=None)

    def finish(status, reason, segments=original, model=None):
        receipt.update(status=status, reason=reason, output_segments_sha256=canonical_hash(segments))
        if binding != input_binding(graph, context, actual_points, native_segments):
            raise ValueError("Joint-axis refiner mutated its frozen inputs")
        result = dict(state=graph["state"], segments=np.array(segments, copy=True),
            components=len(segments), joint_band_actual_axis=receipt)
        if model is not None:
            result["model"] = {key: value.tolist() for key, value in model.items()}
        return result

    if actual_points is None:
        return finish("not_applicable", "actual_points_unavailable")
    if graph["state"] != "complete" or not len(original):
        return finish("not_applicable", "parent_unavailable_or_empty")
    actual = _points(actual_points)
    selected = graph.get("selected_readout")
    if selected is None:
        index = graph.get("selected_candidate")
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or index < 0 or index >= len(graph.get("readouts", []))):
            raise ValueError("Selected original actual support metadata required")
        selected = graph["readouts"][index]
    if (selected.get("actual_point_count") != len(actual)
            or selected.get("actual_points_sha256") != canonical_hash(actual)):
        raise ValueError("Provided actual points differ from selected original support")
    voxel, origin = graph["voxel_size"], np.asarray(graph.get("origin", [0., 0., 0.]), float)
    if (isinstance(voxel, (bool, np.bool_)) or not np.isfinite(voxel) or voxel <= 0
            or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("Original positive voxel size and finite origin required")
    if len(actual) > axis.DEFAULTS["maximum_axis_samples"]:
        raise OverflowError("point_budget_exceeded")
    unique, representatives = axis.voxel_representatives(actual, voxel, origin)
    receipt["actual_support"] = dict(unique_point_count=len(unique),
        representative_count=len(representatives), representatives_sha256=canonical_hash(representatives),
        voxel_size_m=float(voxel), origin=origin.tolist())
    if len(representatives) < POLICY["minimum_actual_voxels"]:
        return finish("not_applicable", "insufficient_original_actual_voxels")
    center, direction, basis = _parameterization(original)
    tolerance = POLICY["numerical_eps_factor"] * np.finfo(float).eps * max(1., float(np.abs(original).max()))
    if np.max(np.linalg.norm(np.cross(original - center, direction), axis=2)) > tolerance:
        return finish("not_applicable", "parent_segments_do_not_share_one_axis")
    bands = _bands(context)
    if len({band["view_id"] for band in bands}) < 2:
        return finish("not_applicable", "fewer_than_two_original_marked_views")
    # Validate original projections, quantization and dimensions before optimizing.
    original_audit = admission.axis_band_audit(dict(centroid=center, direction=direction), bands)
    receipt["band_evidence"] = dict(band_count=len(bands), band_set_sha256=canonical_hash(bands),
        view_band_counts={name: sum(band["view_id"] == name for band in bands)
                          for name in sorted({band["view_id"] for band in bands})},
        parent_quantized_supported=all(row["state"] == "supported" for row in original_audit))
    if any(row["state"] == "unresolved" for row in original_audit):
        return finish("not_applicable", "parent_projection_unresolved")

    def residual(parameters):
        return _residuals(_model(parameters, center, direction, basis, voxel), bands, representatives, voxel)

    start = np.zeros(4)
    receipt["before_loss"] = _loss(residual(start), len(bands))
    receipt["fresh_fit_calls"] = 1
    try:
        fit = least_squares(residual, start, **POLICY["solver"])
        receipt["solver"] = dict(success=bool(fit.success), status=int(fit.status),
            nfev=int(fit.nfev), njev=None if fit.njev is None else int(fit.njev),
            optimality=float(fit.optimality), message=str(fit.message))
        if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.jac).all():
            return finish("optimization_failed", "solver_did_not_converge_finitely")
        receipt["solver"]["jacobian_rank"] = int(np.linalg.matrix_rank(fit.jac))
        if receipt["solver"]["jacobian_rank"] != 4:
            return finish("optimization_failed", "joint_axis_underconstrained")
        model = _model(fit.x, center, direction, basis, voxel)
        receipt["after_loss"] = _loss(residual(fit.x), len(bands))
        receipt["candidate_model"] = {key: value.tolist() for key, value in model.items()}
        if receipt["after_loss"]["objective"] >= receipt["before_loss"]["objective"]:
            return finish("unchanged", "objective_not_strictly_improved")
        audit = admission.axis_band_audit(model, bands)
        receipt["quantized_guard"] = dict(passed=all(row["state"] == "supported" for row in audit),
            state_counts={state: sum(row["state"] == state for row in audit)
                          for state in ("supported", "contradicted", "unresolved")})
        mapped, receipt["finite_guard"] = _map_endpoints(original, model, direction, voxel)
        if not receipt["quantized_guard"]["passed"] or not receipt["finite_guard"]["passed"]:
            return finish("guard_rejected", "quantized_band_or_finite_endpoint_guard_failed")
        if np.array_equal(mapped, original):
            return finish("unchanged", "candidate_geometry_exactly_original")
        return finish("candidate_accepted", "joint_objective_improved_and_fixed_guards_passed", mapped, model)
    except (FloatingPointError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        receipt["optimization_error"] = dict(type=type(exc).__name__, message=str(exc))
        return finish("optimization_failed", "numerical_solver_or_candidate_failure")
