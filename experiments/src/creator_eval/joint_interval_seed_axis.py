"""Fit seed geometry against fixed raw-band intervals, without midpoint pull.

The multiview evidence, weights, solver, admission and rigid finite mapping are
unchanged. Only image residual semantics change: normalized signed excess is
zero throughout each original band plus its declared quantization allowance.
"""

import copy

import numpy as np
from scipy.optimize import least_squares

from . import evidence_fingerprint as fingerprint
from . import joint_band_actual_axis as numeric
from . import joint_band_seed_axis as seed
from . import joint_multiview_seed_axis as previous
from . import rgb_quantized_band_admission as admission
from . import single_axis_readout as axis
from .finite_mark_witness import _segments
from .foreground_support import _points
from .rod_fixture_finite import canonical_hash

VERSION = "joint-interval-seed-axis-1"
VARIANT = "interval_seed_rigid"
POLICY = copy.deepcopy(previous.POLICY)
POLICY.update(version=VERSION, variant=VARIANT, previous_method_version=previous.VERSION,
    previous_policy_sha256=canonical_hash(previous.POLICY),
    centerline_assumption="none_within_original_quantized_band_interval",
    band_residual="sign(z)*max(abs(z)-1,0),z=(projected_x-mid)/(halfwidth+declared_quantization)",
    loss="squared_signed_normalized_interval_excess_and_seed_distance_no_robustification",
    active_interval="abs(z)>1_exact_no_additional_tolerance",
    band_preparation="fixed_projection_arrays_row_midpoint_scales_and_equal_view_weights_once_before_solver",
    interval_support_is_physical_proof=False)


def input_binding(graph, context, seed_points, actual_points, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(graph),
        context_fingerprint_version=fingerprint.VERSION,
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        native_segments_sha256=canonical_hash(_segments(native_segments)),
        seed_points_sha256=None if seed_points is None else canonical_hash(_points(seed_points)),
        actual_points_sha256=None if actual_points is None else canonical_hash(_points(actual_points)))


def _prepare_bands(bands):
    """Pack the unchanged fixed band identities and weights once per fit."""
    if not bands:
        raise ValueError("Nonempty fixed original fit bands required")
    projections = np.asarray([band["projection"] for band in bands], float)
    rows = np.asarray([band["row"] for band in bands], float)
    edges = np.asarray([[band["left"], band["right"]] for band in bands], float)
    quantization = np.asarray([admission._quantization(band["quantization_half_width_px"]) for band in bands])
    if (projections.shape != (len(bands), 3, 4) or not np.isfinite(projections).all()
            or not np.isfinite(rows).all() or not np.isfinite(edges).all()
            or np.any(edges[:, 0] >= edges[:, 1])):
        raise ValueError("Finite original projections, rows and positive bands required")
    views, inverse, counts = np.unique([band["view_id"] for band in bands], return_inverse=True, return_counts=True)
    return dict(linear=projections[:, :, :3], translation=projections[:, :, 3], rows=rows,
        midpoints=(edges[:, 0]+edges[:, 1])/2,
        scales=(edges[:, 1]-edges[:, 0])/2+quantization,
        weights=np.sqrt(.5/(len(views)*counts[inverse])), count=len(bands))


def _interval_values(model, prepared):
    center, direction = model["centroid"], model["direction"]
    origin_projection = prepared["linear"] @ center + prepared["translation"]
    direction_projection = prepared["linear"] @ direction
    lines = np.cross(origin_projection, direction_projection)
    if (not np.isfinite(lines).all() or np.any(np.abs(lines[:, 0])
            <= POLICY["projection_relative_floor"]*np.linalg.norm(lines[:, :2], axis=1))):
        raise FloatingPointError("unresolved_x_at_original_pixel_row")
    x = -(lines[:, 1]*prepared["rows"]+lines[:, 2])/lines[:, 0]
    z = (x-prepared["midpoints"])/prepared["scales"]
    values = np.sign(z)*np.maximum(np.abs(z)-1., 0.)*prepared["weights"]
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite_joint_residual")
    return values, int(np.count_nonzero(np.abs(z) > 1.))


def _residuals(model, prepared, representatives, voxel):
    image, _ = _interval_values(model, prepared)
    actual = (np.cross(representatives-model["centroid"], model["direction"])/voxel
              * np.sqrt(.5/len(representatives))).ravel()
    values = np.r_[image, actual]
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite_joint_residual")
    return values


def _loss(values, count):
    result = seed._loss(values, count)
    result["band_normalized_mse"] = result.pop("equal_view_band_mse")
    return result


def refine_graph(graph, *, binding, context, seed_points, actual_points, native_segments):
    """One interval/seed optimizer call with unchanged fixed output guards."""
    if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
        raise ValueError("Frozen interval-seed-axis input binding differs")
    original = _segments(graph["segments"])
    receipt = dict(variant=VARIANT, policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        status=None, reason=None, fresh_fit_calls=0, output_segments_sha256=None)

    def finish(status, reason, segments=original, model=None):
        receipt.update(status=status, reason=reason, output_segments_sha256=canonical_hash(segments))
        if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
            raise ValueError("Interval seed refiner mutated its frozen inputs")
        result = dict(state=graph["state"], segments=np.array(segments, copy=True),
            components=len(segments), joint_interval_seed_axis=receipt)
        if model is not None:
            result["model"] = {key: value.tolist() for key, value in model.items()}
        return result

    if seed_points is None or actual_points is None:
        return finish("not_applicable", "seed_or_actual_points_unavailable")
    if graph["state"] != "complete" or not len(original):
        return finish("not_applicable", "parent_unavailable_or_empty")
    seeds, actual = _points(seed_points), _points(actual_points)
    selected = graph.get("selected_readout")
    if selected is None:
        index = graph.get("selected_candidate")
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or index < 0 or index >= len(graph.get("readouts", []))):
            raise ValueError("Selected original actual support metadata required")
        selected = graph["readouts"][index]
    if (selected.get("source") != POLICY["eligible_source"]
            or graph.get("selected_source", selected["source"]) != selected["source"]):
        raise ValueError("Original fixed-seed-expansion selected source required")
    if (selected.get("actual_point_count") != len(actual)
            or selected.get("actual_points_sha256") != canonical_hash(actual)):
        raise ValueError("Provided actual points differ from selected original support")
    if max(len(seeds), len(actual)) > axis.DEFAULTS["maximum_axis_samples"]:
        raise OverflowError("point_budget_exceeded")
    if not set(map(tuple, seeds)) <= set(map(tuple, actual)):
        raise ValueError("Original seeds must be contained in selected actual points")
    voxel, origin = graph["voxel_size"], np.asarray(graph.get("origin", [0., 0., 0.]), float)
    if (isinstance(voxel, (bool, np.bool_)) or not np.isfinite(voxel) or voxel <= 0
            or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("Original positive voxel size and finite origin required")
    unique, representatives = axis.voxel_representatives(seeds, voxel, origin)
    receipt["seed_support"] = dict(unique_point_count=len(unique),
        representative_count=len(representatives), representatives_sha256=canonical_hash(representatives),
        actual_point_count=len(actual), seeds_are_actual_subset=True, expanded_actual_points_in_fit=False,
        selected_source=selected["source"], support_set_sha256=selected.get("support_set_sha256"),
        voxel_size_m=float(voxel), origin=origin.tolist())
    if len(representatives) < POLICY["minimum_seed_voxels"]:
        return finish("not_applicable", "insufficient_original_seed_voxels")
    center, direction, basis = numeric._parameterization(original)
    tolerance = POLICY["numerical_eps_factor"]*np.finfo(float).eps*max(1., float(np.abs(original).max()))
    if np.max(np.linalg.norm(np.cross(original-center, direction), axis=2)) > tolerance:
        return finish("not_applicable", "parent_segments_do_not_share_one_axis")
    marked, bands, receipt["band_evidence"] = previous.fixed_multiview_bands(context)
    receipt["original_model"] = dict(centroid=center.tolist(), direction=direction.tolist())
    if not receipt["band_evidence"]["added_nonmarked_view_ids"]:
        return finish("not_applicable", "no_added_consensus_band_in_nonmarked_view")
    original_model = dict(centroid=center, direction=direction)
    fit_audit = admission.axis_band_audit(original_model, bands)
    marked_audit = admission.axis_band_audit(original_model, marked)
    receipt["band_evidence"]["parent_marked_quantized_supported"] = all(
        row["state"] == "supported" for row in marked_audit)
    if any(row["state"] == "unresolved" for row in fit_audit):
        return finish("not_applicable", "parent_fit_band_projection_unresolved")
    prepared = _prepare_bands(bands)

    def residual(parameters):
        return _residuals(numeric._model(parameters, center, direction, basis, voxel), prepared, representatives, voxel)

    start = np.zeros(4)
    receipt["before_loss"] = _loss(residual(start), len(bands))
    receipt["before_active_interval_count"] = _interval_values(original_model, prepared)[1]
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
        model = numeric._model(fit.x, center, direction, basis, voxel)
        receipt["after_loss"] = _loss(residual(fit.x), len(bands))
        receipt["after_active_interval_count"] = _interval_values(model, prepared)[1]
        receipt["candidate_model"] = {key: value.tolist() for key, value in model.items()}
        if receipt["after_loss"]["objective"] >= receipt["before_loss"]["objective"]:
            return finish("unchanged", "objective_not_strictly_improved")
        audit = admission.axis_band_audit(model, marked)
        receipt["quantized_guard"] = dict(scope="original_marked_bands_only",
            passed=all(row["state"] == "supported" for row in audit),
            state_counts={state: sum(row["state"] == state for row in audit)
                          for state in ("supported", "contradicted", "unresolved")})
    except (FloatingPointError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        receipt["optimization_error"] = dict(type=type(exc).__name__, message=str(exc))
        return finish("optimization_failed", "numerical_solver_or_candidate_failure")
    try:
        mapped, receipt["finite_guard"] = seed._map_rigid_endpoints(original, model, center, direction, voxel)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        receipt["mapping_error"] = dict(type=type(exc).__name__, message=str(exc))
        return finish("mapping_failed", "numerical_endpoint_mapping_failure")
    if not receipt["quantized_guard"]["passed"] or not receipt["finite_guard"]["passed"]:
        return finish("guard_rejected", "marked_quantized_band_or_rigid_endpoint_guard_failed")
    if np.array_equal(mapped, original):
        return finish("unchanged", "candidate_geometry_exactly_original")
    return finish("candidate_accepted", "interval_seed_objective_improved_and_original_guards_passed", mapped, model)
