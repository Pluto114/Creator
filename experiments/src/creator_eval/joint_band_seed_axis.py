"""Fit one band/seed axis, then emit projected and rigid finite mappings.

Original seed voxel representatives locate the axis. Expanded actual points
only establish the bound support provenance and seed subset; their residuals
never enter the optimizer. The current parent supplies every finite interval.
Band midpoints remain an explicit photometric centerline assumption.
"""

import copy

import numpy as np
from scipy.optimize import least_squares

from . import evidence_fingerprint as fingerprint
from . import joint_band_actual_axis as previous
from . import rgb_quantized_band_admission as admission
from . import single_axis_readout as axis
from .finite_mark_witness import _segments
from .foreground_support import _points
from .rod_fixture_finite import canonical_hash

VERSION = "joint-band-seed-axis-1"
VARIANTS = ("seed_projected", "seed_rigid")
POLICY = dict(version=VERSION, previous_method_version=previous.VERSION,
    previous_policy_sha256=canonical_hash(previous.POLICY),
    bands=previous.POLICY["bands"], centerline_assumption=previous.POLICY["centerline_assumption"],
    band_residual=previous.POLICY["band_residual"],
    seed_residual=previous.POLICY["actual_residual"],
    weighting="half_equal_views_equal_unique_bands_plus_half_equal_original_seed_voxel_representatives",
    seed_representatives=previous.POLICY["actual_representatives"],
    seed_identity="caller_verified_original_saved_seed_array_bound_by_sha256_and_checked_actual_subset",
    eligible_source="fixed_seed_expansion", expanded_actual_points_in_fit=False,
    actual_role="verify_original_selected_support_and_seed_subset_only",
    finite_occupancy="current_parent_intervals_preserved_by_index_without_reconstruction",
    loss=previous.POLICY["loss"], variables=previous.POLICY["variables"],
    initialization=previous.POLICY["initialization"], solver=copy.deepcopy(previous.POLICY["solver"]),
    projection_relative_floor=previous.POLICY["projection_relative_floor"],
    minimum_seed_voxels=previous.POLICY["minimum_actual_voxels"],
    numerical_eps_factor=previous.POLICY["numerical_eps_factor"],
    acceptance=previous.POLICY["acceptance"],
    variants=dict(seed_projected="old_orthogonal_endpoint_projection_ablation",
                  seed_rigid="fixed_original_longitudinal_coordinates_on_new_axis_main_method"),
    rigid_anchor="mean_of_all_current_parent_endpoints_same_as_optimizer_anchor",
    variant_selection="emit_both_predeclared_variants_without_ranking_or_fallback_between_them",
    maximum_endpoint_displacement_voxels=previous.POLICY["maximum_endpoint_displacement_voxels"],
    minimum_segment_length_m=previous.POLICY["minimum_segment_length_m"],
    fallback=previous.POLICY["fallback"], malformed_or_unbound_input="raise",
    missing_seed_or_actual="not_applicable_no_fit", native_geometry_changed=False,
    new_annotations=0, gt_used=False, global_optimality_claimed=False,
    finite_physical_identity_proven=False)


def input_binding(graph, context, seed_points, actual_points, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(graph),
        context_fingerprint_version=fingerprint.VERSION,
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        native_segments_sha256=canonical_hash(_segments(native_segments)),
        seed_points_sha256=None if seed_points is None else canonical_hash(_points(seed_points)),
        actual_points_sha256=None if actual_points is None else canonical_hash(_points(actual_points)))


def _loss(values, band_count):
    loss = previous._loss(values, band_count)
    loss["seed_voxel_mse"] = loss.pop("actual_voxel_mse")
    return loss


def _map_rigid_endpoints(segments, model, original_center, original_direction, voxel):
    """Keep each original signed axial parameter, not its new-axis projection."""
    coordinates = (segments - original_center) @ original_direction
    mapped = model["centroid"] + coordinates[..., None] * model["direction"]
    movement = np.linalg.norm(mapped - segments, axis=2)
    if not np.isfinite(mapped).all() or not np.isfinite(movement).all():
        raise FloatingPointError("nonfinite_rigid_endpoints")
    old_coordinates = coordinates.ravel()
    order = np.argsort(old_coordinates, kind="stable")
    old_steps = np.diff(old_coordinates[order])
    # Recompute from emitted coordinates so catastrophic floating-point collapse
    # cannot pass solely because symbolic axial parameters preserved their order.
    new_coordinates = (mapped - model["centroid"]) @ model["direction"]
    new_steps = np.diff(new_coordinates.ravel()[order])
    reasons = []
    if np.max(movement) > voxel * POLICY["maximum_endpoint_displacement_voxels"]:
        reasons.append("endpoint_displacement_exceeds_one_voxel")
    if np.any(np.linalg.norm(mapped[:, 1] - mapped[:, 0], axis=1) <= POLICY["minimum_segment_length_m"]):
        reasons.append("mapped_parent_segment_degenerate")
    if np.any(new_steps[old_steps > 0] <= 0):
        reasons.append("parent_endpoint_or_gap_order_collapsed")
    records = [dict(parent_segment_index=i, output_segment_index=i,
        original_axis_coordinates=coordinates[i].tolist(),
        fitted_axis_coordinates=new_coordinates[i].tolist(),
        endpoint_displacement_m=movement[i].tolist()) for i in range(len(segments))]
    return mapped, dict(passed=not reasons, reasons=reasons,
        maximum_endpoint_displacement_m=float(np.max(movement)),
        maximum_segment_length_change_m=float(np.max(np.abs(
            np.linalg.norm(mapped[:, 1] - mapped[:, 0], axis=1)
            - np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)))),
        parent_endpoint_mapping=records)


def refine_graph(graph, *, binding, context, seed_points, actual_points, native_segments):
    """Optimize once; report both finite variants without choosing between them."""
    if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
        raise ValueError("Frozen joint-seed-axis input binding differs")
    original = _segments(graph["segments"])
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        status=None, reason=None, fresh_fit_calls=0)

    def variant_result(name, status, reason, segments=original, model=None, finite_guard=None):
        note = dict(variant=name, status=status, reason=reason,
            output_segments_sha256=canonical_hash(segments), finite_guard=finite_guard)
        result = dict(state=graph["state"], segments=np.array(segments, copy=True),
            components=len(segments), joint_band_seed_axis=note)
        if model is not None:
            result["model"] = {key: value.tolist() for key, value in model.items()}
        return result

    def finish(status, reason, variants=None):
        receipt.update(status=status, reason=reason)
        if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
            raise ValueError("Joint-seed refiner mutated its frozen inputs")
        if variants is None:
            variants = {name: variant_result(name, status, reason) for name in VARIANTS}
        receipt["output_segments_sha256"] = {
            name: value["joint_band_seed_axis"]["output_segments_sha256"] for name, value in variants.items()}
        shared_hash = canonical_hash(receipt)
        for value in variants.values():
            value["joint_band_seed_axis"]["shared_fit_receipt_sha256"] = shared_hash
        return dict(joint_band_seed_axis=receipt, variants=variants)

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
        actual_point_count=len(actual), seeds_are_actual_subset=True,
        expanded_actual_points_in_fit=False, selected_source=selected["source"],
        support_set_sha256=selected.get("support_set_sha256"),
        voxel_size_m=float(voxel), origin=origin.tolist())
    if len(representatives) < POLICY["minimum_seed_voxels"]:
        return finish("not_applicable", "insufficient_original_seed_voxels")
    center, direction, basis = previous._parameterization(original)
    tolerance = POLICY["numerical_eps_factor"] * np.finfo(float).eps * max(1., float(np.abs(original).max()))
    if np.max(np.linalg.norm(np.cross(original - center, direction), axis=2)) > tolerance:
        return finish("not_applicable", "parent_segments_do_not_share_one_axis")
    bands = previous._bands(context)
    if len({band["view_id"] for band in bands}) < 2:
        return finish("not_applicable", "fewer_than_two_original_marked_views")
    original_audit = admission.axis_band_audit(dict(centroid=center, direction=direction), bands)
    receipt["band_evidence"] = dict(band_count=len(bands), band_set_sha256=canonical_hash(bands),
        view_band_counts={name: sum(band["view_id"] == name for band in bands)
                          for name in sorted({band["view_id"] for band in bands})},
        parent_quantized_supported=all(row["state"] == "supported" for row in original_audit))
    receipt["original_model"] = dict(centroid=center.tolist(), direction=direction.tolist())
    if any(row["state"] == "unresolved" for row in original_audit):
        return finish("not_applicable", "parent_projection_unresolved")

    def residual(parameters):
        return previous._residuals(previous._model(parameters, center, direction, basis, voxel),
                                   bands, representatives, voxel)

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
        model = previous._model(fit.x, center, direction, basis, voxel)
        receipt["after_loss"] = _loss(residual(fit.x), len(bands))
        receipt["candidate_model"] = {key: value.tolist() for key, value in model.items()}
        if receipt["after_loss"]["objective"] >= receipt["before_loss"]["objective"]:
            return finish("unchanged", "objective_not_strictly_improved")
        audit = admission.axis_band_audit(model, bands)
        receipt["quantized_guard"] = dict(passed=all(row["state"] == "supported" for row in audit),
            state_counts={state: sum(row["state"] == state for row in audit)
                          for state in ("supported", "contradicted", "unresolved")})
    except (FloatingPointError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        receipt["optimization_error"] = dict(type=type(exc).__name__, message=str(exc))
        return finish("optimization_failed", "numerical_solver_or_candidate_failure")

    variants = {}
    for name in VARIANTS:
        try:
            if name == "seed_projected":
                mapped, guard = previous._map_endpoints(original, model, direction, voxel)
            else:
                mapped, guard = _map_rigid_endpoints(original, model, center, direction, voxel)
            if not receipt["quantized_guard"]["passed"] or not guard["passed"]:
                variants[name] = variant_result(name, "guard_rejected",
                    "quantized_band_or_finite_endpoint_guard_failed", finite_guard=guard)
            elif np.array_equal(mapped, original):
                variants[name] = variant_result(name, "unchanged",
                    "candidate_geometry_exactly_original", finite_guard=guard)
            else:
                variants[name] = variant_result(name, "candidate_accepted",
                    "joint_seed_objective_improved_and_fixed_guards_passed", mapped, model, guard)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
            variants[name] = variant_result(name, "mapping_failed", "numerical_endpoint_mapping_failure")
            variants[name]["joint_band_seed_axis"]["mapping_error"] = dict(type=type(exc).__name__, message=str(exc))
    return finish("candidate_fitted", "one_seed_fit_evaluated_under_both_predeclared_mappings", variants)
