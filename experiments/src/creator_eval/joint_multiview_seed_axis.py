"""Fit the seed axis to fixed marked bands and same-chain raw consensus bands.

Additional views are reused observations, not held-out evidence. Missing or
ambiguous rows add no residual and no negative evidence. The original marked
bands alone retain their admission role; added views enter the fit directly.
"""

import copy

import numpy as np
from scipy.optimize import least_squares

from . import evidence_fingerprint as fingerprint
from . import joint_band_actual_axis as numeric
from . import joint_band_seed_axis as previous
from . import multiview_candidate_selection as consensus
from . import rgb_quantized_band_admission as admission
from . import single_axis_readout as axis
from .finite_mark_witness import _segments
from .foreground_support import _points
from .rod_fixture_finite import canonical_hash

VERSION = "joint-multiview-seed-axis-1"
VARIANT = "consensus_seed_rigid"
POLICY = dict(version=VERSION, variant=VARIANT,
    previous_method_version=previous.VERSION, previous_policy_sha256=canonical_hash(previous.POLICY),
    consensus_source_version=consensus.VERSION, original_view_count=5,
    fit_bands="fixed_original_marked_bands_union_candidate_independent_raw_assignment_consensus",
    band_identity="view_id_row_left_right_declared_quantization",
    marked_consensus_row_conflict="retain_all_original_marked_bands_exclude_conflicting_added_consensus",
    missing_or_ambiguous="no_residual_no_negative_evidence",
    applicability="at_least_one_added_consensus_band_in_a_nonmarked_original_view",
    centerline_assumption=previous.POLICY["centerline_assumption"],
    band_residual=previous.POLICY["band_residual"], seed_residual=previous.POLICY["seed_residual"],
    weighting="half_equal_observed_views_equal_unique_band_identities_plus_half_equal_seed_voxel_representatives",
    seed_representatives=previous.POLICY["seed_representatives"], seed_identity=previous.POLICY["seed_identity"],
    eligible_source=previous.POLICY["eligible_source"], expanded_actual_points_in_fit=False,
    actual_role=previous.POLICY["actual_role"], finite_occupancy=previous.POLICY["finite_occupancy"],
    loss=previous.POLICY["loss"], variables=previous.POLICY["variables"],
    initialization=previous.POLICY["initialization"], solver=copy.deepcopy(previous.POLICY["solver"]),
    projection_relative_floor=previous.POLICY["projection_relative_floor"],
    minimum_seed_voxels=previous.POLICY["minimum_seed_voxels"],
    numerical_eps_factor=previous.POLICY["numerical_eps_factor"],
    acceptance="converged_full_rank_strict_joint_objective_decrease_original_marked_quantized_guard_and_rigid_finite_guard",
    extra_view_pareto_or_postfit_admission=False, reused_views_are_held_out=False,
    finite_mapping=previous.POLICY["variants"]["seed_rigid"], rigid_anchor=previous.POLICY["rigid_anchor"],
    maximum_endpoint_displacement_voxels=previous.POLICY["maximum_endpoint_displacement_voxels"],
    minimum_segment_length_m=previous.POLICY["minimum_segment_length_m"],
    fallback=previous.POLICY["fallback"], malformed_or_unbound_input="raise",
    missing_seed_or_actual="not_applicable_no_fit", native_geometry_changed=False,
    new_annotations=0, gt_used=False, global_optimality_claimed=False, finite_physical_identity_proven=False)


def input_binding(graph, context, seed_points, actual_points, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(graph),
        context_fingerprint_version=fingerprint.VERSION,
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        native_segments_sha256=canonical_hash(_segments(native_segments)),
        seed_points_sha256=None if seed_points is None else canonical_hash(_points(seed_points)),
        actual_points_sha256=None if actual_points is None else canonical_hash(_points(actual_points)))


def _identity(band):
    return (band["view_id"], band["row"], band["left"], band["right"], band["quantization_half_width_px"])


def fixed_multiview_bands(context):
    """Fuse original identities once, without inspecting any candidate axis."""
    marked = numeric._bands(context)
    measured = consensus.consensus_bands(context)
    unique = {_identity(band): band for band in marked}
    marked_rows, marked_views = {}, {band["view_id"] for band in marked}
    for identity in unique:
        marked_rows.setdefault(identity[:2], set()).add(identity[2:])
    conflicts, additions, duplicates = [], [], 0
    for band in measured["bands"]:
        identity = _identity(band)
        marked_identities = marked_rows.get(identity[:2])
        if marked_identities and any(value != identity[2:] for value in marked_identities):
            conflicts.append(dict(view_id=identity[0], row=identity[1],
                marked_identities=sorted(marked_identities), excluded_consensus_identity=identity[2:]))
            continue
        if identity in unique:
            if not np.array_equal(unique[identity]["projection"], band["projection"]):
                raise ValueError("Identical original band has inconsistent projection")
            duplicates += 1
            continue
        unique[identity] = band
        additions.append(identity)
    bands = [unique[key] for key in sorted(unique)]
    extra_views = sorted({identity[0] for identity in additions} - marked_views)
    inventory = []
    for view in measured["views"]:
        rows = view["row_inventory"]
        inventory.append(dict(view_id=view["view_id"], raw_row_count=len(rows),
            state_counts={state: sum(row["status"] == state for row in rows) for state in
                ("consensus", "ambiguous_band_identity", "missing_assignment_support", "unknown", "absent")}))
    evidence = dict(independent_of_candidate_axes=True, reused_views_are_held_out=False,
        original_view_ids=[view["view_id"] for view in context["views"]],
        marked_view_ids=sorted(marked_views), added_nonmarked_view_ids=extra_views,
        marked_band_count=len(marked), consensus_band_count=len(measured["bands"]),
        fit_band_count=len(bands), added_band_count=len(additions), duplicate_consensus_band_count=duplicates,
        excluded_marked_consensus_conflicts=conflicts,
        marked_band_set_sha256=canonical_hash(marked), consensus_band_set_sha256=measured["band_set_sha256"],
        fit_band_set_sha256=canonical_hash(bands), added_band_identities_sha256=canonical_hash(additions),
        view_band_counts={name: sum(band["view_id"] == name for band in bands)
                          for name in sorted({band["view_id"] for band in bands})},
        consensus_inventory=inventory, membership_checks=measured["membership_checks"],
        assignment_count=measured["assignment_count"])
    return marked, bands, evidence


def refine_graph(graph, *, binding, context, seed_points, actual_points, native_segments):
    """One directly optimized five-view-context candidate, one rigid mapping."""
    if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
        raise ValueError("Frozen multiview-seed-axis input binding differs")
    original = _segments(graph["segments"])
    receipt = dict(variant=VARIANT, policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        status=None, reason=None, fresh_fit_calls=0, output_segments_sha256=None)

    def finish(status, reason, segments=original, model=None):
        receipt.update(status=status, reason=reason, output_segments_sha256=canonical_hash(segments))
        if binding != input_binding(graph, context, seed_points, actual_points, native_segments):
            raise ValueError("Multiview seed refiner mutated its frozen inputs")
        result = dict(state=graph["state"], segments=np.array(segments, copy=True),
            components=len(segments), joint_multiview_seed_axis=receipt)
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
    tolerance = POLICY["numerical_eps_factor"] * np.finfo(float).eps * max(1., float(np.abs(original).max()))
    if np.max(np.linalg.norm(np.cross(original - center, direction), axis=2)) > tolerance:
        return finish("not_applicable", "parent_segments_do_not_share_one_axis")
    marked, bands, receipt["band_evidence"] = fixed_multiview_bands(context)
    receipt["original_model"] = dict(centroid=center.tolist(), direction=direction.tolist())
    if not receipt["band_evidence"]["added_nonmarked_view_ids"]:
        return finish("not_applicable", "no_added_consensus_band_in_nonmarked_view")
    original_model = dict(centroid=center, direction=direction)
    fit_audit = admission.axis_band_audit(original_model, bands)
    marked_audit = admission.axis_band_audit(original_model, marked)
    receipt["band_evidence"]["parent_marked_quantized_supported"] = all(
        row["state"] == "supported" for row in marked_audit)
    # This checks whether x(row) is defined, never whether additional evidence
    # already agrees. Contradictory added bands must be able to move the axis.
    if any(row["state"] == "unresolved" for row in fit_audit):
        return finish("not_applicable", "parent_fit_band_projection_unresolved")

    def residual(parameters):
        return numeric._residuals(numeric._model(parameters, center, direction, basis, voxel),
                                  bands, representatives, voxel)

    start = np.zeros(4)
    receipt["before_loss"] = previous._loss(residual(start), len(bands))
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
        receipt["after_loss"] = previous._loss(residual(fit.x), len(bands))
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
        mapped, receipt["finite_guard"] = previous._map_rigid_endpoints(original, model, center, direction, voxel)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        receipt["mapping_error"] = dict(type=type(exc).__name__, message=str(exc))
        return finish("mapping_failed", "numerical_endpoint_mapping_failure")
    if not receipt["quantized_guard"]["passed"] or not receipt["finite_guard"]["passed"]:
        return finish("guard_rejected", "marked_quantized_band_or_rigid_endpoint_guard_failed")
    if np.array_equal(mapped, original):
        return finish("unchanged", "candidate_geometry_exactly_original")
    return finish("candidate_accepted", "multiview_seed_objective_improved_and_original_guards_passed", mapped, model)
