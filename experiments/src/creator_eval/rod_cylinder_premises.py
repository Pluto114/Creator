"""Bind conditional radius receipts without inventing premise certification.

This module checks stored provenance and integer receipt consistency only. It
does not recompute radius geometry or implement any physical-evidence verifier.
"""

from __future__ import annotations

import copy

import numpy as np

from .rod_projected_mark_distance import _fraction, _index, _rgb, _sha
from .rod_radius_intervals import POLICY as RADIUS_POLICY
from .rod_radius_intervals import VERSION as RADIUS_VERSION

VERSION = "conditional-cylinder-premise-receipt-1"
POLICY = dict(version=VERSION, radius_version=RADIUS_VERSION,
    scope="premise_receipt_for_reviewed_legacy_producers_not_physical_certification",
    radius_validation="bound_inputs_complete_edge_inventory_and_stored_integer_intersection_only",
    camera_numeric_equality="exact_finite_binary64_matrix_values_no_tolerance",
    calibration_score_scope="original_rgb_calibration_camera_only_not_transferred_to_native_camera",
    camera_export_conversion_verification="not_implemented",
    supported_physical_evidence_verifiers=[],
    extra_declaration_scopes="selected_pair_and_edges_calibration_and_cameras_finite_axis_model",
    extra_declaration_policy="unrecognized_field_inventory_and_exact_value_hash_only_not_verified",
    missing_evidence_scope="no_verified_evidence_from_supported_validators_not_global_nonexistence",
    legacy_source_contract="source-aware-hybrid-admission-1_supplied_retained_family_only",
    source_exclusion_allowed=False, publication_allowed=False, identity_decision_allowed=False,
    radius_geometry_recomputed=False, fitting_performed=False, matching_performed=False)

PAIR_FIELDS = frozenset(("center_x", "width", "polarity", "contrast", "center_value", "left_background",
    "right_background", "left_edge", "right_edge", "orientation", "continuity", "quantization_half_width_px",
    "candidate_kind", "physical_width_resolved", "edge_balance", "limitation"))
CALIBRATION_FIELDS = frozenset(("state", "cameras", "flags", "initial_K", "solver_rms_px", "distortion",
    "solver_error", "convergence_certificate", "solver_note", "coordinate_system", "units"))
CAMERA_FIELDS = frozenset(("view_id", "state", "reasons", "K_index", "world_to_camera_cv", "training",
    "validation", "training_score", "validation_score"))
AXIS_FIELDS = frozenset(("anchor", "direction", "view_count", "singular_values", "second_to_first_singular_ratio",
    "direction_gap_ratio", "plane_residuals", "plane_rmse", "direction_plane_residuals", "anchor_constraint", "scope"))
UNKNOWN_REASONS = frozenset(("unresolved_physical_width_or_narrow_pair", "missing_original_quantization_bound",
    "quantization_box_outside_original_image", "denominator_not_strictly_positive_over_box",
    "forward_parameter_not_strictly_positive_over_box"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _presence(value, key):
    return dict(present=key in value, value=copy.deepcopy(value.get(key)))


def _extras(value, known, path):
    fields = [dict(name=key, value_sha256=_sha(value[key])) for key in sorted(set(value) - known)]
    return [] if not fields else [dict(path=path, object_sha256=_sha(value), fields=fields,
        state="not_verified", reason="no_supported_verifier_for_extra_declarations")]


def _score_summary(score):
    if score is None:
        return None
    _require(isinstance(score, dict), "Original calibration scores must be dictionaries or null")
    return {key: copy.deepcopy(score[key]) for key in
            ("count", "median_px", "p95_px", "maximum_px", "positive_depth") if key in score}


def _matrix_bindings(camera, view):
    keys = ("K_index", "world_to_camera_cv")
    original = {key: copy.deepcopy(camera[key]) for key in keys}
    native = {key: copy.deepcopy(view[key]) for key in keys}
    differences = {}
    for key in keys:
        first, second = (np.asarray(value[key], dtype=object) for value in (original, native))
        shapes = ((3, 3),) if key == "K_index" else ((3, 4), (4, 4))
        _require(first.shape in shapes and second.shape in shapes, "Malformed original camera matrix shape")
        for matrix in (first, second):
            for value in matrix.flat:
                _fraction(value)
        changes = []
        for row in range(max(first.shape[0], second.shape[0])):
            for column in range(max(first.shape[1], second.shape[1])):
                a = first[row, column] if row < first.shape[0] and column < first.shape[1] else None
                b = second[row, column] if row < second.shape[0] and column < second.shape[1] else None
                if a is None or b is None or _fraction(a) != _fraction(b):
                    changes.append(dict(row=row, column=column, calibration_value=copy.deepcopy(a),
                                        fixed_native_value=copy.deepcopy(b)))
        differences[key] = changes
    return dict(original_calibration=dict(**original, sha256=_sha(original)),
        fixed_native=dict(**native, sha256=_sha(native)),
        K_index_exact_equal=not differences["K_index"],
        world_to_camera_cv_exact_equal=not differences["world_to_camera_cv"],
        exact_equal=not any(differences.values()), exact_numeric_equal=not any(differences.values()),
        matrix_sha256_equal=_sha(original) == _sha(native), differences=differences,
        export_conversion_relation="not_verified")


def _unsigned_integer_string(value):
    _require(isinstance(value, str) and value.isascii() and value.isdecimal()
             and str(int(value)) == value, "Canonical nonnegative stored interval integer required")
    return int(value)


def _check_edge(edge, expected):
    for key, value in expected.items():
        _require(type(edge.get(key)) is type(value) and edge[key] == value,
                 "Radius edge order or original index differs: " + key)
    if edge["state"] == "bounded":
        lower, upper = (_unsigned_integer_string(edge[key]) for key in ("lower_scaled", "upper_scaled"))
        _require(lower <= upper and edge["reason"] is None, "Invalid bounded radius receipt")
    else:
        _require(edge["state"] == "unknown" and edge["reason"] in UNKNOWN_REASONS
                 and edge["lower_scaled"] is None and edge["upper_scaled"] is None,
                 "Invalid unknown radius receipt")


def _check_aggregate(radius, edges, support_count, pair_count, accepted):
    bounded = [edge for edge in edges if edge["state"] == "bounded"]
    unknown = len(edges) - len(bounded)
    known = None
    if bounded:
        low = max(bounded, key=lambda e: (int(e["lower_scaled"]), -e["edge_index"]))
        high = min(bounded, key=lambda e: (int(e["upper_scaled"]), e["edge_index"]))
        known = dict(lower_scaled=low["lower_scaled"], upper_scaled=high["upper_scaled"],
            empty=int(low["lower_scaled"]) > int(high["upper_scaled"]),
            max_lower_edge_index=low["edge_index"], min_upper_edge_index=high["edge_index"])
    complete = accepted and bool(edges) and unknown == 0
    state = ("empty_outer_intersection" if known["empty"] else "not_excluded_by_outer_bounds") if complete else "unknown"
    scope = "all_required_edges" if complete else "partial_known_edges_only" if accepted else "no_computed_edges"
    aggregate = dict(state=state, edge_count=len(edges), bounded_count=len(bounded), unknown_count=unknown,
        outer_intersection=known if complete else None, known_outer_intersection=known, known_intersection_scope=scope)
    evaluations = sum(edge["state"] == "bounded" or edge["reason"] in {
        "denominator_not_strictly_positive_over_box", "forward_parameter_not_strictly_positive_over_box"} for edge in edges)
    counts = dict(supporting_view_count=support_count, selected_pair_count=pair_count,
        selected_edge_count=len(edges), bounded_edge_count=len(bounded), unknown_edge_count=unknown,
        edge_interval_evaluations=evaluations)
    reason = ("original_finite_not_accepted" if not accepted else
              "all_required_edge_outer_bounds_intersected" if complete else
              "one_or_more_required_edges_unknown" if edges else "no_original_selected_edges")
    _require(radius["state"] == state and radius["reason"] == reason
             and _sha(radius["aggregate"]) == _sha(aggregate) and _sha(radius["counts"]) == _sha(counts),
             "Stored radius aggregate or counts disagree with complete edge receipts")


def audit_cylinder_premises(proposal, views, frames, calibration, radius_audit):
    """Preserve original evidence and explicitly withhold unsupported conclusions."""
    _require(views and len(views) == len(frames), "Original views and RGB frames must align")
    ordinal = _index(proposal["ordinal"], "proposal ordinal")
    accepted = proposal["finite"]["state"] == "accepted"
    _require(radius_audit["version"] == RADIUS_VERSION and _sha(radius_audit["policy"]) == _sha(RADIUS_POLICY),
             "Unexpected frozen radius version or policy")
    for key in ("publication_allowed", "source_exclusion_allowed", "identity_decision_allowed",
                "silhouette_certified", "physical_width_certified"):
        _require(radius_audit[key] is False, "Radius receipt claims an unsupported permission/certification")
    frame_projection = [{key: frame[key] for key in ("view_id", "rgb_sha256", "observations")} for frame in frames]
    radius_components = dict(proposal_summary_sha256=_sha(proposal), views_sha256=_sha(views),
                            frames_sha256=_sha(frame_projection), policy_sha256=_sha(RADIUS_POLICY))
    expected_binding = dict(**radius_components, input_sha256=_sha(radius_components),
        proposal_hash_scope=RADIUS_POLICY["proposal_hash_scope"], frame_hash_scope=RADIUS_POLICY["frame_hash_scope"],
        axis_source=None, axis_sha256=None, hypothesis_model_equals_finite_line=None,
        hypothesis_axis_equals_finite_axis=None)
    if accepted:
        axis = {key: proposal["finite"]["line"][key] for key in ("anchor", "direction")}
        upstream = {key: proposal["hypothesis"]["model"][key] for key in ("anchor", "direction")}
        expected_binding.update(axis_source="original_accepted_finite_line", axis_sha256=_sha(axis),
            hypothesis_model_equals_finite_line=_sha(proposal["hypothesis"]["model"]) == _sha(proposal["finite"]["line"]),
            hypothesis_axis_equals_finite_axis=_sha(upstream) == _sha(axis))
    _require(_sha(radius_audit["input_binding"]) == _sha(expected_binding)
             and type(radius_audit["proposal_ordinal"]) is int and radius_audit["proposal_ordinal"] == ordinal
             and radius_audit["original_finite_state"] == proposal["finite"]["state"],
             "Radius receipt detached from original proposal/views/frames/axis")
    components = dict(**radius_components, calibration_sha256=_sha(calibration),
        radius_audit_sha256=_sha(radius_audit), premise_policy_sha256=_sha(POLICY))
    binding = dict(**components, input_sha256=_sha(components),
        frame_hash_scope=RADIUS_POLICY["frame_hash_scope"], proposal_hash_scope=RADIUS_POLICY["proposal_hash_scope"])
    _require(len(calibration["cameras"]) == len(views), "Original calibration camera count differs")
    declarations = _extras(calibration, CALIBRATION_FIELDS, "calibration")
    camera_evidence, seen = [], set()
    for vi, (view, frame, camera) in enumerate(zip(views, frames, calibration["cameras"])):
        name = view["view_id"]
        _require(isinstance(name, str) and name not in seen and name == frame["view_id"] == camera["view_id"],
                 "Original view/frame/calibration ordering differs")
        seen.add(name)
        _require(_rgb(view["rgb_sha256"]) == _rgb(frame["rgb_sha256"]), "Raw RGB binding differs")
        camera_evidence.append(dict(view_index=vi, view_id=name, camera_sha256=_sha(camera),
            state=copy.deepcopy(camera.get("state")), reasons=copy.deepcopy(camera.get("reasons")),
            training_score=_score_summary(camera.get("training_score")),
            validation_score=_score_summary(camera.get("validation_score")),
            field_names=sorted(camera), uncertainty_enclosure_verification="not_implemented",
            calibration_score_scope="original_rgb_calibration_camera", fixed_camera_scope="radius_bound_native_view_camera",
            native_camera_source=_presence(view, "camera_source"), matrix_bindings=_matrix_bindings(camera, view)))
        declarations.extend(_extras(camera, CAMERA_FIELDS, f"calibration.cameras[{vi}]"))
    if accepted:
        declarations.extend(_extras(proposal["finite"]["line"], AXIS_FIELDS, "proposal.finite.line"))
    pair_evidence, edges = [], radius_audit["edges"]
    _require(isinstance(edges, list), "Complete original radius edge list required")
    supporting = []
    if accepted:
        hypothesis = proposal["hypothesis"]
        supporting = [_index(value, "supporting view") for value in hypothesis["supporting_views"]]
        _require(supporting == sorted(set(supporting)) and all(vi < len(views) for vi in supporting)
                 and _index(hypothesis["support_view_count"], "support count") == len(supporting)
                 and len(hypothesis["matches"]) == len(views), "Original supporting view inventory differs")
        for vi in supporting:
            view, rows = views[vi], frames[vi]["observations"]["rows"]
            ci = _index(hypothesis["matches"][vi]["candidate_index"], "image candidate")
            _require(ci < len(view["candidates"]), "Original candidate index out of bounds")
            previous = -1
            for match in view["candidates"][ci]["row_matches"]:
                _require(len(match) == 3, "Original row/pair/residual triple required")
                ri, pi = _index(match[0], "row index"), _index(match[1], "pair index")
                _require(previous < ri < len(rows) and pi < len(rows[ri]["candidates"]),
                         "Original selected raw indices repeated, unordered or out of bounds")
                previous = ri
                row, pair = rows[ri], rows[ri]["candidates"][pi]
                references = []
                for side in ("left", "right"):
                    ei = 2 * len(pair_evidence) + len(references)
                    _require(ei < len(edges), "Missing original radius edge")
                    expected = dict(edge_index=ei, view_index=vi, view_id=view["view_id"], candidate_index=ci,
                                    row_index=ri, pair_index=pi, side=side)
                    _check_edge(edges[ei], expected)
                    references.append(dict(edge_index=ei, side=side, state=edges[ei]["state"], edge_sha256=_sha(edges[ei])))
                pair_evidence.append(dict(pair_record_index=len(pair_evidence), view_index=vi, view_id=view["view_id"],
                    candidate_index=ci, row_index=ri, pair_index=pi, row_sha256=_sha(row), selected_pair_sha256=_sha(pair),
                    row_metadata=copy.deepcopy({key: value for key, value in row.items() if key != "candidates"}),
                    candidate_count=len(row["candidates"]), selected_pair=copy.deepcopy(pair),
                    field_presence={key: _presence(pair, key) for key in
                        ("physical_width_resolved", "candidate_kind", "quantization_half_width_px")},
                    radius_edge_refs=references))
                path = f"frames[{vi}].observations.rows[{ri}].candidates[{pi}]"
                declarations.extend(_extras(pair, PAIR_FIELDS, path))
                for side in ("left", "right"):
                    declarations.extend(_extras(pair[side + "_edge"], {"x", "gradient"}, path + "." + side + "_edge"))
    _require(len(edges) == 2 * len(pair_evidence), "Extra radius edges or nonaccepted edge computation")
    _check_aggregate(radius_audit, edges, len(supporting), len(pair_evidence), accepted)
    counts = dict(supporting_view_count=len(supporting), selected_pair_count=len(pair_evidence),
        referenced_radius_edge_count=len(edges),
        ambiguous_row_pair_count=sum(p["row_metadata"].get("status") == "ambiguous" for p in pair_evidence),
        physical_width_flag_missing_pair_count=sum(not p["field_presence"]["physical_width_resolved"]["present"] for p in pair_evidence),
        physical_width_false_pair_count=sum(p["field_presence"]["physical_width_resolved"]["present"]
            and p["field_presence"]["physical_width_resolved"]["value"] is False for p in pair_evidence),
        candidate_kind_missing_pair_count=sum(not p["field_presence"]["candidate_kind"]["present"] for p in pair_evidence),
        quantization_field_missing_pair_count=sum(not p["field_presence"]["quantization_half_width_px"]["present"] for p in pair_evidence))
    observed = dict(radius_state=radius_audit["state"], radius_aggregate=copy.deepcopy(radius_audit["aggregate"]),
        radius_receipt_geometry_verified_here=False,
        axis=dict(source=expected_binding["axis_source"], axis_sha256=expected_binding["axis_sha256"],
            point_estimate=copy.deepcopy(proposal["finite"].get("line")) if accepted else None,
            hypothesis_model_equals_finite_line=expected_binding["hypothesis_model_equals_finite_line"],
            hypothesis_axis_equals_finite_axis=expected_binding["hypothesis_axis_equals_finite_axis"],
            uncertainty_enclosure_verification="not_implemented"),
        calibration=dict(state=copy.deepcopy(calibration.get("state")), solver_rms_px=_presence(calibration, "solver_rms_px"),
            convergence_certificate=_presence(calibration, "convergence_certificate"), field_names=sorted(calibration),
            convergence_certificate_verification="not_verified",
            solver_note=copy.deepcopy(calibration.get("solver_note")), cameras=camera_evidence,
            residuals_are_parameter_bounds=False))
    missing = [dict(premise=name, state="not_verified", reason="no_supported_evidence_verifier_in_this_legacy_receipt_scope")
        for name in ("same_object_lateral_silhouette_membership", "total_edge_localization_error_enclosure",
                     "camera_parameter_or_ray_enclosure", "axis_parameter_enclosure",
                     "mandatory_cylinder_model_and_coverage_of_all_allowed_source_explanations")]
    return dict(version=VERSION, policy=copy.deepcopy(POLICY), input_binding=binding, proposal_ordinal=ordinal,
        original_finite_state=proposal["finite"]["state"], radius_state=radius_audit["state"],
        state="missing_verified_premises" if accepted else "unknown_original_finite_not_accepted",
        observed_evidence=observed, pair_evidence=pair_evidence, counts=counts,
        assumption_only=["all_selected_edges_are_same_object_forward_cylinder_tangents",
            "constant_circular_cross_section", "fixed_numeric_camera_and_axis_are_exact_for_the_model",
            "declared_x_quantization_and_added_y_half_pixel_cover_assumed_edge_locations"],
        missing_verified_evidence=missing,
        incompatible_scope=["empty_conditional_outer_intersection_does_not_exclude_original_source",
            "nonempty_outer_intersection_does_not_prove_cylinder_feasibility",
            "original_calibration_scores_do_not_certify_radius_bound_native_camera_or_export_conversion",
            "legacy_source_accounting_does_not_require_physical_cylinder_or_cover_future_normalization",
            "missing_verified_premises_does_not_prove_source_false"],
        unverified_declarations=declarations, publication_allowed=False, source_exclusion_allowed=False,
        identity_decision_allowed=False)
