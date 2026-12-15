"""Compose fresh native families without historical runs, case labels or I/O.

The input is an already bound, retained hybrid image pool with its original raw
observations and fixed cameras. Every case builds its own fixed-point parent;
ordinary qualification failure retains that parent. Exceptions propagate.
"""

from __future__ import annotations

import copy

import numpy as np

from . import rod_fixed_point_association as fixed
from . import rod_joint_raw_association as joint
from . import rod_source_aware_identity as aware
from .rod_all_assignment_association import associate_all_assignments
from .rod_compatible_evidence_identity import select_stroke_identity
from .rod_cylinder_support import select_supported_cylinders
from .rod_fixed_point_association import _integer, _sha256
from .rod_foreground_identity import build_anchor_proposals
from .rod_multiview_candidates import _validated_views
from .rod_source_aware_identity import audit_family, select_with_family_gate
from .rod_stroke_identity import _validated_strokes

fixed_refine_association = fixed.refine_association
joint_refine_association = joint.refine_association

VERSION = "fresh-source-aware-native-pipeline-1"
NATIVE_ARMS = ("baseline", "cylinder_support")
POLICY = dict(
    version=VERSION,
    input_scope="supplied_retained_hybrid_views_original_raw_observations_fixed_cameras_and_marks",
    parent="fresh_same_input_all_assignment_then_assignment_fixed_point_family",
    candidate="joint_raw_family_derived_from_the_same_case_fixed_point_parent",
    global_normalization_gates="original_parent_and_candidate_gates_preserved_with_pre_gate_identity",
    admission="source_aware_family_audit_of_the_full_untrimmed_candidate_baseline",
    route="both_source_aware_native_arms_accepted_else_retain_both_fresh_parent_arms",
    error_fallback=False,
    historical_parent_required=False,
    case_or_scale_selection=False,
    conditional_cylinder_required_for_upgrade=True,
    new_image_pool_enumeration=False,
    cameras_refined=False,
    marks_used_as_3d_correspondences=False,
    physical_identity_equivalence_claimed=False,
    common_readout_performed=False,
    persistence_performed=False,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hypotheses(association):
    return ([association["selected"]] if association["selected"] is not None else []) + association["alternatives"]


def _gated_identity(identity, normalization_complete):
    """Preserve the existing saved-stage global gate, including its audit."""
    value = copy.deepcopy(identity)
    value["assignment_normalization_complete"] = bool(normalization_complete)
    if not normalization_complete:
        value["pre_normalization_gate_decision"] = {key: copy.deepcopy(value[key]) for key in
            ("state", "reason", "selected_ordinal", "segments")}
        value.update(state="unresolved", reason="assignment_normalization_incomplete", selected_ordinal=None,
                     segments=np.empty((0, 2, 3)))
    return value


def _family(association, views, observations, anchors, method, normalized, counts, prefix):
    counts[prefix + "_cylinder_family_calls"] = 1
    cylinder = select_supported_cylinders(association, views, observations, method["extent"], method["cylinder_screen"])
    counts[prefix + "_cylinder_axis_fit_attempts"] = len(cylinder["cylinder_support"]["hypotheses"]) + sum(
        "duplicate_assignment_of" not in audit for audit in cylinder["cylinder_screen"]["hypotheses"])
    arms, before, bundles = {}, {}, {}
    for arm, proposal_family in (("baseline", association), ("cylinder_support", cylinder)):
        count_prefix = prefix + "_" + arm
        counts[count_prefix + "_bundle_build_calls"] = 1
        bundle = build_anchor_proposals(proposal_family, views, observations, method["extent"],
                                       method["cylinder_screen"] if arm == "cylinder_support" else None)
        bundles[arm] = bundle
        counts[count_prefix + "_finite_bound_calls"] = len(bundle["proposals"])
        counts[count_prefix + "_finite_axis_fit_attempts"] = sum(
            "line" in p["finite"] or any(reason.startswith("candidate_fit_degenerate:")
                for reason in p["finite"]["rejection_reasons"]) for p in bundle["proposals"])
        counts[count_prefix + "_finite_leave_one_out_fit_attempts"] = sum(
            len(p["finite"].get("geometry", {}).get("leave_one_out", [])) for p in bundle["proposals"])
        counts[count_prefix + "_compatible_identity_calls"] = 1
        before[arm] = select_stroke_identity(bundle, views, observations, anchors)
        arms[arm] = _gated_identity(before[arm], normalized)
        _require(arms[arm]["state"] == "accepted" or len(arms[arm]["segments"]) == 0,
                 "Nonaccepted native identity emitted geometry")
    return dict(views=copy.deepcopy(views), association=copy.deepcopy(association), cylinder=cylinder,
                bundles=bundles, arms=arms, identity_before_normalization=before,
                normalization_complete=bool(normalized))


def _origin_map(candidate, refinement, arm):
    hypotheses = _hypotheses(refinement["association"])
    positions = (list(range(len(hypotheses))) if arm == "baseline" else
                 candidate["cylinder"]["cylinder_support"]["surviving_original_ordinals"])
    if arm != "baseline":
        _require(len(positions) == len(_hypotheses(candidate["cylinder"])), "Cylinder origin inventory differs")
    result = {}
    for proposal in candidate["bundles"][arm]["proposals"]:
        ordinal = proposal["ordinal"]
        _require(type(ordinal) is int and 0 <= ordinal < len(positions), "Invalid arm proposal origin")
        output = positions[ordinal]
        _require(type(output) is int and 0 <= output < len(hypotheses), "Arm source outside family")
        actual, origin = proposal["hypothesis"], hypotheses[output]
        if arm == "baseline":
            _require(_sha256(actual) == _sha256(origin), "Baseline proposal detached from family")
        else:
            _require(set(actual["supporting_views"]).issubset(origin["supporting_views"])
                and all(actual["matches"][v]["candidate_index"] == origin["matches"][v]["candidate_index"]
                        for v in actual["supporting_views"]), "Cylinder changed its source candidate assignment")
        sources = [row["source_ordinal"] for row in refinement["lineage"] if row["output_ordinal"] == output]
        _require(sources, "Arm origin has no source lineage")
        result[ordinal] = sources
    return result


def _choose_route(arms):
    _require(set(arms) == set(NATIVE_ARMS), "Exactly two native qualification decisions required")
    for value in arms.values():
        gate = value.get("source_aware_gate")
        _require(isinstance(gate, dict) and type(gate.get("passed")) is bool
            and value.get("state") in ("accepted", "unresolved", "rejected")
            and gate["passed"] == (value["state"] == "accepted"), "Malformed source-aware qualification")
    return "upgrade" if all(value["source_aware_gate"]["passed"] for value in arms.values()) else "parent_retained"


def build_native_flow(views, observations, anchors, method, *, maximum_iterations=32):
    """Build parent/candidate artifacts and choose both native arms atomically.

    Caller-owned inputs are never mutated. Counts distinguish generator fit
    attempts and finite/cylinder attempts observed in their returned diagnostics;
    no failed execution is converted into an ordinary parent-retention decision.
    """
    maximum_iterations = _integer(maximum_iterations, "maximum_iterations", 1)
    cap = _integer(method["candidate_cap"], "candidate_cap", 1)
    _validated_views(views)
    _require(len(views) == len(observations) and all(len(v["candidates"]) <= cap for v in views),
             "Bound observations and the declared retained candidate cap required")
    _validated_strokes(anchors, views)
    for key in ("association_common", "extent", "image_hypotheses", "cylinder_screen"):
        _require(isinstance(method[key], dict), "Explicit native method configuration required: " + key)
    input_hash = _sha256(dict(views=views, observations=observations, anchors=anchors, method=method,
                             maximum_iterations=maximum_iterations, policy=POLICY))
    binding = dict(input_sha256=input_hash, views_sha256=_sha256(views), observations_sha256=_sha256(observations),
        anchors_sha256=_sha256(anchors), method_sha256=_sha256(method), maximum_iterations=maximum_iterations,
        versions=dict(pipeline=VERSION, fixed=fixed.VERSION, joint=joint.VERSION, source_aware=aware.VERSION),
        policy_hashes=dict(pipeline=_sha256(POLICY), fixed=_sha256(fixed.POLICY),
                           joint=_sha256(joint.POLICY), source_aware=_sha256(aware.POLICY)))
    original_views = copy.deepcopy(views)
    counts = dict(seed_association_calls=1)
    seed = associate_all_assignments(views, method["association_common"])
    counts["seed_multiview_fit_attempts"] = seed["attempted_combination_count"]
    counts["fixed_association_calls"] = 1
    fixed_result = fixed_refine_association(seed, views, method["association_common"], method["extent"],
                                            maximum_iterations=maximum_iterations)
    counts["fixed_multiview_fit_attempts"] = fixed_result["counts"]["fit_attempt_count"]
    parent = _family(fixed_result["association"], views, observations, anchors, method,
                     fixed_result["normalization_complete"], counts, "parent")
    counts["joint_association_calls"] = 1
    joint_result = joint_refine_association(parent["association"], views, observations,
        method["association_common"], method["extent"], method["image_hypotheses"], maximum_iterations=maximum_iterations)
    counts["joint_local_image_tls_calls"] = joint_result["counts"]["local_image_tls_calls"]
    counts["joint_multiview_fit_calls"] = joint_result["counts"]["multiview_fit_calls"]
    candidate = _family(joint_result["association"], joint_result["views"], observations, anchors, method,
                        joint_result["normalization_complete"], counts, "candidate")
    counts["source_family_audit_calls"] = 1
    family_audit = audit_family(joint_result, candidate["bundles"]["baseline"], candidate["views"],
        observations, anchors, extent_config=method["extent"], expected_source=parent["association"], original_views=views)
    origin_maps, qualification = {}, {}
    for arm in NATIVE_ARMS:
        origin_maps[arm] = _origin_map(candidate, joint_result, arm)
        counts[arm + "_source_aware_gate_calls"] = 1
        qualification[arm] = select_with_family_gate(candidate["identity_before_normalization"][arm],
                                                     family_audit, arm_source_ordinals=origin_maps[arm])
    route = _choose_route(qualification)
    selected = candidate if route == "upgrade" else parent
    chosen = {key: copy.deepcopy(selected[key]) for key in
              ("views", "association", "cylinder", "bundles", "arms", "normalization_complete")}
    if route == "upgrade":
        chosen["arms"] = copy.deepcopy(qualification)
    chosen.update(route=route, producer="source_aware_candidate" if route == "upgrade" else "fresh_fixed_parent")
    _require(_sha256(dict(views=views, observations=observations, anchors=anchors, method=method,
                          maximum_iterations=maximum_iterations, policy=POLICY)) == input_hash,
             "Native flow mutated its bound input")
    return dict(input_binding=binding, original_views=original_views, seed_association=seed,
        fixed_refinement=fixed_result, parent=parent, joint_refinement=joint_result, candidate=candidate,
        family_audit=family_audit, qualification=qualification, arm_origin_maps=origin_maps,
        route=route, chosen=chosen, counts=counts, version=VERSION, policy=copy.deepcopy(POLICY),
        count_scope="direct_calls_and_generator_attempt_receipts_plus_finite_cylinder_axis_attempt_diagnostics",
        gt_read=False)
