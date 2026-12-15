"""Require fixed five-view consensus evidence before changing a saved choice.

The extra views are reused observations, not held-out evidence. Ambiguous bands
are unavailable, not candidate-specific alternatives from which to pick a fit.
"""

import copy

import numpy as np

from . import evidence_fingerprint as fingerprint
from . import quantized_margin_selection as margin
from . import rgb_quantized_band_admission as admission
from .rgb_segment_cells import DEFAULTS as CELL_BUDGETS
from .rod_fixture_finite import canonical_hash

VERSION = "multiview-candidate-selection-1"
POLICY = dict(version=VERSION, original_view_count=5,
    bands="one_unique_exact_raw_band_identity_in_every_saved_assignment_at_the_same_view_row",
    ambiguous_or_missing_assignment_band="exclude_row_without_candidate_specific_band_selection",
    switch="every_original_view_has_consensus_rows_and_all_view_metrics_nonworsening_and_one_nonanchor_view_strictly_improves",
    view_metrics=["contradicted_rows", "maximum_normalized_center_residual", "equal_row_center_rms"],
    residual="absolute_center_residual_divided_by_original_halfwidth_plus_declared_quantization",
    raw_leading_rank="challenger_original_anchor_max_excess_then_excess_rms_not_lexicographically_worse",
    finite_guard="unchanged_quantized_margin_selection_finite_guard",
    exact_tie="retain_legacy_selected_candidate", unavailable_evidence="retain_exact_legacy_graph",
    unresolved_projection="retain_exact_legacy_graph", illegal_inputs="raise",
    new_fits=0, new_geometry=False, new_annotations=0,
    new_numeric_tolerances=0, empirical_threshold_fitting=False,
    training_rmse_ranked=False, candidate_specific_band_selection=False,
    reused_views_are_held_out=False, finite_identity_proven=False, gt_used=False)


def input_binding(parent_graph, candidate_pair, context, legacy_graph):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(parent_graph), candidate_pair_sha256=canonical_hash(candidate_pair),
        legacy_graph_sha256=canonical_hash(legacy_graph),
        context_fingerprint_version=fingerprint.VERSION,
        context_content_fingerprint=fingerprint.context_fingerprint(context))


def consensus_bands(context):
    """Select bands once from saved memberships, before looking at either axis."""
    views, frames, memberships = context["views"], context["raw_frames"], context["row_members"]
    association = context["association"]
    if (len(views) != POLICY["original_view_count"] or len(frames) != len(views)
            or len(memberships) != len(views) or association["fallback_to_raw_union"]
            or len({view["view_id"] for view in views}) != len(views)
            or [frame["view_id"] for frame in frames] != [view["view_id"] for view in views]):
        raise ValueError("Five ordered distinct original views and complete saved same-chain context required")
    assignments = association["assignments"]
    if any(len(assignment) != len(views) for assignment in assignments):
        raise ValueError("Saved assignment must specify every original view")
    bands, inventory, work = [], [], 0
    for vi, (view, frame, members) in enumerate(zip(views, frames, memberships)):
        members = np.asarray(members)
        left, right = np.asarray(view["left"]), np.asarray(view["right"])
        if (left.ndim != 2 or right.shape != left.shape or members.dtype != np.bool_
                or members.ndim != 3 or members.shape[:2] != left.shape
                or frame["observations"]["pixel_convention"] != admission.POLICY["pixel_convention"]
                or list(frame["size_wh"]) != list(view["size_wh"])):
            raise ValueError("Original row arrays, image dimensions and pixel convention required")
        projection = np.asarray(view["K_index"]) @ np.asarray(view["world_to_camera_cv"])
        if projection.shape != (3, 4) or not np.isfinite(projection).all():
            raise ValueError("Finite original pinhole projection required")
        candidates_by_assignment = []
        for assignment in assignments:
            ids = np.asarray(assignment[vi])
            if len(ids) and (ids.ndim != 1 or ids.dtype.kind not in "iu"
                    or np.any(ids < 0) or np.any(ids >= members.shape[2])):
                raise ValueError("Saved assignment references invalid image-line indices")
            candidates_by_assignment.append(tuple(int(index) for index in ids))
        seen, rows = set(), []
        for raw_index, row in enumerate(frame["observations"]["rows"]):
            y, state = row["y"], row["status"]
            if type(y) is not int or not 0 <= y < len(left) or y in seen or state not in ("observed", "ambiguous", "unknown", "absent"):
                raise ValueError("Unique original integer rows and explicit states required")
            seen.add(y)
            if state in ("unknown", "absent"):
                rows.append(dict(row=y, status=state, admissible_band_identities=[]))
                continue
            raw = row["candidates"]
            if (state == "observed" and len(raw) != 1 or state == "ambiguous" and len(raw) < 2
                    or len(raw) > left.shape[1]):
                raise ValueError("Original row state and candidate capacity disagree")
            identities = []
            for slot, pair in enumerate(raw):
                a, b = pair["left_edge"]["x"], pair["right_edge"]["x"]
                q = admission._quantization(pair["quantization_half_width_px"])
                if not np.isfinite([a, b]).all() or a >= b or left[y, slot] != a or right[y, slot] != b:
                    raise ValueError("Original raw bands and restored measurement arrays differ")
                identities.append((float(a), float(b), q))
            allowed = []
            for ids in candidates_by_assignment:
                work += len(raw) * len(ids)
                if work > CELL_BUDGETS["maximum_membership_checks"]:
                    raise OverflowError("multiview_consensus_membership_budget_exceeded")
                present = np.any(members[y, :len(raw), ids], axis=0) if ids else np.zeros(len(raw), bool)
                allowed.append({identities[slot] for slot in np.flatnonzero(present)})
            union = set().union(*allowed) if allowed else set()
            consistent = bool(allowed) and all(len(values) == 1 for values in allowed) and len(union) == 1
            status = "consensus" if consistent else "missing_assignment_support" if not allowed or any(not values for values in allowed) else "ambiguous_band_identity"
            rows.append(dict(row=y, status=status, admissible_band_identities=sorted(union)))
            if consistent:
                a, b, q = next(iter(union))
                slots = [slot for slot, identity in enumerate(identities) if identity == (a, b, q)]
                bands.append(dict(view_id=view["view_id"], row=y, left=a, right=b,
                    projection=projection.copy(), quantization_half_width_px=q,
                    raw_row_index=raw_index, raw_candidate_indices=slots, rgb_sha256=frame["rgb_sha256"],
                    candidate_kinds=[raw[slot].get("candidate_kind", "resolved_double_edge") for slot in slots]))
        inventory.append(dict(view_id=view["view_id"], row_inventory=rows,
            consensus_rows=sum(row["status"] == "consensus" for row in rows),
            ambiguous_rows=sum(row["status"] == "ambiguous_band_identity" for row in rows),
            missing_assignment_rows=sum(row["status"] == "missing_assignment_support" for row in rows)))
    return dict(bands=bands, views=inventory, membership_checks=work,
        assignment_count=len(assignments), band_set_sha256=canonical_hash(bands),
        independent_of_candidate_axes=True)


def view_metrics(audit, view_ids):
    result = {}
    for view_id in view_ids:
        rows = [row for row in audit if row["view_id"] == view_id]
        unresolved = any(row["projected_x"] is None for row in rows)
        values = [abs(row["projected_x"]-(row["left"]+row["right"])/2.) /
                  ((row["right"]-row["left"])/2.+row["quantization_half_width_px"])
                  for row in rows if row["projected_x"] is not None]
        if values and not np.isfinite(values).all():
            raise ValueError("Nonfinite projected consensus residual")
        result[view_id] = dict(consensus_rows=len(rows), unresolved=unresolved or not rows,
            contradicted_rows=sum(row["state"] == "contradicted" for row in rows),
            maximum_normalized_center_residual=None if unresolved or not rows else float(max(values)),
            equal_row_center_rms=None if unresolved or not rows else float(np.sqrt(np.mean(np.square(values)))))
    return result


def decision(metrics, legacy_choice, anchor_views, raw_ranks, finite_passed):
    challenger = "seed" if legacy_choice == "original" else "original"
    checks, reasons, strict_other = [], [], False
    if not finite_passed:
        reasons.append("existing_finite_guard_failed")
    if tuple(raw_ranks[challenger][:2]) > tuple(raw_ranks[legacy_choice][:2]):
        reasons.append("original_anchor_raw_leading_rank_worse")
    for view_id, old in metrics[legacy_choice].items():
        new = metrics[challenger][view_id]
        available = not old["unresolved"] and not new["unresolved"]
        fields = POLICY["view_metrics"]
        weak = available and all(new[name] <= old[name] for name in fields)
        strict = available and any(new[name] < old[name] for name in fields)
        checks.append(dict(view_id=view_id, anchor_view=view_id in anchor_views,
            available=available, all_metrics_nonworsening=weak, some_metric_strictly_better=strict))
        if not available:
            reasons.append("missing_consensus_or_unresolved_projection:" + view_id)
        elif not weak:
            reasons.append("view_metric_regression:" + view_id)
        strict_other |= view_id not in anchor_views and strict and weak
    if not strict_other:
        reasons.append("no_strict_nonanchor_view_improvement")
    return dict(selected_candidate=legacy_choice if reasons else challenger,
        legacy_selected_candidate=legacy_choice, challenger_candidate=challenger,
        switched=not reasons, reasons=reasons, per_view_checks=checks)


def select_saved(parent_graph, candidate_pair, context, legacy_graph, *, binding):
    if binding != input_binding(parent_graph, candidate_pair, context, legacy_graph):
        raise ValueError("Frozen multiview candidate input binding differs")
    evidence = consensus_bands(context)
    anchor_bands = admission.quantized_foreground_bands(context)
    # This validates both summaries, exact old selection, original bands and
    # existing finite guard. Its proposed margin-based choice is not adopted.
    validated = margin.select_saved(parent_graph, candidate_pair, anchor_bands, legacy_graph)
    validation = validated["quantized_margin_selection"]
    view_ids = [view["view_id"] for view in context["views"]]
    anchor_views = {anchor["view_id"] for anchor in context["association"]["anchors"]}
    if not anchor_views <= set(view_ids) or len(anchor_views) < 2:
        raise ValueError("Original anchor views must belong to the five frozen views")
    auditable = len({band["view_id"] for band in evidence["bands"]}) >= 2
    audits, metrics = {}, {}
    for name, candidate in candidate_pair.items():
        audits[name] = admission.axis_band_audit(candidate["model"], evidence["bands"]) if auditable else []
        metrics[name] = view_metrics(audits[name], view_ids)
    note = decision(metrics, validation["legacy_selected_candidate"], anchor_views,
                    validation["ranks"], validation["finite_guard"]["passed"])
    choice = note["selected_candidate"]
    result = (margin._compact_graph(parent_graph, candidate_pair[choice],
              validation["candidate_audits"][choice], choice) if note["switched"] else copy.deepcopy(legacy_graph))
    result["multiview_candidate_selection"] = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        status="challenger_selected" if note["switched"] else "legacy_retained", decision=note,
        consensus_evidence=evidence, candidate_audits=audits, candidate_view_metrics=metrics,
        anchor_view_ids=sorted(anchor_views), original_validation=validation,
        ignored_margin_candidate=validation["selected_candidate"],
        selected_segments_sha256=canonical_hash(result["segments"]), fresh_fit_calls=0,
        original_band_audit_calls=2, consensus_band_audit_calls=2 if auditable else 0,
        scope="same-chain reused five-view infinite-axis consistency, not held-out or finite physical identity")
    if binding != input_binding(parent_graph, candidate_pair, context, legacy_graph):
        raise ValueError("Multiview selector mutated its frozen inputs")
    return result
