"""Couple measured row correspondences to a fixed-camera multiview line.

Every trajectory keeps its source supporting views. It may derive new image
candidates from the original raw pairs, but cannot erase an unresolved source.
The local TLS and multiview objectives differ; convergence is checked exactly,
not inferred from a monotone loss or from physical uniqueness.
"""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np

from .line_controls import LineFitDegenerate, fit_multiview_line
from .rod_all_assignment_association import assignment_key
from .rod_candidate_pool import _PackedRows
from .rod_fixed_point_association import _finite_number, _integer, _sha256, _validate_source
from .rod_multiview_candidates import _as_line, _line_x, _project_world_line, _validated_views
from .rod_self_consistent_pool import _candidate, _fit_tls, _points, _validate_pairs

VERSION = "joint-raw-row-association-1"
POLICY = dict(
    version=VERSION,
    source_scope="original_retained_cap8_assignment_fixed_points_only",
    derived_scope="new_raw_pair_candidates_from_original_observations_not_cap8_dictionary_rematching",
    supporting_views="each_source_original_supporting_views_fixed_no_addition_or_removal",
    fit="original_per_view_unweighted_orthogonal_TLS_then_extent_constrained_multiview_fit",
    support="original_nearest_raw_pair_per_row_inclusive_orthogonal_threshold_first_index_ties",
    convergence="exact_per_view_raw_pairs_under_both_3d_projection_and_local_TLS_support",
    final_reprojection_gate="original_nine_y_sample_median_horizontal_projection_to_TLS_threshold",
    deduplication="converged_exact_view_and_raw_pair_sets_only",
    candidates="append_derived_candidates_only_original_view_prefix_immutable",
    fallback="each_failed_source_original_full_hypothesis_unchanged",
    source_search_complete_preserved=True,
    normalization_complete_required_for_publication=True,
    monotonic_objective_claimed=False,
    global_optimum_claimed=False,
    physical_uniqueness_claimed=False,
    cylinder_model_used=False,
    seed_enumeration_performed=False,
    marks_or_truth_used=False,
)


def _pairs(matches):
    return tuple((int(m[0]), int(m[1])) for m in matches)


def _raw_key(supporting, pairs):
    return tuple((v, tuple(pairs[v])) for v in supporting)


def _support(packed, line, threshold):
    if packed is None:
        return []
    return packed.support(float(-line[1] / line[0]), float(-line[2] / line[0]), threshold)


def _support_failure(pairs, observations, minimum_rows, minimum_span):
    if len(pairs) < minimum_rows:
        return "insufficient_support"
    if np.ptp([observations["rows"][ri]["y"] for ri, _ in pairs]) < minimum_span:
        return "insufficient_y_span"
    return None


def _validate_observations(observations, views):
    if len(observations) != len(views):
        raise ValueError("Raw observations must match the ordered views")
    packed = []
    for observation in observations:
        rows = observation["rows"]
        ys = [_finite_number(row["y"], "raw row y") for row in rows]
        if any(b <= a for a, b in zip(ys, ys[1:])):
            raise ValueError("Raw row coordinates must be strictly increasing")
        for row in rows:
            for candidate in row["candidates"]:
                _finite_number(candidate["center_x"], "raw pair center")
                width = _finite_number(candidate["width"], "raw pair width")
                left = _finite_number(candidate["left_edge"]["x"], "left edge")
                right = _finite_number(candidate["right_edge"]["x"], "right edge")
                if width <= 0 or right <= left:
                    raise ValueError("Positive measured pair widths and ordered edges required")
        usable = [(i, row) for i, row in enumerate(rows) if row["candidates"]]
        packed.append(_PackedRows(usable) if usable else None)
    return packed


def _iterate(original, initial, supporting, views, observations, packed,
             image_config, extent_config, threshold, minimum_views, maximum_iterations, counts):
    """Return a recorded trajectory; invalid inputs have already been rejected."""
    current = dict(initial)
    seen = {_raw_key(supporting, current): 0}
    steps = []
    if len(supporting) < minimum_views:
        return dict(terminal_state="insufficient_support_views", steps=steps)
    for iteration in range(1, maximum_iterations + 1):
        step = dict(iteration=iteration, input_raw_assignment=_raw_key(supporting, current))
        steps.append(step)
        for v in supporting:
            failure = _support_failure(current[v], observations[v], image_config["minimum_rows"],
                                       image_config["minimum_y_span"])
            if failure:
                step.update(outcome=failure, failing_view=v)
                return dict(terminal_state=failure, steps=steps)
        local, projected_matches, projected_lines, residuals = {}, {}, {}, {}
        try:
            for v in supporting:
                counts["local_image_tls_calls"] += 1
                try:
                    slope, intercept = _fit_tls(_points(current[v], observations[v]))
                except ValueError as error:
                    if str(error) not in {"nonunique_orthogonal_line", "near_horizontal_line_outside_original_x_of_y_interface"}:
                        raise
                    raise LineFitDegenerate(str(error)) from error
                if not np.isfinite([slope, intercept]).all():
                    raise LineFitDegenerate("nonfinite_local_TLS")
                line = _as_line(slope, intercept)
                if not np.isfinite(line).all() or abs(line[0]) <= 1e-12:
                    raise LineFitDegenerate("unsupported_local_TLS_orientation")
                local[v] = dict(slope=slope, intercept=intercept, line=line,
                                row_matches=packed[v].support(slope, intercept, image_config["inlier_distance_px"]))
            step["local_fits"] = copy.deepcopy(local)
            counts["multiview_fit_calls"] += 1
            model = fit_multiview_line(
                [local[v]["line"] for v in supporting],
                [views[v]["K_index"] for v in supporting],
                [views[v]["world_to_camera_cv"] for v in supporting],
                min_second_to_first_ratio=extent_config["minimum_second_to_first_plane_ratio"],
                min_direction_gap_ratio=extent_config["minimum_direction_gap_ratio"],
            )
            if not all(np.isfinite(np.asarray(model[name], float)).all() for name in ("anchor", "direction")):
                raise LineFitDegenerate("nonfinite_multiview_model")
            step["model"] = copy.deepcopy(model)
            for v in supporting:
                projected = _project_world_line(model, views[v])
                if not np.isfinite(projected).all():
                    raise LineFitDegenerate("nonfinite_projection")
                if abs(projected[0]) <= 1e-12:
                    raise LineFitDegenerate("unsupported_normalized_projection_orientation")
                projected_lines[v] = projected
                projected_matches[v] = _support(packed[v], projected, image_config["inlier_distance_px"])
                ys = np.linspace(*views[v]["y_range"], 9)
                residuals[v] = float(np.median(np.abs(_line_x(projected, ys) - _line_x(local[v]["line"], ys))))
                if not np.isfinite(residuals[v]):
                    raise LineFitDegenerate("nonfinite_reprojection_residual")
        except (LineFitDegenerate, np.linalg.LinAlgError, FloatingPointError) as error:
            step.update(outcome="degenerate", error_type=type(error).__name__, error=str(error))
            return dict(terminal_state="degenerate", steps=steps)
        following = {v: _pairs(projected_matches[v]) for v in supporting}
        next_key = _raw_key(supporting, following)
        step.update(output_raw_assignment=next_key, projected_lines=copy.deepcopy(projected_lines),
                    projected_matches=copy.deepcopy(projected_matches), reprojection_residuals_px=residuals)
        for v in supporting:
            failure = _support_failure(following[v], observations[v], image_config["minimum_rows"],
                                       image_config["minimum_y_span"])
            if failure:
                step.update(outcome=failure, failing_view=v)
                return dict(terminal_state=failure, steps=steps)
        if next_key == _raw_key(supporting, current):
            mismatched = [v for v in supporting if _pairs(local[v]["row_matches"]) != current[v]]
            if mismatched:
                step.update(outcome="image_fixed_point_mismatch", failing_views=mismatched)
                return dict(terminal_state="image_fixed_point_mismatch", steps=steps)
            failed_residuals = [v for v in supporting if residuals[v] > threshold]
            if failed_residuals:
                step.update(outcome="reprojection_threshold_exceeded", failing_views=failed_residuals)
                return dict(terminal_state="reprojection_threshold_exceeded", steps=steps)
            step["outcome"] = "fixed_point"
            return dict(terminal_state="fixed_point", steps=steps, model=model, raw_assignment=next_key,
                        candidates={v: _candidate(local[v], observations[v]) for v in supporting},
                        projected_lines=projected_lines, residuals=residuals)
        if next_key in seen:
            step.update(outcome="cycle", repeated_assignment_iteration=seen[next_key])
            return dict(terminal_state="cycle", steps=steps)
        seen[next_key] = iteration
        current = following
        step["outcome"] = "continue" if iteration < maximum_iterations else "iteration_budget_exhausted"
    return dict(terminal_state="iteration_budget_exhausted", steps=steps)


def refine_association(source, views, observations, association_config, extent_config,
                       image_config, maximum_iterations=32):
    """Return the append-only family and an independent audit for every source."""
    maximum_iterations = _integer(maximum_iterations, "maximum_iterations", 1)
    _validated_views(views)
    minimum = _integer(association_config["minimum_support_views"], "minimum_support_views", 3)
    extent_minimum = _integer(extent_config["minimum_fit_views"], "minimum_fit_views", 4)
    if max(minimum, extent_minimum) > len(views):
        raise ValueError("Minimum supporting view requirement exceeds the bound views")
    threshold = _finite_number(association_config["reprojection_threshold_px"], "reprojection_threshold_px")
    distance = _finite_number(image_config["inlier_distance_px"], "inlier_distance_px")
    span = _finite_number(image_config["minimum_y_span"], "minimum_y_span")
    _integer(image_config["minimum_rows"], "minimum_rows", 2)
    plane = _finite_number(extent_config["minimum_second_to_first_plane_ratio"], "minimum_second_to_first_plane_ratio")
    gap = _finite_number(extent_config["minimum_direction_gap_ratio"], "minimum_direction_gap_ratio")
    if threshold < 0 or distance <= 0 or span <= 0 or not 0 < plane < 1 or not 0 <= gap < 1:
        raise ValueError("Invalid original image/association/extent policies")
    if not isinstance(source["search_complete"], bool) or not isinstance(source["alternatives"], list):
        raise ValueError("Explicit source completion and retained alternatives required")
    if source["selected"] is None and source["alternatives"]:
        raise ValueError("Alternatives require a selected source")
    sources = ([source["selected"]] if source["selected"] is not None else []) + source["alternatives"]
    keys = [_validate_source(h, views, minimum, threshold) for h in sources]
    if len(set(keys)) != len(keys):
        raise ValueError("Source retained assignments must be distinct")
    packed = _validate_observations(observations, views)
    initial_pairs = []
    for original in sources:
        pairs = {}
        for v in original["supporting_views"]:
            candidate = views[v]["candidates"][original["matches"][v]["candidate_index"]]
            if any(len(m) != 3 for m in candidate["row_matches"]):
                raise ValueError("Original row matches must contain index/index/residual triples")
            pairs[v] = _validate_pairs([m[:2] for m in candidate["row_matches"]], observations[v])
            slope = _finite_number(candidate["slope"], "source image slope")
            intercept = _finite_number(candidate["intercept"], "source image intercept")
            if not np.array_equal(candidate["line"], _as_line(slope, intercept)):
                raise ValueError("Source image line is detached from its slope and intercept")
            actual = packed[v].support(slope, intercept, distance) if packed[v] is not None else []
            if _pairs(actual) != pairs[v]:
                raise ValueError("Source image candidate is detached from its original raw support")
        initial_pairs.append(pairs)
    input_sha256 = _sha256(dict(source=source, views=views, observations=observations,
        association_config=association_config, extent_config=extent_config, image_config=image_config,
        maximum_iterations=maximum_iterations, policy=POLICY))
    output_views = copy.deepcopy(views)
    original_prefix_sha256 = [_sha256(v["candidates"]) for v in views]
    appended = [dict() for _ in views]
    retained, trajectories, lineage, converged_outputs = [], [], [], {}
    counts = Counter(local_image_tls_calls=0, multiview_fit_calls=0)
    fallback_reasons = Counter()
    converged_count = 0
    for ordinal, (original, initial) in enumerate(zip(sources, initial_pairs)):
        supporting = list(original["supporting_views"])
        result = _iterate(original, initial, supporting, views, observations, packed, image_config,
                          extent_config, threshold, max(minimum, extent_minimum), maximum_iterations, counts)
        converged = result["terminal_state"] == "fixed_point"
        if converged:
            converged_count += 1
            final_key = result["raw_assignment"]
            matches = [dict(candidate_index=None, residual_px=None, projected_line=None,
                            state="outside_frozen_support") for _ in views]
            for v, pairs in final_key:
                candidate = result["candidates"][v]
                candidate_sha256 = _sha256(candidate)
                if pairs not in appended[v]:
                    index = len(output_views[v]["candidates"])
                    output_views[v]["candidates"].append(copy.deepcopy(candidate))
                    appended[v][pairs] = (index, candidate_sha256)
                index, prior_hash = appended[v][pairs]
                if prior_hash != candidate_sha256:
                    raise RuntimeError("Equal raw pairs produced different derived image candidates")
                matches[v] = dict(candidate_index=index, residual_px=result["residuals"][v],
                                  projected_line=result["projected_lines"][v])
            terminal = {**copy.deepcopy(original), "model": result["model"], "matches": matches,
                        "supporting_views": supporting, "support_view_count": len(supporting),
                        "residual_median_px": float(np.median(list(result["residuals"].values()))),
                        "final_fit_views": supporting,
                        "final_fit_candidate_indices": [matches[v]["candidate_index"] for v in supporting],
                        "final_fit_raw_assignment": final_key}
            output_ordinal = converged_outputs.get(final_key)
            if output_ordinal is None:
                output_ordinal = len(retained)
                converged_outputs[final_key] = output_ordinal
                retained.append(terminal)
        else:
            fallback_reasons[result["terminal_state"]] += 1
            final_key = _raw_key(supporting, initial)
            terminal = copy.deepcopy(original)
            output_ordinal = len(retained)
            retained.append(terminal)
        source_hash = _sha256(original)
        entry = dict(source_ordinal=ordinal, source_sha256=source_hash, output_ordinal=output_ordinal,
                     terminal_state=result["terminal_state"], normalization_complete=converged,
                     initial_raw_assignment=_raw_key(supporting, initial), final_raw_assignment=final_key)
        lineage.append(entry)
        trajectories.append(dict(**copy.deepcopy(entry), source_hypothesis=copy.deepcopy(original),
                                 terminal_hypothesis=copy.deepcopy(terminal), steps=result["steps"]))
    complete = converged_count == len(sources)
    association = copy.deepcopy(source)
    state = ("ambiguous" if not source["search_complete"] or not complete or len(retained) > 1 else
             "accepted" if retained else "rejected")
    reason = ("search_budget_exhausted" if not source["search_complete"] else
              "joint_raw_normalization_incomplete" if not complete else
              "multiple_joint_raw_fixed_points_require_identity" if len(retained) > 1 else
              "one_joint_raw_fixed_point" if retained else "no_retained_assignment_sources")
    association.update(state=state, reason=reason, selected=retained[0] if retained else None,
        alternatives=retained[1:], normalization_complete=complete,
        distinct_assignment_count=len({assignment_key(h) for h in retained}),
        retained_hypothesis_count=len(retained), source_retention_policy=copy.deepcopy(source.get("retention_policy")),
        retention_policy=copy.deepcopy(POLICY), normalization_input_sha256=input_sha256)
    appended_counts = [len(items) for items in appended]
    counts.update(source_count=len(sources), converged_source_count=converged_count,
        fallback_source_count=len(sources) - converged_count, output_hypothesis_count=len(retained),
        converged_assignment_count=len(converged_outputs), converged_alias_count=converged_count-len(converged_outputs),
        appended_candidate_count=sum(appended_counts))
    return dict(association=association, views=output_views, trajectories=trajectories, lineage=lineage,
        counts={**dict(counts), "fallback_reasons": dict(fallback_reasons), "appended_candidates_by_view": appended_counts},
        normalization_complete=complete, input_sha256=input_sha256, source_sha256=_sha256(source),
        original_view_prefix_sha256=original_prefix_sha256, output_views_sha256=_sha256(output_views),
        maximum_iterations=maximum_iterations, policy=copy.deepcopy(POLICY))
