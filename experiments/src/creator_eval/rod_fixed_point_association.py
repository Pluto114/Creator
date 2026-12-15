"""Refine the retained assignment family without enumerating new seeds.

The plane fit and nine-row image matcher optimize different quantities. This is
a bounded deterministic fixed-point search, not a monotone optimizer or a proof
of physical uniqueness. Every failed trajectory retains its original hypothesis.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter

import numpy as np

from .line_controls import LineFitDegenerate
from .rod_all_assignment_association import assignment_key
from .rod_candidate_association import _CachedViewMatcher
from .rod_cylinder_gate import refit_hypothesis
from .rod_multiview_candidates import _validated_views

VERSION = "retained-assignment-fixed-point-1"
POLICY = dict(
    version=VERSION,
    scope="fixed_points_of_the_original_retained_assignment_sources_and_image_pools",
    fit="all_current_supporting_image_lines_with_original_extent_degeneracy_policy",
    matching="original_cached_nine_y_samples_median_horizontal_residual_first_index_ties",
    support="original_inclusive_reprojection_threshold_and_minimum_support_views",
    convergence="exact_supporting_view_and_candidate_index_assignment",
    deduplication="exact_final_assignment_of_converged_sources_only",
    fallback="preserve_each_original_hypothesis_without_modification",
    support_shrink="any_previously_supporting_view_lost_requires_original_fallback",
    source_search_complete_preserved=True,
    monotonic_objective_claimed=False,
    global_optimum_claimed=False,
    physical_uniqueness_claimed=False,
    seed_enumeration_performed=False,
    downstream_cylinder_trim_fixed_point_claimed=False,
    marks_or_truth_used=False,
)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Unsupported input binding type: " + type(value).__name__)


def _sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False, default=_json_value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))
    return int(value)


def _finite_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
        raise ValueError(name + " must be a finite number")
    return float(value)


def _validate_source(hypothesis, views, minimum_support, threshold):
    if not isinstance(hypothesis, dict):
        raise ValueError("Every source hypothesis must be a mapping")
    if len(hypothesis["matches"]) != len(views):
        raise ValueError("One source match per ordered view required")
    key = assignment_key(hypothesis)
    indices = hypothesis["supporting_views"]
    if list(indices) != sorted(indices):
        raise ValueError("Source supporting views must retain canonical ascending order")
    if len(key) < minimum_support:
        raise ValueError("Source does not satisfy the original minimum support")
    if _integer(hypothesis["support_view_count"], "support_view_count") != len(key):
        raise ValueError("Source support count does not match its assignment")
    for name in ("anchor", "direction"):
        vector = np.asarray(hypothesis["model"][name], float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Source model requires finite 3D " + name)
    if np.linalg.norm(hypothesis["model"]["direction"]) <= 1e-12:
        raise ValueError("Source model direction cannot be zero")
    supported = []
    for i, (match, view) in enumerate(zip(hypothesis["matches"], views)):
        candidate = match["candidate_index"]
        residual = match["residual_px"]
        if candidate is None:
            if view["candidates"] or residual is not None:
                raise ValueError("Only an empty candidate pool can have an empty source match")
            continue
        candidate = _integer(candidate, "source candidate index")
        if candidate >= len(view["candidates"]):
            raise ValueError("Source candidate index is outside its bound image pool")
        residual = _finite_number(residual, "source match residual")
        if residual < 0:
            raise ValueError("Source match residual cannot be negative")
        if residual <= threshold:
            supported.append(i)
    if supported != list(indices):
        raise ValueError("Source support differs from its original thresholded matches")
    if "source_fit_views" in hypothesis or "source_candidate_indices" in hypothesis:
        fit_views = hypothesis["source_fit_views"]
        candidates = hypothesis["source_candidate_indices"]
        if len(fit_views) < 3 or len(fit_views) != len(candidates):
            raise ValueError("Source seed provenance requires matching view and candidate indices")
        checked = [_integer(v, "source fit view") for v in fit_views]
        if len(set(checked)) != len(checked) or any(v >= len(views) for v in checked):
            raise ValueError("Source seed views must be unique and inside the bound views")
        for v, c in zip(checked, candidates):
            if _integer(c, "source seed candidate") >= len(views[v]["candidates"]):
                raise ValueError("Source seed candidate is outside its bound image pool")
    return key


def refine_association(source, views, association_config, extent_config, maximum_iterations=32):
    """Return an association plus per-source trajectories and source/output lineage.

    ``search_complete`` is copied from seed enumeration; ``normalization_complete``
    separately records whether every retained source reached a fixed point. Input
    binding hashes include the full ordered views/candidates, original association,
    both configurations and iteration budget. No caller-owned object is mutated.
    """
    maximum_iterations = _integer(maximum_iterations, "maximum_iterations", 1)
    _validated_views(views)
    minimum = _integer(association_config["minimum_support_views"], "minimum_support_views", 3)
    if minimum > len(views):
        raise ValueError("Minimum support exceeds the number of bound views")
    threshold = _finite_number(association_config["reprojection_threshold_px"], "reprojection_threshold_px")
    if threshold < 0:
        raise ValueError("Reprojection threshold cannot be negative")
    plane_ratio = _finite_number(extent_config["minimum_second_to_first_plane_ratio"], "minimum_second_to_first_plane_ratio")
    gap_ratio = _finite_number(extent_config["minimum_direction_gap_ratio"], "minimum_direction_gap_ratio")
    if not 0 < plane_ratio < 1 or not 0 <= gap_ratio < 1:
        raise ValueError("Invalid extent degeneracy policy")
    if not isinstance(source["search_complete"], bool):
        raise ValueError("Source search_complete must be an explicit boolean")
    if not isinstance(source["alternatives"], list):
        raise ValueError("Source alternatives must be a list")
    if source["selected"] is None and source["alternatives"]:
        raise ValueError("Alternatives require a selected source hypothesis")
    sources = ([source["selected"]] if source["selected"] is not None else []) + source["alternatives"]
    keys = [_validate_source(h, views, minimum, threshold) for h in sources]
    if len(set(keys)) != len(keys):
        raise ValueError("Original retained assignment sources must be distinct")
    input_sha256 = _sha256(dict(source=source, views=views, association_config=association_config,
                               extent_config=extent_config, maximum_iterations=maximum_iterations,
                               policy=POLICY))
    matchers = [_CachedViewMatcher(view) for view in views]
    trajectories, lineage, retained, converged_outputs = [], [], [], {}
    fallback_reasons = Counter()
    fit_attempts = converged_count = 0
    for ordinal, (original, initial_key) in enumerate(zip(sources, keys)):
        current = copy.deepcopy(original)
        current_key = initial_key
        seen = {current_key: 0}
        trajectory = dict(source_ordinal=ordinal, source_sha256=_sha256(original),
                          source_hypothesis=copy.deepcopy(original), initial_assignment=initial_key, steps=[])
        terminal_state = "iteration_budget_exhausted"
        for iteration in range(1, maximum_iterations + 1):
            step = dict(iteration=iteration, fit_assignment=current_key)
            trajectory["steps"].append(step)
            fit_attempts += 1
            try:
                fitted = refit_hypothesis(current, views, extent_config)
                model = fitted["model"]
                if not all(np.isfinite(np.asarray(model[name], float)).all() for name in ("anchor", "direction")):
                    raise LineFitDegenerate("nonfinite_refit_model")
                step["model"] = copy.deepcopy(model)
                matches = [matcher.match(model) for matcher in matchers]
                if any(m["residual_px"] is not None and not np.isfinite(m["residual_px"]) for m in matches):
                    raise LineFitDegenerate("nonfinite_rematch_residual")
            except (LineFitDegenerate, np.linalg.LinAlgError, FloatingPointError) as error:
                terminal_state = "degenerate"
                step.update(outcome=terminal_state, error_type=type(error).__name__, error=str(error))
                break
            supporting = [i for i, match in enumerate(matches)
                          if match["residual_px"] is not None and match["residual_px"] <= threshold]
            next_hypothesis = {**fitted, "matches": matches, "supporting_views": supporting,
                               "support_view_count": len(supporting)}
            next_key = assignment_key(next_hypothesis)
            step.update(matches=copy.deepcopy(matches), next_assignment=next_key,
                        supporting_views=supporting)
            if len(supporting) < minimum:
                terminal_state = "insufficient_support"
            elif not set(current["supporting_views"]).issubset(supporting):
                terminal_state = "support_shrink"
            elif next_key == current_key:
                terminal_state = "fixed_point"
                next_hypothesis.update(
                    residual_median_px=float(np.median([matches[i]["residual_px"] for i in supporting])),
                    final_fit_views=[v for v, _ in current_key],
                    final_fit_candidate_indices=[c for _, c in current_key],
                )
                current = next_hypothesis
            elif next_key in seen:
                terminal_state = "cycle"
                step["repeated_assignment_iteration"] = seen[next_key]
            else:
                seen[next_key] = iteration
                current, current_key = next_hypothesis, next_key
                step["outcome"] = "continue" if iteration < maximum_iterations else "iteration_budget_exhausted"
                continue
            step["outcome"] = terminal_state
            break
        converged = terminal_state == "fixed_point"
        terminal = current if converged else copy.deepcopy(original)
        final_key = assignment_key(terminal)
        if converged:
            converged_count += 1
            output_ordinal = converged_outputs.get(final_key)
            if output_ordinal is None:
                output_ordinal = len(retained)
                converged_outputs[final_key] = output_ordinal
                retained.append(terminal)
        else:
            fallback_reasons[terminal_state] += 1
            output_ordinal = len(retained)
            retained.append(terminal)
        trajectory.update(terminal_state=terminal_state, normalization_complete=converged,
                          terminal_hypothesis=copy.deepcopy(terminal), final_assignment=final_key,
                          output_ordinal=output_ordinal)
        trajectories.append(trajectory)
        lineage.append(dict(source_ordinal=ordinal, source_sha256=trajectory["source_sha256"],
                            output_ordinal=output_ordinal, terminal_state=terminal_state,
                            normalization_complete=converged,
                            initial_assignment=initial_key, final_assignment=final_key))
    complete = converged_count == len(sources)
    association = copy.deepcopy(source)
    state = ("ambiguous" if not source["search_complete"] or not complete or len(retained) > 1
             else "accepted" if retained else "rejected")
    reason = ("search_budget_exhausted" if not source["search_complete"] else
              "assignment_normalization_incomplete" if not complete else
              "multiple_retained_assignments_require_identity" if len(retained) > 1 else
              "one_fixed_point_assignment" if retained else "no_retained_assignment_sources")
    association.update(state=state, reason=reason, selected=retained[0] if retained else None,
                       alternatives=retained[1:], normalization_complete=complete,
                       distinct_assignment_count=len({assignment_key(h) for h in retained}),
                       retained_hypothesis_count=len(retained), retention_policy=copy.deepcopy(POLICY),
                       source_retention_policy=copy.deepcopy(source.get("retention_policy")),
                       normalization_input_sha256=input_sha256)
    counts = dict(source_count=len(sources), converged_source_count=converged_count,
                  fallback_source_count=len(sources) - converged_count,
                  output_hypothesis_count=len(retained), converged_assignment_count=len(converged_outputs),
                  converged_alias_count=converged_count - len(converged_outputs),
                  fit_attempt_count=fit_attempts, fallback_reasons=dict(fallback_reasons))
    return dict(association=association, trajectories=trajectories, lineage=lineage, counts=counts,
                normalization_complete=complete, input_sha256=input_sha256,
                source_sha256=_sha256(source), maximum_iterations=maximum_iterations,
                policy=copy.deepcopy(POLICY))
