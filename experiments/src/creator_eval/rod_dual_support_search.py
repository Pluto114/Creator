"""Bounded exact-state search under the existing local and projected updates.

This diagnostic generator never publishes or replaces its original hypothesis.
Exhausting this two-operator reachable graph is not exhaustive image search,
physical uniqueness, a monotonic objective, or permission to discard a source.
"""

from __future__ import annotations

import copy
from collections import Counter, deque

import numpy as np

from . import rod_joint_raw_association as joint
from .rod_fixed_point_association import _finite_number, _integer, _sha256, _validate_source
from .rod_multiview_candidates import _as_line, _validated_views
from .rod_self_consistent_pool import _validate_pairs

VERSION = "dual-support-reachable-search-1"
POLICY = dict(
    version=VERSION,
    source_scope="one_supplied_original_hypothesis_preserved_unconditionally",
    state="exact_ordered_view_row_pair_indices",
    supporting_views="source_views_fixed_no_additions_or_removals",
    transition="immutable_joint_raw_one_step_local_TLS_and_3d_projection",
    expansion_order="breadth_first_projected_then_local_TLS",
    deduplication="exact_raw_state_only_including_fixed_view_indices",
    convergence="both_successor_states_equal_input_and_original_reprojection_gate_passes",
    degenerate_transition="retain_each_available_successor_even_if_other_transition_is_unavailable",
    discovery="all_reached_dual_fixed_points_retained_no_early_stop",
    budget="maximum_expanded_states_including_terminal_states",
    completion_scope="only_frontier_exhaustion_of_the_two_declared_updates",
    fallback="source_original_always_retained_no_publication_or_source_replacement",
    publication_allowed=False,
    full_image_search_complete_claimed=False,
    monotonic_objective_claimed=False,
    global_optimum_claimed=False,
    physical_uniqueness_claimed=False,
    marks_or_truth_used=False,
)


def _evaluate_state(state, source, views, observations, packed, image, extent,
                    threshold, minimum_views, counts):
    """Reuse immutable arithmetic once; its one-step budget is not BFS budget."""
    supporting = list(source["supporting_views"])
    result = joint._iterate(source, dict(state), supporting, views, observations, packed,
                            image, extent, threshold, minimum_views, 1, counts)
    step = result["steps"][0] if result["steps"] else None
    projected = step.get("output_raw_assignment") if step is not None else None
    local = None
    if step is not None and "local_fits" in step:
        local = joint._raw_key(supporting, {
            v: joint._pairs(step["local_fits"][v]["row_matches"]) for v in supporting})
    solution = None
    if result["terminal_state"] == "fixed_point":
        if local != state or projected != state:
            raise RuntimeError("Recorded fixed point does not satisfy both exact updates")
        solution = {key: copy.deepcopy(result[key]) for key in
                    ("raw_assignment", "model", "candidates", "projected_lines", "residuals")}
    return dict(local_raw_assignment=local, projected_raw_assignment=projected,
                solution=solution, one_step_terminal_state=result["terminal_state"],
                one_step_receipt=copy.deepcopy(step))


def _explore(initial, evaluate, maximum_expanded_states):
    """Pure deterministic graph traversal; evaluator errors deliberately escape."""
    queue = deque([initial])
    discovered = {initial: 0}
    nodes, solutions = [], []
    while queue and len(nodes) < maximum_expanded_states:
        state = queue.popleft()
        ordinal = discovered[state]
        evaluated = evaluate(state)
        edges = []
        for label, name in (("projected", "projected_raw_assignment"), ("local_tls", "local_raw_assignment")):
            successor = evaluated[name]
            if successor is None:
                edges.append(dict(operator=label, available=False, target_node_ordinal=None))
                continue
            fresh = successor not in discovered
            if fresh:
                discovered[successor] = len(discovered)
                queue.append(successor)
            edges.append(dict(operator=label, available=True, target_node_ordinal=discovered[successor],
                              newly_discovered=fresh))
        solution = evaluated["solution"]
        if solution is not None:
            solutions.append(dict(node_ordinal=ordinal, **copy.deepcopy(solution)))
        nodes.append(dict(node_ordinal=ordinal, raw_assignment=state, successors=edges,
                          **{k: v for k, v in evaluated.items() if k != "solution"}))
    return dict(nodes=nodes, solutions=solutions,
                frontier=[dict(node_ordinal=discovered[s], raw_assignment=s) for s in queue],
                search_complete=not queue, budget_exhausted=bool(queue),
                discovered_states=len(discovered), expanded_states=len(nodes))


def search_source(source_hypothesis, views, observations, association_config, extent_config,
                  image_config, *, maximum_expanded_states=32):
    """Return all discovered dual-fixed candidates and the untouched source.

    Expected geometric degeneracy is a recorded node outcome from the original
    evaluator. Other execution exceptions propagate; no exception is relabelled
    as successful search, ordinary parent retention, or a new accepted result.
    """
    maximum_expanded_states = _integer(maximum_expanded_states, "maximum_expanded_states", 1)
    _validated_views(views)
    minimum = _integer(association_config["minimum_support_views"], "minimum_support_views", 3)
    extent_minimum = _integer(extent_config["minimum_fit_views"], "minimum_fit_views", 4)
    if max(minimum, extent_minimum) > len(views):
        raise ValueError("Minimum supporting view requirement exceeds bound views")
    threshold = _finite_number(association_config["reprojection_threshold_px"], "reprojection_threshold_px")
    distance = _finite_number(image_config["inlier_distance_px"], "inlier_distance_px")
    span = _finite_number(image_config["minimum_y_span"], "minimum_y_span")
    _integer(image_config["minimum_rows"], "minimum_rows", 2)
    plane = _finite_number(extent_config["minimum_second_to_first_plane_ratio"], "minimum_second_to_first_plane_ratio")
    gap = _finite_number(extent_config["minimum_direction_gap_ratio"], "minimum_direction_gap_ratio")
    if threshold < 0 or distance <= 0 or span <= 0 or not 0 < plane < 1 or not 0 <= gap < 1:
        raise ValueError("Invalid original image/association/extent policies")
    _validate_source(source_hypothesis, views, minimum, threshold)
    packed = joint._validate_observations(observations, views)
    pairs = {}
    for v in source_hypothesis["supporting_views"]:
        candidate = views[v]["candidates"][source_hypothesis["matches"][v]["candidate_index"]]
        if any(len(m) != 3 for m in candidate["row_matches"]):
            raise ValueError("Original row matches require index/index/residual triples")
        pairs[v] = _validate_pairs([m[:2] for m in candidate["row_matches"]], observations[v])
        slope = _finite_number(candidate["slope"], "source image slope")
        intercept = _finite_number(candidate["intercept"], "source image intercept")
        if not np.array_equal(candidate["line"], _as_line(slope, intercept)):
            raise ValueError("Source line is detached from its slope/intercept")
        actual = packed[v].support(slope, intercept, distance) if packed[v] is not None else []
        if joint._pairs(actual) != pairs[v]:
            raise ValueError("Source candidate is detached from its original raw support")
    bound = dict(source=source_hypothesis, views=views, observations=observations,
                 association_config=association_config, extent_config=extent_config, image_config=image_config,
                 maximum_expanded_states=maximum_expanded_states, policy=POLICY)
    before = _sha256(bound)
    initial = joint._raw_key(source_hypothesis["supporting_views"], pairs)
    counts = Counter(local_image_tls_calls=0, multiview_fit_calls=0)
    result = _explore(initial, lambda state: _evaluate_state(
        state, source_hypothesis, views, observations, packed, image_config, extent_config,
        threshold, max(minimum, extent_minimum), counts), maximum_expanded_states)
    if _sha256(bound) != before:
        raise RuntimeError("Search mutated its bound input")
    counts.update(expanded_states=result["expanded_states"], discovered_states=result["discovered_states"],
                  solution_count=len(result["solutions"]), frontier_states=len(result["frontier"]))
    return dict(**result, source_original=copy.deepcopy(source_hypothesis), initial_raw_assignment=initial,
                input_binding=dict(input_sha256=before, source_sha256=_sha256(source_hypothesis),
                    views_sha256=_sha256(views), observations_sha256=_sha256(observations),
                    original_evaluator_version=joint.VERSION, original_evaluator_policy_sha256=_sha256(joint.POLICY)),
                counts=dict(counts), maximum_expanded_states=maximum_expanded_states,
                version=VERSION, policy=copy.deepcopy(POLICY), publication_allowed=False,
                gt_read=False)
