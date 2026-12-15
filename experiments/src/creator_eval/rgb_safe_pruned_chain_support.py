"""All original pair seeds with a necessary stroke-match gate before full matching.

For each marked view, a final positive assignment must contain a candidate that
matches the proposal AND supports every mark in that view. Rejecting a proposal
without such a candidate cannot remove a positive assignment. No seed is removed
on the basis of its own image-line membership. This preserves final positive
assignments when both searches complete, not unconditioned audits or old budget
failure behavior. Enumeration and full matching have separate explicit limits.
"""

from itertools import combinations

import numpy as np

from . import rgb_chain_support as chain
from .rgb_candidate_readout import support_views
from .rgb_stroke_chain_support import condition_stroke_context
from .rgb_stroke_seeded_chain_support import select_seed_indices
from .rod_fixture_finite import canonical_hash

VERSION = "stroke-safe-pruned-pair-1"
EXECUTION_DEFAULTS = dict(maximum_enumerated_pairs=1000000, maximum_full_match_pairs=500000)
SCOPE = ("All original nondegenerate pair-plane seeds with a necessary all-stroke-match gate; "
         "final positive assignments equivalent to sufficiently budgeted original search on completion")


def execution_limits(policy=None):
    value = dict(EXECUTION_DEFAULTS if policy is None else policy)
    if set(value) != set(EXECUTION_DEFAULTS) or any(type(v) is not int or v < 1 for v in value.values()):
        raise ValueError("Complete positive integer enumeration/full-match budgets required")
    return value


def associate_pruned(lines, projections, ys, policy, supported_indices, marked_view_indices,
                     execution_policy=None):
    """Exhaust the original seeds; only survivors incur full-pool matching."""
    p, limits = chain._policy(policy), execution_limits(execution_policy)
    if not len(lines) == len(projections) == len(ys) == len(supported_indices):
        raise ValueError("Matching pools, projections, sample rows and supported indices required")
    marked = sorted(marked_view_indices)
    if (len(marked) < 2 or len(set(marked)) != len(marked)
            or any(type(v) is not int or not 0 <= v < len(lines) for v in marked)):
        raise ValueError("At least two distinct in-range marked views required")
    supported = []
    for ids, pool in zip(supported_indices, lines):
        if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < len(pool) for i in ids):
            raise ValueError("Unique in-range supported candidate indices required")
        supported.append(np.asarray(sorted(ids), dtype=int))
    counts = list(map(len, lines))
    pair_count = sum(counts[a]*counts[b] for a, b in combinations(range(len(lines)), 2))
    stats = dict(policy=p, execution_policy=limits, scope=SCOPE, proposal_version=VERSION,
        pool_counts=counts, raw_pair_count=pair_count, pair_count=pair_count,
        supported_counts=list(map(len, supported)), supported_indices=[s.tolist() for s in supported],
        marked_view_indices=marked, attempted_pairs=0, nondegenerate_pairs=0,
        gate_rejected_pairs=0, full_match_pairs=0, gate_view_projections=0, full_view_projections=0,
        gate_candidate_tests_upper_bound=0, full_matching_proposal_views=0,
        feasible_pairs=0, chain_count=0, search_complete=False, fallback_to_raw_union=True,
        target_identity_confirmed=False, all_original_seed_pairs_enumerated=False,
        positive_assignment_equivalence_on_completion=True,
        equivalent_unconditioned_audit=False, equivalent_legacy_budget_behavior=False,
        legacy_maximum_pairs_is_reference_only=True,
        chain_budget_scope="unique unconditioned signatures of gate survivors")
    if pair_count > limits["maximum_enumerated_pairs"]:
        return dict(**stats, reason="enumeration_budget_exceeded", assignments=[])
    planes = []
    for pool, projection in zip(lines, projections):
        values = pool @ projection
        norms = np.linalg.norm(values[:, :3], axis=1)
        if np.any(norms <= 1e-12) or not np.isfinite(values).all():
            raise ValueError("Finite nondegenerate image backprojection planes required")
        planes.append(values/norms[:, None])
    signatures = set()
    for a, b in combinations(range(len(lines)), 2):
        total = counts[a]*counts[b]
        for offset in range(0, total, p["batch_size"]):
            flat = np.arange(offset, min(total, offset+p["batch_size"]))
            first, second = planes[a][flat//counts[b]], planes[b][flat % counts[b]]
            stats["attempted_pairs"] += len(flat)
            cross = np.cross(first[:, :3], second[:, :3])
            sine = np.linalg.norm(cross, axis=1)
            keep = sine >= p["minimum_plane_sine"]
            first, second, cross, sine = first[keep], second[keep], cross[keep], sine[keep]
            stats["nondegenerate_pairs"] += len(first)
            if not len(first):
                continue
            cosine = np.sum(first[:, :3]*second[:, :3], axis=1)
            denominator = sine*sine
            alpha = (-first[:, 3]+cosine*second[:, 3])/denominator
            beta = (-second[:, 3]+cosine*first[:, 3])/denominator
            points = alpha[:, None]*first[:, :3]+beta[:, None]*second[:, :3]
            directions = cross/sine[:, None]
            projected_cache = {}

            def project(view):
                # Preserve the original batch shape and expression, including
                # for proposals later rejected, avoiding a changed GEMM shape.
                if view not in projected_cache:
                    projection = projections[view]
                    projected_cache[view] = np.cross(
                        points @ projection[:, :3].T+projection[:, 3], directions @ projection[:, :3].T)
                return projected_cache[view]

            active = np.arange(len(first))
            for view in marked:
                if not len(active):
                    break
                if not len(supported[view]):
                    active = active[:0]
                    break
                if view not in projected_cache:
                    stats["gate_view_projections"] += len(first)
                stats["gate_candidate_tests_upper_bound"] += len(active)*len(supported[view])
                matches = chain._matching_candidates(project(view)[active], lines[view][supported[view]],
                    ys[view], p["reprojection_threshold_px"])
                active = active[np.asarray([bool(ids) for ids in matches])]
            stats["gate_rejected_pairs"] += len(first)-len(active)
            if stats["full_match_pairs"]+len(active) > limits["maximum_full_match_pairs"]:
                return dict(**stats, reason="full_match_budget_exceeded", assignments=[])
            if not len(active):
                continue
            stats["full_match_pairs"] += len(active)
            matches = []
            for view, (pool, sample_y) in enumerate(zip(lines, ys)):
                if view not in projected_cache:
                    stats["full_view_projections"] += len(first)
                stats["full_matching_proposal_views"] += len(active)
                matches.append(chain._matching_candidates(project(view)[active], pool, sample_y,
                    p["reprojection_threshold_px"]))
            for index in range(len(active)):
                signature = tuple(tuple(view[index]) for view in matches)
                if sum(bool(ids) for ids in signature) >= p["minimum_chain_views"]:
                    stats["feasible_pairs"] += 1
                    signatures.add(signature)
                    if len(signatures) > p["maximum_chains"]:
                        stats["chain_count"] = len(signatures)
                        return dict(**stats, reason="chain_budget_exceeded", assignments=[])
    assignments = sorted(signatures)
    stats.update(chain_count=len(assignments), search_complete=True, fallback_to_raw_union=False,
        all_original_seed_pairs_enumerated=True)
    return dict(**stats, reason="all_pair_seeds_exhausted_with_necessary_stroke_gate", assignments=assignments)


def build_context(evidence, cameras, anchors, policy=None, execution_policy=None):
    p = chain._policy(policy)
    if len(evidence) != len(cameras):
        raise ValueError("Matching original evidence and cameras required")
    views = support_views(evidence, cameras)
    if p["minimum_chain_views"] > len(views):
        raise ValueError("Enough distinct views required")
    lines, projections, ys, rows = [], [], [], []
    for frame, view in zip(evidence, views):
        if (canonical_hash(frame["observations"]) != frame["observation_sha256"]
                or canonical_hash(frame["pool"]) != frame["pool_sha256"]):
            raise ValueError("Unchanged original observation and pool identities required")
        values = np.asarray([item["line"] for item in frame["pool"]["candidates"]], float).reshape(-1, 3)
        norms = np.linalg.norm(values[:, :2], axis=1)
        if not np.isfinite(values).all() or np.any(norms <= 1e-12) or np.any(np.abs(values[:, 0]) <= 1e-10*norms):
            raise ValueError("Finite nonhorizontal image lines required")
        values = values/norms[:, None]
        guide = np.asarray(frame["guide_xyxy"], float)
        if guide.shape != (2, 2) or not np.isfinite(guide).all() or guide[1, 1] <= guide[0, 1]:
            raise ValueError("Finite increasing-y search interval required")
        lines.append(values)
        projections.append(view["K_index"] @ view["world_to_camera_cv"])
        ys.append(np.linspace(guide[0, 1], guide[1, 1], 9))
        rows.append(chain._row_members(frame, values, view, p["row_inlier_distance_px"]))
    # Reuse the membership helper only, never yesterday's seed-family restriction.
    supported, audits = select_seed_indices(evidence, views, rows, anchors)
    marked = [i for i, audit in enumerate(audits) if audit["marked"]]
    association = associate_pruned(lines, projections, ys, p, supported, marked, execution_policy)
    association.update(stroke_gate_audit=audits, original_evidence_unchanged=True,
        matching_uses_full_original_pools=True, seed_marks_used_as_3d_correspondences=False,
        assignment_sha256=canonical_hash(association["assignments"]),
        evidence_sha256=canonical_hash(evidence), cameras_sha256=canonical_hash(cameras))
    context = dict(views=views, row_members=rows, association=association, sha256=canonical_hash(association))
    return condition_stroke_context(context, evidence, cameras, anchors)
