"""A narrower, explicitly named proposal family seeded by existing RGB strokes.

Only proposal seeds are restricted. Matching and measured row memberships use
the full original pools. This is NOT equivalent to exhaustively conditioning
all original pair seeds: an excluded seed can have supported matches elsewhere.
"""

from itertools import combinations

import numpy as np

from . import rgb_chain_support as chain
from .rgb_anchored_chain_support import _anchor_states
from .rgb_candidate_readout import support_views
from .rgb_stroke_chain_support import condition_stroke_context
from .rod_fixture_finite import canonical_hash
from .rod_foreground_identity import validate_anchors

VERSION = "stroke-seeded-pair-1"
SCOPE = "All nondegenerate cross-marked-view seeds supporting every mark in each seed view; not all original pair proposals"


def select_seed_indices(evidence, views, row_members, anchors):
    """Intersect supported (never unresolved) candidate sets across all marks."""
    identities = [dict(view_id=f["view_id"], rgb_sha256=f["rgb_sha256"], size_wh=f["size_wh"],
        K_index=v["K_index"], world_to_camera_cv=v["world_to_camera_cv"],
        y_range=[f["guide_xyxy"][0][1], f["guide_xyxy"][1][1]], candidates=f["pool"]["candidates"])
        for f, v in zip(evidence, views)]
    groups = {}
    for a in anchors:
        groups.setdefault(a["view_id"], []).append(a)
    if len(groups) < 2 or any(len(items) < 2 or len({float(a["xy"][1]) for a in items}) < 2
                              for items in groups.values()):
        raise ValueError("At least two distinct stroke rows in two independent marked views required")
    ordered = [groups[key] for key in sorted(groups)]
    for layer in range(max(map(len, ordered))):
        validate_anchors([items[min(layer, len(items)-1)] for items in ordered], identities)
    seeds, audits = [], []
    for frame, view, members in zip(evidence, views, row_members):
        marks = groups.get(frame["view_id"], [])
        accepted = np.ones(members.shape[2], bool) if marks else np.zeros(members.shape[2], bool)
        states = []
        for mark in marks:
            audit = _anchor_states(mark, view, members)
            accepted &= np.asarray(audit["candidate_states"]) == "supported"
            states.append(audit)
        ids = np.flatnonzero(accepted).tolist()
        seeds.append(ids)
        audits.append(dict(view_id=frame["view_id"], marked=bool(marks),
            full_pool_count=members.shape[2], selected_indices=ids, marks=states))
    return seeds, audits


def associate_seeded(lines, projections, ys, policy, seed_indices):
    """Generate only selected seeds, but match each proposal to every original line."""
    p = chain._policy(policy)
    if len(seed_indices) != len(lines):
        raise ValueError("One seed-index list per original view required")
    seeds = []
    for indices, pool in zip(seed_indices, lines):
        if any(type(i) is not int or not 0 <= i < len(pool) for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("Unique in-range seed indices required")
        seeds.append(np.asarray(sorted(indices), dtype=int))
    counts, seed_counts = list(map(len, lines)), list(map(len, seeds))
    raw_count = sum(counts[a]*counts[b] for a, b in combinations(range(len(lines)), 2))
    seed_count = sum(seed_counts[a]*seed_counts[b] for a, b in combinations(range(len(lines)), 2))
    stats = dict(policy=p, scope=SCOPE, proposal_version=VERSION, pool_counts=counts,
        raw_pair_count=raw_count, pair_count=seed_count, seed_pair_count=seed_count,
        seed_counts=seed_counts, seed_indices=[s.tolist() for s in seeds],
        attempted_pairs=0, nondegenerate_pairs=0, feasible_pairs=0, chain_count=0,
        search_complete=False, fallback_to_raw_union=True, target_identity_confirmed=False,
        equivalent_to_all_pair_search=False)
    if seed_count > p["maximum_pairs"]:
        return dict(**stats, reason="seed_pair_budget_exceeded", assignments=[])
    planes = []
    for pool, projection in zip(lines, projections):
        values = pool @ projection
        norms = np.linalg.norm(values[:, :3], axis=1)
        if np.any(norms <= 1e-12) or not np.isfinite(values).all():
            raise ValueError("Finite nondegenerate image backprojection planes required")
        planes.append(values/norms[:, None])
    signatures = set()
    for a, b in combinations(range(len(lines)), 2):
        total = seed_counts[a]*seed_counts[b]
        for offset in range(0, total, p["batch_size"]):
            flat = np.arange(offset, min(total, offset+p["batch_size"]))
            first = planes[a][seeds[a][flat//seed_counts[b]]]
            second = planes[b][seeds[b][flat % seed_counts[b]]]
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
            matches = []
            for pool, projection, sample_y in zip(lines, projections, ys):
                projected = np.cross(points @ projection[:, :3].T+projection[:, 3],
                                     directions @ projection[:, :3].T)
                matches.append(chain._matching_candidates(projected, pool, sample_y, p["reprojection_threshold_px"]))
            for index in range(len(first)):
                signature = tuple(tuple(view[index]) for view in matches)
                if sum(bool(ids) for ids in signature) >= p["minimum_chain_views"]:
                    stats["feasible_pairs"] += 1
                    signatures.add(signature)
                    if len(signatures) > p["maximum_chains"]:
                        stats["chain_count"] = len(signatures)
                        return dict(**stats, reason="chain_budget_exceeded", assignments=[])
    assignments = sorted(signatures)
    stats.update(chain_count=len(assignments), search_complete=True, fallback_to_raw_union=False)
    return dict(**stats, reason="stroke_seed_proposals_exhausted" if seed_count else "no_supported_stroke_seed_pairs",
                assignments=assignments)


def build_context(evidence, cameras, anchors, policy=None):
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
    seeds, audits = select_seed_indices(evidence, views, rows, anchors)
    association = associate_seeded(lines, projections, ys, p, seeds)
    association.update(seed_selection_audit=audits, original_evidence_unchanged=True,
        matching_uses_full_original_pools=True, seed_marks_used_as_3d_correspondences=False,
        assignment_sha256=canonical_hash(association["assignments"]),
        evidence_sha256=canonical_hash(evidence), cameras_sha256=canonical_hash(cameras))
    context = dict(views=views, row_members=rows, association=association, sha256=canonical_hash(association))
    return condition_stroke_context(context, evidence, cameras, anchors)
