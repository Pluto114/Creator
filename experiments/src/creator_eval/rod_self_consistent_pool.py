"""Normalize a supplied image pool with orthogonal fit/support fixed points.

This is a new candidate-generation policy within a saved pool, not evidence
that old candidates were physically wrong. Unknown trajectories remain explicit
fallbacks and block downstream claims of complete normalized search.
"""

from __future__ import annotations

import copy

import numpy as np

from .rod_candidate_pool import _PackedRows
from .rod_fixture_finite import canonical_hash
from .rod_multiview_candidates import _as_line

VERSION = "orthogonal-fixed-support-pool-1"
POLICY = dict(version=VERSION, fit="unweighted_orthogonal_TLS_of_selected_raw_centers",
    support="original_nearest_raw_pair_per_row_and_inclusive_orthogonal_threshold",
    convergence="exact_raw_row_pair_set_fixed_point", maximum_iterations=32,
    deduplication="equal_converged_raw_pair_sets_only_with_all_source_indices_retained",
    unresolved="retain_original_candidate_and_block_normalized_search_completeness",
    scope="normalization_of_supplied_retained_image_pool_not_all_RANSAC_trials_or_physical_identity",
    marks_used=False, finite_extents_used=False)


def _pairs(matches):
    return tuple((int(m[0]), int(m[1])) for m in matches)


def _validate_pairs(pairs, observations):
    result, rows = [], observations["rows"]
    for pair in pairs:
        if len(pair) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in pair):
            raise ValueError("Original integer row/pair indices required")
        ri, ci = map(int, pair)
        if not 0 <= ri < len(rows) or not 0 <= ci < len(rows[ri]["candidates"]):
            raise ValueError("Raw pair index outside source observations")
        result.append((ri, ci))
    if len({p[0] for p in result}) != len(result):
        raise ValueError("At most one selected raw pair per row")
    return tuple(sorted(result))


def _points(pairs, observations):
    points = np.array([[observations["rows"][ri]["candidates"][ci]["center_x"],
        observations["rows"][ri]["y"]] for ri, ci in pairs], float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("Finite observed centers required")
    return points


def _fit_tls(points):
    center = points.mean(axis=0)
    _, singular, vh = np.linalg.svd(points - center, full_matrices=False)
    if len(singular) != 2 or singular[0] <= 0 or (
            singular[0] ** 2 - singular[1] ** 2 <= 64 * np.finfo(float).eps * max(1., singular[0] ** 2)):
        raise ValueError("nonunique_orthogonal_line")
    normal = vh[-1]
    if abs(normal[0]) <= 64 * np.finfo(float).eps:
        raise ValueError("near_horizontal_line_outside_original_x_of_y_interface")
    slope = float(-normal[1] / normal[0])
    intercept = float(normal @ center / normal[0])
    return slope, intercept


def _cost(packed, slope, intercept, threshold):
    residual = np.abs(packed.centers - (slope * packed.y + intercept)[:, None]) / np.hypot(1., slope)
    return float(np.minimum(np.min(residual, axis=1) ** 2, threshold ** 2).sum())


def _iterate(packed, observations, pairs, config, maximum_iterations):
    seen, trace, previous_cost = {}, [], None
    for iteration in range(maximum_iterations):
        seen[pairs] = iteration
        points = _points(pairs, observations)
        if len(points) < config["minimum_rows"] or len(points) < 2:
            return dict(state="insufficient_support", trace=trace, iterations=len(trace))
        if np.ptp(points[:, 1]) < config["minimum_y_span"]:
            return dict(state="insufficient_y_span", trace=trace, iterations=len(trace))
        try:
            slope, intercept = _fit_tls(points)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return dict(state="degenerate", reason=str(exc), trace=trace, iterations=len(trace))
        matches = packed.support(slope, intercept, config["inlier_distance_px"])
        output_pairs = _pairs(matches)
        cost = _cost(packed, slope, intercept, config["inlier_distance_px"])
        trace.append(dict(input_pairs_sha256=canonical_hash(pairs), output_pairs_sha256=canonical_hash(output_pairs),
            input_rows=len(pairs), output_rows=len(matches), slope=slope, intercept=intercept,
            truncated_orthogonal_cost=cost))
        tolerance = 64 * np.finfo(float).eps * max(1., cost, previous_cost or 0.)
        if previous_cost is not None and cost > previous_cost + tolerance:
            return dict(state="nonmonotone_numeric_step", trace=trace, iterations=len(trace))
        if output_pairs == pairs:
            return dict(state="converged", slope=slope, intercept=intercept, row_matches=matches,
                trace=trace, iterations=len(trace))
        if output_pairs in seen:
            return dict(state="cycle", cycle_length=iteration + 1 - seen[output_pairs],
                trace=trace, iterations=len(trace))
        previous_cost, pairs = cost, output_pairs
    return dict(state="iteration_limit", trace=trace, iterations=len(trace))


def refine_support(observations, initial_pairs, config, *, maximum_iterations=32):
    """Expose the small iterative kernel for analytic counterexamples."""
    if type(maximum_iterations) is not int or maximum_iterations < 1:
        raise ValueError("A positive integer iteration budget is required")
    pairs = _validate_pairs(initial_pairs, observations)
    rows = [(i, row) for i, row in enumerate(observations["rows"]) if row["candidates"]]
    if not rows:
        return dict(state="insufficient_support", trace=[], iterations=0)
    return _iterate(_PackedRows(rows), observations, pairs, config, maximum_iterations)


def _candidate(result, observations):
    matches, widths, enclosed = result["row_matches"], [], []
    for ri, ci, _ in matches:
        options = observations["rows"][ri]["candidates"]
        chosen = options[ci]
        widths.append(chosen["width"])
        enclosed.append(any(other["width"] > chosen["width"] + 1
            and other["left_edge"]["x"] <= chosen["left_edge"]["x"]
            and other["right_edge"]["x"] >= chosen["right_edge"]["x"]
            for j, other in enumerate(options) if j != ci))
    return dict(line=_as_line(result["slope"], result["intercept"]), slope=result["slope"],
        intercept=result["intercept"], row_matches=matches, support_rows=len(matches),
        residual_median_px=float(np.median([m[2] for m in matches])),
        width_median_px=float(np.median(widths)), width_p10_px=float(np.quantile(widths, .1)),
        width_p90_px=float(np.quantile(widths, .9)), enclosing_wider_row_fraction=float(np.mean(enclosed)))


def refine_pool(source_pool, observations, config, *, maximum_iterations=32):
    """Return a new pool and every original trajectory, including unresolved ones.

    Consumers MUST require normalization_complete before asserting normalized
    search completion. The original pool is an explicit input restriction; its
    old geometric deduplication is not undone and all-image coverage is unproved.
    """
    if type(maximum_iterations) is not int or maximum_iterations < 1:
        raise ValueError("A positive integer iteration budget is required")
    rows = [(i, row) for i, row in enumerate(observations["rows"]) if row["candidates"]]
    packed = _PackedRows(rows) if rows else None
    grouped, trajectories, unresolved, counts = {}, [], [], dict(source_candidates=len(source_pool["candidates"]),
        converged_sources=0, unresolved_sources=0, tls_calls=0, output_candidates=0)
    for index, source in enumerate(source_pool["candidates"]):
        if packed is None:
            raise ValueError("A retained candidate requires raw observations")
        if any(len(m) != 3 for m in source["row_matches"]):
            raise ValueError("Original matched row triples required")
        pairs = _validate_pairs([m[:2] for m in source["row_matches"]], observations)
        actual = packed.support(source["slope"], source["intercept"], config["inlier_distance_px"])
        if (canonical_hash(actual) != canonical_hash(source["row_matches"])
                or not np.array_equal(source["line"], _as_line(source["slope"], source["intercept"]))):
            raise ValueError("Source candidate detached from original support or line")
        result = _iterate(packed, observations, pairs, config, maximum_iterations)
        trajectory = dict(source_index=index, source_candidate_sha256=canonical_hash(source), **result)
        trajectories.append(trajectory)
        counts["tls_calls"] += result["iterations"] + (result["state"] == "degenerate")
        if result["state"] == "converged":
            counts["converged_sources"] += 1
            key = ("converged", _pairs(result["row_matches"]))
            candidate = _candidate(result, observations)
        else:
            counts["unresolved_sources"] += 1
            unresolved.append(dict(source_index=index, state=result["state"],
                source_candidate_sha256=canonical_hash(source)))
            # Keep each unresolved source independently, even at identical geometry.
            key, candidate = ("unresolved", index), copy.deepcopy(source)
        if key not in grouped:
            grouped[key] = dict(candidate=candidate, source_indices=[], state=result["state"])
        grouped[key]["source_indices"].append(index)
    entries = sorted(grouped.values(), key=lambda e: (-e["candidate"]["support_rows"],
        e["candidate"]["residual_median_px"], e["source_indices"][0]))
    candidates = [entry["candidate"] for entry in entries]
    lineage = [dict(candidate_index=i, source_indices=e["source_indices"], state=e["state"],
        candidate_sha256=canonical_hash(e["candidate"])) for i, e in enumerate(entries)]
    counts["output_candidates"] = len(candidates)
    complete = not unresolved
    pool = dict(candidates=candidates, scope=POLICY["scope"], maximum_models_applied=False,
        refit_support_validated=True, source_sampling=copy.deepcopy(source_pool.get("sampling")),
        normalization_complete=complete, normalization_version=VERSION,
        normalization_counts=copy.deepcopy(counts))
    return dict(pool=pool, lineage=lineage, trajectories=trajectories, unresolved_sources=unresolved,
        normalization_complete=complete, counts=counts, source_pool_sha256=canonical_hash(source_pool),
        observations_sha256=canonical_hash(observations), config_sha256=canonical_hash(config),
        maximum_iterations=maximum_iterations, policy=copy.deepcopy(POLICY))
