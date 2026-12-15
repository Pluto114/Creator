"""Keep every distinct supported assignment from the existing native search.

The cap-limited views, seed enumeration, nearest matches and budgets stay fixed.
Only retention changes: image-distance deduplication and relative-support rival
filtering cannot discard different assignments before finite identity checks.
"""

import itertools
import math

import numpy as np

from .line_controls import LineFitDegenerate, fit_multiview_line
from .rod_candidate_association import _CachedViewMatcher
from .rod_multiview_candidates import _validated_views

VERSION = "all-retained-pool-assignments-1"
POLICY = dict(version=VERSION,
    scope="all_distinct_supported_assignments_generated_by_original_retained_pool_triples_and_nearest_matches",
    remaining_limits="original_cap8_image_pools_seed_family_nearest_candidate_matching_and_search_budgets",
    geometric_deduplication=False, relative_support_competitor_filter=False,
    assignment_deduplication="exact_sorted_supporting_view_and_candidate_index_tuple",
    representative="first_in_original_support_count_then_residual_stable_sort",
    marks_used_in_association=False, full_image_pool_completeness_claimed=False)


def assignment_key(hypothesis):
    """All downstream finite fitting/support depends on this fixed assignment."""
    indices = hypothesis["supporting_views"]
    matches = hypothesis["matches"]
    if (len(set(indices)) != len(indices)
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                   or not 0 <= i < len(matches) for i in indices)):
        raise ValueError("Unique supporting view indices required")
    result = []
    for i in sorted(indices):
        candidate = matches[i]["candidate_index"]
        if isinstance(candidate, bool) or not isinstance(candidate, (int, np.integer)) or candidate < 0:
            raise ValueError("Supporting views require nonnegative candidate indices")
        result.append((int(i), int(candidate)))
    return tuple(result)


def associate_all_assignments(views, config):
    """Enumerate the original native seeds once; retain all assignment rivals."""
    _validated_views(views)
    fit_count = int(config["fit_view_count"])
    maximum = int(config["maximum_hypotheses"])
    max_attempts = int(config.get("maximum_fit_attempts", 100000))
    if fit_count < 3 or maximum < 1 or max_attempts < 1:
        raise ValueError("Invalid candidate search budget")
    matchers = [_CachedViewMatcher(view) for view in views]
    combinations = list(itertools.combinations(range(len(views)), fit_count))
    total = sum(math.prod(len(views[i]["candidates"]) for i in indices) for indices in combinations)
    generated, attempted, stop = [], 0, False
    for selected_views in combinations:
        candidate_ranges = [range(len(views[index]["candidates"])) for index in selected_views]
        for selected_candidates in itertools.product(*candidate_ranges):
            if len(generated) >= maximum or attempted >= max_attempts:
                stop = True
                break
            attempted += 1
            try:
                model = fit_multiview_line(
                    [views[v]["candidates"][c]["line"] for v, c in zip(selected_views, selected_candidates)],
                    [views[v]["K_index"] for v in selected_views],
                    [views[v]["world_to_camera_cv"] for v in selected_views],
                )
                matches = [matcher.match(model) for matcher in matchers]
            except (LineFitDegenerate, np.linalg.LinAlgError):
                continue
            supporting = [index for index, match in enumerate(matches)
                if match["residual_px"] is not None
                and match["residual_px"] <= config["reprojection_threshold_px"]]
            if len(supporting) < int(config["minimum_support_views"]):
                continue
            generated.append(dict(model=model, matches=matches, supporting_views=supporting,
                support_view_count=len(supporting),
                residual_median_px=float(np.median([matches[i]["residual_px"] for i in supporting])),
                source_fit_views=list(selected_views), source_candidate_indices=list(selected_candidates)))
        if stop:
            break
    generated.sort(key=lambda row: (-row["support_view_count"], row["residual_median_px"]))
    retained, seen = [], set()
    for hypothesis in generated:
        key = assignment_key(hypothesis)
        if key not in seen:
            seen.add(key)
            retained.append(hypothesis)
    complete = attempted == total
    state = "ambiguous" if not complete or len(retained) > 1 else "accepted" if retained else "rejected"
    reason = ("search_budget_exhausted" if not complete else "multiple_retained_assignments_require_identity"
              if len(retained) > 1 else "one_retained_assignment" if retained else "no_assignment_with_required_view_support")
    return dict(state=state, reason=reason, selected=retained[0] if retained else None,
        alternatives=retained[1:], distinct_assignment_count=len(retained),
        generated_hypothesis_count=len(generated), exact_assignment_duplicates=len(generated)-len(retained),
        search_complete=complete, attempted_combination_count=attempted, total_combination_count=total,
        scope=POLICY["scope"], retention_policy=dict(POLICY))
