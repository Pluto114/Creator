"""A complete accounting of resolved lines and unchanged unresolved fallbacks.

This new family does not claim complete normalization. Native association must
actually enumerate its declared retained input; finite and identity gates still
decide which explanations are usable. No source is removed here.
"""

import copy

from .rod_fixture_finite import canonical_hash
from .rod_self_consistent_pool import VERSION as NORMALIZATION_VERSION
from .rod_self_consistent_pool import _candidate

VERSION = "retained-hybrid-image-family-1"
UNRESOLVED = {"insufficient_support", "insufficient_y_span", "degenerate",
    "nonmonotone_numeric_step", "cycle", "iteration_limit"}
POLICY = dict(version=VERSION, family="resolved_TLS_plus_unchanged_original_unresolved_candidates",
    complete="each_supplied_source_accounted_once_not_all_sources_normalized",
    candidate_order="unchanged_from_bound_refinement", unresolved="retain_full_original_candidate",
    native_scope="actual_retained_cap8_inputs_only_not_all_family_or_physical_identity",
    association_completion="must_be_measured_by_new_association_search",
    new_fits=False, new_support_assignment=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def build_hybrid_pool(refinement, source_pool, observations, image_config):
    """Validate saved lineage and expose a distinct family; perform no refitting."""
    source_hash, observation_hash, config_hash = map(canonical_hash, (source_pool, observations, image_config))
    _require(refinement["source_pool_sha256"] == source_hash
        and refinement["observations_sha256"] == observation_hash
        and refinement["config_sha256"] == config_hash
        and refinement["policy"]["version"] == NORMALIZATION_VERSION, "Detached normalization inputs")
    sources = source_pool["candidates"]
    candidates, lineage, trajectories = (refinement["pool"]["candidates"], refinement["lineage"], refinement["trajectories"])
    _require(len(lineage) == len(candidates) and len(trajectories) == len(sources), "Incomplete source inventory")
    by_source = {}
    for trajectory in trajectories:
        index = trajectory["source_index"]
        _require(type(index) is int and 0 <= index < len(sources) and index not in by_source,
            "Invalid or repeated trajectory source")
        _require(trajectory["source_candidate_sha256"] == canonical_hash(sources[index]), "Trajectory source changed")
        by_source[index] = trajectory
    seen, unresolved, resolved_count = set(), [], 0
    for index, (candidate, entry) in enumerate(zip(candidates, lineage)):
        _require(type(entry["candidate_index"]) is int and entry["candidate_index"] == index
            and entry["candidate_sha256"] == canonical_hash(candidate), "Candidate order or content changed")
        indices, state = entry["source_indices"], entry["state"]
        _require(indices and state in UNRESOLVED | {"converged"}, "Unknown family member state")
        _require(state == "converged" or len(indices) == 1, "Unresolved sources must stay independent")
        for source_index in indices:
            _require(type(source_index) is int and source_index in by_source and source_index not in seen,
                "Missing or duplicated family source")
            seen.add(source_index)
            trajectory = by_source[source_index]
            _require(trajectory["state"] == state, "Trajectory state relabelled")
            if state == "converged":
                resolved_count += 1
                trace = trajectory["trace"]
                pairs = [(m[0], m[1]) for m in trajectory["row_matches"]]
                pairs_hash = canonical_hash(pairs)
                _require(trace and trajectory["iterations"] == len(trace)
                    and trace[-1]["input_pairs_sha256"] == pairs_hash == trace[-1]["output_pairs_sha256"]
                    and trajectory["slope"] == trace[-1]["slope"]
                    and trajectory["intercept"] == trace[-1]["intercept"], "Not a recorded exact fixed point")
                _require(canonical_hash(_candidate(trajectory, observations)) == canonical_hash(candidate),
                    "Resolved candidate differs from its recorded fit/support")
            else:
                _require(canonical_hash(candidate) == canonical_hash(sources[source_index]),
                    "Unresolved fallback changed or removed")
                unresolved.append(dict(source_index=source_index, state=state,
                    source_candidate_sha256=canonical_hash(sources[source_index])))
    _require(seen == set(range(len(sources))), "Some source explanations disappeared")
    unresolved.sort(key=lambda item: item["source_index"])
    _require(canonical_hash(unresolved) == canonical_hash(refinement["unresolved_sources"]),
        "Unresolved inventory changed")
    normalized = refinement["normalization_complete"]
    _require(type(normalized) is bool and normalized == (not unresolved)
        and refinement["pool"]["normalization_complete"] is normalized, "Normalization completion relabelled")
    counts = dict(source_candidates=len(sources), resolved_sources=resolved_count,
        fallback_sources=len(unresolved), family_candidates=len(candidates))
    previous = refinement["counts"]
    _require(previous["source_candidates"] == len(sources)
        and previous["converged_sources"] == resolved_count
        and previous["unresolved_sources"] == len(unresolved)
        and previous["output_candidates"] == len(candidates), "Source counts differ")
    pool = copy.deepcopy(refinement["pool"])
    pool.update(normalization_scope=pool["scope"], scope=POLICY["native_scope"], family_version=VERSION,
        family_source_accounting_complete=True)
    return dict(pool=pool, family_source_accounting_complete=True, normalization_complete=normalized,
        lineage=copy.deepcopy(lineage), unresolved_sources=copy.deepcopy(unresolved), counts=counts,
        source_pool_sha256=source_hash, refinement_sha256=canonical_hash(refinement),
        observations_sha256=observation_hash, config_sha256=config_hash, policy=copy.deepcopy(POLICY))
