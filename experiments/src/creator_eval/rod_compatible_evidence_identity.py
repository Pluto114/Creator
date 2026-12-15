"""Conservative whole-view extensions of unchanged finite candidate evidence.

This research policy is conditional on the supplied candidate inventory. Shared
fitting inputs must be identical, and finite components must agree within the
original sampling step. Grid-scale agreement is not physical identity proof.
"""

import copy

import numpy as np

from .rod_candidate_extent import _index
from .rod_evidence_dominance_identity import _raw_atoms
from .rod_stroke_identity import select_stroke_identity as original_identity

VERSION = "compatible-view-extension-1"
POLICY = dict(
    version=VERSION,
    acceptance="one_supported_proposal_directly_covers_every_possible_rival",
    dominance="strict_raw_subset_by_whole_view_extension_only",
    shared_input_policy="identical_image_line_coefficients_and_complete_row_pair_sets",
    finite_policy="equal_config_equal_component_count_ordered_endpoint_displacement_within_minimum_original_grid_step",
    geometric_tolerance="existing_finite_sampling_step_not_evaluation_tolerance",
    numerical_eps_factor=64,
    transitive_coverage=False,
    equal_evidence="keep_separate_even_if_geometry_equal",
    unknown_subset="original_unknown_audit_retained_requires_direct_compatible_coverage",
    scope="supplied_finite_inventory_only_not_physical_identity_equivalence",
    per_proposal_geometry_and_mark_gates="unchanged",
    geometry_changed=False,
    partial_geometry_merged=False,
    anchors_used_as_3d_correspondences=False,
)


def _fit_inputs(proposal, views):
    """Check that finite selections still bind the actual upstream fit inputs."""
    result = {}
    hypothesis = proposal["hypothesis"]
    support = [_index(vi, len(views), "original supporting view")
        for vi in hypothesis["supporting_views"]]
    if len(set(support)) != len(support) or len(hypothesis["matches"]) != len(views):
        raise ValueError("Original unique support and one match record per view required")
    for vi, (selection, view) in enumerate(zip(proposal["finite"]["candidate_selection"], views)):
        ci = selection["candidate_index"]
        selected = frozenset(tuple(pair) for pair in selection["row_matches"])
        if (ci is not None) != (vi in support):
            raise ValueError("Finite fitted views differ from original hypothesis")
        if ci is None:
            if selected:
                raise ValueError("Unfitted view cannot contain selected measurements")
            continue
        ci = _index(ci, len(view["candidates"]), "selected fitted image candidate")
        matched = _index(hypothesis["matches"][vi]["candidate_index"],
            len(view["candidates"]), "original matched image candidate")
        if ci != matched:
            raise ValueError("Finite candidate differs from original hypothesis")
        candidate = view["candidates"][ci]
        line = np.asarray(candidate["line"], float)
        if line.shape != (3,) or not np.isfinite(line).all() or np.linalg.norm(line[:2]) <= 1e-12:
            raise ValueError("Finite nondegenerate original image line required")
        matches = candidate["row_matches"]
        if any(len(match) != 3 for match in matches):
            raise ValueError("Original image candidate row triples required")
        original = frozenset((match[0], match[1]) for match in matches)
        if len(original) != len(matches) or original != selected:
            raise ValueError("Finite selection detached from original candidate measurements")
        result[vi] = (line, selected)
    return result


def _finite_geometry(proposal):
    finite = proposal["finite"]
    if not finite["geometry"]["passed"] or not finite["ablations"]["geometric_gate"]:
        raise ValueError("Original finite geometric and leave-one-out gates required")
    segments = np.asarray(finite["segments"], float)
    if (segments.ndim != 3 or segments.shape[1:] != (2, 3) or not len(segments)
            or not np.isfinite(segments).all()
            or np.any(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) <= 0)):
        raise ValueError("Nonempty finite components required")
    step = float(finite["evidence"]["step"])
    declared = float(finite["camera_span"]) * float(finite["config"]["step_camera_span_fraction"])
    if not np.isfinite([step, declared]).all() or step <= 0 or step != declared:
        raise ValueError("Original finite sampling step must match its policy and camera span")
    return segments, step


def _ordered_components(segments, direction):
    parameters = segments @ direction
    swap = parameters[:, 0] > parameters[:, 1]
    ordered = segments.copy()
    ordered[swap] = ordered[swap, ::-1]
    parameters = np.sort(parameters, axis=1)
    order = np.argsort(parameters[:, 0], kind="stable")
    intervals = parameters[order]
    if (np.any(intervals[:, 1] <= intervals[:, 0])
            or np.any(intervals[1:, 0] <= intervals[:-1, 1])):
        return None
    return ordered[order]


def _coverage(partial, full, atoms, inputs, geometry):
    """A directed, nontransitive test; no geometry or measurements are changed."""
    i, j = partial["ordinal"], full["ordinal"]
    audit = dict(partial_ordinal=i, covering_ordinal=j, compatible=False, failures=[])
    if not atoms[i] < atoms[j]:
        audit["failures"].append("not_strict_raw_subset")
        return audit
    a, b = inputs[i], inputs[j]
    if not set(a) < set(b):
        audit["failures"].append("not_strict_whole_view_extension")
    for vi in a:
        if vi not in b:
            audit["failures"].append(f"missing_shared_fit_view:{vi}")
            continue
        if not np.array_equal(a[vi][0], b[vi][0]):
            audit["failures"].append(f"changed_shared_image_line:{vi}")
        if a[vi][1] != b[vi][1]:
            audit["failures"].append(f"changed_shared_row_pairs:{vi}")
    audit["added_fit_views"] = sorted(set(b) - set(a))
    first, step_a = geometry[i]
    second, step_b = geometry[j]
    if partial["finite"]["config"] != full["finite"]["config"]:
        audit["failures"].append("different_finite_policy")
    audit.update(partial_component_count=len(first), covering_component_count=len(second),
        endpoint_limit_m=min(step_a, step_b))
    if len(first) != len(second):
        audit["failures"].append("changed_finite_component_count")
    else:
        direction = first[0, 1] - first[0, 0]
        direction /= np.linalg.norm(direction)
        ordered_a = _ordered_components(first, direction)
        ordered_b = _ordered_components(second, direction)
        if ordered_a is None or ordered_b is None:
            audit["failures"].append("incompatible_component_order")
        else:
            distance = float(np.linalg.norm(ordered_a - ordered_b, axis=2).max())
            epsilon = POLICY["numerical_eps_factor"] * np.finfo(float).eps * max(
                1., float(np.abs(first).max()), float(np.abs(second).max()))
            audit.update(maximum_endpoint_displacement_m=distance, numerical_tolerance_m=epsilon)
            if distance > min(step_a, step_b) + epsilon:
                audit["failures"].append("finite_geometry_exceeds_original_grid_step")
    audit["compatible"] = not audit["failures"]
    return audit


def select_stroke_identity(bundle, views, observations, anchors):
    """Select only an existing supported proposal with direct universal coverage."""
    result = original_identity(bundle, views, observations, anchors)
    original = {key: copy.deepcopy(result[key]) for key in
        ("state", "reason", "selected_ordinal", "supported_count", "possible_count")}
    states = {row["ordinal"]: row["state"] for row in result["proposal_audit"]}
    possible = [p for p in bundle["proposals"] if states[p["ordinal"]] in ("supported", "unresolved")]
    atoms = {p["ordinal"]: _raw_atoms(p, views, observations) for p in possible}
    inputs = {p["ordinal"]: _fit_inputs(p, views) for p in possible}
    geometry = {p["ordinal"]: _finite_geometry(p) for p in possible}
    audit = [_coverage(a, b, atoms, inputs, geometry)
        for a in possible for b in possible if a["ordinal"] != b["ordinal"]]
    compatible = {(row["partial_ordinal"], row["covering_ordinal"])
        for row in audit if row["compatible"]}
    # Pairwise tolerance is not transitive: never discard A just because A->B
    # and B->C. The selected C must independently cover A as well as B.
    winners = [p["ordinal"] for p in possible if states[p["ordinal"]] == "supported"
        and all(q["ordinal"] == p["ordinal"] or (q["ordinal"], p["ordinal"]) in compatible
            for q in possible)]
    result.update(state="unresolved", reason="no_supported_direct_compatible_cover",
        selected_ordinal=None, segments=np.empty((0, 2, 3)), policy=copy.deepcopy(POLICY),
        scope=POLICY["scope"], original_identity_decision=original,
        compatibility_audit=audit, direct_covering_ordinals=winners,
        physical_identity_equivalence_claimed=False, partial_geometry_merged=False,
        raw_measurements_reassigned=False)
    if not bundle["search_complete"]:
        result["reason"] = "incomplete_retained_candidate_search"
    elif len(winners) == 1:
        selected = next(p for p in possible if p["ordinal"] == winners[0])
        result.update(state="accepted", reason="unique_supported_direct_compatible_cover",
            selected_ordinal=winners[0], segments=copy.deepcopy(selected["finite"]["segments"]))
    elif not possible:
        result.update(state="rejected", reason="no_finite_candidate_supports_stroke_identity")
    return result
