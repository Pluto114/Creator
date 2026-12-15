"""Choose a supported maximum of exact raw-measurement evidence.

This is a research decision policy, not proof that partial fits describe the
same physical rod. Each finite fit and mark audit stays intact. Only a strict
subset of selected (view, raw row, raw edge-pair) measurements is dominated;
nearby geometry, compatible overlaps and equal evidence are never merged.
"""

import copy
import hashlib
import json

import numpy as np

from .rod_candidate_extent import _index
from .rod_stroke_identity import select_stroke_identity as original_identity

VERSION = "raw-evidence-dominance-1"
POLICY = dict(
    version=VERSION,
    acceptance="one_raw_evidence_maximum_that_originally_supports_all_marks",
    dominance="strict_subset_of_exact_view_row_raw_pair_tokens",
    equal_evidence="keep_separate_even_if_geometry_equal",
    unknown_subset="retain_unknown_audit_but_allow_coverage_by_supported_maximum",
    unknown_maximum="blocks_acceptance",
    scope="decision_over_supplied_finite_proposals_not_physical_identity_equivalence",
    per_proposal_geometry_and_mark_gates="unchanged",
    geometry_changed=False,
    partial_geometry_merged=False,
    anchors_used_as_3d_correspondences=False,
)


def _raw_atoms(proposal, views, observations):
    """Bind indices to the supplied original observations, rejecting bad tokens."""
    selections = proposal["finite"]["candidate_selection"]
    if len(selections) != len(views):
        raise ValueError("One finite selection per original view required")
    atoms = set()
    for vi, (selection, view, extracted) in enumerate(zip(selections, views, observations)):
        if selection["view_id"] != view["view_id"]:
            raise ValueError("Finite selection changed original view order")
        rows = extracted["rows"]
        seen_indices, seen_y = set(), set()
        for pair in selection["row_matches"]:
            if len(pair) != 2:
                raise ValueError("Finite raw row and edge-pair indices required")
            ri = _index(pair[0], len(rows), "selected raw row")
            row = rows[ri]
            ci = _index(pair[1], len(row["candidates"]), "selected raw edge pair")
            y = float(row["y"])
            if not np.isfinite(y) or y != np.floor(y):
                raise ValueError("Original finite integer pixel row required")
            if ri in seen_indices or y in seen_y:
                raise ValueError("Each selected view/row may contain only one raw pair")
            seen_indices.add(ri)
            seen_y.add(y)
            raw_pair = row["candidates"][ci]
            left, right = float(raw_pair["left_edge"]["x"]), float(raw_pair["right_edge"]["x"])
            if not np.isfinite([left, right]).all() or left >= right:
                raise ValueError("Finite positive original measured band required")
            atoms.add((vi, ri, ci))
    if not atoms:
        raise ValueError("Accepted finite proposal must select original raw measurements")
    return frozenset(atoms)


def select_stroke_identity(bundle, views, observations, anchors):
    """Select existing geometry by strict evidence dominance, never refit it.

    Missing observations in a partial fit stay missing. A supported maximum may
    cover their evidence subset for this decision only; it does not turn that
    partial fit's unresolved mark into a supported mark. Distinct maximum fits
    always remain competitors, including equal-token and nonconflicting ones.
    """
    result = original_identity(bundle, views, observations, anchors)
    original_decision = {key: copy.deepcopy(result[key]) for key in
        ("state", "reason", "selected_ordinal", "supported_count", "possible_count")}
    proposals = {p["ordinal"]: p for p in bundle["proposals"]}
    states = {p["ordinal"]: p["state"] for p in result["proposal_audit"]}
    possible = [p["ordinal"] for p in bundle["proposals"]
                if states[p["ordinal"]] in ("supported", "unresolved")]
    atoms = {ordinal: _raw_atoms(proposals[ordinal], views, observations) for ordinal in possible}
    supersets = {i: [j for j in possible if atoms[i] < atoms[j]] for i in possible}
    maxima = [i for i in possible if not supersets[i]]
    audit = []
    for ordinal in possible:
        tokens = sorted(atoms[ordinal])
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        audit.append(dict(ordinal=ordinal, original_mark_state=states[ordinal],
            raw_atom_count=len(tokens), raw_atom_sha256=digest,
            strict_superset_ordinals=supersets[ordinal],
            maximal_covering_ordinals=[j for j in maxima if atoms[ordinal] < atoms[j]],
            status="dominated_partial_evidence" if supersets[ordinal] else "maximal_evidence"))
    result.update(state="unresolved", reason="competing_or_unknown_raw_evidence_maxima",
        selected_ordinal=None, segments=np.empty((0, 2, 3)),
        policy=copy.deepcopy(POLICY), scope=POLICY["scope"],
        original_identity_decision=original_decision,
        evidence_dominance_audit=audit, maximal_ordinals=maxima,
        dominated_ordinals=[i for i in possible if supersets[i]],
        maximal_supported_count=sum(states[i] == "supported" for i in maxima),
        maximal_possible_count=len(maxima), physical_identity_equivalence_claimed=False,
        partial_geometry_merged=False, raw_measurements_reassigned=False)
    if not bundle["search_complete"]:
        result["reason"] = "incomplete_retained_candidate_search"
    elif len(maxima) == 1 and states[maxima[0]] == "supported":
        selected = maxima[0]
        result.update(state="accepted", reason="unique_supported_raw_evidence_maximum",
            selected_ordinal=selected, segments=copy.deepcopy(proposals[selected]["finite"]["segments"]))
    elif not maxima:
        result.update(state="rejected", reason="no_finite_candidate_supports_stroke_identity")
    return result
