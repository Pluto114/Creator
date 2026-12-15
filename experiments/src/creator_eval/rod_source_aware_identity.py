"""Admit a supplied hybrid family without treating unknown fallbacks as false.

This selector performs no fitting, matching, or cylinder screening. Every
original source is accounted for against the untrimmed baseline bundle. Only
existing finite reprojection contradictions or the original full mark audit
can exclude a fallback; sensitivity, missing evidence and solver failure cannot.
"""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np

from .rod_compatible_evidence_identity import _fit_inputs
from .rod_evidence import _config
from .rod_evidence_dominance_identity import _raw_atoms
from .rod_fixed_point_association import _sha256
from .rod_stroke_identity import _validated_strokes
from .rod_stroke_identity import select_stroke_identity as original_identity

VERSION = "source-aware-hybrid-admission-1"
POLICY = dict(
    version=VERSION,
    scope="conditional_admission_of_supplied_converged_and_original_fallback_family_only",
    source_accounting="all_bound_original_sources_and_full_untrimmed_baseline_outputs",
    fallback_exclusion="finite_strict_direct_or_held_out_line_reprojection_failure_or_original_mark_contradiction",
    fallback_unknown="supported_unresolved_missing_degenerate_budget_and_angle_or_offset_only_remain_blocking",
    fallback_coverage="compatible_cover_and_cylinder_view_trimming_cannot_remove_a_fallback",
    winner="original_identity_accepted_and_every_selected_source_converged",
    source_accounting_is_normalization=False,
    future_normalized_outcome_claimed=False,
    physical_uniqueness_claimed=False,
    geometry_changed=False,
    fitting_performed=False,
    raw_measurements_reassigned=False,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(first, second):
    return _sha256(first) == _sha256(second)


def _index(value, length, name):
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
             and 0 <= value < length, "Invalid " + name)
    return int(value)


def _hypotheses(association):
    _require(isinstance(association, dict) and isinstance(association.get("alternatives"), list)
             and isinstance(association.get("search_complete"), bool), "Explicit source association required")
    _require("selected" in association, "Missing selected hypothesis field")
    _require(association["selected"] is not None or not association["alternatives"],
             "Alternatives require a selected hypothesis")
    return ([association["selected"]] if association["selected"] is not None else []) + association["alternatives"]


def _raw_assignment(hypothesis, views, observations):
    support = hypothesis["supporting_views"]
    _require(isinstance(support, list) and support == sorted(set(support))
             and len(hypothesis["matches"]) == len(views), "Ordered unique original supporting views required")
    result = []
    for index in support:
        vi = _index(index, len(views), "supporting view")
        ci = _index(hypothesis["matches"][vi]["candidate_index"], len(views[vi]["candidates"]), "image candidate")
        matches = views[vi]["candidates"][ci]["row_matches"]
        pairs = []
        for match in matches:
            _require(len(match) == 3, "Original row/index/residual triples required")
            ri = _index(match[0], len(observations[vi]["rows"]), "raw row")
            raw_ci = _index(match[1], len(observations[vi]["rows"][ri]["candidates"]), "raw pair")
            pairs.append((ri, raw_ci))
        _require(pairs and len({ri for ri, _ in pairs}) == len(pairs), "Nonempty unique raw rows required")
        result.append((vi, tuple(sorted(pairs))))
    return tuple(result)


def _final_signature(hypothesis):
    fields = ("model", "matches", "supporting_views", "support_view_count", "residual_median_px",
              "final_fit_views", "final_fit_candidate_indices", "final_fit_raw_assignment")
    return {key: hypothesis[key] for key in fields}


def _value(value, name):
    if value is None:
        return None
    _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.number)),
             "Invalid numeric diagnostic: " + name)
    _require(np.isfinite(value) and value >= 0, "Nonfinite or negative diagnostic: " + name)
    return float(value)


def _geometry_witnesses(proposal, views, expected_config):
    finite = proposal["finite"]
    _require(_same(finite["config"], expected_config), "Finite configuration differs from the original policy")
    _require(finite["ablations"].get("geometric_gate") is True,
             "Original finite geometric gate must be enabled")
    _require(finite["state"] in {"accepted", "rejected"}, "Unknown finite candidate state")
    geometry = finite.get("geometry")
    if geometry is None:
        _require(finite["state"] == "rejected", "Accepted candidate has no geometry diagnostics")
        return []
    _require(isinstance(geometry, dict) and isinstance(geometry.get("passed"), bool),
             "Explicit finite geometry completion required")
    failures = geometry["failures"]
    _require(isinstance(failures, list) and all(isinstance(x, str) for x in failures)
             and len(set(failures)) == len(failures), "Unique geometric failure reasons required")
    _require(geometry["passed"] == (not failures), "Geometry pass flag disagrees with failures")
    if finite["state"] == "accepted":
        _require(geometry["passed"], "Accepted finite candidate failed its enabled geometry gate")
    ids = [views[i]["view_id"] for i in proposal["hypothesis"]["supporting_views"]]
    per_view, leave_out = geometry["per_view"], geometry["leave_one_out"]
    _require([r["view_id"] for r in per_view] == ids
             and [r["omitted_view_id"] for r in leave_out] == ids,
             "Geometry diagnostics detached from the complete untrimmed fit views")
    threshold = float(expected_config["maximum_reprojection_error_px"])
    witnesses = []
    for row in per_view:
        reason = "view_reprojection:" + row["view_id"]
        front = row["all_probes_in_front"]
        _require(isinstance(front, bool), "Boolean probe visibility required")
        errors = row["probe_reprojection_errors_px"]
        _require(len(errors) == 3, "Exactly three original reprojection probes required")
        values = [_value(x, "probe_reprojection_error") for x in errors]
        maximum = _value(row["maximum_reprojection_error_px"], "maximum_reprojection_error_px")
        if maximum is not None:
            _require(front and all(x is not None for x in values) and maximum == max(values),
                     "Reprojection maximum is detached from finite forward probes")
        if maximum is not None and maximum > threshold and reason in failures:
            witnesses.append(dict(kind="direct_view_reprojection", view_id=row["view_id"],
                                  value=maximum, threshold=threshold, failure_reason=reason))
    for row in leave_out:
        _require(row["state"] in {"fitted", "degenerate"}, "Unknown leave-one-out diagnostic state")
        if row["state"] != "fitted":
            continue
        maximum = _value(row["held_out_line_reprojection_max_px"], "held_out_line_reprojection_max_px")
        reason = "leave_one_out_reprojection:" + row["omitted_view_id"]
        if maximum is not None and maximum > threshold and reason in failures:
            witnesses.append(dict(kind="held_out_line_reprojection", view_id=row["omitted_view_id"],
                                  value=maximum, threshold=threshold, failure_reason=reason))
    return witnesses


def audit_family(refinement, baseline_bundle, views, observations, anchors, *,
                 extent_config, expected_source, original_views):
    """Bind every source to its original, untrimmed finite and mark evidence."""
    try:
        return _audit_family(refinement, baseline_bundle, views, observations, anchors,
                             extent_config, expected_source, original_views)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing or malformed source-aware bound data: " + str(error)) from error


def _audit_family(refinement, bundle, views, observations, anchors, extent_config, expected_source, original_views):
    sources = _hypotheses(expected_source)
    outputs = _hypotheses(refinement["association"])
    _require(len(views) == len(original_views) == len(observations), "Bound view/observation counts differ")
    _require(refinement["source_sha256"] == _sha256(expected_source), "Original source association hash differs")
    _require(refinement["output_views_sha256"] == _sha256(views), "Derived views hash differs")
    prefixes = refinement["original_view_prefix_sha256"]
    _require(len(prefixes) == len(views), "Original view prefix inventory differs")
    for index, (original, derived) in enumerate(zip(original_views, views)):
        count = len(original["candidates"])
        _require(prefixes[index] == _sha256(original["candidates"])
                 and _same(derived["candidates"][:count], original["candidates"])
                 and _same({k: v for k, v in original.items() if k != "candidates"},
                           {k: v for k, v in derived.items() if k != "candidates"}),
                 "Original views or candidate prefixes changed")
    _require(refinement["association"]["search_complete"] == expected_source["search_complete"]
             and bundle["search_complete"] == expected_source["search_complete"], "Original search completion changed")
    proposals = bundle["proposals"]
    _require(len(proposals) == len(outputs), "Untrimmed baseline does not cover every family output")
    by_output = {}
    for proposal in proposals:
        ordinal = _index(proposal["ordinal"], len(outputs), "baseline proposal ordinal")
        _require(ordinal not in by_output and _same(proposal["hypothesis"], outputs[ordinal]),
                 "Baseline proposal is repeated, changed or trimmed")
        _fit_inputs(proposal, views)
        _raw_atoms(proposal, views, observations)
        by_output[ordinal] = proposal
    lineage, trajectories = refinement["lineage"], refinement["trajectories"]
    _require(len(lineage) == len(trajectories) == len(sources), "Source accounting inventory differs")
    by_source, trajectory_by_source = {}, {}
    for collection, target in ((lineage, by_source), (trajectories, trajectory_by_source)):
        for entry in collection:
            index = _index(entry["source_ordinal"], len(sources), "original source ordinal")
            _require(index not in target, "Duplicated source accounting entry")
            target[index] = entry
    output_sources = [[] for _ in outputs]
    source_records = []
    for index, source in enumerate(sources):
        entry, trajectory = by_source[index], trajectory_by_source[index]
        _require(all(_same(entry[key], trajectory[key]) for key in (
            "source_ordinal", "source_sha256", "output_ordinal", "terminal_state", "normalization_complete",
            "initial_raw_assignment", "final_raw_assignment")), "Trajectory and lineage disagree")
        _require(entry["source_sha256"] == _sha256(source)
                 and _same(trajectory["source_hypothesis"], source), "Original source object changed")
        ordinal = _index(entry["output_ordinal"], len(outputs), "family output ordinal")
        output_sources[ordinal].append(index)
        converged = entry["normalization_complete"]
        _require(isinstance(converged, bool) and converged == (entry["terminal_state"] == "fixed_point"),
                 "Source normalization status relabelled")
        initial = _raw_assignment(source, original_views, observations)
        final = _raw_assignment(outputs[ordinal], views, observations)
        _require(_same(entry["initial_raw_assignment"], initial)
                 and _same(entry["final_raw_assignment"], final), "Raw source/output assignment detached")
        terminal = trajectory["terminal_hypothesis"]
        if converged:
            _require(_same(_final_signature(terminal), _final_signature(outputs[ordinal]))
                     and terminal["supporting_views"] == source["supporting_views"]
                     and _same(terminal["final_fit_raw_assignment"], final), "Converged alias changed final fit inputs")
            last = trajectory["steps"][-1]
            _require(last["outcome"] == "fixed_point" and _same(last["input_raw_assignment"], final)
                     and _same(last["output_raw_assignment"], final) and _same(last["model"], terminal["model"]),
                     "Missing recorded exact raw fixed point")
        else:
            _require(_same(terminal, source) and _same(outputs[ordinal], source), "Original fallback changed or was replaced")
        source_records.append(dict(source_ordinal=index, source_sha256=entry["source_sha256"],
            output_ordinal=ordinal, normalization_complete=converged, terminal_state=entry["terminal_state"]))
    _require(all(output_sources), "A family output has no original source")
    for indices in output_sources:
        if any(not source_records[i]["normalization_complete"] for i in indices):
            _require(len(indices) == 1, "Fallback sources cannot be aliased or hidden by converged outputs")
    normalized = all(row["normalization_complete"] for row in source_records)
    _require(refinement["normalization_complete"] is normalized
             and refinement["association"]["normalization_complete"] is normalized, "Family normalization status changed")
    counts = refinement["counts"]
    converged_count = sum(row["normalization_complete"] for row in source_records)
    expected_counts = dict(source_count=len(sources), output_hypothesis_count=len(outputs),
        converged_source_count=converged_count, fallback_source_count=len(sources)-converged_count,
        converged_assignment_count=sum(all(source_records[i]["normalization_complete"] for i in ids) for ids in output_sources))
    expected_counts["converged_alias_count"] = converged_count - expected_counts["converged_assignment_count"]
    _require(all(type(counts[key]) is int and counts[key] == value for key, value in expected_counts.items()),
             "Source accounting counts differ")
    _require(counts["fallback_reasons"] == dict(Counter(row["terminal_state"] for row in source_records
             if not row["normalization_complete"])), "Fallback reason inventory differs")
    policy = _config(extent_config)
    geometry = {ordinal: _geometry_witnesses(proposal, views, policy) for ordinal, proposal in by_output.items()}
    marks, _ = _validated_strokes(anchors, views)
    identity = original_identity(bundle, views, observations, anchors)
    _require(identity["mark_count"] == len(marks), "Original mark audit is incomplete")
    mark_audits = {row["ordinal"]: row for row in identity["proposal_audit"]}
    _require(len(identity["proposal_audit"]) == len(mark_audits) == len(outputs)
             and set(mark_audits) == set(by_output), "Original per-proposal mark audit is incomplete")
    for ordinal, proposal in by_output.items():
        audit = mark_audits[ordinal]
        if proposal["finite"]["state"] != "accepted":
            _require(audit["state"] == "geometric_rejection", "Rejected finite proposal was given a mark identity")
            continue
        checks = audit["anchors"]
        _require(len(checks) == len(marks) and [c["view_id"] for c in checks] == [m["view_id"] for m in marks]
                 and all(c["state"] in {"supported", "unresolved", "contradicted"} for c in checks),
                 "Original full per-mark audit differs")
        states = [c["state"] for c in checks]
        expected = "contradicted" if "contradicted" in states else "supported" if all(s == "supported" for s in states) else "unresolved"
        _require(audit["state"] == expected, "Original mark decision differs from its complete checks")
    blocked, excluded = [], []
    for record in source_records:
        ordinal = record["output_ordinal"]
        audit = mark_audits[ordinal]
        witnesses = copy.deepcopy(geometry[ordinal])
        if audit["state"] == "contradicted":
            witnesses.extend(dict(kind="original_mark_contradiction", mark_index=i, audit=copy.deepcopy(check))
                             for i, check in enumerate(audit["anchors"]) if check["state"] == "contradicted")
        record.update(original_mark_state=audit["state"], witnesses=witnesses,
                      proposal_sha256=_sha256(by_output[ordinal]))
        if record["normalization_complete"]:
            record["state"] = "converged"
        else:
            record["source_hypothesis"] = copy.deepcopy(sources[record["source_ordinal"]])
            record["state"] = "excluded" if witnesses else "blocked"
            (excluded if witnesses else blocked).append(record["source_ordinal"])
    result = dict(version=VERSION, policy=copy.deepcopy(POLICY), scope=POLICY["scope"],
        source_accounting_complete=True, family_source_accounting_complete=True,
        search_complete=expected_source["search_complete"], normalization_complete=normalized,
        source_audit=source_records, output_sources=[dict(output_ordinal=i, source_ordinals=ids)
                                                  for i, ids in enumerate(output_sources)],
        blocking_fallback_source_ordinals=blocked, excluded_fallback_source_ordinals=excluded,
        original_identity_audit=identity, source_sha256=_sha256(expected_source),
        baseline_bundle_sha256=_sha256(bundle), output_views_sha256=_sha256(views),
        observations_sha256=_sha256(observations), anchors_sha256=_sha256(anchors),
        input_sha256=_sha256(dict(refinement=refinement, baseline_bundle=bundle, views=views,
            observations=observations, anchors=anchors, extent_config=policy,
            expected_source=expected_source, original_views=original_views)))
    result["audit_sha256"] = _sha256(result)
    return result


def select_with_family_gate(identity_result, family_audit, *, arm_source_ordinals):
    """Gate an existing arm decision without allowing it to hide a fallback."""
    try:
        return _select_with_family_gate(identity_result, family_audit, arm_source_ordinals)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing or malformed source-aware arm binding: " + str(error)) from error


def _select_with_family_gate(identity, family, mapping):
    _require(family["audit_sha256"] == _sha256({k: v for k, v in family.items() if k != "audit_sha256"}),
             "Source-aware family audit changed after validation")
    _require(family["version"] == VERSION and family["source_accounting_complete"] is True
             and family["family_source_accounting_complete"] is True, "Verified source accounting required")
    _require(isinstance(family["search_complete"], bool) and isinstance(family["normalization_complete"], bool),
             "Explicit family completion flags required")
    _require(identity["state"] in {"accepted", "rejected", "unresolved"}, "Unknown original identity state")
    _require(isinstance(mapping, dict), "Arm proposal ordinal to complete source-ordinal lists required")
    sources = family["source_audit"]
    groups = {row["output_ordinal"]: row["source_ordinals"] for row in family["output_sources"]}
    arm_outputs = {}
    for ordinal, ids in mapping.items():
        _require(type(ordinal) is int and ordinal >= 0 and isinstance(ids, list) and ids,
                 "Invalid arm proposal/source mapping")
        checked = [_index(i, len(sources), "arm source ordinal") for i in ids]
        _require(len(set(checked)) == len(checked), "Repeated arm source ordinal")
        outputs = {sources[i]["output_ordinal"] for i in checked}
        _require(len(outputs) == 1, "One arm proposal cannot mix different family outputs")
        output = next(iter(outputs))
        _require(sorted(checked) == groups[output], "Arm mapping omits or changes source aliases")
        arm_outputs[ordinal] = output
    selected = identity["selected_ordinal"]
    selected_output = None
    selected_converged = False
    if selected is not None:
        _require(type(selected) is int and selected in arm_outputs, "Selected identity is detached from family sources")
        selected_output = arm_outputs[selected]
        selected_converged = all(sources[i]["normalization_complete"] for i in groups[selected_output])
    if identity["state"] == "accepted":
        _require(selected is not None, "Accepted original identity has no selected proposal")
        segments = np.asarray(identity["segments"], float)
        _require(segments.ndim == 3 and segments.shape[1:] == (2, 3) and len(segments)
                 and np.isfinite(segments).all(), "Accepted original identity needs finite segments")
    blocked = family["blocking_fallback_source_ordinals"]
    expected_blocked = [s["source_ordinal"] for s in sources if not s["normalization_complete"] and s["state"] == "blocked"]
    _require(blocked == expected_blocked, "Fallback blocking inventory differs")
    passed = identity["state"] == "accepted" and family["search_complete"] and not blocked and selected_converged
    output = copy.deepcopy(identity)
    output["source_aware_gate"] = dict(passed=bool(passed), family_source_accounting_complete=True,
        normalization_complete=family["normalization_complete"], blocking_fallback_source_ordinals=copy.deepcopy(blocked),
        selected_family_output_ordinal=selected_output, selected_sources_converged=selected_converged,
        source_search_complete=family["search_complete"], scope=POLICY["scope"])
    if identity["state"] == "accepted" and not passed:
        reason = ("incomplete_source_search" if not family["search_complete"] else
                  "source_aware_fallback_remains_possible" if blocked else "source_aware_winner_not_converged")
        output.update(state="unresolved", reason=reason, selected_ordinal=None, segments=np.empty((0, 2, 3)),
                      pre_source_aware_gate_decision=copy.deepcopy(identity))
    return output
