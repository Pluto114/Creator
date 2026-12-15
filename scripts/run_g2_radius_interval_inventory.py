"""Complete saved inventory of conditional fixed-axis radius-squared outer bounds."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import run_g2_projected_mark_inventory as previous

ROOT = previous.ROOT
from creator_eval import rod_radius_intervals as radius  # noqa: E402

VERSION = "radius-interval-full-inventory-1"
RUN = ROOT / ".runtime/experiments/g2-radius-interval-inventory-dev-20261108-001"
PREVIOUS_RUN = previous.RUN
PROTOCOL = ROOT / "docs/experiments/2026-11-08-g2-radius-interval-protocol.md"
PREVIOUS_PLAN_SHA = "998c4ab6c891aa5715783127e774b9cb0ac9c8dc7f4f2841b87a5709ad44b8a9"
PREVIOUS_NORMAL_SHA = "e984ddee840f3154151170dfdaba8f24d5c85818312da7f45602e045b8d04f0a"
CASE_IDS = previous.CASE_IDS
read, sha, write, require, relative, semantic_sha = (
    previous.read, previous.sha, previous.write, previous.require, previous.relative, previous.semantic_sha)


def source_paths():
    base = ROOT / "experiments/src/creator_eval"
    found = set(previous.source_paths()) | {Path(__file__).resolve(), PROTOCOL,
        ROOT / "tests/test_g2_radius_intervals.py"}
    pending = [base / "rod_radius_intervals.py"]
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for name in ([node.module] if node.module else [alias.name for alias in node.names]):
                    candidate = base / (name.replace(".", "/") + ".py")
                    if candidate.is_file():
                        pending.append(candidate)
    return sorted(found)


def input_paths():
    return [*previous.input_paths(), PREVIOUS_RUN / "plan.json", PREVIOUS_RUN / "normal.json",
            *[PREVIOUS_RUN / (case_id + "-inventory.json") for case_id in CASE_IDS]]


def load_inputs():
    require(sha(PREVIOUS_RUN / "plan.json") == PREVIOUS_PLAN_SHA, "Projected plan changed")
    require(sha(PREVIOUS_RUN / "normal.json") == PREVIOUS_NORMAL_SHA, "Projected normal changed")
    plan, normal = read(PREVIOUS_RUN / "plan.json"), read(PREVIOUS_RUN / "normal.json")
    require(normal["plan_sha256"] == PREVIOUS_PLAN_SHA, "Projected run detached from its plan")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Projected dependency changed: " + name)
    cases, raw_receipts = previous.load_inputs()
    projected_receipts = {}
    for case_id in CASE_IDS:
        case = cases[case_id]
        require(case["input_sha256"] == plan["case_input_hashes"][case_id], "Original input context differs")
        summary = [item for item in normal["cases"] if item["case_id"] == case_id]
        require(len(summary) == 1 and summary[0]["state"] == "complete", "Complete projected case required")
        path = PREVIOUS_RUN / (case_id + "-inventory.json")
        require(relative(path) == summary[0]["artifact_path"] and sha(path) == summary[0]["artifact_sha256"],
                "Projected full receipt changed")
        result = read(path)
        require(result["input_sha256"] == case["input_sha256"] and not result["counts"]["projected_audit_errors"],
                "Projected receipt has errors or different inputs")
        outputs = {p["output_ordinal"]: p for p in result["outputs"]}
        require(len(outputs) == len(result["outputs"]) == len(case["proposals"])
                and set(outputs) == set(range(len(outputs))), "Projected output inventory incomplete")
        sources, fallbacks = previous.source_bindings(case, raw_receipts[case_id])
        require(semantic_sha(sources) == semantic_sha(result["sources"]), "Projected source lineage differs")
        require(result["original_possible"] == result["possible_after_diagnostic"]
                == raw_receipts[case_id]["result"]["counterfactual"]["original_possible"],
                "Prior possible inventory changed")
        for proposal in case["proposals"]:
            row = outputs[proposal["ordinal"]]
            binding = row["projected_audit"]["input_binding"]
            require(row["error"] is None and row["hypothesis_sha256"] == semantic_sha(proposal["hypothesis"])
                    and row["original_finite_state"] == proposal["finite"]["state"]
                    and binding["proposal_summary_sha256"] == semantic_sha(proposal), "Projected proposal binding differs")
            require(binding["views_sha256"] == raw_receipts[case_id]["common_input_hashes"]["views_sha256"]
                    and binding["marks_sha256"] == raw_receipts[case_id]["common_input_hashes"]["marks_sha256"],
                    "Projected context binding differs")
        projected_receipts[case_id] = dict(path=relative(path), sha256=summary[0]["artifact_sha256"],
            result=result, outputs=outputs, sources=sources, fallbacks=fallbacks)
    return cases, raw_receipts, projected_receipts


def selected_inventory(proposal, views):
    selected = []
    if proposal["finite"]["state"] == "accepted":
        hypothesis = proposal["hypothesis"]
        for vi in hypothesis["supporting_views"]:
            ci = hypothesis["matches"][vi]["candidate_index"]
            for match in views[vi]["candidates"][ci]["row_matches"]:
                selected.extend((vi, ci, match[0], match[1], side) for side in ("left", "right"))
    return selected


def axis_binding(proposal):
    model, line = proposal["hypothesis"]["model"], proposal["finite"]["line"]
    upstream_axis = {key: model[key] for key in ("anchor", "direction")}
    finite_axis = {key: line[key] for key in ("anchor", "direction")}
    return dict(output_ordinal=proposal["ordinal"], hypothesis_model_sha256=semantic_sha(model),
        finite_line_sha256=semantic_sha(line), hypothesis_axis_sha256=semantic_sha(upstream_axis),
        finite_axis_sha256=semantic_sha(finite_axis),
        full_model_equal=semantic_sha(model) == semantic_sha(line),
        axis_coordinates_equal=semantic_sha(upstream_axis) == semantic_sha(finite_axis))


def inventory(case, projected_receipt):
    counts = Counter(outputs=len(case["proposals"]), sources=len(projected_receipt["sources"]),
        fallbacks=projected_receipt["fallbacks"], accepted=0, rejected=0,
        supporting_view_uses=0, selected_row_uses=0, selected_edge_uses=0)
    axes = []
    for proposal in case["proposals"]:
        state = proposal["finite"]["state"]
        require(state in ("accepted", "rejected"), "Unexpected original finite state")
        counts[state] += 1
        if state == "accepted":
            axes.append(axis_binding(proposal))
            edges = selected_inventory(proposal, case["views"])
            counts["supporting_view_uses"] += len(proposal["hypothesis"]["supporting_views"])
            counts["selected_row_uses"] += len(edges) // 2
            counts["selected_edge_uses"] += len(edges)
    return dict(**counts, full_model_line_mismatch_count=sum(not axis["full_model_equal"] for axis in axes),
        axis_coordinates_mismatch_count=sum(not axis["axis_coordinates_equal"] for axis in axes),
        accepted_axis_bindings=axes)


def full_proposal_hashes(case):
    grouped = {}
    for source in case["family"]["source_audit"]:
        grouped.setdefault(source["output_ordinal"], set()).add(source["proposal_sha256"])
    require(set(grouped) == {p["ordinal"] for p in case["proposals"]}
            and all(len(values) == 1 for values in grouped.values()), "Original full-proposal SHA declarations differ")
    return {ordinal: next(iter(values)) for ordinal, values in grouped.items()}


def diagnose_case(case, raw_receipt, projected_receipt):
    started = time.perf_counter()
    expected = inventory(case, projected_receipt)
    originals = full_proposal_hashes(case)
    counts = Counter(baseline_output_inventory=expected["outputs"], original_source_inventory=expected["sources"],
        original_fallback_inventory=expected["fallbacks"], radius_audit_calls=0, rejected_finite_unknown=0,
        radius_audit_errors=0, reused_raw_output_receipts=expected["outputs"],
        reused_projected_output_receipts=expected["outputs"], reused_raw_fallback_receipts=expected["fallbacks"],
        new_raw_audit_calls=0, new_projected_audit_calls=0, selected_edge_inventory=expected["selected_edge_uses"],
        returned_selected_edge_count=0, returned_bounded_edge_count=0, returned_unknown_edge_count=0,
        returned_edge_interval_evaluations=0, returned_supporting_view_count=0, returned_selected_pair_count=0)
    outputs, audit_seconds = [], 0.0
    for proposal in sorted(case["proposals"], key=lambda p: p["ordinal"]):
        ordinal = proposal["ordinal"]
        raw_row, projected_row = raw_receipt["outputs"][ordinal], projected_receipt["outputs"][ordinal]
        row = dict(output_ordinal=ordinal, hypothesis_sha256=semantic_sha(proposal["hypothesis"]),
            proposal_summary_sha256=semantic_sha(proposal), original_full_proposal_sha256=originals[ordinal],
            original_full_proposal_sha_scope="declared_by_original_family_audit_bound_to_verified_extraction_not_rehashed_from_summary",
            original_finite_state=proposal["finite"]["state"], original_mark_state=raw_row["original_mark_state"],
            reused_raw_witness=raw_row["raw_witness"], error=None,
            raw_receipt=dict(artifact_path=raw_receipt["path"], artifact_sha256=raw_receipt["sha256"],
                output_ordinal=ordinal, full_raw_audit_sha256=semantic_sha(raw_row["raw_audit"])),
            projected_receipt=dict(artifact_path=projected_receipt["path"], artifact_sha256=projected_receipt["sha256"],
                output_ordinal=ordinal, full_projected_audit_sha256=semantic_sha(projected_row["projected_audit"])))
        if proposal["finite"]["state"] != "accepted":
            counts["rejected_finite_unknown"] += 1
            row.update(radius_audit=None, radius_state="unknown", reason="original_finite_not_accepted_algorithm_not_called",
                radius_audit_seconds=0.0, publication_allowed=False,
                source_exclusion_allowed=False, identity_decision_allowed=False)
        else:
            row["axis_binding"] = axis_binding(proposal)
            audit, call_started = None, time.perf_counter()
            try:
                counts["radius_audit_calls"] += 1
                audit = radius.audit_radius_intervals(proposal, case["views"], case["frames"])
                row["radius_audit"] = audit
                require(all(audit[key] is False for key in
                    ("publication_allowed", "source_exclusion_allowed", "identity_decision_allowed")),
                    "Radius diagnostic attempted a formal decision")
                expected_binding = dict(proposal_summary_sha256=row["proposal_summary_sha256"],
                    views_sha256=raw_receipt["common_input_hashes"]["views_sha256"],
                    frames_sha256=raw_receipt["common_input_hashes"]["observation_frames_sha256"],
                    policy_sha256=semantic_sha(radius.POLICY))
                require(all(audit["input_binding"][key] == value for key, value in expected_binding.items())
                        and audit["input_binding"]["input_sha256"] == semantic_sha(expected_binding),
                        "Radius input binding differs")
                require(audit["input_binding"]["axis_source"] == "original_accepted_finite_line"
                        and audit["input_binding"]["axis_sha256"] == row["axis_binding"]["finite_axis_sha256"]
                        and audit["input_binding"]["hypothesis_model_equals_finite_line"]
                        == row["axis_binding"]["full_model_equal"]
                        and audit["input_binding"]["hypothesis_axis_equals_finite_axis"]
                        == row["axis_binding"]["axis_coordinates_equal"], "Fixed finite-axis binding differs")
                edges = audit["edges"]
                expected_edges = selected_inventory(proposal, case["views"])
                require([edge["edge_index"] for edge in edges] == list(range(len(edges)))
                        and [(edge["view_index"], edge["candidate_index"], edge["row_index"],
                              edge["pair_index"], edge["side"]) for edge in edges] == expected_edges,
                        "Complete selected-edge inventory changed")
                require(all((edge["lower_scaled"] is not None and edge["upper_scaled"] is not None)
                            if edge["state"] == "bounded" else
                            (edge["state"] == "unknown" and edge["lower_scaled"] is None and edge["upper_scaled"] is None)
                            for edge in edges), "Unknown edge bounds were not preserved")
                require(audit["counts"]["selected_edge_count"] == len(expected_edges)
                        and audit["aggregate"]["edge_count"] == len(expected_edges), "Edge counts differ")
                if any(edge["state"] == "unknown" for edge in edges):
                    require(audit["state"] == "unknown" and audit["aggregate"]["outer_intersection"] is None,
                            "Unknown edge did not propagate to whole-proposal result")
                for name in ("selected_edge_count", "bounded_edge_count", "unknown_edge_count",
                             "edge_interval_evaluations", "supporting_view_count", "selected_pair_count"):
                    counts["returned_" + name] += audit["counts"][name]
                row.update(radius_audit=audit, radius_state=audit["state"], reason=audit["reason"])
                counts["radius_state_" + audit["state"]] += 1
            except Exception as error:
                counts["radius_audit_errors"] += 1
                row.update(error=repr(error), radius_audit=audit, radius_state="error", reason="audit_failed")
            row["radius_audit_seconds"] = time.perf_counter() - call_started
            audit_seconds += row["radius_audit_seconds"]
        outputs.append(row)
    require(semantic_sha({k: v for k, v in case.items() if k != "input_sha256"}) == case["input_sha256"],
            "Original inputs mutated")
    possible = projected_receipt["result"]["original_possible"]
    return dict(case_id=case["case_id"], input_sha256=case["input_sha256"], expected_inventory=expected,
        counts=dict(counts), outputs=outputs, sources=copy.deepcopy(projected_receipt["sources"]),
        original_identity=copy.deepcopy(case["identity"]), original_cylinder_identity=copy.deepcopy(case["cylinder_identity"]),
        original_qualification=case["qualification"], original_arm_origin_maps=case["origin_maps"],
        original_possible=possible, possible_after_diagnostic=possible,
        original_blocking_fallback_sources=case["family"]["blocking_fallback_source_ordinals"],
        new_counterfactual_performed=False, original_identity_changed=False,
        marks_used_by_radius_algorithm=False, publication_allowed=False, source_exclusion_allowed=False,
        identity_decision_allowed=False, radius_audit_and_validation_seconds=audit_seconds,
        elapsed_seconds=time.perf_counter()-started)


def freeze():
    started = time.perf_counter()
    cases, _, projected_receipts = load_inputs()
    expected = {key: inventory(cases[key], projected_receipts[key]) for key in CASE_IDS}
    for case in cases.values():
        full_proposal_hashes(case)
    sources = {relative(path): sha(path) for path in source_paths()}
    inputs = {relative(path): sha(path) for path in input_paths()}
    RUN.mkdir(exist_ok=False)
    for name in sources:
        target = RUN / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write(RUN / "plan.json", dict(run_id=RUN.name, version=VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_hashes=sources, input_hashes=inputs,
        case_input_hashes={key: value["input_sha256"] for key, value in cases.items()}, expected_inventory=expected,
        cases=list(CASE_IDS), previous_plan_sha256=PREVIOUS_PLAN_SHA, previous_normal_sha256=PREVIOUS_NORMAL_SHA,
        publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False,
        marks_used_by_radius_algorithm=False, gt_read=False, freeze_seconds=time.perf_counter()-started))
    print(json.dumps(dict(state="frozen", plan_sha256=sha(RUN / "plan.json"), inventory=expected)))


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Frozen dependency changed: " + name)
    write(RUN / "normal-started.json", dict(created_at_utc=datetime.now(timezone.utc).isoformat()))
    cases, raw_receipts, projected_receipts = load_inputs()
    rows, counts = [], Counter()
    for case_id in CASE_IDS:
        require(cases[case_id]["input_sha256"] == plan["case_input_hashes"][case_id], "Case binding changed")
        try:
            result = diagnose_case(cases[case_id], raw_receipts[case_id], projected_receipts[case_id])
            counts.update(result["counts"])
            path = RUN / (case_id + "-inventory.json")
            write(path, result)
            rows.append(dict(case_id=case_id, state="complete", error=None, counts=result["counts"],
                original_possible=result["original_possible"], possible_after_diagnostic=result["possible_after_diagnostic"],
                key_outputs=[dict(output_ordinal=p["output_ordinal"], error=p["error"], radius_state=p["radius_state"],
                    aggregate=p["radius_audit"]["aggregate"] if not p["error"] and p["radius_audit"] else None,
                    counts=p["radius_audit"]["counts"] if not p["error"] and p["radius_audit"] else None)
                    for p in result["outputs"] if p["output_ordinal"] in result["original_possible"]],
                radius_audit_and_validation_seconds=result["radius_audit_and_validation_seconds"],
                elapsed_seconds=result["elapsed_seconds"], artifact_path=relative(path), artifact_sha256=sha(path)))
        except Exception as error:
            counts["case_errors"] += 1
            rows.append(dict(case_id=case_id, state="error", error=repr(error)))
            write(RUN / (case_id + "-error.json"), rows[-1])
    counts.setdefault("case_errors", 0)
    result = dict(run_id=RUN.name, plan_sha256=sha(RUN / "plan.json"), cases=rows, counts=dict(counts),
        elapsed_seconds=time.perf_counter()-started, model_calls=0, geometry_fit_calls=0,
        raw_rematching_calls=0, scoring_calls=0, gt_read=False, publication_allowed=False,
        source_exclusion_allowed=False, identity_decision_allowed=False, new_counterfactual_performed=False,
        marks_used_by_radius_algorithm=False, scope="conditional_fixed_axis_infinite_cylinder_necessary_radius_squared_outer_intervals")
    write(RUN / "normal.json", result)
    print(json.dumps(dict(run_id=RUN.name, counts=dict(counts), elapsed_seconds=result["elapsed_seconds"],
                         normal_sha256=sha(RUN / "normal.json"))))
    if counts["case_errors"] or counts["radius_audit_errors"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "freeze", "normal"))
    stage = parser.parse_args().stage
    sys.addaudithook(previous.raw.guard)
    if stage == "preflight":
        cases, _, projected_receipts = load_inputs()
        for case in cases.values():
            full_proposal_hashes(case)
        print(json.dumps({key: inventory(cases[key], projected_receipts[key]) for key in CASE_IDS}))
    elif stage == "freeze":
        freeze()
    else:
        normal()


if __name__ == "__main__":
    main()
