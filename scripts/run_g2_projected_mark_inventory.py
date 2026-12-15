"""Fixed saved finite-segment distances; no identity or source decision changes."""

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

import run_g2_raw_mark_inventory as raw

ROOT = raw.ROOT
from creator_eval import rod_projected_mark_distance as projected  # noqa: E402

VERSION = "projected-mark-full-inventory-1"
RUN = ROOT / ".runtime/experiments/g2-projected-mark-inventory-dev-20261108-001"
RAW_RUN = raw.RUN
PROTOCOL = ROOT / "docs/experiments/2026-11-08-g2-projected-mark-distance-protocol.md"
RAW_PLAN_SHA = "6262770e8d8c1a1845ab72fbd08b2af97f963df889c7bff4e4502ed8c4115aea"
RAW_NORMAL_SHA = "df5ed1a8a2c14541a30084585d6216d5083bf58791c14e1fc113fd5056cc1cfd"
CASE_IDS = raw.CASE_IDS
read, sha, write, require, relative, semantic_sha = (
    raw.read, raw.sha, raw.write, raw.require, raw.relative, raw._sha256)


def source_paths():
    """Bind the complete dynamically imported old runner closure explicitly."""
    base = ROOT / "experiments/src/creator_eval"
    found = set(raw.source_paths()) | {Path(__file__).resolve(), PROTOCOL,
        ROOT / "tests/test_g2_projected_mark_distance.py"}
    pending = [base / "rod_projected_mark_distance.py"]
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
    return [*raw.input_paths(), RAW_RUN / "plan.json", RAW_RUN / "normal.json",
            *[RAW_RUN / (case_id + "-inventory.json") for case_id in CASE_IDS]]


def load_inputs():
    require(sha(RAW_RUN / "plan.json") == RAW_PLAN_SHA, "Prior raw plan changed")
    require(sha(RAW_RUN / "normal.json") == RAW_NORMAL_SHA, "Prior raw normal changed")
    raw_plan, raw_normal = read(RAW_RUN / "plan.json"), read(RAW_RUN / "normal.json")
    require(raw_normal["plan_sha256"] == RAW_PLAN_SHA, "Prior raw run detached from its plan")
    for name, digest in (raw_plan["source_hashes"] | raw_plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Prior raw input/source changed: " + name)
    cases = raw.load_cases()
    receipts = {}
    for case_id in CASE_IDS:
        case = cases[case_id]
        require(case["input_sha256"] == raw_plan["case_input_hashes"][case_id], "Raw input context differs")
        summaries = [item for item in raw_normal["cases"] if item["case_id"] == case_id]
        require(len(summaries) == 1 and summaries[0]["state"] == "complete", "Raw case receipt missing")
        summary = summaries[0]
        path = RAW_RUN / (case_id + "-inventory.json")
        require(relative(path) == summary["artifact_path"] and sha(path) == summary["artifact_sha256"],
                "Raw full receipt changed")
        result = read(path)
        require(result["input_sha256"] == case["input_sha256"] and not result["counts"]["raw_audit_errors"],
                "Raw receipt inputs or audit errors prevent reuse")
        proposals = {p["ordinal"]: p for p in case["proposals"]}
        outputs = {p["output_ordinal"]: p for p in result["outputs"]}
        audits = {p["ordinal"]: p for p in case["identity"]["proposal_audit"]}
        require(len(proposals) == len(case["proposals"]) == len(outputs) == len(result["outputs"])
                == len(audits) == len(case["identity"]["proposal_audit"])
                and set(proposals) == set(outputs) == set(audits) == set(range(len(proposals))),
                "Complete unique baseline/raw/identity inventory required")
        common = dict(views_sha256=semantic_sha(case["views"]),
            observation_frames_sha256=semantic_sha([{k: frame[k] for k in
                ("view_id", "rgb_sha256", "observations")} for frame in case["frames"]]),
            marks_sha256=semantic_sha(case["marks"]), policy_sha256=semantic_sha(raw.witness.POLICY))
        for ordinal, proposal in proposals.items():
            output = outputs[ordinal]
            hyp_sha = semantic_sha(proposal["hypothesis"])
            require(output["error"] is None and output["hypothesis_sha256"] == hyp_sha
                    and output["original_finite_state"] == proposal["finite"]["state"]
                    and output["original_mark_state"] == audits[ordinal]["state"], "Raw output binding differs")
            audit = output["raw_audit"]
            require(audit["publication_allowed"] is False and audit["source_exclusion_allowed"] is False,
                    "Raw receipt unexpectedly changes formal decisions")
            binding = audit["input_binding"]
            require(binding["hypothesis_sha256"] == hyp_sha
                    and all(binding[key] == value for key, value in common.items())
                    and binding["raw_assignment_sha256"] == semantic_sha(audit["raw_assignment"]),
                    "Raw complete receipt context differs")
            require(output["raw_witness"] == bool(audit["witness_mark_indices"]), "Raw witness flag differs")
        receipts[case_id] = dict(path=relative(path), sha256=summary["artifact_sha256"],
            result=result, outputs=outputs, common_input_hashes=common)
    return cases, receipts


def source_bindings(case, receipt):
    proposals = {p["ordinal"]: p for p in case["proposals"]}
    lineage = {p["source_ordinal"]: p for p in case["lineage"]}
    sources = {p["source_ordinal"]: p for p in case["family"]["source_audit"]}
    require(len(lineage) == len(case["lineage"]) == len(sources) == len(case["family"]["source_audit"])
            and set(lineage) == set(sources) == set(range(len(case["parents"]))), "Source inventory incomplete")
    expected = {p["output_ordinal"]: p["source_ordinals"] for p in case["family"]["output_sources"]}
    require(len(expected) == len(case["family"]["output_sources"]) and set(expected) == set(proposals)
            and all(sorted(expected[o]) == sorted(s for s, row in lineage.items() if row["output_ordinal"] == o)
                    for o in proposals), "Complete output/source mapping differs")
    raw_fallbacks = {p["source_ordinal"]: p for p in receipt["result"]["fallbacks"]}
    bindings, fallbacks = [], 0
    for ordinal in sorted(sources):
        source, link, parent = sources[ordinal], lineage[ordinal], case["parents"][ordinal]
        require(source["source_sha256"] == link["source_sha256"] == semantic_sha(parent)
                and all(source[k] == link[k] for k in ("output_ordinal", "normalization_complete", "terminal_state")),
                "Original source lineage differs")
        output = source["output_ordinal"]
        output_receipt = receipt["outputs"][output]
        if not source["normalization_complete"]:
            fallbacks += 1
            require(semantic_sha(source["source_hypothesis"]) == semantic_sha(parent)
                    == output_receipt["hypothesis_sha256"], "Original fallback hypothesis differs")
            for vi in parent["supporting_views"]:
                require(parent["matches"][vi]["candidate_index"] < len(case["original_views"][vi]["candidates"]),
                        "Fallback switched to appended candidate")
            old = raw_fallbacks[ordinal]
            require(old["source_sha256"] == source["source_sha256"] and old["output_ordinal"] == output
                    and old["reused_complete_output_audit_sha256"] == semantic_sha(output_receipt["raw_audit"]),
                    "Prior fallback full receipt differs")
        bindings.append(dict(source_ordinal=ordinal, source_sha256=source["source_sha256"],
            output_ordinal=output, output_hypothesis_sha256=output_receipt["hypothesis_sha256"],
            original_normalization_complete=source["normalization_complete"],
            original_terminal_state=source["terminal_state"], original_family_state=source["state"],
            original_source_audit_sha256=semantic_sha(source), original_lineage_sha256=semantic_sha(link),
            reused_raw_witness=output_receipt["raw_witness"], source_exclusion_allowed=False))
    require(set(raw_fallbacks) == {s["source_ordinal"] for s in bindings if not s["original_normalization_complete"]}
            and len(raw_fallbacks) == len(receipt["result"]["fallbacks"]) == fallbacks,
            "Full fallback reuse inventory differs")
    return bindings, fallbacks


def inspect_inventory(case, receipt):
    bindings, fallbacks = source_bindings(case, receipt)
    states = Counter(p["finite"]["state"] for p in case["proposals"])
    require(set(states) <= {"accepted", "rejected"}, "Unexpected original finite state")
    return dict(outputs=len(case["proposals"]), sources=len(bindings), fallbacks=fallbacks,
        original_finite_states=dict(states), original_possible=receipt["result"]["counterfactual"]["original_possible"])


def diagnose_case(case, receipt):
    started = time.perf_counter()
    bindings, fallbacks = source_bindings(case, receipt)
    counts = Counter(baseline_output_inventory=len(case["proposals"]), original_source_inventory=len(bindings),
        original_fallback_inventory=fallbacks, reused_complete_raw_output_receipts=0,
        reused_complete_raw_fallback_receipts=fallbacks, new_raw_audit_calls=0, projected_audit_calls=0,
        accepted_finite_audit_calls=0, rejected_finite_unknown_audit_calls=0, projected_audit_errors=0,
        computed_mark_distances=0, unknown_mark_distances=0, computed_projection_views=0,
        computed_projected_segments=0)
    outputs = []
    for proposal in sorted(case["proposals"], key=lambda p: p["ordinal"]):
        ordinal = proposal["ordinal"]
        prior = receipt["outputs"][ordinal]
        counts["reused_complete_raw_output_receipts"] += 1
        row = dict(output_ordinal=ordinal, hypothesis_sha256=prior["hypothesis_sha256"],
            original_finite_state=prior["original_finite_state"], original_mark_state=prior["original_mark_state"],
            reused_raw_witness=prior["raw_witness"], raw_receipt=dict(artifact_path=receipt["path"],
                artifact_sha256=receipt["sha256"], output_ordinal=ordinal,
                full_raw_audit_sha256=semantic_sha(prior["raw_audit"])), error=None)
        try:
            counts["projected_audit_calls"] += 1
            key = ("accepted_finite_audit_calls" if proposal["finite"]["state"] == "accepted"
                   else "rejected_finite_unknown_audit_calls")
            counts[key] += 1
            audit = projected.audit_projected_marks(proposal, case["views"], case["marks"])
            require(audit["object_membership_state"] == "unknown" and all(audit[key] is False for key in
                    ("publication_allowed", "source_exclusion_allowed", "identity_decision_allowed")),
                    "Projection diagnostic attempted a formal decision")
            require(len(audit["marks"]) == len(case["marks"]), "Projection mark inventory changed")
            expected_binding = dict(proposal_summary_sha256=semantic_sha(proposal),
                views_sha256=receipt["common_input_hashes"]["views_sha256"],
                marks_sha256=receipt["common_input_hashes"]["marks_sha256"], policy_sha256=semantic_sha(projected.POLICY))
            require(all(audit["input_binding"][key] == value for key, value in expected_binding.items())
                    and audit["input_binding"]["input_sha256"] == semantic_sha(expected_binding),
                    "Projected summary input binding differs")
            computed = sum(mark["state"] == "computed" for mark in audit["marks"])
            if proposal["finite"]["state"] != "accepted":
                require(computed == 0, "Rejected finite geometry was used")
            require(all((mark["critical_radius_exact"] is not None)
                        if mark["state"] == "computed" else
                        (mark["critical_radius_exact"] is None and mark["critical_radius_px"] is None)
                        for mark in audit["marks"]), "Unknown/zero distance representation differs")
            require(all(mark["critical_radius_px"] == 0.0 for mark in audit["marks"]
                        if mark["critical_radius_exact"] is not None
                        and mark["critical_radius_exact"]["numerator"] == "0"), "Computed zero was not preserved")
            counts["computed_mark_distances"] += computed
            counts["unknown_mark_distances"] += len(audit["marks"]) - computed
            counts["computed_projection_views"] += sum(v["state"] == "computed" for v in audit["projection_views"])
            counts["computed_projected_segments"] += sum(len(v["segments"]) for v in audit["projection_views"]
                                                        if v["state"] == "computed")
            row["projected_audit"] = audit
        except Exception as error:
            counts["projected_audit_errors"] += 1
            row.update(error=repr(error), projected_audit=None)
        outputs.append(row)
    require(semantic_sha({k: v for k, v in case.items() if k != "input_sha256"}) == case["input_sha256"],
            "Original inputs mutated")
    possible = [p["ordinal"] for p in case["identity"]["proposal_audit"] if p["state"] in ("supported", "unresolved")]
    return dict(case_id=case["case_id"], input_sha256=case["input_sha256"], counts=dict(counts),
        outputs=outputs, sources=bindings, reused_raw_artifact=dict(path=receipt["path"], sha256=receipt["sha256"]),
        original_identity=copy.deepcopy(case["identity"]), original_cylinder_identity=copy.deepcopy(case["cylinder_identity"]),
        original_qualification=case["qualification"], original_arm_origin_maps=case["origin_maps"],
        original_possible=possible, possible_after_diagnostic=possible,
        original_blocking_fallback_sources=case["family"]["blocking_fallback_source_ordinals"],
        new_counterfactual_performed=False, original_identity_changed=False,
        object_membership_state="unknown", publication_allowed=False, source_exclusion_allowed=False,
        identity_decision_allowed=False, elapsed_seconds=time.perf_counter()-started)


def freeze():
    started = time.perf_counter()
    cases, receipts = load_inputs()
    inventory = {key: inspect_inventory(cases[key], receipts[key]) for key in CASE_IDS}
    sources = {relative(path): sha(path) for path in source_paths()}
    inputs = {relative(path): sha(path) for path in input_paths()}
    RUN.mkdir(exist_ok=False)
    for name in sources:
        target = RUN / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write(RUN / "plan.json", dict(run_id=RUN.name, version=VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_hashes=sources, input_hashes=inputs,
        case_input_hashes={key: value["input_sha256"] for key, value in cases.items()},
        expected_inventory=inventory, cases=list(CASE_IDS), raw_plan_sha256=RAW_PLAN_SHA,
        raw_normal_sha256=RAW_NORMAL_SHA, publication_allowed=False, source_exclusion_allowed=False,
        identity_decision_allowed=False, gt_read=False, freeze_seconds=time.perf_counter()-started))
    print(json.dumps(dict(state="frozen", plan_sha256=sha(RUN / "plan.json"), inventory=inventory)))


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Frozen dependency changed: " + name)
    write(RUN / "normal-started.json", dict(created_at_utc=datetime.now(timezone.utc).isoformat()))
    cases, receipts = load_inputs()
    rows, counts = [], Counter()
    for case_id in CASE_IDS:
        require(cases[case_id]["input_sha256"] == plan["case_input_hashes"][case_id], "Case binding changed")
        try:
            result = diagnose_case(cases[case_id], receipts[case_id])
            counts.update(result["counts"])
            path = RUN / (case_id + "-inventory.json")
            write(path, result)
            key_outputs = [p for p in result["outputs"] if p["output_ordinal"] in result["original_possible"]]
            rows.append(dict(case_id=case_id, state="complete", error=None, counts=result["counts"],
                original_possible=result["original_possible"], possible_after_diagnostic=result["possible_after_diagnostic"],
                key_outputs=[dict(output_ordinal=p["output_ordinal"], error=p["error"],
                    aggregate=p["projected_audit"]["aggregate"] if p["projected_audit"] else None,
                    marks=[{key: m[key] for key in ("mark_index", "view_id", "original_supporting_view", "state",
                        "reason", "critical_radius_exact", "critical_radius_px")} for m in p["projected_audit"]["marks"]]
                    if p["projected_audit"] else None) for p in key_outputs],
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
        scope="fixed_saved_geometry_linf_mark_distances_no_object_envelope_or_identity_exclusion")
    write(RUN / "normal.json", result)
    print(json.dumps(dict(run_id=RUN.name, counts=dict(counts), elapsed_seconds=result["elapsed_seconds"],
                         normal_sha256=sha(RUN / "normal.json"))))
    if counts["case_errors"] or counts["projected_audit_errors"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "freeze", "normal"))
    stage = parser.parse_args().stage
    sys.addaudithook(raw.guard)
    if stage == "preflight":
        cases, receipts = load_inputs()
        print(json.dumps({key: inspect_inventory(cases[key], receipts[key]) for key in CASE_IDS}))
    elif stage == "freeze":
        freeze()
    else:
        normal()


if __name__ == "__main__":
    main()
