"""Score a sealed saved-input selector replay against both fixed source runs.

Historical scores and GT are opened only after the complete 240-row normal
inventory and original-row bindings have been checked. No old globals change.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_acceptance_replay as metrics
from creator_eval.fixture_physical_metrics import POLICY

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "g2-balanced-seed-axis-dev-20261109-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
RESOLUTIONS = (504, 756)
CASES, ARMS, SCALES = metrics.CASES, metrics.ARMS, metrics.SCALES
METHODS, CONTROLS, EPSILON = metrics.METHODS, metrics.CONTROLS, metrics.EPSILON
read, write, digest, canonical, require = metrics.read, metrics.write, metrics.digest, metrics.canonical, metrics.require
TRACK_FIELDS = (("strategy", "rows"), ("parent", "parent_rows"))
OUTPUT_FIELDS = ("native_state", "native_source_state", "native_segments", "error", "graph",
                 "pre_admission_graph", "pre_unified_graph", "unified_route", "unified_input_binding")
SCORED_FIELDS = ("common_evaluation", "native_evaluation")
COMPLETE_FLAGS = ("execution_complete", "all_workers_complete", "evaluation_allowed")
SOURCE_IDS = {504: "g2-acceptance-replay-dev-20261109-002", 756: "g2-acceptance-756-dev-20261109-001"}


def key(row):
    require(type(row.get("process_res")) is int and type(row.get("repeat")) is int and row["repeat"] == 0,
            "Exact integer resolution and source repeat zero required")
    return tuple(row[name] for name in ("process_res", "case_id", "variant", "fraction"))


def verify_rows(rows, resolutions=RESOLUTIONS):
    expected = {(res, case, arm, scale) for res in resolutions for case in CASES for arm in ARMS for scale in SCALES}
    require(isinstance(rows, list) and len(rows) == len(expected), "Complete planned row count required")
    keys = [key(row) for row in rows]
    require(len(set(keys)) == len(keys) and set(keys) == expected, "Unique complete row inventory required")
    for row in rows:
        require(all(name in row for name in OUTPUT_FIELDS) and row["error"] is None
            and row.get("gt_read") is False and row["native_state"] == "complete"
            and isinstance(row["native_source_state"], str) and isinstance(row["native_segments"], list)
            and isinstance(row["graph"], dict) and row["graph"].get("state") == "complete"
            and isinstance(row["graph"].get("segments"), list), "Execution failure or incomplete algorithm output")
    return dict(zip(keys, rows))


def verify_inventory(normal):
    """Pure gate; no score, truth or historical file is accessed."""
    require(normal.get("gt_read") is False and all(normal.get(name) is True for name in COMPLETE_FLAGS),
            "Incomplete normal execution blocks all evaluation")
    indexed = {field: verify_rows(normal[field]) for _, field in TRACK_FIELDS}
    evidence = normal["case_evidence"]
    expected = {(res, case) for res in RESOLUTIONS for case in CASES}
    identities = [(item["process_res"], item["case_id"]) for item in evidence]
    require(len(evidence) == 10 and len(set(identities)) == 10 and set(identities) == expected,
            "All ten resolution-case receipts required")
    require(all(item.get("all_original_input_bindings_verified") is True and item.get("failed_rows") == 0
        and item.get("error") is None and item.get("gt_read") is False for item in evidence), "Source restoration failed")
    workers = normal["workers"]
    worker_ids = [(item["process_res"], item["case_id"]) for item in workers]
    require(len(workers) == 10 and len(set(worker_ids)) == 10 and set(worker_ids) == expected, "Complete case execution inventory required")
    require(all(item.get("success") is True and type(item.get("exit_code")) is int and item["exit_code"] == 0
        and item.get("timed_out") is False and item.get("process_tree_drained") is True
        and item.get("artifact_bindings_verified") is True for item in workers), "Incomplete case execution")
    require(all(normal["counts"].get(name) == 0 for name in ("failed_rows", "failed_parent_rows", "worker_failures",
        "fresh_rgb_calls", "fresh_da3_calls", "fresh_native_calls", "fresh_reader_calls", "fresh_association_searches")),
        "Saved-input scope or complete execution differs")
    return indexed


def source_truth_declarations(plan):
    """Read only the hash-bound old plans, not their declared GT files."""
    truths = None
    for item in plan["config"]["source_runs"]:
        path = ROOT / ".runtime/experiments" / item["run_id"] / "plan.json"
        require(digest(path) == item["plan_sha256"], "Preselected source plan changed")
        source = read(path)
        require(source["run_id"] == item["run_id"] and source["physical_policy"] == POLICY,
                "Source plan policy differs")
        declared = source["truths"]
        require(truths is None or canonical(truths) == canonical(declared), "Source truth declarations differ")
        truths = declared
    require(truths is not None, "Frozen source truth declarations required")
    return truths


def verify_normal():
    runner = importlib.import_module("run_g2_balanced_seed_axis")
    require(runner.RUN == RUN, "Wrong replay run")
    plan, frozen = runner.frozen_plan()
    normal, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    indexed = verify_inventory(normal)
    require(manifest.get("state") == "normal_complete" and manifest.get("gt_read") is False
        and all(manifest.get(name) is True for name in COMPLETE_FLAGS)
        and manifest["normal_sha256"] == digest(RUN / "normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == frozen["plan_sha256"], "Normal seal or plan binding failed")
    require(plan["physical_policy"] == POLICY and plan["config"]["quality_delta_epsilon"] == EPSILON,
            "Physical policy or comparison epsilon changed")
    verified = []
    evidence_lookup = {(item["process_res"], item["case_id"]): item for item in normal["case_evidence"]}
    for worker in normal["workers"]:
        resolution, case = worker["process_res"], worker["case_id"]
        folder = runner.case_folder(resolution, case)
        require(folder == RUN / "cases" / str(resolution) / case and worker["case_path"] == folder.relative_to(ROOT).as_posix(),
                "Noncanonical case output path")
        require(digest(folder / "completed.json") == worker["completed_sha256"], "Case completion changed")
        completion = read(folder / "completed.json")
        require(completion["complete_execution"] is True and completion["failed_rows"] == 0
            and completion["gt_read"] is False and completion["process_res"] == resolution and completion["case_id"] == case,
            "Case completion is not successful")
        for name, filename in (("normal_sha256", "normal.json"), ("case_evidence_sha256", "case-evidence.json"),
                               ("output_binding_sha256", "output-binding.json")):
            require(digest(folder / filename) == completion[name], "Case artifact changed: " + filename)
        require(completion["output_binding_sha256"] == worker["output_binding_sha256"], "Worker output binding changed")
        runner.verify_output_binding(folder, read(folder / "output-binding.json"))
        evidence = read(folder / "case-evidence.json")
        require(canonical(evidence) == canonical(evidence_lookup[(resolution, case)])
            and all(plan["direct_hashes"].get(name) == value for name, value in evidence["direct_hashes"].items()),
            "Case restoration receipt detached from normal or frozen inputs")
        require(plan["direct_hashes"].get(evidence["source_folder"] + "/normal.json") == evidence["source_normal_sha256"],
                "Historical case-normal binding differs")
        case_normal = read(folder / "normal.json")
        require(case_normal["plan_sha256"] == frozen["plan_sha256"] and case_normal["gt_read"] is False,
                "Case normal is detached from the frozen replay plan")
        for track, field in TRACK_FIELDS:
            rows = case_normal[field]
            require(len(rows) == 12 and len({key(row) for row in rows}) == 12,
                    "Each case must preserve all twelve slots per track")
            for row in rows:
                identity = key(row)
                require(identity[:2] == (resolution, case) and canonical(row) == canonical(indexed[field][identity]),
                        "Aggregate row detached from full case output")
                receipt = row["balanced_replay"]
                require(receipt.get("success") is True and receipt["track"] == track
                    and receipt["source_normal_sha256"] == evidence["source_normal_sha256"]
                    and receipt["source_slot"] == dict(process_res=resolution, case_id=case, variant=row["variant"],
                                                       fraction=row["fraction"], repeat=0)
                    and receipt["refiner_input_key"] == canonical(row["unified_input_binding"]), "Replay receipt identity differs")
                require(type(receipt["reused"]) is bool and math.isfinite(receipt["refiner_elapsed_seconds"])
                    and receipt["refiner_elapsed_seconds"] >= 0, "Missing actual refiner reuse/time receipt")
                require(row["graph"]["balanced_seed_axis"]["input_binding"] == receipt["input_binding"],
                        "Returned refiner graph does not bind the executed input")
        verified.append(dict(process_res=resolution, case_id=case, normal_sha256=completion["normal_sha256"],
                             output_binding_sha256=completion["output_binding_sha256"]))
    sources = load_source_normal(plan)
    compare_source_rows(normal, sources)
    for track, field in TRACK_FIELDS:
        original = {key(row): row for row in sources[field]}
        for row in normal[field]:
            old, receipt = original[key(row)], row["balanced_replay"]
            require(receipt["source_row_sha256"] == canonical(old) and receipt["old_graph_sha256"] == canonical(old["graph"]),
                    "Replay input row or old graph binding changed")
    return {**plan, "truths": source_truth_declarations(plan)}, normal, manifest, sources, verified


def compare_source_rows(current, sources):
    """Only the output graph and declared replay metadata may change."""
    for _, field in TRACK_FIELDS:
        original = {key(row): row for row in sources[field]}
        require(set(original) == set(verify_rows(current[field])), "Source slots do not match replay")
        for row in current[field]:
            old = original[key(row)]
            stripped = {name: value for name, value in row.items() if name not in ("graph", "balanced_replay")}
            require(canonical(stripped) == canonical({name: value for name, value in old.items() if name != "graph"}),
                    "Replay changed original row data outside graph and declared metadata")
            require(all(canonical(row[name]) == canonical(old[name]) for name in
                ("native_state", "native_source_state", "native_segments")), "Native geometry or state changed")
    return True


def load_source_normal(plan):
    sources = dict(rows=[], parent_rows=[])
    declarations = plan["config"]["source_runs"]
    require([item["process_res"] for item in declarations] == list(RESOLUTIONS), "Two predeclared resolution sources required")
    for declaration in declarations:
        resolution = declaration["process_res"]
        require(declaration["run_id"] == SOURCE_IDS[resolution] and type(declaration["repeat"]) is int
            and declaration["repeat"] == 0, "Only fixed source run and repeat zero permitted")
        path = ROOT / ".runtime/experiments" / declaration["run_id"] / "normal.json"
        require(digest(path) == declaration["normal_sha256"], "Source normal bytes changed")
        source = read(path)
        require(source["run_id"] == declaration["run_id"] and source["plan_sha256"] == declaration["plan_sha256"]
            and source["gt_read"] is False and all(source[name] is True for name in COMPLETE_FLAGS),
            "Source normal was not completely sealed")
        for _, field in TRACK_FIELDS:
            chosen = [row for row in source[field] if row["repeat"] == 0]
            verify_rows(chosen, (resolution,))
            sources[field].extend(chosen)
    return sources


def load_source_scores(plan, source_normal):
    """Called only after normal verification; never choose the better old repeat."""
    scored = dict(rows=[], parent_rows=[])
    originals = {field: {key(row): row for row in source_normal[field]} for _, field in TRACK_FIELDS}
    for declaration in plan["config"]["source_runs"]:
        path = ROOT / ".runtime/experiments" / declaration["run_id"] / "evaluation.json"
        require(digest(path) == declaration["evaluation_sha256"], "Predeclared old evaluation bytes changed")
        evaluation = read(path)
        require(evaluation["run_id"] == declaration["run_id"] and evaluation["normal_sha256"] == declaration["normal_sha256"]
            and evaluation["plan_sha256"] == declaration["plan_sha256"] and evaluation["physical_policy"] == POLICY
            and evaluation["truth_hashes"] == {name: item["sha256"] for name, item in plan["truths"].items()},
            "Source score identity, truth or physical policy differs")
        for _, field in TRACK_FIELDS:
            chosen = [row for row in evaluation[field] if row["repeat"] == 0]
            verify_rows(chosen, (declaration["process_res"],))
            for row in chosen:
                require(all(name in row for name in SCORED_FIELDS), "Source score fields missing")
                stripped = {name: value for name, value in row.items() if name not in SCORED_FIELDS}
                require(canonical(stripped) == canonical(originals[field][key(row)]), "Old score detached from entire original row")
            scored[field].extend(chosen)
    return scored


def detailed_comparison(old, new, *, track, category):
    require(key(old)[:2] == key(new)[:2] and old["fraction"] == new["fraction"], "Same resolution, case and scale required")
    result = metrics.comparison(old, new, "common")
    result.update(process_res=new["process_res"], track=track, category=category,
        old_row_key=list(key(old)), new_row_key=list(key(new)),
        false_length_reduction=result["false_length_delta_m"] is not None and result["false_length_delta_m"] < -EPSILON,
        guarded_gap_reduction=result["guarded_gap_delta_m"] is not None and result["guarded_gap_delta_m"] < -EPSILON,
        old_physical=copy.deepcopy(old["common_evaluation"]["physical"]),
        new_physical=copy.deepcopy(new["common_evaluation"]["physical"]),
        old_scoring_error=old["common_evaluation"]["scoring_error"], new_scoring_error=new["common_evaluation"]["scoring_error"])
    result["any_declared_improvement"] = bool(result["recovery_gain"] or result["false_length_reduction"] or result["guarded_gap_reduction"])
    return result


def finite_diagnostic(old, new, track):
    a, b = (row["common_evaluation"]["physical"] for row in (old, new))
    available = a is not None and b is not None
    names = ("segment_count", "boundary_count", "boundary_bijection_state", "boundary_max_error_m",
             "total_length_m", "signed_length_error_m")
    record = dict(row_key=list(key(new)), track=track, available=available,
        old={name: None if a is None else a[name] for name in names},
        new={name: None if b is None else b[name] for name in names},
        old_empty=old["common_evaluation"]["empty"], new_empty=new["common_evaluation"]["empty"],
        old_scoring_error=old["common_evaluation"]["scoring_error"], new_scoring_error=new["common_evaluation"]["scoring_error"],
        scope="Retain finite components, endpoints and length separately; not an additional quality gate")
    record["segment_count_changed"] = available and a["segment_count"] != b["segment_count"]
    record["endpoint_error_delta_m"] = (b["boundary_max_error_m"] - a["boundary_max_error_m"]
        if available and a["boundary_max_error_m"] is not None and b["boundary_max_error_m"] is not None else None)
    record["absolute_length_error_delta_m"] = (abs(b["signed_length_error_m"]) - abs(a["signed_length_error_m"]) if available else None)
    return record


def build_comparisons(current, previous):
    same_slot, controls, finite, native = [], [], [], []
    for track, field in TRACK_FIELDS:
        new = verify_rows(current[field])
        old = verify_rows(previous[field])
        for identity, row in new.items():
            same_slot.append(detailed_comparison(old[identity], row, track=track, category="new_vs_old_same_slot_common"))
            finite.append(finite_diagnostic(old[identity], row, track))
            same_geometry = all(canonical(row[name]) == canonical(old[identity][name]) for name in
                ("native_state", "native_source_state", "native_segments"))
            same_score = canonical(row["native_evaluation"]) == canonical(old[identity]["native_evaluation"])
            native.append(dict(row_key=list(identity), track=track, geometry_and_state_exact=same_geometry,
                evaluation_exact=same_score, applicable=row["native_evaluation"]["applicable"]))
            if row["variant"] in METHODS:
                res, case, _, scale = identity
                for control in CONTROLS:
                    controls.append(detailed_comparison(new[(res, case, control, scale)], row,
                        track=track, category="same_track_same_resolution_common_control"))
    return dict(same_slot_common_comparisons=same_slot, same_batch_common_controls=controls,
        finite_output_diagnostics=finite, native_exact_comparisons=native)


def counts(rows):
    return dict(**metrics.count_comparisons(rows), false_length_reduction=sum(r["false_length_reduction"] for r in rows),
        guarded_gap_reduction=sum(r["guarded_gap_reduction"] for r in rows),
        any_declared_improvement=sum(r["any_declared_improvement"] for r in rows))


def summarize(current, comparisons):
    rows = current["rows"] + current["parent_rows"]
    paired, native = comparisons["same_slot_common_comparisons"], comparisons["native_exact_comparisons"]
    require(len(rows) == len(paired) == len(native) == 240 and len(comparisons["same_batch_common_controls"]) == 360,
            "Complete evaluation comparison inventory required")
    errors = [dict(row_key=list(key(row)), track=track, output=output, error=row[output + "_evaluation"]["scoring_error"])
        for track, field in TRACK_FIELDS for row in current[field] for output in ("common", "native")
        if row[output + "_evaluation"]["scoring_error"]]
    native_exact = all(item["geometry_and_state_exact"] and item["evaluation_exact"] for item in native)
    protected = metrics.protected(paired)
    improvement = any(item["any_declared_improvement"] for item in paired)
    controls = {}
    for track, _ in TRACK_FIELDS:
        values = [item for item in comparisons["same_batch_common_controls"] if item["track"] == track]
        controls[track] = dict(**counts(values), protected=metrics.protected(values), included_in_retention_gate=False)
    return dict(total_rows=240, scoring_errors=len(errors), scoring_failures=errors, native_exact=native_exact,
        old_common_protection_pass=protected, any_declared_improvement=improvement,
        development_retention_gate_passed=not errors and native_exact and protected and improvement,
        same_slot_common=counts(paired), same_batch_common_controls=controls,
        by_resolution={str(res): counts([r for r in paired if r["process_res"] == res]) for res in RESOLUTIONS},
        empty_outputs={output: sum(row[output + "_evaluation"]["empty"] for row in rows if row[output + "_evaluation"]["applicable"])
                       for output in ("common", "native")},
        native_inapplicable=sum(not row["native_evaluation"]["applicable"] for row in rows),
        finite_diagnostic_count=len(comparisons["finite_output_diagnostics"]),
        endpoint_or_component_gate_added=False)


def evaluate():
    started = time.perf_counter()
    plan, normal, manifest, source_normal, verified = verify_normal()
    write(RUN / "evaluation-started.json", dict(normal_sha256=manifest["normal_sha256"], verified_cases=verified,
        scope="All 240 output rows and native/source bindings sealed before historical scores or GT reads"))
    previous = load_source_scores(plan, source_normal)
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared GT bytes changed")
        truth_hashes[cohort] = declaration["sha256"]
        for case in read(path)["cases"]:
            require(case["case_id"] not in truths, "Duplicate truth case")
            truths[case["case_id"]] = case["declared"]
    require(set(truths) == set(CASES), "Complete five-case truth inventory required")
    cache, scoring_counts = {}, Counter()
    for field in ("parent_rows", "rows"):
        metrics.score_all(normal[field], truths, cache, scoring_counts)
    comparisons = build_comparisons(normal, previous)
    summary = summarize(normal, comparisons)
    report = dict(run_id=RUN_ID, normal_sha256=manifest["normal_sha256"], plan_sha256=normal["plan_sha256"],
        physical_policy=POLICY, quality_delta_epsilon=EPSILON, truth_hashes=truth_hashes,
        rows=normal["rows"], parent_rows=normal["parent_rows"], **comparisons, summary=summary,
        development_retention_gate_passed=summary["development_retention_gate_passed"],
        historical_reference=dict(source_runs=plan["config"]["source_runs"], selected_repeat=0,
            rows=previous["rows"], parent_rows=previous["parent_rows"], old_score_rows_reused=240,
            fresh_historical_score_calls=0), scoring_counts=dict(scoring_counts),
        scoring_scope="240 rows; 440 applicable common/native geometries; 40 base-native N/A; exact geometry cache within this evaluation",
        native_policy="Every native state/source/segment is unchanged; recomputed native score must match its frozen source score exactly",
        gt_read=True, model_runs=0, full_photo_pipeline=False, repeatability_verified=False,
        independent_test=False, blind_evaluation=False, formal_G2_GO=False, stable_promotion_allowed=False,
        elapsed_seconds=time.perf_counter()-started,
        scope="One admitted original/seed selector factor on previously seen saved inputs at 504 and 756; not independent or end-to-end validation")
    write(RUN / "evaluation.json", report)
    print(json.dumps(dict(summary=summary, scoring_counts=dict(scoring_counts)), ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
