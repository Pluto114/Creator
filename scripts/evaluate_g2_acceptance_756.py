"""Evaluate one sealed 756 run and the predeclared 504 repeat-zero control.

No historical runner globals are changed. Old scores and truth are opened only
after the independent 120-slot, five-worker normal gate and artifact checks.
Cross-resolution comparisons are resource diagnostics, not new-method gains.
"""

from __future__ import annotations

import copy
import importlib
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_acceptance_replay as metrics
from creator_eval.fixture_physical_metrics import POLICY

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "g2-acceptance-756-dev-20261109-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
OLD_RUN_ID = "g2-acceptance-replay-dev-20261109-002"
CASES, ARMS, SCALES = metrics.CASES, metrics.ARMS, metrics.SCALES
METHODS, CONTROLS, EPSILON = metrics.METHODS, metrics.CONTROLS, metrics.EPSILON
read, write, digest, canonical, require = metrics.read, metrics.write, metrics.digest, metrics.canonical, metrics.require
SCORED_FIELDS = ("common_evaluation", "native_evaluation")
COMPLETE_FLAGS = ("execution_complete", "all_workers_complete", "evaluation_allowed")
OUTPUT_FIELDS = ("native_state", "native_source_state", "native_segments", "error", "graph",
                 "pre_admission_graph", "pre_unified_graph", "unified_route", "unified_input_binding")


def row_key(row):
    require(type(row.get("repeat")) is int, "Repeat must be an integer, not a boolean")
    return tuple(row[name] for name in ("repeat", "case_id", "variant", "fraction"))


def verify_rows(rows, *, repeats, process_res):
    expected = {(rep, case, arm, scale) for rep in repeats for case in CASES for arm in ARMS for scale in SCALES}
    require(isinstance(rows, list) and len(rows) == len(expected), "Complete row count required")
    identities = [row_key(row) for row in rows]
    require(len(set(identities)) == len(identities) and set(identities) == expected, "Unique exact row inventory required")
    for row in rows:
        require(all(name in row for name in OUTPUT_FIELDS) and row.get("process_res") == process_res
            and row.get("error") is None and "error" in row
            and row.get("gt_read") is False and row.get("native_state") == "complete"
            and isinstance(row.get("native_source_state"), str)
            and isinstance(row.get("native_segments"), list)
            and isinstance(row.get("graph"), dict) and row["graph"].get("state") == "complete"
            and isinstance(row["graph"].get("segments"), list), "Failed or incomplete output row")
    return dict(zip(identities, rows))


def verify_inventory(normal, *, repeats=(0,), process_res=756):
    """Pure inventory and shared-input gate; no artifact or truth IO."""
    require(normal.get("gt_read") is False and all(normal.get(name) is True for name in COMPLETE_FLAGS),
            "Incomplete normal execution blocks evaluation")
    indexed = {field: verify_rows(normal[field], repeats=repeats, process_res=process_res)
               for field in ("rows", "parent_rows")}
    workers = normal.get("workers", [])
    expected_workers = {(rep, case) for rep in repeats for case in CASES}
    require(len(workers) == len(expected_workers), "Complete worker count required")
    identities = [(w.get("repeat"), w.get("case_id")) for w in workers]
    require(all(type(w.get("repeat")) is int for w in workers) and len(set(identities)) == len(identities)
        and set(identities) == expected_workers, "Unique exact worker inventory required")
    for worker in workers:
        require(type(worker.get("exit_code")) is int and worker["exit_code"] == 0
            and worker.get("success") is True and worker.get("timed_out") is False
            and worker.get("process_tree_drained") is True and worker.get("artifact_bindings_verified") is True,
            "Unverified or unfinished worker blocks evaluation")
    counts = normal.get("counts", {})
    require(all(counts.get(name) == 0 for name in ("failed_rows", "failed_parent_rows", "worker_failures")),
            "Failed inventory cannot be scored as successful")
    require(all(counts.get(name) == len(expected_workers) for name in
        ("fresh_rgb_completed", "fresh_da3_completed", "fresh_base_snapshots")), "Fresh computation counts differ")
    for rep, case in expected_workers:
        rows = [row for field in indexed.values() for key, row in field.items() if key[:2] == (rep, case)]
        for name in ("base_snapshot_id", "context_sha256"):
            values = [row.get(name) for row in rows]
            require(all(isinstance(v, str) and len(v) == 64 for v in values) and len(set(values)) == 1,
                    "All same-case arms and scales must share the fresh " + name)
    return indexed


def verify_normal():
    runner = importlib.import_module("run_g2_acceptance_756")
    require(runner.RUN == RUN and runner.REPEATS == (0,), "Wrong single-repeat runner")
    plan, frozen = runner.frozen_plan()
    normal, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    indexed = verify_inventory(normal)
    require(manifest.get("state") == "normal_complete" and manifest.get("gt_read") is False
        and all(manifest.get(name) is True for name in COMPLETE_FLAGS), "Normal manifest is incomplete")
    require(manifest["normal_sha256"] == digest(RUN / "normal.json") and manifest["plan_sha256"]
        == normal["plan_sha256"] == frozen["plan_sha256"], "Normal/plan file binding failed")
    require(plan["config"]["quality_delta_epsilon"] == EPSILON and plan["physical_policy"] == POLICY
        and plan["process_res"] == 756 and plan["config"]["model"] == "large",
        "Frozen physical policy or LARGE 756 configuration differs")
    verified = []
    case_evidence = normal["repeatability_cases"]
    require(len(case_evidence) == len(CASES) and {(r["repeat"], r["case_id"]) for r in case_evidence}
        == {(0, case) for case in CASES}, "Complete five-case input receipts required")
    for worker in normal["workers"]:
        folder = runner.case_folder(0, worker["case_id"])
        require(folder.relative_to(ROOT).as_posix() == worker["case_path"], "Worker path differs")
        require(digest(folder / "completed.json") == worker["completion_sha256"], "Completion changed")
        completion = read(folder / "completed.json")
        require(completion.get("complete_execution") is True and completion.get("failed_rows") == 0
            and completion.get("gt_read") is False and completion.get("repeat") == 0
            and completion.get("case_id") == worker["case_id"], "Incomplete worker completion")
        for field, filename in (("output_binding_sha256", "output-binding.json"), ("normal_sha256", "normal.json"),
                               ("repeatability_case_sha256", "repeatability-case.json")):
            require(digest(folder / filename) == worker[field] == completion[field], "Worker artifact changed: " + filename)
        runner.verify_output_binding(folder, read(folder / "output-binding.json"))
        evidence = read(folder / "repeatability-case.json")
        require(canonical(evidence) == canonical(next(r for r in case_evidence if r["case_id"] == worker["case_id"])),
                "Aggregate input receipt detached from sealed worker")
        case = next(c for c in plan["cases"] if c["case_id"] == worker["case_id"])
        require(canonical(evidence["input_semantics"]) == canonical(runner.input_semantics(plan, case))
            and canonical(evidence["environment_semantics"]) == canonical(plan["environment"]),
            "Worker inputs or environment detached from frozen plan")
        depth_report = read(folder / "depth/report.json")
        require(depth_report.get("ok") is True and depth_report.get("gt_read") is False
            and depth_report["model"] == plan["local_model"]["repo_id"]
            and depth_report["model_revision"] == plan["local_model"]["revision"],
            "Actual model report is not the frozen LARGE model")
        runner.validate_prediction_resolution(depth_report)
        runner.validate_point_resolution(folder, case, depth_report, read(folder / "integration.json"))
        case_normal = read(folder / "normal.json")
        for field in ("rows", "parent_rows"):
            rows = case_normal[field]
            require(len(rows) == len(ARMS) * len(SCALES) and len({row_key(r) for r in rows}) == len(rows),
                    "Case normal slot count differs")
            require(all(row_key(row)[:2] == (0, worker["case_id"]) and
                canonical(row) == canonical(indexed[field][row_key(row)]) for row in rows),
                "Aggregate normal row detached from sealed case output")
        verified.append(dict(case_id=worker["case_id"], normal_sha256=worker["normal_sha256"],
                             output_binding_sha256=worker["output_binding_sha256"]))
    return plan, normal, manifest, verified


def bind_scored_rows(normal, evaluation):
    """Bind all old scored rows to both sealed old repetitions, then select zero."""
    original = verify_inventory(normal, repeats=(0, 1), process_res=504)
    selected = {}
    for field in ("rows", "parent_rows"):
        scored = verify_rows(evaluation[field], repeats=(0, 1), process_res=504)
        for identity, row in scored.items():
            require(all(name in row for name in SCORED_FIELDS), "Historical scored row lacks evaluation")
            stripped = {name: value for name, value in row.items() if name not in SCORED_FIELDS}
            require(canonical(stripped) == canonical(original[field][identity]),
                    "Historical score detached from its original full normal row")
        selected[field] = [row for row in evaluation[field] if row["repeat"] == 0]
    return selected


def compare_input_conditions(current, historical):
    """Compare full input records except declared resolution and source inventory."""
    result = []
    inventories = []
    for normal, repeats in ((current, (0,)), (historical, (0, 1))):
        records = normal["repeatability_cases"]
        expected = {(rep, case) for rep in repeats for case in CASES}
        require(len(records) == len(expected) and {(r["repeat"], r["case_id"]) for r in records} == expected,
                "Complete input-condition inventory required")
        inventories.append({r["case_id"]: r for r in records if r["repeat"] == 0})
    for case in CASES:
        now_record, old_record = (inventory[case] for inventory in inventories)
        require(canonical(now_record["environment_semantics"]) == canonical(old_record["environment_semantics"]),
                "Cross-resolution worker environment changed")
        now, old = (record["input_semantics"] for record in (now_record, old_record))
        require(now["process_res"] == 756 and old["process_res"] == 504, "Resolution conditions differ")
        omit = {"process_res", "source_hashes"}
        require(canonical({k: v for k, v in now.items() if k not in omit}) ==
                canonical({k: v for k, v in old.items() if k not in omit}),
                "Cross-resolution RGB/CAD/method/marks/model/seed input mismatch")
        shared = now["source_hashes"].keys() & old["source_hashes"].keys()
        changed = [name for name in sorted(shared) if now["source_hashes"][name] != old["source_hashes"][name]]
        require(not changed, "A shared frozen source changed between resource conditions")
        result.append(dict(case_id=case, fixed_input_fields_equal=True, worker_environment_equal=True, shared_source_hashes_equal=True,
            current_only_sources=sorted(now["source_hashes"].keys() - old["source_hashes"].keys()),
            historical_only_sources=sorted(old["source_hashes"].keys() - now["source_hashes"].keys()),
            current_input_sha256=canonical(now), historical_input_sha256=canonical(old)))
    return result


def compare_plan_conditions(current, historical):
    names = ("cases", "direct_hashes", "method", "method_sha256", "cad", "anchors", "local_model", "environment")
    require(current["process_res"] == 756 and historical["process_res"] == 504, "Plan resolutions differ")
    for name in names:
        require(canonical(current[name]) == canonical(historical[name]), "Cross-resolution plan input changed: " + name)
    new, old = current["source_hashes"], historical["source_hashes"]
    shared = new.keys() & old.keys()
    require(shared and all(new[name] == old[name] for name in shared), "Shared algorithm/upstream source changed")
    return dict(equal_plan_fields=list(names), equal_shared_source_count=len(shared),
        current_only_sources=sorted(new.keys() - old.keys()), historical_only_sources=sorted(old.keys() - new.keys()),
        native_camera_arrays_forced_equal=False, native_camera_scope="Resolution-specific export rounding may differ")


def load_fixed_504(plan, current):
    declaration = plan["config"]["baseline_504"]
    require(declaration["run_id"] == OLD_RUN_ID and type(declaration["repeat"]) is int
        and declaration["repeat"] == 0, "Only predeclared 504 repeat zero may be selected")
    loaded = {}
    for name in ("plan", "normal", "evaluation"):
        record = declaration[name]
        expected = f".runtime/experiments/{OLD_RUN_ID}/{name}.json"
        require(record["path"] == expected and digest(ROOT / record["path"]) == record["sha256"],
                "Frozen 504 reference binding failed: " + name)
        loaded[name] = read(ROOT / record["path"])
    normal, evaluation = loaded["normal"], loaded["evaluation"]
    require(normal["run_id"] == evaluation["run_id"] == OLD_RUN_ID
        and evaluation["normal_sha256"] == declaration["normal"]["sha256"]
        and evaluation["plan_sha256"] == normal["plan_sha256"] == declaration["plan"]["sha256"]
        and evaluation["physical_policy"] == POLICY
        and evaluation["truth_hashes"] == {name: truth["sha256"] for name, truth in plan["truths"].items()},
        "Historical evaluation policy, truth or normal binding differs")
    selected = bind_scored_rows(normal, evaluation)
    conditions = compare_input_conditions(current, normal)
    plan_conditions = compare_plan_conditions(plan, loaded["plan"])
    return selected, dict(case_inputs=conditions, plan=plan_conditions)


def detailed_comparison(control, current, output, *, control_track, current_track, category):
    result = metrics.comparison(control, current, output)
    result.update(category=category, control_track=control_track, current_track=current_track,
        control_process_res=control["process_res"], current_process_res=current["process_res"],
        control_row_key=list(row_key(control)), current_row_key=list(row_key(current)),
        control_physical=copy.deepcopy(control[output + "_evaluation"]["physical"]),
        current_physical=copy.deepcopy(current[output + "_evaluation"]["physical"]),
        control_empty=control[output + "_evaluation"]["empty"], current_empty=current[output + "_evaluation"]["empty"],
        control_scoring_error=control[output + "_evaluation"]["scoring_error"],
        current_scoring_error=current[output + "_evaluation"]["scoring_error"])
    return result


def control_coverage(old_candidate, old_control, current_control, output):
    require(all(row["repeat"] == 0 for row in (old_candidate, old_control, current_control))
        and len({(row["case_id"], row["fraction"]) for row in (old_candidate, old_control, current_control)}) == 1
        and old_candidate["process_res"] == old_control["process_res"] == 504 and current_control["process_res"] == 756
        and old_control["variant"] == current_control["variant"] in CONTROLS,
        "Coverage requires the fixed same-case/scale 504 candidate and same control across resolutions")
    result = detailed_comparison(old_candidate, current_control, output, control_track="strategy",
        current_track="strategy", category="756_control_vs_fixed_504_strategy")
    previous = metrics.comparison(old_control, old_candidate, output)
    values = [result[name] for name in ("recovery_delta", "false_length_delta_m", "guarded_gap_delta_m")]
    assessed = result["available"] and not result["control_scoring_error"] and not result["current_scoring_error"]
    assessed = assessed and all(value is not None for value in values)
    coverage = bool(values[0] >= -EPSILON and values[1] <= EPSILON and values[2] <= EPSILON) if assessed else None
    previous_gain = previous["recovery_gain"] and metrics.protected([previous])
    result.update(candidate_504_variant=old_candidate["variant"], control_756_variant=current_control["variant"],
        previous_504_same_control_comparison=previous, previous_504_protected_recovery_gain=previous_gain,
        control_covers_504_candidate_recovery=coverage,
        covers_previous_504_positive_recovery_gain=bool(previous_gain and coverage) if assessed else None,
        coverage_reason=None if assessed else "not_applicable_or_recovery_metric_unavailable_or_score_error",
        coverage_scope="Recovery not lower and false/gap length not higher under old epsilon; not finite-structure superiority")
    return result


def build_comparisons(current, historical):
    indexed = {track: verify_rows(current[field], repeats=(0,), process_res=756)
               for track, field in (("strategy", "rows"), ("parent", "parent_rows"))}
    old = {track: verify_rows(historical[field], repeats=(0,), process_res=504)
           for track, field in (("strategy", "rows"), ("parent", "parent_rows"))}
    relative, controls, boundary, gains, cross, coverage = [], [], [], [], [], []
    for identity, row in indexed["strategy"].items():
        for output in ("common", "native"):
            relative.append(detailed_comparison(indexed["parent"][identity], row, output,
                control_track="parent", current_track="strategy", category="same_756_arm_parent_vs_strategy"))
    for track, rows in indexed.items():
        for identity, row in rows.items():
            rep, case, arm, scale = identity
            for output in ("common", "native"):
                cross.append(detailed_comparison(old[track][identity], row, output,
                    control_track=track, current_track=track, category="fixed_504_vs_756_same_arm"))
            if arm not in METHODS:
                continue
            for output in ("common", "native"):
                for control in CONTROLS:
                    controls.append(detailed_comparison(rows[(rep, case, control, scale)], row, output,
                        control_track=track, current_track=track, category="same_756_batch_control"))
                    if track == "strategy":
                        coverage.append(control_coverage(old[track][identity], old[track][(rep, case, control, scale)],
                                                         rows[(rep, case, control, scale)], output))
                if arm == "baseline_boundary":
                    boundary.append(detailed_comparison(rows[(rep, case, "baseline", scale)], row, output,
                        control_track=track, current_track=track, category="same_756_boundary_vs_baseline"))
            if arm != "cylinder_support":
                gains.append(detailed_comparison(rows[(rep, case, "base", scale)], row, "common",
                    control_track=track, current_track=track, category="same_756_baseline_or_boundary_vs_base"))
    return dict(relative_parent_comparisons=relative, same_batch_comparisons=controls,
        boundary_comparisons=boundary, base_gain_comparisons=gains,
        cross_resolution_same_arm_comparisons=cross, cross_resolution_control_coverage=coverage)


def summarize(current, comparisons):
    relative = [r for r in comparisons["relative_parent_comparisons"]
                if not (r["variant"] == "base" and r["output"] == "native")]
    controls = [r for r in comparisons["same_batch_comparisons"] if r["current_track"] == "strategy" and r["output"] == "common"]
    gains = [r for r in comparisons["base_gain_comparisons"] if r["current_track"] == "strategy"]
    rows = current["rows"] + current["parent_rows"]
    errors = sum(bool(row[o + "_evaluation"]["scoring_error"]) for row in rows for o in ("common", "native"))
    passed = not errors and metrics.protected(relative) and metrics.protected(controls) and any(r["recovery_gain"] for r in gains)
    coverage = comparisons["cross_resolution_control_coverage"]
    return dict(repeat=0, total_rows=len(rows), scoring_errors=errors, development_gate_passed=passed,
        relative_parent=metrics.count_comparisons(relative), same_batch_strategy_common_controls=metrics.count_comparisons(controls),
        baseline_or_boundary_vs_base=metrics.count_comparisons(gains),
        diagnostics={name: dict(total=len(values), applicable=sum(r["applicable"] for r in values),
            inapplicable=sum(not r["applicable"] for r in values),
            applicable_metrics=metrics.count_comparisons([r for r in values if r["applicable"]]))
            for name, values in comparisons.items()},
        cross_resolution_coverage_counts=dict(total=len(coverage),
            assessed=sum(r["control_covers_504_candidate_recovery"] is not None for r in coverage),
            covered=sum(r["control_covers_504_candidate_recovery"] is True for r in coverage),
            previous_positive_gains=sum(r["previous_504_protected_recovery_gain"] for r in coverage),
            previous_positive_gains_covered=sum(r["covers_previous_504_positive_recovery_gain"] is True for r in coverage)),
        empty_outputs={o: sum(row[o + "_evaluation"]["empty"] for row in rows if row[o + "_evaluation"]["applicable"])
                       for o in ("common", "native")})


def evaluate():
    started = time.perf_counter()
    plan, normal, manifest, verified = verify_normal()
    write(RUN / "evaluation-started.json", dict(normal_sha256=manifest["normal_sha256"], verified_workers=verified,
        scope="All 120 current slots and five fresh worker artifacts sealed before historical scores or GT are opened"))
    historical, input_conditions = load_fixed_504(plan, normal)
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = declaration["sha256"]
        for case in read(path)["cases"]:
            require(case["case_id"] not in truths, "Duplicate truth case")
            truths[case["case_id"]] = case["declared"]
    require(set(truths) == set(CASES), "Complete five-case truth inventory required")
    cache, counts = {}, Counter()
    for field in ("parent_rows", "rows"):
        metrics.score_all(normal[field], truths, cache, counts)
    comparisons = build_comparisons(normal, historical)
    summary = summarize(normal, comparisons)
    result = dict(run_id=RUN_ID, normal_sha256=manifest["normal_sha256"], plan_sha256=normal["plan_sha256"],
        physical_policy=POLICY, quality_delta_epsilon=EPSILON, truth_hashes=truth_hashes,
        rows=normal["rows"], parent_rows=normal["parent_rows"], repeat_summaries=[summary], **comparisons,
        baseline_504=dict(binding=plan["config"]["baseline_504"], selected_repeat=0, rows=historical["rows"],
            parent_rows=historical["parent_rows"], historical_score_rows_reused=120, fresh_historical_score_calls=0),
        cross_resolution_input_conditions=input_conditions, scoring_counts=dict(counts),
        development_gate_passed=summary["development_gate_passed"], gt_read=True,
        repeatability_pass=None, repeatability_reason="one_fresh_repeat", independent_confirmation=False,
        stable_promotion_allowed=False, formal_G2_GO=False, elapsed_seconds=time.perf_counter()-started,
        scope="Seen-case LARGE 756 resource control; same original 640x480 RGB, upsampled depth grid 756x574, no new image information",
        cross_resolution_scope="504 repeat zero fixed in advance; camera export rounding and depth/base differ; cross-resolution changes are not attributed to a new reconstruction method",
        finite_structure_scope="All segment coordinates and physical segment/boundary/length/endpoint error diagnostics retained; recovery coverage is not overall structure superiority")
    write(RUN / "evaluation.json", result)
    print(json.dumps(dict(summary=summary, scoring_counts=dict(counts), repeatability_pass=None), ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
