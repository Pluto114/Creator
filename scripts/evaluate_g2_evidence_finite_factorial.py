"""Score all three sealed saved-input factors before reporting any retention gate.

The original 504/756 repeat-zero runs are the fixed reference. Stored candidate
receipts supply normal-stage inputs only, never ground-truth-selected outputs.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import evaluate_g2_balanced_seed_axis as reference

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "g2-evidence-finite-factorial-dev-20261109-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
FACTORS = ("selection_only", "finite_only", "combined")
RESOLUTIONS = reference.RESOLUTIONS
CASES, ARMS, SCALES = reference.CASES, reference.ARMS, reference.SCALES
METHODS, CONTROLS, EPSILON = reference.METHODS, reference.CONTROLS, reference.EPSILON
TRACK_FIELDS, COMPLETE_FLAGS = reference.TRACK_FIELDS, reference.COMPLETE_FLAGS
POLICY, metrics = reference.POLICY, reference.metrics
read, write, digest, canonical, require = reference.read, reference.write, reference.digest, reference.canonical, reference.require
source_key = reference.key
source_truth_declarations = reference.source_truth_declarations
load_source_normal = reference.load_source_normal
load_source_scores = reference.load_source_scores
ZERO_COUNTS = ("failed_rows", "failed_parent_rows", "worker_failures", "fresh_rgb_calls",
    "fresh_da3_calls", "fresh_native_calls", "fresh_reader_calls", "fresh_association_searches", "fresh_fit_calls")


def key(row):
    require(row.get("factorial_variant") in FACTORS, "Unknown or missing factorial variant")
    return (row["factorial_variant"], *source_key(row))


def verify_rows(rows):
    expected = {(factor, res, case, arm, scale) for factor in FACTORS for res in RESOLUTIONS
        for case in CASES for arm in ARMS for scale in SCALES}
    require(isinstance(rows, list) and len(rows) == len(expected), "Complete three-factor row count required")
    identities = [key(row) for row in rows]
    require(len(set(identities)) == len(identities) and set(identities) == expected,
            "Unique complete three-factor row inventory required")
    for row in rows:
        require(all(name in row for name in reference.OUTPUT_FIELDS) and row["error"] is None
            and row.get("gt_read") is False and row["native_state"] == "complete"
            and isinstance(row["native_source_state"], str) and isinstance(row["native_segments"], list)
            and isinstance(row["graph"], dict) and row["graph"].get("state") == "complete"
            and isinstance(row["graph"].get("segments"), list)
            and isinstance(row.get("factorial_replay"), dict), "Execution failure or incomplete factorial output")
    return dict(zip(identities, rows))


def verify_inventory(normal):
    """Pure complete-720 gate: no score, historical evaluation or truth IO."""
    require(normal.get("gt_read") is False and all(normal.get(name) is True for name in COMPLETE_FLAGS),
            "Incomplete factorial execution blocks all evaluation")
    indexed = {field: verify_rows(normal[field]) for _, field in TRACK_FIELDS}
    expected = {(res, case) for res in RESOLUTIONS for case in CASES}
    evidence, workers = normal["case_evidence"], normal["workers"]
    for items, label in ((evidence, "source restoration"), (workers, "worker")):
        identities = [(item["process_res"], item["case_id"]) for item in items]
        require(len(identities) == len(set(identities)) == 10 and set(identities) == expected,
                "All ten complete resolution-case receipts required: " + label)
    require(all(item.get("all_original_input_bindings_verified") is True and item.get("failed_rows") == 0
        and item.get("error") is None and item.get("gt_read") is False for item in evidence), "Input restoration failed")
    require(all(item.get("success") is True and type(item.get("exit_code")) is int and item["exit_code"] == 0
        and item.get("timed_out") is False and item.get("process_tree_drained") is True
        and item.get("artifact_bindings_verified") is True for item in workers), "Incomplete case execution")
    require(all(type(normal["counts"].get(name)) is int and normal["counts"][name] == 0 for name in ZERO_COUNTS),
            "Complete execution or no-new-model/reader/fit scope differs")
    return indexed


def compare_source_rows(current, sources):
    """Require all original data outside graph and explicit new metadata exact."""
    for _, field in TRACK_FIELDS:
        originals = reference.verify_rows(sources[field])
        for identity, row in verify_rows(current[field]).items():
            original = originals[identity[1:]]
            stripped = {name: value for name, value in row.items()
                if name not in ("graph", "factorial_variant", "factorial_replay")}
            require(canonical(stripped) == canonical({name: value for name, value in original.items() if name != "graph"}),
                    "Factorial replay changed original row outside graph and explicit metadata")
            require(all(canonical(row[name]) == canonical(original[name]) for name in
                ("native_state", "native_source_state", "native_segments")), "Native geometry or state changed")
    return True


def verify_factor_input_binding(row, candidate_sha):
    receipt = row["factorial_replay"]
    graph_receipt = row["graph"]["evidence_finite_factorial"]
    binding = receipt["input_binding"]
    require(canonical(graph_receipt["input_binding"]) == canonical(binding)
        and graph_receipt["factorial_variant"] == row["factorial_variant"] == binding["factorial_variant"],
        "Returned graph does not bind the executed factor input")
    require(binding["sealed_candidate_normal_sha256"] == candidate_sha
        and canonical(binding["original_unified_input"]) == canonical(row["unified_input_binding"])
        and binding["old_graph_sha256"] == receipt["old_graph_sha256"]
        and binding["native_segments_sha256"] == canonical(row["native_segments"]),
        "Factor input detached from sealed candidate or original row/native evidence")
    return True


def verify_normal():
    runner = importlib.import_module("run_g2_evidence_finite_factorial")
    require(runner.RUN == RUN, "Wrong factorial replay run")
    plan, frozen = runner.frozen_plan()
    normal, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    indexed = verify_inventory(normal)
    require(manifest.get("state") == "normal_complete" and manifest.get("gt_read") is False
        and all(manifest.get(name) is True for name in COMPLETE_FLAGS)
        and manifest["normal_sha256"] == digest(RUN / "normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == frozen["plan_sha256"], "Normal seal or plan binding failed")
    require(plan["physical_policy"] == POLICY and plan["config"]["quality_delta_epsilon"] == EPSILON,
            "Physical policy or comparison epsilon changed")
    candidate_source = plan["config"]["sealed_candidates"]
    candidate_sha = candidate_source["normal_sha256"]
    candidate_path = ".runtime/experiments/" + candidate_source["run_id"] + "/normal.json"
    require(plan["direct_hashes"].get(candidate_path) == candidate_sha, "Sealed candidate normal absent from frozen input inventory")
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
        require(evidence["sealed_candidate_normal_sha256"] == candidate_sha, "Case candidate source differs from preselected normal")
        require(plan["direct_hashes"].get(evidence["source_folder"] + "/normal.json") == evidence["source_normal_sha256"],
                "Historical case-normal binding differs")
        case_normal = read(folder / "normal.json")
        require(case_normal["plan_sha256"] == frozen["plan_sha256"] and case_normal["gt_read"] is False,
                "Case normal detached from the frozen factorial plan")
        expected_case = {(factor, resolution, case, arm, scale) for factor in FACTORS for arm in ARMS for scale in SCALES}
        for track, field in TRACK_FIELDS:
            rows = case_normal[field]
            require(len(rows) == len(expected_case) and {key(row) for row in rows} == expected_case,
                    "All 36 slots per case and track required")
            for row in rows:
                identity = key(row)
                require(canonical(row) == canonical(indexed[field][identity]), "Aggregate row detached from case output")
                receipt = row["factorial_replay"]
                require(receipt.get("success") is True and receipt["track"] == track
                    and receipt["factorial_variant"] == row["factorial_variant"]
                    and receipt["source_normal_sha256"] == evidence["source_normal_sha256"]
                    and receipt["source_slot"] == dict(process_res=resolution, case_id=case, variant=row["variant"],
                                                       fraction=row["fraction"], repeat=0)
                    and receipt["refiner_input_key"] == canonical(row["unified_input_binding"]), "Factorial receipt identity differs")
                require(type(receipt["reused"]) is bool and math.isfinite(receipt["refiner_elapsed_seconds"])
                    and receipt["refiner_elapsed_seconds"] >= 0, "Missing transform reuse/time receipt")
                verify_factor_input_binding(row, candidate_sha)
        verified.append(dict(process_res=resolution, case_id=case, normal_sha256=completion["normal_sha256"],
                             output_binding_sha256=completion["output_binding_sha256"]))
    sources = load_source_normal(plan)
    compare_source_rows(normal, sources)
    for _, field in TRACK_FIELDS:
        originals = {source_key(row): row for row in sources[field]}
        for row in normal[field]:
            old, receipt = originals[source_key(row)], row["factorial_replay"]
            require(receipt["source_row_sha256"] == canonical(old) and receipt["old_graph_sha256"] == canonical(old["graph"]),
                    "Original row or old graph binding changed")
    return {**plan, "truths": source_truth_declarations(plan)}, normal, manifest, sources, verified


def detailed_comparison(old, new, *, track, category):
    result = reference.detailed_comparison(old, new, track=track, category=category)
    result.update(factorial_variant=new["factorial_variant"],
        reference_factorial_variant=old.get("factorial_variant", "original"),
        old_row_key=[old.get("factorial_variant", "original"), *source_key(old)], new_row_key=list(key(new)),
        recovery_loss=result["recovery_delta"] is not None and result["recovery_delta"] < -EPSILON)
    return result


def finite_diagnostic(old, new, track, category):
    result = reference.finite_diagnostic(old, new, track)
    result.update(row_key=list(key(new)), category=category, factorial_variant=new["factorial_variant"],
        reference_factorial_variant=old.get("factorial_variant", "original"))
    return result


def build_comparisons(current, previous):
    same_slot, controls, finite, native, effects, effects_finite = [], [], [], [], [], []
    for track, field in TRACK_FIELDS:
        new, old = verify_rows(current[field]), reference.verify_rows(previous[field])
        for identity, row in new.items():
            factor, *slot = identity
            original = old[tuple(slot)]
            same_slot.append(detailed_comparison(original, row, track=track, category="new_vs_old_same_slot_common"))
            finite.append(finite_diagnostic(original, row, track, "new_vs_old_same_slot_common"))
            native.append(dict(row_key=list(identity), track=track, factorial_variant=factor,
                geometry_and_state_exact=all(canonical(row[name]) == canonical(original[name]) for name in
                    ("native_state", "native_source_state", "native_segments")),
                evaluation_exact=canonical(row["native_evaluation"]) == canonical(original["native_evaluation"]),
                applicable=row["native_evaluation"]["applicable"]))
            if row["variant"] in METHODS:
                res, case, _, scale = slot
                for control in CONTROLS:
                    controls.append(detailed_comparison(new[(factor, res, case, control, scale)], row,
                        track=track, category="same_factor_track_resolution_common_control"))
            if factor == "combined":
                for single in FACTORS[:2]:
                    category = "combined_vs_" + single
                    effects.append(detailed_comparison(new[(single, *slot)], row, track=track, category=category))
                    effects_finite.append(finite_diagnostic(new[(single, *slot)], row, track, category))
    return dict(same_slot_common_comparisons=same_slot, same_batch_common_controls=controls,
        finite_output_diagnostics=finite, native_exact_comparisons=native,
        main_effect_comparisons=effects, main_effect_finite_diagnostics=effects_finite)


def counts(rows):
    return dict(**reference.counts(rows), recovery_loss=sum(row["recovery_loss"] for row in rows))


def summarize(current, comparisons):
    rows = current["rows"] + current["parent_rows"]
    expected_counts = dict(same_slot_common_comparisons=720, same_batch_common_controls=1080,
        finite_output_diagnostics=720, native_exact_comparisons=720,
        main_effect_comparisons=480, main_effect_finite_diagnostics=480)
    require(len(rows) == 720 and all(len(comparisons[name]) == size for name, size in expected_counts.items()),
            "Complete three-factor evaluation comparison inventory required")
    failures = [dict(row_key=list(key(row)), track=track, output=output, error=row[output + "_evaluation"]["scoring_error"])
        for track, field in TRACK_FIELDS for row in current[field] for output in ("common", "native")
        if row[output + "_evaluation"]["scoring_error"]]
    factors = {}
    for factor in FACTORS:
        chosen = [row for row in rows if row["factorial_variant"] == factor]
        paired = [row for row in comparisons["same_slot_common_comparisons"] if row["factorial_variant"] == factor]
        native = [row for row in comparisons["native_exact_comparisons"] if row["factorial_variant"] == factor]
        require(len(chosen) == len(paired) == len(native) == 240, "Complete per-factor scored inventory required")
        native_exact = all(row["geometry_and_state_exact"] and row["evaluation_exact"] for row in native)
        protected, improvement = metrics.protected(paired), any(row["any_declared_improvement"] for row in paired)
        controls = {}
        for track, _ in TRACK_FIELDS:
            values = [row for row in comparisons["same_batch_common_controls"]
                if row["factorial_variant"] == factor and row["track"] == track]
            require(len(values) == 180, "Complete per-factor per-track control inventory required")
            controls[track] = dict(**counts(values), protected=metrics.protected(values), included_in_retention_gate=False)
        factors[factor] = dict(total_rows=240,
            scoring_errors=sum(item["row_key"][0] == factor for item in failures),
            native_exact=native_exact, old_common_protection_pass=protected, any_declared_improvement=improvement,
            development_retention_gate_passed=not failures and native_exact and protected and improvement,
            same_slot_common=counts(paired), same_batch_common_controls=controls,
            by_resolution={str(res): counts([row for row in paired if row["process_res"] == res]) for res in RESOLUTIONS},
            by_track={track: counts([row for row in paired if row["track"] == track]) for track, _ in TRACK_FIELDS},
            empty_outputs={output: sum(row[output + "_evaluation"]["empty"] for row in chosen
                if row[output + "_evaluation"]["applicable"]) for output in ("common", "native")},
            native_inapplicable=sum(not row["native_evaluation"]["applicable"] for row in chosen),
            finite_diagnostic_count=240)
    effects = {}
    for single in FACTORS[:2]:
        category = "combined_vs_" + single
        values = [row for row in comparisons["main_effect_comparisons"] if row["category"] == category]
        require(len(values) == 240, "Complete combined-versus-single-factor inventory required")
        effects[category] = dict(**counts(values), protected=metrics.protected(values), included_in_retention_gate=False)
    return dict(total_rows=720, original_reference_rows=240, scoring_errors=len(failures), scoring_failures=failures,
        complete_batch_scoring_pass=not failures, by_factorial_variant=factors, main_effects=effects,
        native_exact=all(value["native_exact"] for value in factors.values()),
        any_variant_development_retained=any(value["development_retention_gate_passed"] for value in factors.values()),
        finite_diagnostic_count=720, main_effect_finite_diagnostic_count=480, endpoint_or_component_gate_added=False,
        gate_scope="Each factor protects all original 240 slots and improves recovery or false/gap length; all 720 rows must score successfully")


def evaluate():
    started = time.perf_counter()
    plan, normal, manifest, source_normal, verified = verify_normal()
    write(RUN / "evaluation-started.json", dict(normal_sha256=manifest["normal_sha256"], verified_cases=verified,
        total_rows=720, factorial_variants=list(FACTORS),
        scope="All 720 outputs and unchanged native/source bindings sealed before historical scores or GT reads"))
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
        factorial_variants=list(FACTORS), rows=normal["rows"], parent_rows=normal["parent_rows"],
        **comparisons, summary=summary,
        development_retention_gate_by_variant={factor: summary["by_factorial_variant"][factor]["development_retention_gate_passed"]
            for factor in FACTORS},
        historical_reference=dict(source_runs=plan["config"]["source_runs"], selected_repeat=0,
            rows=previous["rows"], parent_rows=previous["parent_rows"], old_score_rows_reused=240, fresh_historical_score_calls=0),
        scoring_counts=dict(scoring_counts),
        scoring_scope="720 rows; 1320 applicable common/native geometries; 120 base-native N/A; one within-evaluation exact geometry cache",
        native_policy="All 720 native state/source/segments remain exact; newly computed native metrics must equal fixed historical metrics",
        gt_read=True, model_runs=0, full_photo_pipeline=False, repeatability_verified=False,
        independent_test=False, blind_evaluation=False, formal_G2_GO=False, stable_promotion_allowed=False,
        elapsed_seconds=time.perf_counter()-started,
        scope="Seen development factorial replay of stored candidate selection and finite support evidence; not blind, independent or end-to-end validation")
    write(RUN / "evaluation.json", report)
    print(json.dumps(dict(summary=summary, scoring_counts=dict(scoring_counts)), ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
