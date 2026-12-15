"""Replay only quantized-band admission on cached graphs, with strict controls."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_mark_admission as previous
from creator_eval import rgb_quantized_band_admission as admission
from creator_eval.rod_fixture_finite import canonical_hash

g2 = previous.g2
ROOT, read, write, digest, require = g2.ROOT, g2.read, g2.write, g2.digest, previous.require
RUN_ID = "g2-quantized-band-admission-dev-20261101-001"
CONFIG = ROOT / "configs/g2_quantized_band_admission_dev_v1.json"
SOURCES = dict(legacy="g2-compatible-legacy-regression-20261030-002", guard="g2-mark-admission-dev-20261027-001")
CASES = dict(legacy=("chair01", "aframe01"), guard=("basket01", "truss01"))
TRACK = "quantized_band_admission"
FLAGS = dict(full_reader_calls=0, context_search_calls=0, native_refit_calls=0,
    finite_proposal_builds=0, association_search_calls=0, boundary_refinement_calls=0,
    new_da3_calls=0, new_rgb_calibrations=0, new_annotations=0, physical_deepseek_calls=0,
    independent_confirmation=False, output_admission_only=True, previously_seen_objects=True)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def row_key(row):
    return tuple(row[k] for k in ("case_id", "process_res", "variant", "fraction"))


def validate_rows(rows, cohort):
    expected = {(c, r, a, s) for c in CASES[cohort] for r in (504, 756) for a in g2.ARMS for s in g2.SCALES}
    require(len(rows) == len(expected) == 48 and {row_key(r) for r in rows} == expected, "Complete unique cohort inventory required")


def native_hash(row):
    metrics = {"native_physical", "native_scoring_error", "native_false_predicted_length_m"}
    return canonical_hash({k:v for k, v in row.items() if k.startswith("native_") and k not in metrics})


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["admission_version"] == admission.VERSION
        and all(config[c+"_source_run_id"] == s for c, s in SOURCES.items()), "Fixed protocol differs")
    paths, cohorts, cached = {CONFIG}, {}, []
    for cohort, source_id in SOURCES.items():
        source = source_dir(source_id)
        plan, normal, manifest = [read(source/n) for n in ("plan.json", "normal.json", "manifest.json")]
        require(normal["gt_read"] is False and manifest["state"] == "normal_complete"
            and manifest["normal_sha256"] == digest(source/"normal.json")
            and manifest["plan_sha256"] == digest(source/"plan.json") == normal["plan_sha256"]
            and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Original cohort normal identity differs")
        paths.update(source/n for n in ("plan.json", "normal.json", "manifest.json"))
        strict = normal["rows"] if cohort == "legacy" else [r for r in normal["rows"] if r["track"] == "mark_admission"]
        pre = ({row_key(r): r["pre_admission_graph"] for r in strict} if cohort == "legacy" else
            {row_key(r):r["graph"] for r in normal["rows"] if r["track"] == "cached_parent"})
        validate_rows(strict, cohort)
        require(set(pre) == {row_key(r) for r in strict}, "Complete pre-admission graph inventory required")
        for row in strict:
            graph = pre[row_key(row)]
            require(isinstance(graph, dict) and graph["state"] == "complete" and "axis_admission" not in graph,
                "Original complete unadmitted graph required")
            require(row["graph"]["axis_admission"]["policy"] == previous.admission.POLICY,
                "Historical strict policy differs")
            cached.append(dict(cohort=cohort, strict=copy.deepcopy(row), pre_admission_graph=copy.deepcopy(graph),
                pre_admission_sha256=canonical_hash(graph), native_sha256=native_hash(row)))
        bindings = []
        for old in plan["bindings"]:
            binding = {k:copy.deepcopy(old[k]) for k in ("case_id", "process_res", "raw_path", "rods_path", "context_sha256")}
            binding["context_path"] = (g2.relative(source/f"{old['case_id']}-{old['process_res']}"/"context.json")
                if cohort == "legacy" else old["context_path"])
            raw_path, rods_path, context_path = [ROOT/binding[k] for k in ("raw_path", "rods_path", "context_path")]
            for path in (raw_path, rods_path):
                require(digest(path) == plan["direct_input_hashes"][g2.relative(path)], "Original raw/camera file changed")
            raw, rods, saved = read(raw_path), read(rods_path), read(context_path)
            association = saved["association"]
            require(saved["gt_read"] is False and raw["gt_read_during_inference"] is False and rods["gt_read"] is False
                and saved["sha256"] == binding["context_sha256"] == canonical_hash(association)
                and association["evidence_sha256"] == canonical_hash(raw["frames"])
                and association["cameras_sha256"] == canonical_hash(rods["cameras"]), "Original context/raw/camera binding differs")
            selected = [r for r in strict if (r["case_id"], r["process_res"]) == (binding["case_id"], binding["process_res"])]
            require(all(r["context_sha256"] == saved["sha256"] and pre[row_key(r)]["chain_context_sha256"] == saved["sha256"]
                for r in selected), "Pre-admission graph context differs")
            binding["input_hashes"] = {g2.relative(p):digest(p) for p in (raw_path, rods_path, context_path)}
            paths.update((raw_path, rods_path, context_path))
            bindings.append(binding)
        require(len(bindings) == 4, "Exactly four snapshot contexts per cohort")
        cohorts[cohort] = dict(source_run_id=source_id, source_normal_sha256=manifest["normal_sha256"], bindings=bindings,
            scene_run_id="g1-object-scenes-v1-20261006" if cohort == "legacy" else plan["scene_run_id"],
            declared_truth_sha256=plan["declared_truth_sha256"])
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(admission.__file__).resolve()}
    hashes = {g2.relative(p):digest(p) for p in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run/"frozen-protocol.json")
    for path in sources:
        target = run/"source_snapshot"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run/"cached-normal.json", dict(records=cached, gt_read=False))
    plan = dict(run_id=RUN_ID, created_at=g2.now(), config_sha256=digest(CONFIG), cohorts=cohorts,
        admission_policy=admission.POLICY, strict_policy=previous.admission.POLICY,
        physical_policy=g2.PHYSICAL_POLICY, source_hashes=hashes,
        direct_input_hashes={g2.relative(p):digest(p) for p in sorted(paths)},
        expected_new_rows=96, expected_cached_strict_rows=96, gt_read=False, **FLAGS)
    write(run/"plan.json", plan)
    write(run/"frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run/"plan.json"),
        cached_normal_sha256=digest(run/"cached-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("QUANTIZED_FROZEN", RUN_ID, flush=True)


def frozen_plan(run):
    plan, frozen = read(run/"plan.json"), read(run/"frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run/"plan.json")
        and plan["config_sha256"] == digest(run/"frozen-protocol.json")
        and frozen["cached_normal_sha256"] == digest(run/"cached-normal.json")
        and plan["admission_policy"] == admission.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY,
        "Frozen plan/cache/policy differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT/name) == sha, "Frozen source changed: "+name)
    return plan, frozen


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run/"normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run/"cached-normal.json")["records"]
    rows, captures = [], []
    for cohort, metadata in plan["cohorts"].items():
        for binding in metadata["bindings"]:
            begin = time.perf_counter()
            capture = dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"],
                projection_context_restore_calls=0, admission_calls=0)
            context, restore_error = None, None
            try:
                for name, sha in binding["input_hashes"].items():
                    require(digest(ROOT/name) == sha, "Frozen normal input changed")
                raw, rods, saved = [read(ROOT/binding[k]) for k in ("raw_path", "rods_path", "context_path")]
                require(saved["sha256"] == binding["context_sha256"] == canonical_hash(saved["association"]), "Context changed")
                capture["projection_context_restore_calls"] += 1
                context = dict(views=g2.point.support_views(raw["frames"], rods["cameras"]),
                    association=saved["association"], sha256=saved["sha256"], raw_frames=raw["frames"])
            except Exception as exc:
                context, restore_error = None, repr(exc)
            for record in cached:
                strict = record["strict"]
                if record["cohort"] != cohort or (strict["case_id"], strict["process_res"]) != (binding["case_id"], binding["process_res"]):
                    continue
                row = copy.deepcopy(strict)
                historical = {k:row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
                row.update(cohort=cohort, track=TRACK, historical_stage_elapsed_seconds=historical,
                    source_run_id=metadata["source_run_id"], strict_graph_sha256=canonical_hash(strict["graph"]),
                    pre_admission_graph=copy.deepcopy(record["pre_admission_graph"]),
                    pre_admission_sha256=record["pre_admission_sha256"], cached_readout=True)
                before = time.perf_counter()
                try:
                    require(context is not None and restore_error is None, "Context restoration failed: "+str(restore_error))
                    capture["admission_calls"] += 1
                    row["graph"] = admission.admit_graph(record["pre_admission_graph"], context)
                    require(canonical_hash(record["pre_admission_graph"]) == record["pre_admission_sha256"], "Admission mutated cached input")
                    before_segments = np.asarray(record["pre_admission_graph"]["segments"], float).reshape(-1, 2, 3)
                    output_segments = np.asarray(row["graph"]["segments"], float).reshape(-1, 2, 3)
                    require(len(output_segments) == 0 or np.array_equal(before_segments, output_segments), "Admission changed geometry")
                    row["admission_error"] = None
                except Exception as exc:
                    row["admission_error"] = repr(exc)
                    row["graph"] = dict(state="error", reason=repr(exc), segments=[], axis_admission=dict(status="error"))
                require(native_hash(row) == record["native_sha256"], "Admission changed native fields")
                row["admission_elapsed_seconds"] = time.perf_counter()-before
                rows.append(row)
            capture.update(elapsed_seconds=time.perf_counter()-begin, restore_error=restore_error)
            captures.append(capture)
            write(run/f"{cohort}-{binding['case_id']}-{binding['process_res']}-capture.json", capture)
            print("QUANTIZED_SNAPSHOT", cohort, binding["case_id"], binding["process_res"], "admission", capture["admission_calls"], flush=True)
    for cohort in CASES:
        validate_rows([r for r in rows if r["cohort"] == cohort], cohort)
    counts = dict(projection_context_restore_calls=sum(c["projection_context_restore_calls"] for c in captures),
        admission_calls=sum(c["admission_calls"] for c in captures),
        failed_rows=sum(r["graph"]["state"] != "complete" for r in rows))
    write(run/"normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, **counts,
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run/"manifest.json", dict(state="normal_complete", normal_sha256=digest(run/"normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=96, gt_read=False))
    print("QUANTIZED_NORMAL_COMPLETE", counts, flush=True)
    return int(bool(counts["failed_rows"]))


def compare(old, new):
    a, b = old["physical"], new["physical"]
    available = a is not None and b is not None and new["graph"]["state"] == "complete"
    clean = a is not None and a["precision_fraction"] == 1. and a["recovery_fraction"] > 0
    delta_recovery = b["recovery_fraction"]-a["recovery_fraction"] if available else None
    delta_false = new["false_predicted_length_m"]-old["false_predicted_length_m"] if available else None
    delta_gap = b["guarded_gap_false_length_m"]-a["guarded_gap_false_length_m"] if available else None
    return dict(case_id=new["case_id"], process_res=new["process_res"], variant=new["variant"], fraction=new["fraction"],
        old_clean_common=clean, recovery_delta=delta_recovery, false_predicted_length_delta_m=delta_false,
        guarded_gap_false_length_delta_m=delta_gap,
        clean_recovery_regression=clean and (not available or delta_recovery < -1e-12),
        false_length_increase=delta_false is not None and delta_false > 1e-12,
        guarded_gap_increase=delta_gap is not None and delta_gap > 1e-12)


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run/"normal.json"), read(run/"manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run/"normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "All normal rows required before GT")
    for cohort in CASES:
        validate_rows([r for r in data["rows"] if r["cohort"] == cohort], cohort)
    write(run/"evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    from run_g1_object_stroke_chain_readout import score_geometry

    controls, truths, legacy_original, eval_hashes = {}, {}, {}, {}
    cached = {(r["cohort"], row_key(r["strict"])):r["strict"] for r in read(run/"cached-normal.json")["records"]}
    for cohort, metadata in plan["cohorts"].items():
        path = source_dir(metadata["source_run_id"])/"evaluation.json"
        evaluation = read(path)
        require(evaluation["normal_sha256"] == metadata["source_normal_sha256"]
            and evaluation["physical_policy"] == g2.PHYSICAL_POLICY, "Historical strict evaluation differs")
        strict = evaluation["rows"] if cohort == "legacy" else [r for r in evaluation["rows"] if r["track"] == "mark_admission"]
        validate_rows(strict, cohort)
        for row in strict:
            normal_row = cached[(cohort, row_key(row))]
            require(row["graph"] == normal_row["graph"] and native_hash(row) == native_hash(normal_row),
                "Cached strict scoring geometry differs")
            controls[(cohort, row_key(row))] = row
        if cohort == "legacy":
            legacy_original = {row_key(r):r for r in evaluation["cached_controls"]}
        eval_hashes[cohort] = digest(path)
        path = ROOT/"data/eval_gt"/metadata["scene_run_id"]/"manifest.json"
        require(digest(path) == metadata["declared_truth_sha256"], "Predeclared truth changed")
        truths[cohort] = {c["case_id"]:c["declared"] for c in read(path)["cases"]}
    fresh_scores, cached_common, cached_native = 0, 0, 0
    comparisons, original_comparisons = [], []
    for row in data["rows"]:
        control = controls[(row["cohort"], row_key(row))]
        for field in ("native_physical", "native_scoring_error", "native_false_predicted_length_m"):
            row[field] = copy.deepcopy(control[field])
        cached_native += 1
        if row["graph"]["state"] == control["graph"]["state"] and row["graph"]["segments"] == control["graph"]["segments"]:
            for field in ("physical", "scoring_error", "false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            cached_common += 1
        else:
            declared = truths[row["cohort"]][row["case_id"]]
            target = declared["target"]
            truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
            gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
            fresh_scores += 1
            row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
            row["false_predicted_length_m"] = g2.false_predicted_length(row["graph"]["state"], row["physical"])
            if row["physical"] is not None:
                row["physical"]["false_predicted_length_m"] = row["false_predicted_length_m"]
        comparisons.append(dict(compare(control, row), cohort=row["cohort"]))
        if row["cohort"] == "legacy":
            original_comparisons.append(compare(legacy_original[row_key(row)], row))
    summary = dict(new_rows=96, cached_strict_rows=96, failed_rows=data["failed_rows"],
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]),
        fresh_common_scoring_calls=fresh_scores, cached_common_scores=cached_common,
        cached_native_scores=cached_native, fresh_native_scoring_calls=0,
        admission_status_counts=dict(Counter(r["graph"]["axis_admission"]["status"] for r in data["rows"])),
        quantization_only_acceptance_count=sum(r["graph"]["axis_admission"].get("quantization_only_acceptance", False) for r in data["rows"]),
        quantization_only_acceptance_by_cohort={c:sum(r["cohort"] == c and r["graph"]["axis_admission"].get("quantization_only_acceptance", False)
            for r in data["rows"]) for c in CASES},
        strict_clean_recovery_regression_count=sum(c["clean_recovery_regression"] for c in comparisons),
        strict_recovery_gain_count=sum(c["recovery_delta"] is not None and c["recovery_delta"] > 1e-12 for c in comparisons),
        strict_false_length_increase_count=sum(c["false_length_increase"] for c in comparisons),
        strict_guarded_gap_increase_count=sum(c["guarded_gap_increase"] for c in comparisons),
        remaining_legacy_original_clean_regression_count=sum(c["clean_recovery_regression"] for c in original_comparisons))
    summary["quantization_route_failed"] = summary["strict_recovery_gain_count"] == 0 or any(summary[k] > 0 for k in ("failed_rows", "scoring_errors",
        "strict_clean_recovery_regression_count", "strict_false_length_increase_count", "strict_guarded_gap_increase_count"))
    summary["stable_promotion_blocked"] = summary["quantization_route_failed"] or any(summary[k] > 0 for k in ("failed_rows", "scoring_errors",
        "strict_clean_recovery_regression_count", "strict_false_length_increase_count", "strict_guarded_gap_increase_count",
        "remaining_legacy_original_clean_regression_count"))
    write(run/"evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], cached_strict_controls=list(controls.values()),
        comparisons=comparisons, legacy_original_comparisons=original_comparisons, summary=summary,
        normal_counts={k:v for k,v in data.items() if k not in ("rows", "captures")},
        source_evaluation_sha256=eval_hashes, normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
        physical_policy=g2.PHYSICAL_POLICY, elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("QUANTIZED_EVALUATED", summary, flush=True)
    return int(bool(summary["scoring_errors"]))


def normal_guard(event, arguments):
    g2.upstream.rgb.block_truth(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        if Path(os.fsdecode(arguments[0])).name == "evaluation.json":
            raise PermissionError("Normal cannot read historical evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(normal_guard)
    result = globals()[args.stage](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
