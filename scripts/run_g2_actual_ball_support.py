"""Two predeclared cached pipeline counterexamples for actual ball support."""

import argparse
import copy
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import run_g2_marked_finite_clip as prior
from creator_eval import actual_ball_support_clip as clip
from creator_eval.rod_fixture_finite import canonical_hash

g2 = prior.g2
ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
row_key, native_hash, compare = prior.row_key, prior.native_hash, prior.compare
RUN_ID = "g2-actual-ball-support-counterexamples-20261101-003"
SOURCE_ID = "g2-quantized-band-admission-dev-20261101-001"
CONFIG = ROOT/"configs/g2_actual_ball_support_counterexamples_v1.json"
DIAGNOSTIC = ROOT/".runtime/work-logs/20261101-g2-actual-support-diagnostic-003.json"
CASES = ("chair01", "aframe01")
KEYS = {(c, 756, "base", .005) for c in CASES}
FLAGS = dict(new_context_restores=0, new_seed_tls_fits=0, new_selected_axis_fits=0,
    new_readers=0, new_admission_calls=0, association_search_calls=0, new_finite_proposal_builds=0,
    new_da3_calls=0, new_rgb_calibrations=0, new_annotations=0, physical_deepseek_calls=0,
    independent_confirmation=False, full_96_batch_executed=False, previously_seen_counterexamples=True)


def source_dir(name):
    return ROOT/".runtime/experiments"/name


def validate_rows(rows):
    require(len(rows) == 2 and {row_key(r) for r in rows} == KEYS, "Both predeclared counterexamples required")


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["source_run_id"] == SOURCE_ID
        and config["clip_version"] == clip.VERSION and config["case_ids"] == list(CASES)
        and (config["process_res"], config["variant"], config["fraction"]) == (756, "base", .005), "Fixed protocol differs")
    source = source_dir(SOURCE_ID)
    old_plan, normal, manifest = [read(source/n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(old_plan["gt_read"] is False and normal["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(source/"normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == digest(source/"plan.json")
        and old_plan["physical_policy"] == g2.PHYSICAL_POLICY, "Complete source normal differs")
    rows = [r for r in normal["rows"] if row_key(r) in KEYS]
    validate_rows(rows)
    diagnostic = read(DIAGNOSTIC)
    require(diagnostic["gt_read"] is False and diagnostic["evaluation_read"] is False
        and not diagnostic["failures"] and diagnostic["source_normal_sha256"] == manifest["normal_sha256"],
        "Matched normal-only diagnostic required")
    paths = {CONFIG, DIAGNOSTIC, DIAGNOSTIC.with_suffix(".py"), *(source/n for n in ("plan.json", "normal.json", "manifest.json"))}
    bindings = []
    for row in rows:
        record = next(r for r in diagnostic["records"] if r["case_id"] == row["case_id"])
        path = ROOT/record["output_points_path"]
        require(digest(path) == record["output_npy_sha256"], "Diagnostic selected points changed")
        points = np.load(path, allow_pickle=False)
        selected = row["graph"]["selected_readout"]
        require(record["state"] == "matched" and len(points) == selected["actual_point_count"] == record["actual_point_count"]
            and canonical_hash(points) == selected["actual_points_sha256"] == record["actual_points_sha256"],
            "Exact original selected point count/hash required")
        bindings.append(dict(case_id=row["case_id"], points_path=g2.relative(path), points_npy_sha256=digest(path),
            actual_point_count=len(points), actual_points_sha256=canonical_hash(points),
            parent_graph_sha256=canonical_hash(row["graph"]), native_sha256=native_hash(row)))
        paths.add(path)
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(clip.__file__).resolve()}
    hashes = {g2.relative(p):digest(p) for p in sorted(sources)}
    for name, sha in hashes.items():
        if name in old_plan["source_hashes"]:
            require(sha == old_plan["source_hashes"][name], "Shared source changed: "+name)
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run/"frozen-protocol.json")
    for path in sources:
        target = run/"source_snapshot"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run/"cached-normal.json", dict(rows=rows, gt_read=False))
    plan = dict(run_id=RUN_ID, source_run_id=SOURCE_ID, source_normal_sha256=manifest["normal_sha256"],
        created_at=g2.now(), config_sha256=digest(CONFIG), clip_policy=clip.POLICY,
        physical_policy=g2.PHYSICAL_POLICY, bindings=bindings, source_hashes=hashes,
        diagnostic_path=g2.relative(DIAGNOSTIC), diagnostic_sha256=digest(DIAGNOSTIC),
        prior_diagnostic_calls=diagnostic["counts"], prior_diagnostic_elapsed_seconds=diagnostic["elapsed_seconds"],
        direct_input_hashes={g2.relative(p):digest(p) for p in sorted(paths)},
        scene_run_id=old_plan["cohorts"]["legacy"]["scene_run_id"],
        declared_truth_sha256=old_plan["cohorts"]["legacy"]["declared_truth_sha256"],
        expected_new_rows=2, gt_read=False, **FLAGS)
    write(run/"plan.json", plan)
    write(run/"frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run/"plan.json"),
        cached_normal_sha256=digest(run/"cached-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("ACTUAL_BALL_FROZEN", RUN_ID, flush=True)


def frozen_plan(run):
    plan, frozen = read(run/"plan.json"), read(run/"frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run/"plan.json")
        and plan["config_sha256"] == digest(run/"frozen-protocol.json")
        and frozen["cached_normal_sha256"] == digest(run/"cached-normal.json")
        and plan["clip_policy"] == clip.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen protocol differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT/name) == sha, "Frozen source changed: "+name)
    return plan, frozen


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run/"normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run/"cached-normal.json")["rows"]
    rows, calls = [], 0
    for parent in cached:
        row = copy.deepcopy(parent)
        binding = next(b for b in plan["bindings"] if b["case_id"] == row["case_id"])
        history = {k:row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
        row.update(track="actual_ball_support", historical_stage_elapsed_seconds=history, clipping_source_run_id=SOURCE_ID,
            quantized_graph_sha256=binding["parent_graph_sha256"], selected_points_path=binding["points_path"])
        before = time.perf_counter()
        try:
            path = ROOT/binding["points_path"]
            require(digest(path) == binding["points_npy_sha256"], "Selected points changed")
            points = np.load(path, allow_pickle=False)
            require(canonical_hash(points) == binding["actual_points_sha256"], "Selected point coordinates changed")
            calls += 1
            row["graph"] = clip.clip_graph(parent["graph"], points)
            require(canonical_hash(parent["graph"]) == binding["parent_graph_sha256"], "Clip mutated source graph")
            require(row["graph"]["axis_admission"] == parent["graph"]["axis_admission"], "Clip changed admission receipt")
            prior.check_segment_subsets(row["graph"]["segments"], parent["graph"]["segments"])
            row["clip_error"] = None
        except Exception as exc:
            row["clip_error"] = repr(exc)
            row["graph"] = dict(state="error", reason=repr(exc), segments=[], actual_support_clip=dict(status="error"))
        require(native_hash(row) == binding["native_sha256"], "Clip changed native fields")
        row["clip_elapsed_seconds"] = time.perf_counter()-before
        rows.append(row)
        print("ACTUAL_BALL_ROW", row["case_id"], row["graph"]["state"], flush=True)
    validate_rows(rows)
    counts = dict(clip_calls=calls, failed_rows=sum(r["graph"]["state"] != "complete" for r in rows))
    write(run/"normal.json", dict(run_id=RUN_ID, rows=rows, **counts, elapsed_seconds=time.perf_counter()-started,
        plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run/"manifest.json", dict(state="normal_complete", normal_sha256=digest(run/"normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=2, gt_read=False))
    return int(bool(counts["failed_rows"]))


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run/"normal.json"), read(run/"manifest.json")
    validate_rows(data["rows"])
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run/"normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Both normal outputs required before GT")
    write(run/"evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    source_eval_path = source_dir(SOURCE_ID)/"evaluation.json"
    source_eval = read(source_eval_path)
    require(source_eval["normal_sha256"] == plan["source_normal_sha256"] and source_eval["physical_policy"] == g2.PHYSICAL_POLICY,
        "Control evaluation identity differs")
    quantized = {row_key(r):r for r in source_eval["rows"] if row_key(r) in KEYS}
    strict = {row_key(r):r for r in source_eval["cached_strict_controls"] if row_key(r) in KEYS}
    validate_rows(list(quantized.values()))
    validate_rows(list(strict.values()))
    cached = {row_key(r):r for r in read(run/"cached-normal.json")["rows"]}
    for key, row in quantized.items():
        require(row["graph"] == cached[key]["graph"] and native_hash(row) == native_hash(cached[key]), "Scored control differs from normal")
    from run_g1_object_stroke_chain_readout import score_geometry

    truth_path = ROOT/"data/eval_gt"/plan["scene_run_id"]/"manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "Frozen truth changed")
    truths = {c["case_id"]:c["declared"] for c in read(truth_path)["cases"]}
    calls, cached_common, comparisons = 0, 0, []
    for row in data["rows"]:
        old = quantized[row_key(row)]
        for field in ("native_physical", "native_scoring_error", "native_false_predicted_length_m"):
            row[field] = copy.deepcopy(old[field])
        if row["graph"]["state"] == old["graph"]["state"] and row["graph"]["segments"] == old["graph"]["segments"]:
            for field in ("physical", "scoring_error", "false_predicted_length_m"):
                row[field] = copy.deepcopy(old[field])
            cached_common += 1
        else:
            declared = truths[row["case_id"]]
            target = declared["target"]
            truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
            gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
            calls += 1
            row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
            row["false_predicted_length_m"] = g2.false_predicted_length(row["graph"]["state"], row["physical"])
            if row["physical"] is not None:
                row["physical"]["false_predicted_length_m"] = row["false_predicted_length_m"]
        comparisons.append(dict(case_id=row["case_id"], vs_strict=compare(strict[row_key(row)], row), vs_quantized=compare(old, row)))
    by_case = {r["case_id"]:r for r in data["rows"]}
    chair, aframe = by_case["chair01"], by_case["aframe01"]
    chair_passed = (chair["physical"] is not None and chair["physical"]["recovery_fraction"] >= 1.-1e-12
        and chair["physical"]["precision_fraction"] is not None and chair["physical"]["precision_fraction"] >= 1.-1e-12)
    aframe_passed = (aframe["physical"] is not None and aframe["false_predicted_length_m"] is not None
        and aframe["false_predicted_length_m"] <= 1e-12
        and aframe["physical"]["recovery_fraction"] >= quantized[row_key(aframe)]["physical"]["recovery_fraction"]-1e-12)
    summary = dict(new_rows=2, cached_quantized_rows=2, cached_strict_rows=2, failed_rows=data["failed_rows"],
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]),
        clip_calls=data["clip_calls"], fresh_common_scoring_calls=calls, cached_common_scores=cached_common,
        cached_native_scores=2, fresh_native_scoring_calls=0, chair_full_recovery_preserved=chair_passed,
        aframe_false_cleared_without_recovery_loss=aframe_passed,
        strict_false_length_increase_count=sum(c["vs_strict"]["false_length_increase"] for c in comparisons),
        strict_guarded_gap_increase_count=sum(c["vs_strict"]["guarded_gap_increase"] for c in comparisons),
        strict_clean_recovery_regression_count=sum(c["vs_strict"]["clean_recovery_regression"] for c in comparisons))
    summary["counterexample_gate_passed"] = chair_passed and aframe_passed and all(summary[k] == 0 for k in
        ("failed_rows", "scoring_errors", "strict_false_length_increase_count", "strict_guarded_gap_increase_count", "strict_clean_recovery_regression_count"))
    summary["route_stopped_before_96_rows"] = not summary["counterexample_gate_passed"]
    write(run/"evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], cached_quantized_controls=list(quantized.values()),
        cached_strict_controls=list(strict.values()), comparisons=comparisons, summary=summary,
        normal_counts={k:v for k,v in data.items() if k != "rows"}, source_evaluation_sha256=digest(source_eval_path),
        normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("ACTUAL_BALL_EVALUATED", summary, flush=True)
    return int(bool(summary["scoring_errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(prior.prior.normal_guard)
    result = globals()[args.stage](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
