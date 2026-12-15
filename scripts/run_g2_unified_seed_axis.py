"""Reproduce all 96 validated graphs through one fresh unified dispatcher."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_unified_seed_inputs as inputs
from creator_eval import unified_seed_axis as method
from creator_eval.rod_fixture_finite import canonical_hash

prior, base = inputs.prior, inputs.base
ROOT, read, digest, require = inputs.ROOT, inputs.read, inputs.digest, inputs.require
g2, write = prior.g2, prior.write
RUN_ID = "g2-unified-seed-axis-dev-20261105-001"
CONFIG = ROOT / "configs/g2_unified_seed_axis_dev_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-05-g2-unified-seed-axis-protocol.md"
FLAGS = dict(new_model_calls=0, new_da3_calls=0, fresh_scores=0, original_expansion_replays=0,
    cached_candidate_graph_reads=0, independent_test=False, full_photo_pipeline=False)


def freeze(run):
    started = time.perf_counter()
    require(not run.exists() and run.name == RUN_ID, "New immutable run required")
    config, input_plan = read(CONFIG), inputs.load_plan()
    identity = input_plan["source_identities"]
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION
        and config["quantized_run_id"] == inputs.QUANTIZED_RUN and config["reference_run_id"] == inputs.RECOVERY_RUN
        and config["quantized_plan_sha256"] == identity["quantized"]["plan_sha256"]
        and config["quantized_normal_sha256"] == identity["quantized"]["normal_sha256"]
        and config["live_input_plan_sha256"] == identity["live_inputs"]["plan_sha256"]
        and config["reference_plan_sha256"] == identity["rejected_inputs"]["plan_sha256"]
        and config["reference_normal_sha256"] == identity["rejected_inputs"]["normal_sha256"], "Declared source identity differs")
    counts = inputs.inventory(input_plan)
    require(counts == dict(rows=config["expected_rows"], routes=config["expected_routes"],
        references=config["expected_saved_input_rows"], unique_receipts=config["expected_unique_receipts"]), "Declared inventory differs")
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(inputs.__file__).resolve(), Path(method.__file__).resolve(),
        ROOT / "tests/test_g2_unified_seed_axis.py"}
    # Include the new offline integration explicitly even when the old source inventory omits it.
    host_paths = [ROOT / "experiments/src/creator_eval/offline_axis_job.py", ROOT / "scripts/prepare_offline_axis_job.py",
        ROOT / "scripts/run_offline_axis_job.py", ROOT / "tests/test_g3_offline_axis_job.py",
        ROOT / "blender_addon/creator_recon/bridge/job_controller.py", ROOT / "tests/test_g3_host_job_controller.py",
        ROOT / "scripts/verify_g3_unified_axis_blender.py"]
    require(all(p.exists() for p in host_paths), "Completed offline integration sources required")
    sources.update(host_paths)
    hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    shutil.copy2(PROTOCOL, run / "protocol.md")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    rows = input_plan.pop("rows")
    write(run / "input-normal.json", dict(rows=rows, gt_read=False))
    plan = dict(run_id=RUN_ID, created_at=g2.now(), config=config, config_sha256=digest(CONFIG),
        protocol_sha256=digest(PROTOCOL), method_policy=method.POLICY, physical_policy=g2.PHYSICAL_POLICY,
        source_hashes=hashes, input_plan=input_plan, inventory=counts, gt_read=False, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        input_normal_sha256=digest(run / "input-normal.json"), elapsed_seconds=time.perf_counter() - started))
    print("UNIFIED_FROZEN", RUN_ID, counts, flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(run.name == plan["run_id"] == RUN_ID and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "input-normal.json") == frozen["input_normal_sha256"]
        and digest(run / "frozen-config.json") == plan["config_sha256"]
        and digest(run / "protocol.md") == plan["protocol_sha256"]
        and plan["method_policy"] == method.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen run differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha and digest(run / "source_snapshot" / name) == sha, "Frozen source differs: " + name)
    return plan, frozen


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal cannot be retried")
    write(run / "normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    input_plan = dict(plan["input_plan"], rows=read(run / "input-normal.json")["rows"])
    for name, sha in input_plan["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Direct input differs: " + name)
    recovery = inputs.UnifiedSeedInputs(input_plan)
    rows, counts, routes, captures, exports = [], Counter(), Counter(), [], []
    codes = {method.refine_graph.__code__: "dispatcher_calls", method.live.refine_graph.__code__: "live_calls",
        method.rejected.recover_graph.__code__: "rejected_calls", method.admission.admit_graph.__code__: "admission_calls",
        method.live.anchored.fit_line_tls.__code__: "seed_axis_fit_calls",
        method.live.anchored.cells.clip_segments.__code__: "rgb_clip_calls",
        method.live.bracketed.bridge_internal_holes.__code__: "bridge_calls",
        method.live.selection.select_graph.__code__: "selection_calls"}
    def profile(frame, event, arg):
        if event == "call" and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1

    for parent in input_plan["rows"]:
        before = time.perf_counter()
        row = copy.deepcopy(parent)
        row.update(track="unified_seed_axis", cached_seed_candidates=False)
        branch = method.route(parent["graph"], parent["pre_admission_graph"])
        routes[branch] += 1
        try:
            restored = recovery.recover_one(parent)
            previous_profile = sys.getprofile()
            sys.setprofile(profile)
            try:
                row["graph"] = method.refine_graph(parent["graph"], binding=restored["binding"],
                    pre_admission_graph=restored["pre_admission_graph"], seed_points=restored["seed_points"],
                    actual_points=restored["actual_points"], local_context=restored["local_context"])
            finally:
                sys.setprofile(previous_profile)
            require(method.input_binding(parent["graph"], restored["pre_admission_graph"], restored["seed_points"],
                restored["actual_points"], restored["local_context"]) == restored["binding"], "Dispatcher mutated original inputs")
            row["unified_error"] = None
            row["unified_input_binding"] = restored["binding"]
            row["seed_recovery"] = restored["seed_recovery"]
            # Explicit host examples serialize these same inputs after inference;
            # they never participate in algorithm selection or row acceptance.
            for sample in plan["config"]["host_exports"]["jobs"]:
                if list(prior.row_key(parent)) != sample["row_key"]:
                    continue
                record = dict(sample, error=None)
                try:
                    from creator_eval import offline_axis_job as job
                    target = ROOT / plan["config"]["host_exports"]["root"] / sample["name"]
                    request = job.prepare(target, document_id=plan["config"]["host_exports"]["document_id"],
                        row_key="|".join(map(str, prior.row_key(parent))), graph=parent["graph"],
                        pre_admission_graph=restored["pre_admission_graph"], seeds=restored["seed_points"],
                        actual=restored["actual_points"], context=restored["local_context"])
                    record.update(path=g2.relative(target), job_id=request["job_id"],
                        route=request["route"], request_sha256=digest(target / "request.json"))
                except Exception as exc:
                    record["error"] = repr(exc)
                exports.append(record)
        except Exception as exc:
            row["unified_error"] = repr(exc)
            row["graph"] = dict(state="error", reason=repr(exc), segments=[])
        require(prior.native_hash(row) == prior.native_hash(parent), "Dispatcher changed native fields")
        row.update(unified_route=branch, unified_elapsed_seconds=time.perf_counter() - before)
        rows.append(row)
        captures.append(dict(row_key=list(prior.row_key(row)), route=branch,
            error=row["unified_error"], elapsed_seconds=row["unified_elapsed_seconds"]))
        print("UNIFIED_ROW", *prior.row_key(row), branch, row["unified_error"], flush=True)
    for cohort in prior.CASES:
        prior.validate_rows([r for r in rows if r["cohort"] == cohort], cohort)
    counts["failed_rows"] = sum(r["graph"]["state"] != "complete" for r in rows)
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, counts=dict(counts),
        recovery_counts=dict(recovery.counts), routes=dict(routes), elapsed_seconds=time.perf_counter() - started,
        plan_sha256=frozen["plan_sha256"], gt_read=False, host_exports=exports,
        counts_source="scoped Python core call profiler", **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("UNIFIED_NORMAL_COMPLETE", dict(counts), dict(recovery.counts), flush=True)
    return int(bool(counts["failed_rows"]))


def compare(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "comparison-started.json").exists(), "Comparison cannot be retried")
    normal, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(manifest["state"] == "normal_complete" and normal["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == frozen["plan_sha256"], "Complete normal required before reference")
    for cohort in prior.CASES:
        prior.validate_rows([r for r in normal["rows"] if r["cohort"] == cohort], cohort)
    write(run / "comparison-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    config = plan["config"]
    reference = inputs.source_dir(config["reference_run_id"])
    require(digest(reference / "normal.json") == config["reference_normal_sha256"], "Reference normal differs")
    expected = {prior.row_key(r): r for r in read(reference / "normal.json")["rows"]}
    require(set(expected) == {prior.row_key(r) for r in normal["rows"]}, "Reference inventory differs")
    matches = []
    for row in normal["rows"]:
        old = expected[prior.row_key(row)]
        matches.append(dict(row_key=list(prior.row_key(row)), graph_equal=canonical_hash(row["graph"]) == canonical_hash(old["graph"]),
            native_equal=prior.native_hash(row) == prior.native_hash(old), error=row["unified_error"]))
    exact = sum(r["graph_equal"] and r["native_equal"] and r["error"] is None for r in matches)
    passed = exact == 96 and normal["counts"].get("dispatcher_calls") == 96 and normal["routes"] == config["expected_routes"]
    result = dict(run_id=RUN_ID, passed=passed, exact_graph_and_native_matches=exact, expected_rows=96,
        mismatches=[r for r in matches if not (r["graph_equal"] and r["native_equal"] and r["error"] is None)],
        normal_counts=normal["counts"], recovery_counts=normal["recovery_counts"], routes=normal["routes"],
        normal_sha256=manifest["normal_sha256"], reference_run_id=config["reference_run_id"],
        reference_normal_sha256=config["reference_normal_sha256"], elapsed_seconds=time.perf_counter() - started, **FLAGS)
    write(run / "comparison.json", result)
    if passed:
        require(digest(reference / "evaluation.json") == config["reference_evaluation_sha256"], "Reference evaluation differs")
        evaluation = read(reference / "evaluation.json")
        require(evaluation["normal_sha256"] == config["reference_normal_sha256"]
            and evaluation["physical_policy"] == plan["physical_policy"], "Reference scores detached from normal")
        scored = {prior.row_key(r): r for r in evaluation["rows"]}
        require(set(scored) == set(expected), "Scored reference inventory differs")
        for row in normal["rows"]:
            control = scored[prior.row_key(row)]
            require(canonical_hash(control["graph"]) == canonical_hash(row["graph"])
                and prior.native_hash(control) == prior.native_hash(row), "Score geometry/native identity differs")
            for field in ("physical", "scoring_error", "false_predicted_length_m", "native_physical",
                    "native_scoring_error", "native_false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            row["score_cache_source_run_id"] = config["reference_run_id"]
        write(run / "evaluation.json", dict(run_id=RUN_ID, rows=normal["rows"], reproduction=result,
            summary=dict(exact_graph_and_native_matches=96, cached_common_scores=96, cached_native_scores=96,
                fresh_common_scoring_calls=0, fresh_native_scoring_calls=0,
                reference_quality_summary=evaluation["summary"]),
            normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
            source_evaluation_sha256=config["reference_evaluation_sha256"], physical_policy=plan["physical_policy"],
            gt_read=False, historical_evaluation_read=True, **FLAGS))
    print("UNIFIED_COMPARED", result, flush=True)
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "compare"))
    args = parser.parse_args()
    sys.addaudithook(inputs.normal_guard if args.stage != "compare" else g2.upstream.rgb.block_truth)
    return globals()[args.stage](inputs.source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
