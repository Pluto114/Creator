"""Bind hybrid native and original readout families; cache exact dependencies, then score all 96."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_native_hybrid_readout_inputs as inputs
import run_g2_quantized_band_admission as prior
import run_g2_seed_anchored_axis as seed
from creator_eval import unified_seed_axis as unified
from creator_eval.rod_fixture_finite import canonical_hash
from run_g1_object_stroke_chain_readout import score_geometry

ROOT, read, write, digest, require, g2 = prior.ROOT, prior.read, prior.write, prior.digest, prior.require, prior.g2
RUN_ID = "g2-native-hybrid-readout-dev-20261105-001"
CONFIG = ROOT / "configs/g2_native_hybrid_readout_dev_v1.json"
FLAGS = dict(new_model_calls=0, new_image_tls_calls=0, native_recomputation_calls=0, profiler_enabled=False)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def key(row):
    return row["cohort"], *prior.row_key(row)


def inventory(rows):
    require(len(rows) == 96 and len({key(r) for r in rows}) == 96, "Complete unique 96-row inventory required")
    for cohort in prior.CASES:
        prior.validate_rows([r for r in rows if r["cohort"] == cohort], cohort)


def load_reference(plan):
    path = source_dir(plan["config"]["reference_run_id"]) / "normal.json"
    require(digest(path) == plan["config"]["reference_normal_sha256"], "Latest full normal reference changed")
    data = read(path)
    require(data["gt_read"] is False, "Normal reference must not contain an inference truth read")
    inventory(data["rows"])
    return {key(row): row for row in data["rows"]}


def freeze(run):
    started = time.perf_counter()
    require(not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["unified_method_version"] == unified.VERSION,
        "Fixed common protocol differs")
    native, reference = source_dir(config["native_run_id"]), source_dir(config["reference_run_id"])
    require(digest(native / "plan.json") == config["native_plan_sha256"]
        and digest(native / "normal.json") == config["native_normal_sha256"]
        and digest(reference / "normal.json") == config["reference_normal_sha256"], "Declared normal source changed")
    plan = inputs.load_sources(native, reference)
    inventory(plan["reference_rows"])
    require(len(plan["snapshots"]) == 8, "All eight snapshots required")
    sources = inputs.source_paths() | {Path(__file__).resolve(), Path(seed.__file__).resolve()}
    hashes = {g2.relative(path): digest(path) for path in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    plan.update(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=hashes,
        physical_policy=g2.PHYSICAL_POLICY, gt_read=False, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter() - started, reference_scores_read=False, base_arrays_read=False))
    print("NATIVE_HYBRID_READOUT_FROZEN", inputs.inventory(plan), flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run / "plan.json")
        and plan["config_sha256"] == digest(run / "frozen-config.json")
        and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen common inputs differ")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Frozen source changed: " + name)
    return plan, frozen


def failed_snapshot(plan, snapshot, error):
    rows = []
    for reference in plan["reference_rows"]:
        if inputs.same_snapshot(reference, snapshot):
            row = {k: reference[k] for k in ("cohort", "case_id", "process_res", "variant", "fraction")}
            row.update(error=error, admission_error=error, native_state="error", native_source_state="unavailable",
                native_segments=[], pre_admission_graph=None, graph=dict(state="error", reason=error, segments=[]))
            rows.append(row)
    require(len(rows) == 12, "A failed snapshot must retain all 12 slots")
    return dict(rows=rows, inputs={}, cached_keys=[], cache_receipts=[],
        errors=dict(snapshot=error), stage_elapsed_seconds={})


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal cannot be retried")
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), gt_read=False))
    references = load_reference(plan)
    rows, captures, counts = [], [], Counter()
    for snapshot in plan["snapshots"]:
        before, local = time.perf_counter(), Counter()
        print("NATIVE_HYBRID_READOUT_SNAPSHOT_START", snapshot["case_id"], snapshot["process_res"], flush=True)
        try:
            prepared = inputs.prepare_snapshot(run, plan, snapshot, counts=local)
            actual = {prior.row_key(r) for r in prepared["rows"]}
            cached = {tuple(k) for k in prepared["cached_keys"]}
            fresh_inputs = set(prepared["inputs"])
            failed = {prior.row_key(r) for r in prepared["rows"] if r.get("error") is not None}
            expected = {prior.row_key(r) for r in references.values() if inputs.same_snapshot(r, snapshot)}
            require(len(prepared["rows"]) == len(actual) == 12 and not cached & fresh_inputs
                and not cached & failed and not fresh_inputs & failed
                and actual == expected == cached | fresh_inputs | failed,
                "Cached, fresh and failed row inventory must cover this snapshot without overlap")
            for row in prepared["rows"]:
                if prior.row_key(row) in cached:
                    require(canonical_hash(row) == canonical_hash(references[key(row)]),
                        "A cached complete reference record was modified")
        except Exception as exc:
            prepared = failed_snapshot(plan, snapshot, repr(exc))
        cached = {tuple(k) for k in prepared["cached_keys"]}
        for row in prepared["rows"]:
            if prior.row_key(row) in cached:
                local["runner_cached_rows"] += 1
            else:
                local["runner_fresh_rows"] += 1
            if prior.row_key(row) in prepared["inputs"] and row.get("error") is None:
                call_started = time.perf_counter()
                quantized = row["graph"]
                row["pre_unified_graph"] = copy.deepcopy(quantized)
                try:
                    kwargs = prepared["inputs"][prior.row_key(row)]
                    require(canonical_hash(quantized) == row["quantized_graph_sha256"], "Prepared quantized graph changed")
                    local["unified_calls"] += 1
                    local["unified_route_" + row["unified_route"]] += 1
                    row["graph"] = unified.refine_graph(quantized, **kwargs)
                except Exception as exc:
                    row.update(error=repr(exc), graph=dict(state="error", reason=repr(exc), segments=[]))
                    local["unified_errors"] += 1
                row["unified_elapsed_seconds"] = time.perf_counter() - call_started
            if prior.row_key(row) not in cached and row.get("error") is not None:
                local["runner_failed_fresh_rows"] += 1
            rows.append(row)
        capture = {k: snapshot[k] for k in ("cohort", "case_id", "process_res")}
        capture.update(counts=dict(local), stage_elapsed_seconds=prepared["stage_elapsed_seconds"],
            errors=prepared["errors"], cached_keys=prepared["cached_keys"], cache_receipts=prepared["cache_receipts"],
            elapsed_seconds=time.perf_counter() - before)
        counts.update(local)
        captures.append(capture)
        write(run / f"{snapshot['case_id']}-{snapshot['process_res']}-final-rows.json",
            dict(rows=prepared["rows"], capture=capture, gt_read=False))
        print("NATIVE_HYBRID_READOUT_SNAPSHOT_COMPLETE", snapshot["case_id"], snapshot["process_res"],
            "rows", len(rows), "errors", sum(r.get("error") is not None for r in prepared["rows"]), flush=True)
        del prepared
    inventory(rows)
    require(counts["runner_cached_rows"] + counts["runner_fresh_rows"] == 96,
        "Complete normal count must equal cached plus fresh slots")
    counts["failed_rows"] = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows)
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, counts=dict(counts),
        elapsed_seconds=time.perf_counter() - started,
        plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=96, gt_read=False))
    write(run / "normal-timing.json", dict(elapsed_seconds=time.perf_counter() - started, **FLAGS))
    print("NATIVE_HYBRID_READOUT_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"]))


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(not (run / "evaluation-started.json").exists(), "Evaluation cannot be retried")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Complete normal required before scores/GT")
    inventory(data["rows"])
    write(run / "evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    config = plan["config"]
    cached_path = source_dir(config["reference_run_id"]) / config["reference_evaluation_path"]
    require(digest(cached_path) == config["declared_reference_evaluation_sha256"], "Declared reference scores changed")
    cached = read(cached_path)
    require(cached["normal_sha256"] == config["reference_normal_sha256"]
        and cached["physical_policy"] == g2.PHYSICAL_POLICY, "Reference score/normal/policy binding differs")
    inventory(cached["rows"])
    references = load_reference(plan)
    controls = {key(r): r for r in cached["rows"]}
    for item, row in controls.items():
        require(canonical_hash(row["graph"]) == canonical_hash(references[item]["graph"])
            and prior.native_hash(row) == prior.native_hash(references[item]), "Reference score detached from normal")
    truths, truth_hashes = {}, {}
    for cohort, metadata in plan["cohorts"].items():
        path = ROOT / "data/eval_gt" / metadata["scene_run_id"] / "manifest.json"
        require(digest(path) == metadata["declared_truth_sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = metadata["declared_truth_sha256"]
        truths[cohort] = {case["case_id"]: case["declared"] for case in read(path)["cases"]}
    counts, score_cache, comparisons, native_comparisons = Counter(), {}, [], []

    def fresh(row, state, segments, kind):
        cache_key = canonical_hash(dict(cohort=row["cohort"], case_id=row["case_id"],
            state=state, segments=segments, physical_policy=g2.PHYSICAL_POLICY))
        if cache_key in score_cache:
            counts["intra_evaluation_" + kind + "_score_reuses"] += 1
            return copy.deepcopy(score_cache[cache_key])
        declared = truths[row["cohort"]][row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        counts["fresh_" + kind + "_scoring_calls"] += 1
        physical, error = score_geometry(state, segments, truth, gaps)
        false = g2.false_predicted_length(state, physical)
        if physical is not None:
            physical["false_predicted_length_m"] = false
        score_cache[cache_key] = physical, error, false
        return copy.deepcopy(score_cache[cache_key])

    for row in data["rows"]:
        control = controls[key(row)]
        same = row["graph"]["state"] == control["graph"]["state"] and canonical_hash(
            row["graph"]["segments"]) == canonical_hash(control["graph"]["segments"])
        if same:
            for field in ("physical", "scoring_error", "false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            counts["cached_reference_common_scores"] += 1
        else:
            row["physical"], row["scoring_error"], row["false_predicted_length_m"] = fresh(
                row, row["graph"]["state"], row["graph"]["segments"], "common")
        if prior.native_hash(row) == prior.native_hash(control):
            for field in ("native_physical", "native_scoring_error", "native_false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            counts["cached_reference_native_scores"] += 1
        else:
            row["native_physical"], row["native_scoring_error"], row["native_false_predicted_length_m"] = fresh(
                row, row["native_state"], row["native_segments"], "native")
        comparisons.append(dict(prior.compare(control, row), cohort=row["cohort"]))
        def native_row(value):
            return dict(value, graph=dict(state=value["native_state"]), physical=value["native_physical"],
                false_predicted_length_m=value["native_false_predicted_length_m"])
        native_comparisons.append(dict(prior.compare(native_row(control), native_row(row)), cohort=row["cohort"]))
    protection = seed.comparison_counts(comparisons)
    native_protection = seed.comparison_counts(native_comparisons)
    errors = sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"])
    safe = not any(protection[k] or native_protection[k] for k in
        ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase"))
    passed = not data["counts"]["failed_rows"] and not errors and safe and protection["recovery_gain"] > 0
    summary = dict(rows=96, failed_rows=data["counts"]["failed_rows"], scoring_errors=errors,
        scoring_counts=dict(counts), current_common_protection=protection, current_native_protection=native_protection,
        development_route_passed=bool(passed), stable_promotion_blocked=True,
        stable_promotion_scope="historical original pipeline and independent inputs not revalidated by this stage experiment")
    write(run / "evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], comparisons=comparisons,
        native_comparisons=native_comparisons, summary=summary, normal_counts=data["counts"],
        normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
        reference_evaluation_sha256=config["declared_reference_evaluation_sha256"], truth_hashes=truth_hashes,
        physical_policy=g2.PHYSICAL_POLICY, elapsed_seconds=time.perf_counter() - started, gt_read=True, **FLAGS))
    print("NATIVE_HYBRID_READOUT_EVALUATED", summary, flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(inputs.normal_guard)
    return globals()[args.stage](source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
