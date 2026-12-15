"""One fresh 96-row refinement pass; compare to saved outputs only afterwards."""
import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_seed_anchored_axis as base
from creator_eval import live_seed_axis as method
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, read, write, digest, require = base.ROOT, base.read, base.write, base.digest, base.require
RUN_ID = "g2-live-seed-axis-dev-20261105-002"
RUN = ROOT / ".runtime/experiments" / RUN_ID
INPUT_PLAN = base.source_dir(base.RUN_ID) / "plan.json"
REFERENCE = base.source_dir("g2-seed-axis-selection-dev-20261104-004")
PROTOCOL = ROOT / "docs/experiments/2026-11-05-g2-live-seed-axis-protocol.md"
CONFIG = ROOT / "configs/g2_live_seed_axis_dev_v1.json"


def freeze(run):
    started = time.perf_counter()
    require(not run.exists() and run.name == RUN_ID, "New immutable run required")
    config, original = read(CONFIG), read(INPUT_PLAN)
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION,
        "Frozen live protocol differs")
    require(config["parent_run_id"] == base.SOURCE_ID and config["reference_run_id"] == REFERENCE.name
        and config["expected_rows"] == 96, "Fixed input and reference inventory required")
    for key in ("reference_normal_sha256", "reference_evaluation_sha256"):
        require(len(config[key]) == 64 and all(c in "0123456789abcdef" for c in config[key]),
            "Predeclared reference digest required")
    parent_dir = base.source_dir(base.SOURCE_ID)
    normal, manifest = read(parent_dir / "normal.json"), read(parent_dir / "manifest.json")
    require(normal["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(parent_dir / "normal.json")
        == original["source_normal_sha256"], "Complete original quantized normal required")
    for cohort in base.CASES:
        base.validate_rows([r for r in normal["rows"] if r["cohort"] == cohort], cohort)
    # Direct input check only. No recursive verification of ancestor runs.
    for name, sha in original["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Bound direct input changed: " + name)
    sources = base.g2.source_paths() | {Path(__file__).resolve(), Path(method.__file__).resolve(),
        ROOT / "tests/test_g2_live_seed_axis.py"}
    hashes = {base.g2.relative(p): digest(p) for p in sorted(sources)}
    for name, sha in hashes.items():
        if name in original["source_hashes"]:
            require(sha == original["source_hashes"][name], "Shared frozen source changed: " + name)
    run.mkdir(parents=True)
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    shutil.copy2(PROTOCOL, run / "frozen-protocol.md")
    write(run / "parent-normal.json", normal)
    plan = dict(run_id=RUN_ID, created_at=base.g2.now(), method_policy=method.POLICY,
        source_hashes=hashes, direct_input_hashes=original["direct_input_hashes"],
        cohorts=original["cohorts"], recovered_refs=original["recovered_refs"],
        input_plan_sha256=digest(INPUT_PLAN), expected_rows=96,
        parent_normal_sha256=digest(run / "parent-normal.json"),
        config_sha256=digest(CONFIG), protocol_sha256=digest(PROTOCOL),
        reference_run_id=REFERENCE.name,
        reference_normal_sha256=config["reference_normal_sha256"],
        reference_evaluation_sha256=config["reference_evaluation_sha256"],
        gt_read=False, reference_results_read=False)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter() - started))
    print("LIVE_SEED_AXIS_FROZEN", RUN_ID, flush=True)


def checked_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == RUN_ID and frozen["plan_sha256"] == digest(run / "plan.json")
        and plan["method_policy"] == method.POLICY
        and plan["parent_normal_sha256"] == digest(run / "parent-normal.json")
        and plan["config_sha256"] == digest(run / "frozen-config.json")
        and plan["protocol_sha256"] == digest(run / "frozen-protocol.md"), "Frozen plan changed")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Frozen source changed: " + name)
    return plan, frozen


def normal(run):
    started = time.perf_counter()
    plan, frozen = checked_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal stage cannot be retried")
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=base.g2.now(), gt_read=False))
    for name, sha in plan["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Direct normal input changed: " + name)
    parents = read(run / "parent-normal.json")["rows"]
    references = {base.row_key(r): r["reference"] for r in plan["recovered_refs"]}
    rows, captures, counts = [], [], Counter()
    for cohort, metadata in plan["cohorts"].items():
        for binding in metadata["bindings"]:
            selected = [r for r in parents if r["cohort"] == cohort and base.replay.same_snapshot(r, binding)]
            capture, snapshot, restore_error = Counter(), None, None
            begin = time.perf_counter()
            if any(base.replay.needs_seed(r["graph"]) for r in selected):
                try:
                    snapshot = base.OriginalLocalContext(run, binding, capture)
                except Exception as exc:
                    restore_error = repr(exc)
            for parent in selected:
                row = copy.deepcopy(parent)
                row["historical_stage_elapsed_seconds"] = {k: row.pop(k) for k in list(row)
                    if k.endswith("_elapsed_seconds")}
                row.update(track="live_seed_axis", live_source_run_id=base.SOURCE_ID, cached_seed_candidates=False)
                before = time.perf_counter()
                try:
                    seeds, actual, local = None, None, None
                    if base.replay.needs_seed(parent["graph"]):
                        require(snapshot is not None, "Original context unavailable: " + str(restore_error))
                        reference = references[base.row_key(parent)]
                        seeds, actual, local, _ = snapshot.recover_saved(parent, reference)
                        row["seed_recovery"] = copy.deepcopy(reference)
                    bound = method.input_binding(parent["graph"], seeds, actual, local)
                    codes = {method.anchored.fit_line_tls.__code__: "seed_axis_fit_calls",
                        method.anchored.cells.clip_segments.__code__: "rgb_clip_calls",
                        method.anchored.admission.admit_graph.__code__: "admission_calls",
                        method.bracketed.bridge_internal_holes.__code__: "bridge_calls",
                        method.selection.select_graph.__code__: "selection_calls"}
                    previous = sys.getprofile()
                    def profile(frame, event, arg):
                        if event == "call" and frame.f_code in codes:
                            capture[codes[frame.f_code]] += 1
                    capture["live_refinement_calls"] += 1
                    sys.setprofile(profile)
                    try:
                        row["graph"] = method.refine_graph(parent["graph"], binding=bound,
                            seed_points=seeds, actual_points=actual, local_context=local)
                    finally:
                        sys.setprofile(previous)
                    require(method.input_binding(parent["graph"], seeds, actual, local) == bound,
                        "Live refinement mutated original inputs")
                    row["live_error"] = None
                except Exception as exc:
                    row["live_error"] = repr(exc)
                    row["graph"] = dict(state="error", reason=repr(exc), segments=[])
                require(base.native_hash(row) == base.native_hash(parent), "Native track changed")
                row["live_elapsed_seconds"] = time.perf_counter() - before
                rows.append(row)
            counts.update(capture)
            captures.append(dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"],
                counts=dict(capture), restore_error=restore_error, elapsed_seconds=time.perf_counter() - begin))
            print("LIVE_SNAPSHOT", cohort, binding["case_id"], binding["process_res"], dict(capture), flush=True)
            del snapshot
    for cohort in base.CASES:
        base.validate_rows([r for r in rows if r["cohort"] == cohort], cohort)
    counts["failed_rows"] = sum(r["graph"]["state"] != "complete" for r in rows)
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, counts=dict(counts),
        elapsed_seconds=time.perf_counter() - started, plan_sha256=frozen["plan_sha256"],
        gt_read=False, saved_seed_candidate_graph_reads=0, new_model_calls=0, new_scores=0))
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        plan_sha256=frozen["plan_sha256"], normal_sha256=digest(run / "normal.json"), gt_read=False))
    print("LIVE_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"]))


def compare(run):
    started = time.perf_counter()
    plan, frozen = checked_plan(run)
    require(not (run / "comparison-started.json").exists(), "Comparison cannot be retried")
    normal, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == frozen["plan_sha256"]
        and normal["plan_sha256"] == frozen["plan_sha256"] and len(normal["rows"]) == 96,
        "Complete normal inventory required before comparison")
    write(run / "comparison-started.json", dict(started_at=base.g2.now()))
    require(digest(REFERENCE / "normal.json") == plan["reference_normal_sha256"]
        and digest(REFERENCE / "evaluation.json") == plan["reference_evaluation_sha256"], "Frozen reference changed")
    source_normal = {base.row_key(r): r for r in read(REFERENCE / "normal.json")["rows"]}
    evaluation = read(REFERENCE / "evaluation.json")
    source_eval = {base.row_key(r): r for r in evaluation["rows"]}
    require(set(source_normal) == set(source_eval) == {base.row_key(r) for r in normal["rows"]},
        "Complete reference inventory required")
    matches = []
    for row in normal["rows"]:
        key, graph = base.row_key(row), copy.deepcopy(row["graph"])
        receipt = graph.pop("live_seed_axis", None)
        expected = source_normal[key]
        require(canonical_hash(expected["graph"]) == canonical_hash(source_eval[key]["graph"])
            and base.native_hash(expected) == base.native_hash(source_eval[key]), "Reference scores detached from normal")
        exact = (receipt is not None and canonical_hash(graph) == canonical_hash(expected["graph"])
            and base.native_hash(row) == base.native_hash(expected))
        matches.append(dict(row_key=list(key), exact_graph_and_native_match=exact, error=row["live_error"]))
    passed = all(r["exact_graph_and_native_match"] for r in matches)
    result = dict(run_id=RUN_ID, passed=passed, expected_rows=96, exact_matches=sum(
        r["exact_graph_and_native_match"] for r in matches), mismatches=[r for r in matches if not r["exact_graph_and_native_match"]],
        normal_counts=normal["counts"], reference_run_id=REFERENCE.name,
        normal_sha256=manifest["normal_sha256"], reference_normal_sha256=plan["reference_normal_sha256"],
        reference_evaluation_sha256=plan["reference_evaluation_sha256"], new_scores=0, new_model_calls=0,
        elapsed_seconds=time.perf_counter() - started, independent_test=False, full_photo_pipeline=False)
    write(run / "comparison.json", result)
    if passed:
        for row in normal["rows"]:
            for field in ("physical", "scoring_error", "false_predicted_length_m", "native_physical",
                    "native_scoring_error", "native_false_predicted_length_m"):
                row[field] = copy.deepcopy(source_eval[base.row_key(row)][field])
            row["score_cache_source_run_id"] = REFERENCE.name
        # Inherit scores only after exact complete graph and native-track equality.
        write(run / "evaluation.json", dict(run_id=RUN_ID, rows=normal["rows"],
            cached_quantized_controls=evaluation["cached_quantized_controls"],
            cached_strict_controls=evaluation["cached_strict_controls"],
            summary=dict(evaluation["summary"], score_source="exact_graph_cached_reference",
                fresh_common_scores=0, fresh_native_scores=0), reproduction=result,
            normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
            physical_policy=evaluation["physical_policy"], source_evaluation_sha256=plan["reference_evaluation_sha256"],
            new_scores=0, gt_read=False, historical_evaluation_read=True))
    print("LIVE_COMPARISON", result, flush=True)
    return int(not passed)


def normal_guard(event, arguments):
    base.prior.normal_guard(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(arguments[0])).resolve()
        # No saved seed candidates or final selections may enter the fresh pass.
        if name.name == "normal.json" and name.parent.name in (
                base.RUN_ID, "g2-seed-anchored-bracketed-axis-dev-20261104-003", REFERENCE.name):
            raise PermissionError("Live refinement cannot read saved seed candidate outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "compare"))
    args = parser.parse_args()
    if args.stage == "normal":
        sys.addaudithook(normal_guard)
    elif args.stage == "freeze":
        sys.addaudithook(base.g2.upstream.rgb.block_truth)
    raise SystemExit(globals()[args.stage](RUN) or 0)
