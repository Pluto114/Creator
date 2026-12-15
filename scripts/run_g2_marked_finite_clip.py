"""Replay only marked-view finite clipping on frozen quantized graphs."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_quantized_band_admission as prior
from creator_eval import rgb_marked_finite_clip as clip
from creator_eval.rod_fixture_finite import canonical_hash

g2 = prior.g2
ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
row_key, native_hash, validate_rows, compare = prior.row_key, prior.native_hash, prior.validate_rows, prior.compare
CASES = prior.CASES
RUN_ID = "g2-marked-finite-clip-dev-20261101-002"
SOURCE_ID = "g2-quantized-band-admission-dev-20261101-001"
CONFIG = ROOT/"configs/g2_marked_finite_clip_dev_v1.json"
TRACK = "marked_finite_clip"
FLAGS = dict(prior.FLAGS, admission_calls=0, output_admission_only=False, output_finite_clipping_only=True)


def source_dir(name):
    return ROOT/".runtime/experiments"/name


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["source_run_id"] == SOURCE_ID
        and config["clip_version"] == clip.VERSION, "Fixed protocol differs")
    source = source_dir(SOURCE_ID)
    old_plan, normal, manifest = [read(source/n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(normal["gt_read"] is False and old_plan["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(source/"normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == digest(source/"plan.json")
        and old_plan["physical_policy"] == g2.PHYSICAL_POLICY, "Source complete normal identity differs")
    for cohort in CASES:
        validate_rows([r for r in normal["rows"] if r["cohort"] == cohort], cohort)
    require(all(r["graph"]["state"] == "complete" and "axis_admission" in r["graph"] for r in normal["rows"]),
        "Complete quantized graphs required")
    paths = {CONFIG, *(source/n for n in ("plan.json", "normal.json", "manifest.json"))}
    cohorts = copy.deepcopy(old_plan["cohorts"])
    for metadata in cohorts.values():
        for binding in metadata["bindings"]:
            for name, sha in binding["input_hashes"].items():
                require(digest(ROOT/name) == sha, "Direct frozen source input changed")
                paths.add(ROOT/name)
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(clip.__file__).resolve(), Path(prior.__file__).resolve()}
    hashes = {g2.relative(p):digest(p) for p in sorted(sources)}
    for name, sha in hashes.items():
        if name in old_plan["source_hashes"]:
            require(sha == old_plan["source_hashes"][name], "Shared frozen source changed: "+name)
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run/"frozen-protocol.json")
    for path in sources:
        target = run/"source_snapshot"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run/"cached-normal.json", dict(rows=normal["rows"], gt_read=False))
    plan = dict(run_id=RUN_ID, source_run_id=SOURCE_ID, source_normal_sha256=manifest["normal_sha256"],
        created_at=g2.now(), config_sha256=digest(CONFIG), clip_policy=clip.POLICY,
        physical_policy=g2.PHYSICAL_POLICY, cohorts=cohorts, source_hashes=hashes,
        direct_input_hashes={g2.relative(p):digest(p) for p in sorted(paths)},
        expected_new_rows=96, expected_cached_quantized_rows=96, expected_cached_strict_rows=96, gt_read=False, **FLAGS)
    write(run/"plan.json", plan)
    write(run/"frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run/"plan.json"),
        cached_normal_sha256=digest(run/"cached-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("MARKED_CLIP_FROZEN", RUN_ID, flush=True)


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


def check_segment_subsets(output, parent):
    """Every connected output must fit inside one unchanged parent interval."""
    output, parent = np.asarray(output, float).reshape(-1, 2, 3), np.asarray(parent, float).reshape(-1, 2, 3)
    require(np.isfinite(output).all(), "Finite output geometry required")
    for segment in output:
        supported = False
        for original in parent:
            vector = original[1]-original[0]
            length = float(np.linalg.norm(vector))
            if length == 0:
                continue
            direction = vector/length
            tolerance = 64*np.finfo(float).eps*max(1., float(np.abs(original).max()), float(np.abs(segment).max()))
            offsets = segment-original[0]
            parameters = offsets@direction
            residuals = offsets-parameters[:, None]*direction
            if np.linalg.norm(residuals, axis=1).max() <= tolerance and parameters.min() >= -tolerance and parameters.max() <= length+tolerance:
                supported = True
                break
        require(supported, "Output extends, bridges, or leaves original segment")


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run/"normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run/"cached-normal.json")["rows"]
    rows, captures = [], []
    for cohort, metadata in plan["cohorts"].items():
        for binding in metadata["bindings"]:
            begin = time.perf_counter()
            capture = dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"],
                projection_context_restore_calls=0, clip_calls=0)
            context, restore_error = None, None
            try:
                for name, sha in binding["input_hashes"].items():
                    require(digest(ROOT/name) == sha, "Frozen input changed")
                raw, rods, saved = [read(ROOT/binding[k]) for k in ("raw_path", "rods_path", "context_path")]
                require(saved["sha256"] == binding["context_sha256"] == canonical_hash(saved["association"]), "Context changed")
                capture["projection_context_restore_calls"] += 1
                context = dict(views=g2.point.support_views(raw["frames"], rods["cameras"]),
                    association=saved["association"], sha256=saved["sha256"], raw_frames=raw["frames"])
            except Exception as exc:
                context, restore_error = None, repr(exc)
            for parent in cached:
                if parent["cohort"] != cohort or (parent["case_id"], parent["process_res"]) != (binding["case_id"], binding["process_res"]):
                    continue
                row = copy.deepcopy(parent)
                historical = {k:row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
                row.update(track=TRACK, historical_stage_elapsed_seconds=historical,
                    clipping_source_run_id=SOURCE_ID, quantized_graph_sha256=canonical_hash(parent["graph"]), cached_readout=True)
                before = time.perf_counter()
                try:
                    require(context is not None and restore_error is None, "Context restoration failed: "+str(restore_error))
                    capture["clip_calls"] += 1
                    row["graph"] = clip.clip_graph(parent["graph"], context)
                    require(canonical_hash(parent["graph"]) == row["quantized_graph_sha256"], "Clip mutated cached graph")
                    require(row["graph"]["axis_admission"] == parent["graph"]["axis_admission"], "Clip changed old admission receipt")
                    check_segment_subsets(row["graph"]["segments"], parent["graph"]["segments"])
                    row["clip_error"] = None
                except Exception as exc:
                    row["clip_error"] = repr(exc)
                    row["graph"] = dict(state="error", reason=repr(exc), segments=[],
                        axis_admission=copy.deepcopy(parent["graph"]["axis_admission"]), finite_support_clip=dict(status="error"))
                require(native_hash(row) == native_hash(parent), "Clip changed native fields")
                row["clip_elapsed_seconds"] = time.perf_counter()-before
                rows.append(row)
            capture.update(elapsed_seconds=time.perf_counter()-begin, restore_error=restore_error)
            captures.append(capture)
            write(run/f"{cohort}-{binding['case_id']}-{binding['process_res']}-capture.json", capture)
            print("MARKED_CLIP_SNAPSHOT", cohort, binding["case_id"], binding["process_res"], capture["clip_calls"], flush=True)
    for cohort in CASES:
        validate_rows([r for r in rows if r["cohort"] == cohort], cohort)
    counts = dict(projection_context_restore_calls=sum(c["projection_context_restore_calls"] for c in captures),
        clip_calls=sum(c["clip_calls"] for c in captures), failed_rows=sum(r["graph"]["state"] != "complete" for r in rows))
    write(run/"normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, **counts,
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run/"manifest.json", dict(state="normal_complete", normal_sha256=digest(run/"normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=96, gt_read=False))
    print("MARKED_CLIP_NORMAL_COMPLETE", counts, flush=True)
    return int(bool(counts["failed_rows"]))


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
    source_eval_path = source_dir(SOURCE_ID)/"evaluation.json"
    source_eval = read(source_eval_path)
    require(source_eval["normal_sha256"] == plan["source_normal_sha256"]
        and source_eval["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen control evaluation differs")
    quantized = {row_key(r):r for r in source_eval["rows"]}
    strict = {row_key(r):r for r in source_eval["cached_strict_controls"]}
    cached = {row_key(r):r for r in read(run/"cached-normal.json")["rows"]}
    require(set(quantized) == set(strict) == set(cached) and len(cached) == 96, "Complete two control inventories required")
    for key, row in quantized.items():
        require(row["graph"] == cached[key]["graph"] and native_hash(row) == native_hash(cached[key]), "Scored control differs from normal")
    from run_g1_object_stroke_chain_readout import score_geometry

    truths = {}
    for cohort, metadata in plan["cohorts"].items():
        path = ROOT/"data/eval_gt"/metadata["scene_run_id"]/"manifest.json"
        require(digest(path) == metadata["declared_truth_sha256"], "Predeclared truth changed")
        truths[cohort] = {c["case_id"]:c["declared"] for c in read(path)["cases"]}
    fresh, cached_common, strict_comparisons, quantized_comparisons = 0, 0, [], []
    for row in data["rows"]:
        control = quantized[row_key(row)]
        for field in ("native_physical", "native_scoring_error", "native_false_predicted_length_m"):
            row[field] = copy.deepcopy(control[field])
        if row["graph"]["state"] == control["graph"]["state"] and row["graph"]["segments"] == control["graph"]["segments"]:
            for field in ("physical", "scoring_error", "false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            cached_common += 1
        else:
            declared = truths[row["cohort"]][row["case_id"]]
            target = declared["target"]
            truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
            gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
            fresh += 1
            row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
            row["false_predicted_length_m"] = g2.false_predicted_length(row["graph"]["state"], row["physical"])
            if row["physical"] is not None:
                row["physical"]["false_predicted_length_m"] = row["false_predicted_length_m"]
        strict_comparisons.append(dict(compare(strict[row_key(row)], row), cohort=row["cohort"]))
        quantized_comparisons.append(dict(compare(control, row), cohort=row["cohort"]))
    chair_recovered = [r for r in data["rows"] if r["case_id"] == "chair01" and r["process_res"] == 756
        and r["fraction"] == .005 and r["variant"] in ("base", "baseline", "baseline_boundary", "depth_ransac_single_span")]
    aframe_prior_false = [r for r in data["rows"] if r["case_id"] == "aframe01" and r["process_res"] == 756 and r["fraction"] == .005]
    summary = dict(new_rows=96, cached_quantized_rows=96, cached_strict_rows=96, failed_rows=data["failed_rows"],
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]),
        fresh_common_scoring_calls=fresh, cached_common_scores=cached_common, cached_native_scores=96, fresh_native_scoring_calls=0,
        clip_status_counts=dict(Counter(r["graph"]["finite_support_clip"]["status"] for r in data["rows"])),
        strict_clean_recovery_regression_count=sum(c["clean_recovery_regression"] for c in strict_comparisons),
        strict_recovery_gain_count=sum(c["recovery_delta"] is not None and c["recovery_delta"] > 1e-12 for c in strict_comparisons),
        strict_false_length_increase_count=sum(c["false_length_increase"] for c in strict_comparisons),
        strict_guarded_gap_increase_count=sum(c["guarded_gap_increase"] for c in strict_comparisons),
        quantized_clean_recovery_regression_count=sum(c["clean_recovery_regression"] for c in quantized_comparisons),
        chair_recovered_rows_preserved_count=sum(r["physical"] is not None and r["physical"]["recovery_fraction"] >= 1.-1e-12
            and r["false_predicted_length_m"] is not None and r["false_predicted_length_m"] <= 1e-12 for r in chair_recovered),
        aframe_prior_false_rows_remaining_count=sum(r["false_predicted_length_m"] is not None and r["false_predicted_length_m"] > 1e-12 for r in aframe_prior_false),
        aframe_prior_false_rows_with_positive_recovery_count=sum(r["physical"] is not None and r["physical"]["recovery_fraction"] > 1e-12 for r in aframe_prior_false))
    summary["finite_clip_route_failed"] = summary["strict_recovery_gain_count"] == 0 or any(summary[k] > 0 for k in
        ("failed_rows", "scoring_errors", "strict_clean_recovery_regression_count", "strict_false_length_increase_count",
         "strict_guarded_gap_increase_count", "quantized_clean_recovery_regression_count"))
    write(run/"evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], cached_quantized_controls=source_eval["rows"],
        cached_strict_controls=source_eval["cached_strict_controls"], strict_comparisons=strict_comparisons,
        quantized_comparisons=quantized_comparisons, summary=summary,
        normal_counts={k:v for k,v in data.items() if k not in ("rows", "captures")},
        source_evaluation_sha256=digest(source_eval_path), normal_sha256=manifest["normal_sha256"],
        plan_sha256=frozen["plan_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("MARKED_CLIP_EVALUATED", summary, flush=True)
    return int(bool(summary["scoring_errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(prior.normal_guard)
    result = globals()[args.stage](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
