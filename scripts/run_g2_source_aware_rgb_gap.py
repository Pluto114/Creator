"""Fresh two-condition RGB challenge, matched parent and strategy; score afterward."""

import argparse
import copy
import functools
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import g2_source_aware_rgb_gap_inputs as inputs
import g2_source_aware_rgb_gap_pipeline as pipeline
import numpy as np
import smoke_da3
from creator_eval import rod_source_aware_pipeline as native_flow
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from run_g1_object_stroke_chain_readout import score_geometry
from thin_pack_oracle_worker import observe_oracle_inference

ROOT, point, rgb = pipeline.ROOT, pipeline.point, pipeline.rgb
read, write, digest = rgb.read, rgb.write, rgb.digest
ARMS, SCALES = pipeline.ARMS, pipeline.SCALES
CASES = ("gap01", "gap02")
NATIVE_ARMS = ("baseline", "cylinder_support", "baseline_boundary")
RUN_ID = "g2-source-aware-rgb-gap-dev-20261107-001"
CONFIG = ROOT / "configs/g2_source_aware_rgb_gap_v1.json"
RUN = ROOT / ".runtime/experiments" / RUN_ID
FLAGS = dict(development_run=True, blind_evaluation=False, independent_confirmation=False,
    fresh_repeats=1, repeatability_verified=False, stable_promotion_blocked=True,
    inference_cache_used=False, profiler_enabled=False, independent_capture=False,
    synthetic_object_family_count=1, condition_count=2)


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def normal_guard(event, arguments):
    rgb.block_truth(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(arguments[0])).name
        if "evaluation" in name or name == "g2_rgb_gap_challenge_generation_v1.json":
            raise PermissionError("Normal cannot read evaluation artifacts")


def key(row):
    return tuple(row[k] for k in ("case_id", "variant", "fraction"))


def inventory(rows, cases=CASES):
    expected = {(cid, arm, scale) for cid in cases for arm in ARMS for scale in SCALES}
    require(len(rows) == len(expected) and {key(r) for r in rows} == expected,
        "Complete unique case/arm/scale inventory required")


def source_paths():
    result = {Path(__file__).resolve(), ROOT / "docs/experiments/2026-11-07-g2-source-aware-rgb-gap-protocol.md"}
    result.update(ROOT / "tests" / name for name in (
        "test_g2_fixed_point_association.py", "test_g2_joint_raw_association.py",
        "test_g2_source_aware_identity.py", "test_g2_source_aware_native_pipeline.py",
        "test_g2_source_aware_rgb_gap_pipeline.py"))
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                result.add(path)
    return result


def verify(hashes):
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Frozen input/source changed: " + name)


def validate_config(config):
    expected = dict(run_id=RUN_ID, case_ids=list(CASES), arms=list(ARMS), scales=list(SCALES),
        process_res=504, expected_workers=2, expected_parent_rows=24, expected_strategy_rows=24,
        expected_total_rows=48, pipeline_version=pipeline.VERSION, inputs_version=inputs.VERSION,
        native_flow_version=native_flow.VERSION, native_flow_policy=native_flow.POLICY,
        scene_run_id=inputs.SCENE_ID, method_sha256=inputs.METHOD_SHA256,
        maximum_iterations=32, model="large", repeats=1, inference_cache=False,
        automatic_retry=False, profiler=False, normal_gt_or_score_reads=False,
        evaluate_only_after_complete_normal_inventory=True, strong_control_gain_required=False,
        relative_gain_required=False, acquisition_kind="controlled_synthetic_test",
        independent_capture=False, blind_evaluation=False, independent_confirmation=False)
    require(all(config.get(k) == v for k, v in expected.items()), "Fixed gap protocol differs")


def freeze():
    started = time.perf_counter()
    require(not RUN.exists(), "New immutable run required")
    config = read(CONFIG)
    validate_config(config)
    plan = inputs.prepare_inputs()
    require(tuple(c["case_id"] for c in plan["cases"]) == CASES and plan["process_res"] == 504,
        "Both fresh RGB conditions required")
    sources = source_paths()
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)}
    RUN.mkdir(parents=True)
    shutil.copy2(CONFIG, RUN / "frozen-config.json")
    for source in sources:
        target = RUN / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    plan.update(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=hashes,
        physical_policy=PHYSICAL_POLICY, created_at=now(), gt_read=False, **FLAGS)
    write(RUN / "plan.json", plan)
    write(RUN / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(RUN / "plan.json"),
        elapsed_seconds=time.perf_counter()-started, historical_scores_read=False, gt_read=False))
    print("SOURCE_AWARE_GAP_FROZEN", 2, "cases", 24, "parent", 24, "strategy", flush=True)


def frozen_plan():
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    require(frozen["state"] == "frozen" and plan["run_id"] == RUN_ID
        and digest(RUN / "plan.json") == frozen["plan_sha256"]
        and digest(RUN / "frozen-config.json") == plan["config_sha256"]
        and digest(CONFIG) == plan["config_sha256"]
        and plan["physical_policy"] == PHYSICAL_POLICY, "Frozen full pipeline changed")
    validate_config(plan["config"])
    verify(plan["source_hashes"])
    for name, sha in plan["source_hashes"].items():
        require(digest(RUN / "source_snapshot" / name) == sha, "Frozen source snapshot changed: " + name)
    return plan, frozen


def worker(case_id):
    plan, frozen = frozen_plan()
    require(case_id in CASES, "Worker case outside frozen inventory")
    folder = RUN / "cases" / case_id
    folder.mkdir(parents=True, exist_ok=False)
    started, stage, counts = time.perf_counter(), "input_identity", Counter()
    write(folder / "started.json", dict(case_id=case_id, pid=os.getpid(), started_at=now(),
        plan_sha256=frozen["plan_sha256"], gt_read=False))
    try:
        verify(plan["direct_hashes"])
        case = next(c for c in plan["cases"] if c["case_id"] == case_id)
        require(case["annotation_state"] == "available", "Required RGB-only marks unavailable; preserve both failed tracks")
        stage = "fresh_rgb_calibration"
        counts["fresh_rgb_calls"] += 1
        source = pipeline.fresh_rgb(case, plan["cad"], plan["method"])
        write(folder / "rgb.json", source)
        require(source["state"] == "complete", "Fresh RGB stage failed")
        counts["fresh_rgb_completed"] += 1
        print("SOURCE_AWARE_GAP_FRESH_RGB", case_id, source["elapsed_seconds"], flush=True)
        stage = "fresh_da3"
        edge, extrinsics = point.camera_inputs(source["cameras"])
        observer = dict(frames=[dict(K_edge=k.tolist(), width=f["size_wh"][0], height=f["size_wh"][1])
            for k, f in zip(edge, case["frames"])])
        audit, raw = {}, {}
        depth_folder = folder / "depth"
        depth_folder.mkdir(exist_ok=False)
        counts["fresh_da3_calls"] += 1
        report = smoke_da3.run(argparse.Namespace(images=[ROOT / f["rgb"] for f in case["frames"]],
            model=plan["config"]["model"], process_res=plan["process_res"], use_ray_pose=False), ROOT, depth_folder,
            inference_options=dict(extrinsics=extrinsics, intrinsics=edge, align_to_input_ext_scale=True),
            inference_context=functools.partial(observe_oracle_inference, audit=audit, raw_arrays=raw, cameras=observer))
        require(set(raw) == {"depth", "intrinsics", "extrinsics"} and bool(audit), "Fresh DA3 API observation required")
        counts["fresh_da3_completed"] += 1
        with (depth_folder / "raw-before-api.npz").open("xb") as stream:
            np.savez_compressed(stream, **raw)
        report.update(prediction_sha256=digest(depth_folder / "prediction.npz"), api_observation=audit,
            raw_sha256=digest(depth_folder / "raw-before-api.npz"), camera_input_sha256=rgb.canonical_hash(source["cameras"]),
            scope="Fresh RGB-calibrated fixture-conditioned DA3; not oracle camera or learned-pose accuracy", gt_read=False)
        write(depth_folder / "report.json", report)
        print("SOURCE_AWARE_GAP_FRESH_DA3", case_id, report["inference_seconds"], flush=True)
        stage = "fresh_parent_and_source_aware_strategy"
        integrated = pipeline.integrate(folder, case, source, plan, report)
        rows, parent_rows = integrated["rows"], integrated["parent_rows"]
        inventory(rows, (case_id,))
        inventory(parent_rows, (case_id,))
        integration = read(folder / "integration.json")
        counts.update(integration["counts"])
        failed = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows + parent_rows)
        write(folder / "normal.json", dict(rows=rows, parent_rows=parent_rows, case_id=case_id, pid=os.getpid(), counts=dict(counts),
            integration_sha256=digest(folder / "integration.json"), plan_sha256=frozen["plan_sha256"],
            gt_read=False, elapsed_seconds=time.perf_counter()-started, **FLAGS))
        print("SOURCE_AWARE_GAP_WORKER_COMPLETE", case_id, "rows", len(rows), "errors", failed, flush=True)
        return int(bool(failed))
    except Exception as exc:
        write(folder / "failure.json", dict(stage=stage, reason=repr(exc), elapsed_seconds=time.perf_counter()-started,
            pid=os.getpid(), case_id=case_id, counts=dict(counts), gt_read=False))
        raise


def error_rows(case, failure):
    return [dict(case_id=case["case_id"], kind=case["kind"], cohort=case["cohort"], process_res=504,
        variant=arm, fraction=scale, graph=dict(state="error", reason=failure, segments=[]),
        error=failure, native_state="error", native_segments=[], native_source_state="worker_failed", gt_read=False)
        for arm in ARMS for scale in SCALES]


def normal():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    require(not (RUN / "normal-started.json").exists(), "No automatic retries or resume")
    write(RUN / "normal-started.json", dict(pid=os.getpid(), started_at=now(), gt_read=False))
    rows, parent_rows, workers, counts = [], [], [], Counter()
    for case in plan["cases"]:
        cid, before = case["case_id"], time.perf_counter()
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--case", cid]
        print("SOURCE_AWARE_GAP_WORKER_START", cid, flush=True)
        with (RUN / (cid + ".stdout.log")).open("xb") as stdout, (RUN / (cid + ".stderr.log")).open("xb") as stderr:
            process = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr)
        folder = RUN / "cases" / cid
        capture = dict(case_id=cid, command=command, exit_code=process.returncode,
            elapsed_seconds=time.perf_counter()-before, stdout=cid+".stdout.log", stderr=cid+".stderr.log")
        try:
            data = read(folder / "normal.json")
            inventory(data["rows"], (cid,))
            inventory(data["parent_rows"], (cid,))
            require(data["plan_sha256"] == frozen["plan_sha256"] and data["gt_read"] is False,
                "Worker result detached from frozen plan")
            require(digest(folder / "integration.json") == data["integration_sha256"], "Worker integration changed")
            rows.extend(data["rows"])
            parent_rows.extend(data["parent_rows"])
            counts.update(data["counts"])
            capture.update(normal_sha256=digest(folder / "normal.json"), counts=data["counts"], pid=data["pid"])
        except Exception as exc:
            failure = read(folder / "failure.json") if (folder / "failure.json").exists() else dict(reason=repr(exc), counts={})
            capture["failure"] = failure
            counts.update(failure.get("counts", {}))
            rows.extend(error_rows(case, failure))
            parent_rows.extend(error_rows(case, failure))
        workers.append(capture)
        write(RUN / (cid + "-capture.json"), capture)
        print("SOURCE_AWARE_GAP_WORKER_COLLECTED", cid, process.returncode, "strategy", len(rows), "parent", len(parent_rows), flush=True)
    inventory(rows)
    inventory(parent_rows)
    counts["failed_rows"] = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows)
    counts["failed_parent_rows"] = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in parent_rows)
    counts["worker_failures"] = sum(w["exit_code"] != 0 or "failure" in w for w in workers)
    verify(plan["direct_hashes"])
    frozen_plan()
    write(RUN / "normal.json", dict(run_id=RUN_ID, rows=rows, parent_rows=parent_rows, workers=workers, counts=dict(counts),
        gt_read=False, plan_sha256=frozen["plan_sha256"], elapsed_seconds=time.perf_counter()-started, **FLAGS))
    write(RUN / "manifest.json", dict(state="normal_complete", normal_sha256=digest(RUN / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=24, expected_parent_rows=24, expected_total_rows=48,
        all_workers_complete=counts["worker_failures"] == 0, gt_read=False))
    write(RUN / "normal-timing.json", dict(elapsed_seconds=time.perf_counter()-started))
    print("SOURCE_AWARE_GAP_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"] or counts["failed_parent_rows"] or counts["worker_failures"]))


def false_length(state, physical):
    if state != "complete" or physical is None:
        return None
    length, precision = physical["total_length_m"], physical["precision_fraction"]
    return 0. if length == 0 else None if precision is None else length*(1.-precision)


def compare(control, current):
    a, b = control["physical"], current["physical"]
    available = a is not None and b is not None and current["graph"]["state"] == "complete"
    clean = a is not None and a["precision_fraction"] == 1. and a["recovery_fraction"] is not None and a["recovery_fraction"] > 0
    dr = b["recovery_fraction"]-a["recovery_fraction"] if available and all(
        p["recovery_fraction"] is not None for p in (a, b)) else None
    df = false_length(current["graph"]["state"], b)-false_length(control["graph"]["state"], a) if available else None
    dg = b["guarded_gap_false_length_m"]-a["guarded_gap_false_length_m"] if available else None
    return dict(case_id=current["case_id"], variant=current["variant"], fraction=current["fraction"],
        control_variant=control["variant"], control_clean=clean, recovery_delta=dr,
        false_length_delta_m=df, guarded_gap_delta_m=dg,
        clean_recovery_loss=clean and (dr is None or dr < -1e-12),
        false_length_increase=df is not None and df > 1e-12,
        guarded_gap_increase=dg is not None and dg > 1e-12,
        recovery_gain=dr is not None and dr > 1e-12)


def comparison_counts(rows):
    return {name: sum(bool(r[name]) for r in rows) for name in
        ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase", "recovery_gain")}


def score_rows(rows, truths, cache, counts):
    for row in rows:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        require(len(truth) == 2 and "gap_segment" in declared, "Predeclared two-piece finite target required")
        gaps = [declared["gap_segment"]]
        for native in (False, True):
            prefix = "native_" if native else ""
            state, segments = (row["native_state"], row["native_segments"]) if native else (row["graph"]["state"], row["graph"]["segments"])
            identity = rgb.canonical_hash(dict(case_id=row["case_id"], state=state, segments=segments, policy=PHYSICAL_POLICY))
            if identity not in cache:
                counts["fresh_scoring_calls"] += 1
                physical, error = score_geometry(state, segments, truth, gaps)
                pieces = []
                for index, piece in enumerate(truth):
                    counts["fresh_piece_scoring_calls"] += 1
                    score, piece_error = score_geometry(state, segments, [piece], [])
                    pieces.append(dict(piece_index=index, physical=score,
                        scope="Whole prediction compared with this one truth piece; no geometry clipping or reassignment",
                        recovery_fraction=None if score is None else score["recovery_fraction"],
                        positive_coverage=score is not None and score["recovery_fraction"] is not None and score["recovery_fraction"] > 0,
                        scoring_error=piece_error))
                cache[identity] = (physical, error, pieces)
            else:
                counts["same_evaluation_geometry_reuses"] += 1
            physical, error, pieces = copy.deepcopy(cache[identity])
            row[prefix+"physical"], row[prefix+"scoring_error"] = physical, error
            row[prefix+"false_predicted_length_m"] = false_length(state, physical)
            row[prefix+"piece_coverage"] = pieces


def metric_row(row, native=False):
    if not native:
        return row
    return dict(row, physical=row["native_physical"], graph=dict(state=row["native_state"], segments=row["native_segments"]))


def safety_pass(comparisons):
    return all(not c[name] for c in comparisons
        for name in ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase"))


def challenge_diagnostics(rows, parent_rows):
    clear, neighbor = [], []
    for track, values in (("parent", parent_rows), ("strategy", rows)):
        for row in values:
            if row["variant"] not in NATIVE_ARMS:
                continue
            for native in (False, True):
                prefix = "native_" if native else ""
                p = row[prefix+"physical"]
                parts = row[prefix+"piece_coverage"]
                info = dict(track=track, case_id=row["case_id"], variant=row["variant"], fraction=row["fraction"],
                    output="native" if native else "common", physical=p, piece_coverage=parts,
                    nonempty=p is not None and p["segment_count"] > 0,
                    both_pieces_positive=len(parts) == 2 and all(x["positive_coverage"] for x in parts))
                if row["case_id"] == "gap01":
                    info["passed"] = info["nonempty"] and info["both_pieces_positive"]
                    clear.append(info)
                elif track == "strategy":
                    false = row[prefix+"false_predicted_length_m"]
                    info.update(false_predicted_length_m=false,
                        passed=p is not None and false is not None and abs(false) <= 1e-12
                            and abs(p["guarded_gap_false_length_m"]) <= 1e-12,
                        empty_output_is_reconstruction_success=False)
                    neighbor.append(info)
    require(len(clear) == 24 and len(neighbor) == 12, "Complete fixed gap gate inventory required")
    return clear, neighbor


def evaluate():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    data, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    require(not (RUN / "evaluation-started.json").exists(), "No evaluation retries")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(RUN / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Complete bound normal required before GT")
    inventory(data["rows"])
    inventory(data["parent_rows"])
    require(not any(data["counts"][k] for k in ("failed_rows", "failed_parent_rows", "worker_failures")),
        "Do not open truth after an execution failure")
    write(RUN / "evaluation-started.json", dict(started_at=now(), normal_sha256=manifest["normal_sha256"]))
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = declaration["sha256"]
        truths.update({c["case_id"]: c["declared"] for c in read(path)["cases"]})
    require(set(truths) == set(CASES), "Both complete source truths required")
    cache, counts = {}, Counter()
    score_rows(data["parent_rows"], truths, cache, counts)
    score_rows(data["rows"], truths, cache, counts)
    lookup = {key(r): r for r in data["rows"]}
    parents = {key(r): r for r in data["parent_rows"]}
    relative, controls, boundary = [], [], []
    for native in (False, True):
        output = "native" if native else "common"
        for identity, current in lookup.items():
            relative.append(dict(compare(metric_row(parents[identity], native), metric_row(current, native)), output=output))
        for cid in CASES:
            for scale in SCALES:
                for arm in NATIVE_ARMS:
                    for control in ("base", *point.controls.METHODS):
                        controls.append(dict(compare(metric_row(lookup[(cid, control, scale)], native),
                            metric_row(lookup[(cid, arm, scale)], native)), output=output))
                boundary.append(dict(compare(metric_row(lookup[(cid, "baseline", scale)], native),
                    metric_row(lookup[(cid, "baseline_boundary", scale)], native)), output=output))
    clear, neighbor = challenge_diagnostics(data["rows"], data["parent_rows"])
    errors = sum(bool(r["scoring_error"] or r["native_scoring_error"]
        or any(p["scoring_error"] for p in r["piece_coverage"] + r["native_piece_coverage"]))
        for r in data["rows"] + data["parent_rows"])
    gates = dict(execution_complete=not errors, relative_parent_protection=safety_pass(relative),
        same_batch_strong_controls=safety_pass(controls), clear_control_validity=all(r["passed"] for r in clear),
        absolute_neighbor_gap_safety=all(r["passed"] for r in neighbor))
    summary = dict(parent_rows=24, strategy_rows=24, total_rows=48, scoring_errors=errors,
        failed_rows=data["counts"]["failed_rows"], failed_parent_rows=data["counts"]["failed_parent_rows"],
        worker_failures=data["counts"]["worker_failures"],
        scoring_counts=dict(counts), gates=gates, fixed_rgb_challenge_passed=all(gates.values()),
        relative_parent={o: comparison_counts([r for r in relative if r["output"] == o]) for o in ("common", "native")},
        same_batch_strong_controls={o: comparison_counts([r for r in controls if r["output"] == o]) for o in ("common", "native")},
        boundary_vs_baseline={o: comparison_counts([r for r in boundary if r["output"] == o]) for o in ("common", "native")},
        clear_control_failures=sum(not r["passed"] for r in clear),
        neighbor_safety_failures=sum(not r["passed"] for r in neighbor),
        empty_neighbor_outputs=sum(not r["nonempty"] for r in neighbor),
        empty_neighbor_output_is_successful_reconstruction=False,
        historical_scores_read=False, **FLAGS)
    write(RUN / "evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], parent_rows=data["parent_rows"], summary=summary,
        relative_parent_comparisons=relative, same_batch_comparisons=controls, boundary_comparisons=boundary,
        clear_control_diagnostics=clear, neighbor_safety_diagnostics=neighbor,
        physical_policy=PHYSICAL_POLICY, truth_hashes=truth_hashes, normal_sha256=manifest["normal_sha256"],
        plan_sha256=frozen["plan_sha256"], gt_read=True, elapsed_seconds=time.perf_counter()-started))
    print("SOURCE_AWARE_GAP_EVALUATED", summary, flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "worker", "evaluate"))
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(normal_guard)
    if args.stage == "worker":
        require(args.case is not None, "Worker case required")
        return worker(args.case)
    return globals()[args.stage]() or 0


if __name__ == "__main__":
    raise SystemExit(main())
