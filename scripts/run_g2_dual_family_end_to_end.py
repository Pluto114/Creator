"""Five fresh RGB/DA3 workers and 60 dual-family outputs; score only afterward."""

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

import g2_dual_family_pipeline as pipeline
import g2_dual_family_plan as inputs
import numpy as np
import smoke_da3
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from run_g1_object_stroke_chain_readout import score_geometry
from thin_pack_oracle_worker import observe_oracle_inference

ROOT, point, rgb = pipeline.ROOT, pipeline.point, pipeline.rgb
read, write, digest = rgb.read, rgb.write, rgb.digest
ARMS, SCALES = pipeline.ARMS, pipeline.SCALES
CASES = ("r01", "r02", "r03", "chair01", "aframe01")
RUN_ID = "g2-dual-family-end-to-end-dev-20261106-001"
CONFIG = ROOT / "configs/g2_dual_family_end_to_end_v1.json"
RUN = ROOT / ".runtime/experiments" / RUN_ID
FLAGS = dict(development_run=True, blind_evaluation=False, independent_confirmation=False,
    fresh_repeats=1, repeatability_verified=False, stable_promotion_blocked=True,
    inference_cache_used=False, profiler_enabled=False)


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def normal_guard(event, arguments):
    rgb.block_truth(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        if Path(os.fsdecode(arguments[0])).name == "evaluation.json":
            raise PermissionError("Normal cannot read evaluation artifacts")


def key(row):
    return tuple(row[k] for k in ("case_id", "variant", "fraction"))


def inventory(rows, cases=CASES):
    expected = {(cid, arm, scale) for cid in cases for arm in ARMS for scale in SCALES}
    require(len(rows) == len(expected) and {key(r) for r in rows} == expected,
        "Complete unique case/arm/scale inventory required")


def source_paths():
    result = {Path(__file__).resolve(), ROOT / "tests/test_g2_dual_family_pipeline.py"}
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


def freeze():
    started = time.perf_counter()
    require(not RUN.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["case_ids"] == list(CASES)
        and config["arms"] == list(ARMS) and config["scales"] == list(SCALES)
        and config["process_res"] == 504 and config["pipeline_version"] == pipeline.VERSION,
        "Fixed full-pipeline protocol differs")
    plan = inputs.prepare_inputs()
    require(tuple(c["case_id"] for c in plan["cases"]) == CASES and plan["process_res"] == 504,
        "All five fresh source cases required")
    sources = source_paths()
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)}
    historical = ROOT / ".runtime/experiments" / config["historical_reference_run"]
    manifest = read(historical / "manifest.json")
    require(manifest["state"] == "normal_complete" and manifest["expected_rows"] == 60
        and manifest["normal_sha256"] == config["historical_reference_normal_sha256"],
        "Declared complete historical reference differs")
    metric_source = "experiments/src/creator_eval/fixture_physical_metrics.py"
    require(manifest["direct_hashes"][metric_source] == digest(ROOT / metric_source),
        "Historical metric implementation differs")
    RUN.mkdir(parents=True)
    shutil.copy2(CONFIG, RUN / "frozen-config.json")
    for source in sources:
        target = RUN / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    plan.update(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=hashes,
        physical_policy=PHYSICAL_POLICY, historical_manifest_sha256=digest(historical / "manifest.json"),
        created_at=now(), gt_read=False, **FLAGS)
    write(RUN / "plan.json", plan)
    write(RUN / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(RUN / "plan.json"),
        elapsed_seconds=time.perf_counter()-started, historical_scores_read=False, gt_read=False))
    print("DUAL_E2E_FROZEN", len(plan["cases"]), "cases", 60, "rows", flush=True)


def frozen_plan():
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    require(frozen["state"] == "frozen" and plan["run_id"] == RUN_ID
        and digest(RUN / "plan.json") == frozen["plan_sha256"]
        and digest(RUN / "frozen-config.json") == plan["config_sha256"]
        and plan["physical_policy"] == PHYSICAL_POLICY, "Frozen full pipeline changed")
    verify(plan["source_hashes"])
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
        stage = "fresh_rgb_calibration"
        counts["fresh_rgb_calls"] += 1
        source = pipeline.fresh_rgb(case, plan["cad"], plan["method"])
        write(folder / "rgb.json", source)
        require(source["state"] == "complete", "Fresh RGB stage failed")
        counts["fresh_rgb_completed"] += 1
        print("DUAL_E2E_FRESH_RGB", case_id, source["elapsed_seconds"], flush=True)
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
        print("DUAL_E2E_FRESH_DA3", case_id, report["inference_seconds"], flush=True)
        stage = "dual_family_saved_patches_and_common"
        rows = pipeline.integrate(folder, case, source, plan, report)
        inventory(rows, (case_id,))
        integration = read(folder / "integration.json")
        counts.update(integration["counts"])
        failed = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows)
        write(folder / "normal.json", dict(rows=rows, case_id=case_id, pid=os.getpid(), counts=dict(counts),
            integration_sha256=digest(folder / "integration.json"), plan_sha256=frozen["plan_sha256"],
            gt_read=False, elapsed_seconds=time.perf_counter()-started, **FLAGS))
        print("DUAL_E2E_WORKER_COMPLETE", case_id, "rows", len(rows), "errors", failed, flush=True)
        return int(bool(failed))
    except Exception as exc:
        write(folder / "failure.json", dict(stage=stage, reason=repr(exc), elapsed_seconds=time.perf_counter()-started,
            pid=os.getpid(), case_id=case_id, counts=dict(counts), gt_read=False))
        raise


def normal():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    require(not (RUN / "normal-started.json").exists(), "No automatic retries or resume")
    write(RUN / "normal-started.json", dict(pid=os.getpid(), started_at=now(), gt_read=False))
    rows, workers, counts = [], [], Counter()
    for case in plan["cases"]:
        cid, before = case["case_id"], time.perf_counter()
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--case", cid]
        print("DUAL_E2E_WORKER_START", cid, flush=True)
        with (RUN / (cid + ".stdout.log")).open("xb") as stdout, (RUN / (cid + ".stderr.log")).open("xb") as stderr:
            process = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr)
        folder = RUN / "cases" / cid
        capture = dict(case_id=cid, command=command, exit_code=process.returncode,
            elapsed_seconds=time.perf_counter()-before, stdout=cid+".stdout.log", stderr=cid+".stderr.log")
        try:
            data = read(folder / "normal.json")
            inventory(data["rows"], (cid,))
            require(data["plan_sha256"] == frozen["plan_sha256"] and data["gt_read"] is False,
                "Worker result detached from frozen plan")
            require(digest(folder / "integration.json") == data["integration_sha256"], "Worker integration changed")
            rows.extend(data["rows"])
            counts.update(data["counts"])
            capture.update(normal_sha256=digest(folder / "normal.json"), counts=data["counts"], pid=data["pid"])
        except Exception as exc:
            failure = read(folder / "failure.json") if (folder / "failure.json").exists() else dict(reason=repr(exc), counts={})
            capture["failure"] = failure
            counts.update(failure.get("counts", {}))
            rows.extend(dict(case_id=cid, kind=case["kind"], cohort=case["kind"], process_res=plan["process_res"],
                variant=arm, fraction=scale, graph=dict(state="error", reason=failure, segments=[]),
                error=failure, native_state="error", native_segments=[], native_source_state="worker_failed")
                for arm in ARMS for scale in SCALES)
        workers.append(capture)
        write(RUN / (cid + "-capture.json"), capture)
        print("DUAL_E2E_WORKER_COLLECTED", cid, process.returncode, "rows", len(rows), flush=True)
    inventory(rows)
    counts["failed_rows"] = sum(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows)
    counts["worker_failures"] = sum(w["exit_code"] != 0 or "failure" in w for w in workers)
    write(RUN / "normal.json", dict(run_id=RUN_ID, rows=rows, workers=workers, counts=dict(counts),
        gt_read=False, plan_sha256=frozen["plan_sha256"], elapsed_seconds=time.perf_counter()-started, **FLAGS))
    write(RUN / "manifest.json", dict(state="normal_complete", normal_sha256=digest(RUN / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=60, all_workers_complete=counts["worker_failures"] == 0,
        gt_read=False))
    write(RUN / "normal-timing.json", dict(elapsed_seconds=time.perf_counter()-started))
    print("DUAL_E2E_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"] or counts["worker_failures"]))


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


def evaluate():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    data, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    require(not (RUN / "evaluation-started.json").exists(), "No evaluation retries")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(RUN / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Complete bound normal required before GT")
    inventory(data["rows"])
    write(RUN / "evaluation-started.json", dict(started_at=now(), normal_sha256=manifest["normal_sha256"]))
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = declaration["sha256"]
        truths.update({c["case_id"]: c["declared"] for c in read(path)["cases"]})
    require(set(truths) == set(CASES), "Both complete source truths required")
    score_cache, counts = {}, Counter()
    for row in data["rows"]:
        target = truths[row["case_id"]]["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [truths[row["case_id"]]["gap_segment"]] if "gap_segment" in truths[row["case_id"]] else []
        for native in (False, True):
            prefix = "native_" if native else ""
            state, segments = (row["native_state"], row["native_segments"]) if native else (row["graph"]["state"], row["graph"]["segments"])
            identity = rgb.canonical_hash(dict(case_id=row["case_id"], state=state, segments=segments, policy=PHYSICAL_POLICY))
            if identity not in score_cache:
                counts["fresh_scoring_calls"] += 1
                score_cache[identity] = score_geometry(state, segments, truth, gaps)
            else:
                counts["same_evaluation_geometry_reuses"] += 1
            physical, error = copy.deepcopy(score_cache[identity])
            row[prefix+"physical"], row[prefix+"scoring_error"] = physical, error
            row[prefix+"false_predicted_length_m"] = false_length(state, physical)
    lookup = {key(r): r for r in data["rows"]}
    controls, boundary, base_gains = [], [], []
    for cid in CASES:
        for scale in SCALES:
            for arm in ("baseline", "cylinder_support", "baseline_boundary"):
                current = lookup[(cid, arm, scale)]
                for control in ("base", *point.controls.METHODS):
                    controls.append(compare(lookup[(cid, control, scale)], current))
                if arm != "cylinder_support":
                    base_gains.append(compare(lookup[(cid, "base", scale)], current))
            boundary.append(compare(lookup[(cid, "baseline", scale)], lookup[(cid, "baseline_boundary", scale)]))
    config = plan["config"]
    historical_path = ROOT / ".runtime/experiments" / config["historical_reference_run"]
    require(digest(historical_path / "evaluation.json") == config["historical_reference_evaluation_sha256"], "Historical scores changed")
    historical = read(historical_path / "evaluation.json")
    historical_normal = read(historical_path / "normal.json")
    require(digest(historical_path / "normal.json") == historical["normal_sha256"]
        == config["historical_reference_normal_sha256"], "Historical score/normal binding differs")
    inventory(historical["rows"])
    old_normal = {key(r): r for r in historical_normal["rows"]}
    old_comparisons = []
    for old in historical["rows"]:
        require(rgb.canonical_hash(old["graph"]) == rgb.canonical_hash(old_normal[key(old)]["graph"])
            and old["native_segments"] == old_normal[key(old)]["native_segments"], "Historical score geometry detached")
        old_comparisons.append(compare(old, lookup[key(old)]))
    protected = [r for r in controls if r["control_clean"]]
    protection = comparison_counts(protected)
    all_control_counts = comparison_counts(controls)
    failures = data["counts"]["failed_rows"] + data["counts"]["worker_failures"]
    errors = sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"])
    passed = not failures and not errors and not protection["clean_recovery_loss"] and not any(
        all_control_counts[k] for k in ("false_length_increase", "guarded_gap_increase")) and any(r["recovery_gain"] for r in base_gains)
    summary = dict(rows=60, original_configurations=50, additional_boundary_rows=10,
        failed_rows=data["counts"]["failed_rows"], worker_failures=data["counts"]["worker_failures"], scoring_errors=errors,
        scoring_counts=dict(counts), same_batch_clean_control_protection=protection,
        same_batch_all_control_diagnostics=all_control_counts,
        development_gate=dict(clean_control_recovery_loss=protection["clean_recovery_loss"],
            all_control_false_length_increase=all_control_counts["false_length_increase"],
            all_control_guarded_gap_increase=all_control_counts["guarded_gap_increase"]),
        baseline_or_boundary_vs_base=comparison_counts(base_gains),
        boundary_vs_baseline=comparison_counts(boundary), historical_research_reference=comparison_counts(old_comparisons),
        development_gate_passed=bool(passed), historical_comparison_is_identical_input_regression=False, **FLAGS)
    write(RUN / "evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], summary=summary,
        same_batch_comparisons=controls, boundary_comparisons=boundary, historical_comparisons=old_comparisons,
        physical_policy=PHYSICAL_POLICY, truth_hashes=truth_hashes, normal_sha256=manifest["normal_sha256"],
        plan_sha256=frozen["plan_sha256"], historical_evaluation_sha256=config["historical_reference_evaluation_sha256"],
        gt_read=True, elapsed_seconds=time.perf_counter()-started))
    print("DUAL_E2E_EVALUATED", summary, flush=True)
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
