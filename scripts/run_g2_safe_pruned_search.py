"""Frozen all-pair search with necessary-condition pruning on saved G2 geometry."""

import argparse
import copy
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import run_g2_independent_objects as batch
from creator_eval import rgb_safe_pruned_chain_support as safe_pruned
from creator_eval import rgb_stroke_seeded_chain_support as seed_helpers

g2 = batch.g2
ROOT, read, write, digest, require = batch.ROOT, batch.read, batch.write, batch.digest, batch.require
RUN_ID = "g2-safe-pruned-search-dev-20261024-001"
SOURCE_ID = "g2-independent-objects-20261022-001"
TRACKS = ("cached_original", "safe_pruned_search")
EXECUTION_POLICY = dict(maximum_enumerated_pairs=1000000, maximum_full_match_pairs=500000)
FLAGS = dict(development_run=True, previously_seen_objects=True, blind_evaluation=False,
    independent_real_capture=False, g2_qualified=False, new_da3_calls=0, new_rgb_calibration_calls=0,
    original_native_refit_calls=0, annotation_revisions=0, physical_deepseek_calls=0)


def inventory():
    return [dict(item, track=track) for track in TRACKS for item in batch.inventory()]


def row_key(row):
    return (row["track"], *batch.row_key(row))


def validate_rows(rows, case_id=None, process_res=None):
    expected = {row_key(r) for r in inventory() if case_id is None or
                (r["case_id"] == case_id and r["process_res"] == process_res and r["track"] == "safe_pruned_search")}
    require(len(rows) == len(expected) and {row_key(r) for r in rows} == expected,
            "Complete unique safe_pruned/cached inventory required, including every failure")


def validate_protocol(protocol):
    expected = dict(schema_version=1, run_id=RUN_ID, source_run_id=SOURCE_ID,
        scene_run_id="g2-independent-scenes-v1-20261022", cases=list(batch.CASES),
        resolutions=list(batch.RESOLUTIONS), arms=list(batch.ARMS), scales=list(batch.SCALES),
        expected_rows=96, expected_cached_rows=48, expected_fresh_rows=48, worker_timeout_seconds=900,
        planned_new_da3_calls=0, proposal_version=safe_pruned.VERSION,
        positive_chain_equivalence_when_complete=True, budget_and_audit_equivalence_claimed=False,
        physical_policy=g2.PHYSICAL_POLICY, chain_policy=safe_pruned.chain.DEFAULTS,
        execution_policy=EXECUTION_POLICY,
        context_builder="creator_eval.rgb_safe_pruned_chain_support:build_context")
    require(all(protocol.get(k) == v for k, v in expected.items()), "Frozen safe_pruned development protocol differs")
    require(protocol["cost_policy"] == dict(automatic_retry=False, new_annotations=0, new_rgb_calibrations=0,
        new_da3_calls=0, new_native_fits=0, planned_contexts=4, planned_boundary_refinements=4,
        planned_common_readouts=48), "Fixed zero-acquisition/no-retry cost policy required")


def freeze(run, protocol_path):
    require(not run.exists(), "Existing run is immutable")
    freeze_started = time.perf_counter()
    timings, checkpoint = {}, freeze_started

    def phase(name):
        nonlocal checkpoint
        now = time.perf_counter()
        timings[name] = now-checkpoint
        print("G2_SAFE_PRUNED_FREEZE_PHASE", name, f"seconds={timings[name]:.6f}",
              f"total_seconds={now-freeze_started:.6f}", flush=True)
        checkpoint = now

    print("G2_SAFE_PRUNED_FREEZE_START", run.name, flush=True)
    protocol = read(protocol_path)
    validate_protocol(protocol)
    require(run.name == RUN_ID, "Fixed new development run identity required")
    phase("protocol_validation")
    source = g2.upstream.run_path(SOURCE_ID)
    print("G2_SAFE_PRUNED_FREEZE_BEGIN", "source_direct_frozen_verification", flush=True)
    old_plan, old_protocol, old_frozen = batch.frozen_plan(source)
    phase("source_direct_frozen_verification")
    data, manifest = read(source / "normal.json"), read(source / "manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and digest(source / "normal.json") == manifest["normal_sha256"]
        and data["plan_sha256"] == manifest["plan_sha256"] == old_frozen["plan_sha256"],
        "Complete unchanged source normal inventory required")
    batch.validate_rows(data["rows"])
    cached = [dict(copy.deepcopy(r), track="cached_original", cached_readout=True,
                   cached_source_run_id=SOURCE_ID) for r in data["rows"]]
    phase("cached_inventory_validation")
    paths = {protocol_path.resolve()} | {source / n for n in
        ("plan.json", "normal.json", "manifest.json", "frozen-protocol.json", "frozen-manifest.json")}
    bindings = []
    for cid in batch.CASES:
        for res in batch.RESOLUTIONS:
            print("G2_SAFE_PRUNED_FREEZE_BEGIN", "snapshot_binding", cid, res, flush=True)
            folder = source / f"{cid}-{res}"
            raw, rods, report = [read(folder / n) for n in ("rgb.json", "rods.json", "depth/report.json")]
            capture_path = source / f"{cid}-{res}-capture.json"
            capture = read(capture_path)
            base_path = folder / "bundle/base"
            base = read(base_path / "manifest.json")
            prediction_sha = report["prediction_sha256"]
            require(capture == next(w for w in data["workers"] if (w["case_id"], w["process_res"]) == (cid, res))
                and report["source_binding"] == capture["source_binding"]
                and digest(folder / "rgb.json") == capture["source_binding"]["rgb_sha256"]
                and raw["input_case_sha256"] == capture["source_binding"]["input_case_sha256"]
                and raw["method_sha256"] == g2.point.canonical_hash(old_plan["method"])
                and report["process_res"] == res and rods["prediction_sha256"] == prediction_sha
                and rods["cameras_recomputed_from_prediction_export"] is True
                and base["metadata"]["source_prediction_sha256"] == prediction_sha
                and raw["gt_read_during_inference"] is False and rods["gt_read"] is False,
                "Cached RGB/exported cameras/base/model report binding differs")
            integration = None
            if (folder / "integration.json").is_file():
                integration = read(folder / "integration.json")
                require(integration["source_frame_sha256"] == g2.point.canonical_hash(raw["frames"])
                    and integration["camera_sha256"] == g2.point.canonical_hash(rods["cameras"])
                    and integration["prediction_sha256"] == prediction_sha, "Cached integration binding differs")
                require(digest(folder / "integration.json") == capture["integration_sha256"]
                    and digest(folder / "depth/report.json") == capture["model_report_sha256"],
                    "Original successful capture no longer binds its integration/model report")
            paths.add(capture_path)
            for name in ("rgb.json", "rods.json", "depth/report.json", "started.json", "inference-call.json",
                    "inference-return.json", "failure.json", "integration.json", "normal.json"):
                if (folder / name).is_file():
                    paths.add(folder / name)
            for name, array in base["arrays"].items():
                path = base_path / array["file"]
                require(path.parent == base_path and digest(path) == array["sha256"], "Base array bytes differ: " + name)
                paths.add(path)
            paths.add(base_path / "manifest.json")
            native = {r["method"]: r for r in rods["result"]["methods"]}
            patches = {}
            for arm in batch.ARMS[1:-1]:
                if arm.startswith("depth_"):
                    fit_path = folder / (arm + "-fit.json")
                    fit = read(fit_path)
                    require(fit["state"] == "complete" and fit["gt_read"] is False, "Saved native fit incomplete")
                    native[arm] = dict(segments=fit["segments"], state=fit["outcome"],
                                       rejection_reasons=[fit["reason"]] if fit["reason"] else [])
                    paths.add(fit_path)
                candidate_path = folder / f"bundle/{arm}-enabled.json"
                candidate = read(candidate_path)
                patch_path = folder / f"bundle/patch-{arm}"
                patch = read(patch_path / "manifest.json")
                require(candidate["references"] == dict(snapshot="base", patch=f"patch-{arm}")
                    and candidate["enabled"] is True and candidate["base_snapshot_id"] == base["content_id"]
                    and candidate["patch_id"] == patch["content_id"]
                    and patch["metadata"]["base_snapshot_id"] == base["content_id"]
                    and patch["metadata"]["method"]["id"] == arm,
                    "Original native candidate must match this exact snapshot")
                paths.update((candidate_path, patch_path / "manifest.json"))
                for name, array in patch["arrays"].items():
                    path = patch_path / array["file"]
                    require(path.parent == patch_path and digest(path) == array["sha256"], "Native array bytes differ: " + name)
                    paths.add(path)
                segments = np.load(patch_path / patch["arrays"]["segments"]["file"], allow_pickle=False)
                require(np.array_equal(segments, np.asarray(native[arm]["segments"]).reshape(-1, 2, 3)),
                        "Persisted native patch and original reconstruction result differ")
                patches[arm] = dict(candidate_path=g2.relative(candidate_path), native_segments=segments.tolist(),
                    source_state=native[arm]["state"], source_reasons=native[arm]["rejection_reasons"])
            extrinsics = np.asarray([c["world_to_camera_cv"] for c in rods["cameras"]])
            bindings.append(dict(case_id=cid, process_res=res, raw_path=g2.relative(folder / "rgb.json"),
                rods_path=g2.relative(folder / "rods.json"), base_path=g2.relative(base_path),
                base_snapshot_id=base["content_id"], prediction_sha256=prediction_sha, patches=patches,
                anchors=old_plan["anchors"][cid], camera_span_m=g2.point.camera_span(extrinsics),
                old_context_sha256=integration["context_sha256"] if integration else None))
            phase(f"snapshot_binding_{cid}_{res}")
    print("G2_SAFE_PRUNED_FREEZE_BEGIN", "source_inventory_and_hashes", flush=True)
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(safe_pruned.__file__).resolve(),
                                   Path(seed_helpers.__file__).resolve()}
    source_hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    phase("source_inventory_and_hashes")
    print("G2_SAFE_PRUNED_FREEZE_BEGIN", "direct_input_hashes", flush=True)
    direct_input_hashes = {g2.relative(p): digest(p) for p in sorted(paths)}
    phase("direct_input_hashes")
    plan = dict(run_id=run.name, created_at=g2.now(), protocol_sha256=digest(protocol_path), source_run_id=SOURCE_ID,
        source_normal_sha256=manifest["normal_sha256"], source_original_da3_calls=data["fresh_da3_calls"],
        source_original_elapsed_seconds=data["elapsed_seconds"], source_cost_owner=SOURCE_ID,
        scene_run_id=old_protocol["scene_run_id"], declared_truth_sha256=old_plan["declared_truth_sha256"],
        bindings=bindings, inventory=inventory(), physical_policy=g2.PHYSICAL_POLICY, method_policy=g2.method.POLICY,
        chain_policy=safe_pruned.chain.DEFAULTS, execution_policy=EXECUTION_POLICY,
        proposal_version=safe_pruned.VERSION, source_hashes=source_hashes,
        scoring_source_hashes={name: source_hashes[name] for name in g2.SCORING_SOURCES},
        direct_input_hashes=direct_input_hashes, freeze_stage_elapsed_seconds=dict(timings),
        expected_rows=96, planned_context_calls=4, planned_boundary_refinement_calls=4, planned_readout_calls=48,
        gt_read=False, **FLAGS)
    run.mkdir(parents=True, exist_ok=False)
    print("G2_SAFE_PRUNED_FREEZE_BEGIN", "write_protocol_and_source_snapshot", flush=True)
    shutil.copy2(protocol_path, run / "frozen-protocol.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    phase("write_protocol_and_source_snapshot")
    print("G2_SAFE_PRUNED_FREEZE_BEGIN", "write_inventory_and_plan", flush=True)
    write(run / "cached-normal.json", dict(rows=cached, gt_read=False))
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        protocol_sha256=plan["protocol_sha256"], cached_normal_sha256=digest(run / "cached-normal.json")))
    phase("write_inventory_and_plan")
    write(run / "freeze-timing.json", dict(stage_elapsed_seconds=timings,
        elapsed_seconds=time.perf_counter()-freeze_started, clock="time.perf_counter",
        original_source_verification_passes=1, recursive_ancestor_audit=False, gt_read=False))
    print("G2_SAFE_PRUNED_FROZEN", run.name, "cached48/new48/no_DA3", flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    protocol = read(run / "frozen-protocol.json")
    validate_protocol(protocol)
    require(plan["run_id"] == run.name and plan["gt_read"] is False and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-protocol.json") == frozen["protocol_sha256"] == plan["protocol_sha256"]
        and digest(run / "cached-normal.json") == frozen["cached_normal_sha256"]
        and plan["physical_policy"] == g2.PHYSICAL_POLICY and plan["method_policy"] == g2.method.POLICY
        and plan["chain_policy"] == safe_pruned.chain.DEFAULTS and plan["proposal_version"] == safe_pruned.VERSION
        and plan["execution_policy"] == EXECUTION_POLICY,
        "Frozen plan/protocol/cache/policy differs")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, protocol, frozen


def failed_rows(cid, res, reason):
    return [dict(r, track="safe_pruned_search", cached_readout=False) for r in batch.failed_rows(cid, res, reason)]


def compact(graph):
    result = g2.sprint.compact(graph)
    selected = graph.get("selected_candidate")
    readouts = graph.get("readouts", [])
    result["selected_readout"] = readouts[int(selected)] if isinstance(selected, (int, np.integer)) and 0 <= selected < len(readouts) else None
    return result


def worker(run, cid, res):
    started = time.perf_counter()
    plan, _, frozen = frozen_plan(run)
    require((run / "normal-started.json").exists(), "Worker requires frozen normal dispatch")
    binding = next(b for b in plan["bindings"] if (b["case_id"], b["process_res"]) == (cid, res))
    folder = run / f"{cid}-{res}"
    folder.mkdir(exist_ok=False)
    write(folder / "started.json", dict(pid=os.getpid(), plan_sha256=frozen["plan_sha256"], source_binding=binding))
    stages, stage, rows = {}, "load_cached_geometry", []
    try:
        before = time.perf_counter()
        raw, rods = read(ROOT / binding["raw_path"]), read(ROOT / binding["rods_path"])
        base = g2.point.compose(ROOT / binding["base_path"])
        require(base["base_snapshot_id"] == binding["base_snapshot_id"], "Base content identity differs")
        native = {"base": np.empty((0, 2, 3))}
        states = {"base": "base"}
        for arm, patch in binding["patches"].items():
            candidate = g2.point.open_candidate_view(ROOT / patch["candidate_path"])
            g2.point.validate_candidate(base, candidate, np.asarray(patch["native_segments"]).reshape(-1, 2, 3), enabled=True)
            native[arm], states[arm] = candidate["segments"], patch["source_state"]
        stages[stage] = time.perf_counter()-before
        stage, before = "safe_pruned_context", time.perf_counter()
        write(folder / "load-timing.json", dict(stage_elapsed_seconds=stages))
        write(folder / "context-call.json", dict(pid=os.getpid(), count=1))
        context = safe_pruned.build_context(raw["frames"], rods["cameras"], binding["anchors"],
                                            policy=plan["chain_policy"], execution_policy=plan["execution_policy"])
        write(folder / "context.json", dict(sha256=context["sha256"], association=context["association"], gt_read=False))
        stages[stage] = time.perf_counter()-before
        write(folder / "context-timing.json", dict(elapsed_seconds=stages[stage]))
        stage, before = "boundary_refinement", time.perf_counter()
        boundary_error = None
        write(folder / "boundary-call.json", dict(pid=os.getpid(), count=1))
        try:
            refinement = g2.method.refine_boundary(native["baseline"], context)
            native["baseline_boundary"], states["baseline_boundary"] = refinement["segments"], refinement["state"]
            write(folder / "refinement.json", dict(refinement=refinement, policy=g2.method.POLICY,
                context_sha256=context["sha256"], original_native_segments=native["baseline"], gt_read=False))
        except Exception as exc:
            boundary_error = repr(exc)
            write(folder / "boundary-failure.json", dict(reason=boundary_error, gt_read=False))
        stages[stage] = time.perf_counter()-before
        write(folder / "boundary-timing.json", dict(elapsed_seconds=stages[stage]))
        stage, before = "reader_initialization", time.perf_counter()
        adapter = g2.BracketedOccupancyReadout(base["points"], context)
        stages[stage] = time.perf_counter()-before
        write(folder / "reader-initialization-timing.json", dict(elapsed_seconds=stages[stage]))
        stage, before = "common_readouts", time.perf_counter()
        for arm in batch.ARMS:
            for fraction in batch.SCALES:
                item = dict(case_id=cid, process_res=res, variant=arm, fraction=fraction)
                if arm == "baseline_boundary" and boundary_error is not None:
                    rows.append(next(r for r in failed_rows(cid, res, boundary_error) if batch.row_key(r) == batch.row_key(item)))
                    continue
                call_started, error = time.perf_counter(), None
                write(folder / f"readout-{arm}-{fraction}-call.json", dict(pid=os.getpid(), count=1))
                try:
                    graph = compact(adapter(native[arm], dict(voxel_size=binding["camera_span_m"]*fraction, origin=[0., 0., 0.])))
                except Exception as exc:
                    error = repr(exc)
                    graph = dict(state="error", reason=error, segments=[])
                rows.append(dict(item, track="safe_pruned_search", kind="object", cached_readout=False, graph=graph,
                    native_segments=native[arm], native_state="not_applicable" if arm == "base" else "complete",
                    native_source_state=states[arm], context_sha256=context["sha256"],
                    base_snapshot_id=base["base_snapshot_id"], reader_elapsed_seconds=time.perf_counter()-call_started, error=error))
                write(folder / f"row-{arm}-{fraction}.json", rows[-1])
        stages[stage] = time.perf_counter()-before
        validate_rows(rows, cid, res)
        write(folder / "normal.json", dict(case_id=cid, process_res=res, rows=rows, pid=os.getpid(),
            plan_sha256=frozen["plan_sha256"], source_binding=binding, stage_elapsed_seconds=stages,
            elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS))
    except Exception as exc:
        write(folder / "failure.json", dict(stage=stage, reason=repr(exc), stage_elapsed_seconds=stages,
            elapsed_seconds=time.perf_counter()-started, pid=os.getpid(), gt_read=False))
        raise


def normal(run):
    plan, protocol, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), plan_sha256=frozen["plan_sha256"]))
    started, rows, workers = time.perf_counter(), read(run / "cached-normal.json")["rows"], []
    for binding in plan["bindings"]:
        cid, res = binding["case_id"], binding["process_res"]
        label, folder = f"{cid}-{res}", run / f"{cid}-{res}"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--run-id", run.name,
                   "--case", cid, "--process-res", str(res)]
        try:
            require(not any(w["termination"] is not None and not w["termination"]["tree_termination_confirmed"] for w in workers),
                    "Previous worker-tree termination unconfirmed")
            with (run / (label+".stdout.log")).open("xb") as stdout, (run / (label+".stderr.log")).open("xb") as stderr:
                dispatch = g2.dispatch_worker(command, stdout, stderr, protocol["worker_timeout_seconds"])
        except (OSError, ValueError) as exc:
            dispatch = dict(pid=None, exit_code=None, timed_out=False, termination=None, elapsed_seconds=0., dispatch_error=repr(exc))
        capture = dict(case_id=cid, process_res=res, source_binding=binding, command=command, **dispatch)
        capture["launcher_pid"] = capture.pop("pid")
        try:
            require(capture["exit_code"] == 0 and not capture["timed_out"], "Worker exit or timeout: " + repr(dispatch))
            data, receipt = read(folder / "normal.json"), read(folder / "started.json")
            require(data["pid"] == receipt["pid"] and type(data["pid"]) is int and data["pid"] > 0
                and data["source_binding"] == receipt["source_binding"] == binding
                and data["plan_sha256"] == receipt["plan_sha256"] == frozen["plan_sha256"] and data["gt_read"] is False,
                "Actual worker PID, source or plan receipt differs")
            validate_rows(data["rows"], cid, res)
            rows.extend(data["rows"])
            capture.update(worker_pid=data["pid"], normal_sha256=digest(folder / "normal.json"), stage_elapsed_seconds=data["stage_elapsed_seconds"])
        except Exception as exc:
            capture["failure"] = dict(reason=repr(exc), source_failure=read(folder / "failure.json") if (folder / "failure.json").exists() else None)
            rows.extend(failed_rows(cid, res, capture["failure"]))
        capture.update(context_calls=int((folder / "context-call.json").exists()),
            boundary_refinement_calls=int((folder / "boundary-call.json").exists()),
            readout_calls=len(list(folder.glob("readout-*-call.json"))))
        write(run / (label+"-capture.json"), capture)
        workers.append(capture)
        print("G2_SAFE_PRUNED_JOB", label, "exit", capture["exit_code"], flush=True)
    validate_rows(rows)
    frozen_plan(run)
    data = dict(run_id=run.name, rows=rows, workers=workers, cached_rows=48, fresh_rows=48,
        context_calls=sum(w["context_calls"] for w in workers), boundary_refinement_calls=sum(w["boundary_refinement_calls"] for w in workers),
        readout_calls=sum(w["readout_calls"] for w in workers), failed_jobs=sum("failure" in w for w in workers),
        source_original_da3_calls=plan["source_original_da3_calls"], source_cost_owner=SOURCE_ID,
        physical_policy=g2.PHYSICAL_POLICY, plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"],
        elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("G2_SAFE_PRUNED_NORMAL_COMPLETE", len(rows), "no_DA3", flush=True)
    if data["failed_jobs"]:
        raise SystemExit(1)


def evaluate(run):
    require(not (run / "evaluation.json").exists(), "Existing evaluation is immutable")
    plan, _, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and digest(run / "normal.json") == manifest["normal_sha256"]
        and data["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"], "Complete unchanged normal inventory must precede GT")
    validate_rows(data["rows"])
    g2.upstream.verify_hashes(plan["scoring_source_hashes"])
    from run_g1_object_stroke_chain_readout import score_geometry

    started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt" / plan["scene_run_id"] / "manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "Original predeclared truth identity differs")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    require(set(truths) == set(batch.CASES), "Both complete original truths required")
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        if row["native_state"] == "not_applicable":
            row["native_physical"], row["native_scoring_error"] = None, None
        else:
            row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    summary = {track: dict(rows=48, complete_rows=sum(r["graph"]["state"] == "complete" for r in data["rows"] if r["track"] == track),
        failed_rows=sum(r["graph"]["state"] != "complete" for r in data["rows"] if r["track"] == track),
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"] if r["track"] == track)) for track in TRACKS}
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], summary=summary, evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_SAFE_PRUNED_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "worker", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_safe_pruned_search_dev_v1.json")
    parser.add_argument("--case", choices=batch.CASES)
    parser.add_argument("--process-res", type=int, choices=batch.RESOLUTIONS)
    args = parser.parse_args()
    if ((args.stage == "worker" and (args.case is None or args.process_res is None))
            or (args.stage != "worker" and (args.case is not None or args.process_res is not None))):
        parser.error("worker requires both --case and --process-res; other stages accept neither")
    run = g2.upstream.run_path(args.run_id)
    if args.stage != "evaluate":
        sys.addaudithook(batch.normal_guard(read(g2.upstream.run_path(SOURCE_ID) / "frozen-protocol.json")))
    if args.stage == "freeze":
        freeze(run, args.protocol)
    elif args.stage == "normal":
        normal(run)
    elif args.stage == "worker":
        worker(run, args.case, args.process_res)
    else:
        evaluate(run)


if __name__ == "__main__":
    main()
