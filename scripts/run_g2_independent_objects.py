"""Fixed cross-object synthetic G2 test; four serial DA3 jobs and separate scoring."""

import argparse
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_resolution_batch as g2

ROOT = g2.ROOT
read, write, digest = g2.read, g2.write, g2.digest
CASES = ("basket01", "truss01")
RESOLUTIONS = (504, 756)
ARMS, SCALES = g2.ARMS, g2.SCALES
VIEW_IDS = tuple(f"view_{i:02d}" for i in range(5))
ANNOTATION_VIEWS = ("view_00", "view_03")
RUNNER_VERSION = "g2-independent-objects-1"
FLAGS = dict(controlled_synthetic_test=True, independent_object_test=True,
    independent_real_capture=False, blind_evaluation=False, g2_qualified=False,
    scope="Fixed cross-object test under the same renderer, marked local-member task and metric fixture")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    return [dict(case_id=cid, process_res=res, variant=arm, fraction=scale)
            for cid in CASES for res in RESOLUTIONS for arm in ARMS for scale in SCALES]


def row_key(row):
    return tuple(row[k] for k in ("case_id", "process_res", "variant", "fraction"))


def validate_rows(rows, case_id=None, process_res=None):
    expected = {row_key(r) for r in inventory()
        if (case_id is None or r["case_id"] == case_id) and (process_res is None or r["process_res"] == process_res)}
    keys = [row_key(r) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected,
            "Complete unique new-object inventory required, including explicit failures")


def validate_protocol(protocol):
    expected = dict(schema_version=1, cases=list(CASES), resolutions=list(RESOLUTIONS), arms=list(ARMS),
        scales=list(SCALES), expected_rows=48, planned_new_da3_calls=4, model="large",
        model_revision="0e109ae307c5982f319a67cf6f9f99ccdc0ec97c",
        upstream_commit="3d835ec1a5802d64a8b8b15f817a1ab54809bfe4", worker_timeout_seconds=900,
        gpu_concurrency=1, seed=0, use_ray_pose=False, align_to_input_ext_scale=True,
        ref_view_strategy="saddle_balanced", process_res_method="upper_bound_resize", infer_gs=False,
        annotation_view_ids=list(ANNOTATION_VIEWS), annotation_points_per_view=3, physical_policy=g2.PHYSICAL_POLICY)
    require(all(protocol.get(k) == value for k, value in expected.items()), "Fixed independent-object protocol differs")
    require(protocol["cost_policy"]["automatic_retry"] is False
            and protocol["cost_policy"]["fallback_resolution"] is None, "Retries or resolution fallback are forbidden")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,100}", protocol["scene_run_id"]) is not None,
            "Safe input scene identity required")
    require(protocol["input_manifest"] == f"data/inputs/{protocol['scene_run_id']}/manifest.json",
            "Input manifest must belong to the declared new scene")


def validate_manifest(manifest, protocol):
    scene_id = protocol["scene_run_id"]
    require(set(manifest) == g2.upstream.rgb.ROOT_FIELDS and manifest["run_id"] == scene_id,
            "Anonymous root allowlist or new scene identity differs")
    require([c.get("case_id") for c in manifest["cases"]] == list(CASES), "Both ordered new objects required")
    require(set(manifest["declared_cad"]) == {"path", "sha256"}
            and manifest["declared_cad"]["path"] == f"data/inputs/{scene_id}/declared_cad.json",
            "Only this input bundle's supplied metric fixture CAD is allowed")
    for case in manifest["cases"]:
        require(set(case) == {"case_id", "frames"} and [f.get("view_id") for f in case["frames"]] == list(VIEW_IDS),
                "Anonymous cases require exactly five ordered RGB frames")
        for frame in case["frames"]:
            require(set(frame) == g2.upstream.rgb.FRAME_FIELDS
                    and frame["rgb"] == f"data/inputs/{scene_id}/{case['case_id']}/{frame['view_id']}.png"
                    and frame["size_wh"] == [640, 480]
                    and frame["guide_xyxy"] == [[319.5, 20], [319.5, 459]]
                    and frame["guide_source"] == "fixed_screen_coordinates_independent_of_target_geometry"
                    and isinstance(frame["rgb_sha256"], str)
                    and re.fullmatch(r"[0-9a-f]{64}", frame["rgb_sha256"]) is not None,
                    "RGB frame allowlist, fixed guide, dimensions, content hash or local path differs")
    return manifest


def validate_anchors(anchor_manifest, manifest):
    require([c.get("case_id") for c in anchor_manifest["cases"]] == list(CASES), "Both new annotation cases required")
    inputs = {c["case_id"]: {f["view_id"]: f for f in c["frames"]} for c in manifest["cases"]}
    result = {}
    for case in anchor_manifest["cases"]:
        cid, anchors = case["case_id"], case["anchors"]
        state = case.get("annotation_state", "complete")
        if state == "failed":
            failure = case.get("failure", {})
            require(anchors == [] and set(failure) == {"stage", "reason", "view_id"}
                    and failure["stage"] == "rgb_annotation" and failure["reason"] == "preselected_view_unidentifiable"
                    and failure["view_id"] in ANNOTATION_VIEWS, "Only explicit preselected-view annotation failure is admissible")
            result[cid] = []
            continue
        require(state == "complete" and len(anchors) == 6
                and Counter(a.get("view_id") for a in anchors) == Counter({v: 3 for v in ANNOTATION_VIEWS}),
                "Exactly three frozen marks in each of view_00 and view_03 are required")
        for anchor in anchors:
            require(set(anchor) == {"view_id", "xy", "uncertainty_xy_px", "rgb_sha256"}, "Anchor point allowlist differs")
            frame = inputs[cid][anchor["view_id"]]
            xy, uncertainty = np.asarray(anchor["xy"], float), np.asarray(anchor["uncertainty_xy_px"], float)
            require(xy.shape == uncertainty.shape == (2,) and np.isfinite(xy).all() and np.isfinite(uncertainty).all()
                    and np.all(xy >= 0) and np.all(xy < frame["size_wh"]) and np.all(uncertainty >= 0)
                    and anchor["rgb_sha256"] == frame["rgb_sha256"], "Anchor bounds, uncertainty or RGB identity differs")
        require(all(len({float(a["xy"][1]) for a in anchors if a["view_id"] == view}) == 3 for view in ANNOTATION_VIEWS),
                "Each preselected view requires three distinct interior sample rows")
        result[cid] = anchors
    return result


def normal_guard(protocol):
    scene_folder = (ROOT / ".runtime/experiments" / protocol["scene_run_id"]).resolve()
    prepared_path = scene_folder / "prepared.json"

    def block(event, arguments):
        g2.upstream.rgb.block_truth(event, arguments)
        if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(arguments[0])).resolve()
            if (path.name == "g2_independent_objects_generation_v1.json"
                    or (path.is_relative_to(scene_folder) and path != prepared_path)):
                raise PermissionError("Normal new-object processing cannot read generation configuration or scene-run artifacts")
    return block


def freeze(run, protocol_path):
    require(not run.exists(), "Use a new run ID; existing attempts are immutable")
    protocol = read(protocol_path)
    validate_protocol(protocol)
    require(protocol["run_id"] == run.name, "Run identity differs from the fixed protocol")
    manifest_path, anchor_path = ROOT / protocol["input_manifest"], ROOT / protocol["anchors_manifest"]
    manifest = validate_manifest(read(manifest_path), protocol)
    marks = read(anchor_path)
    anchors = validate_anchors(marks, manifest)
    require(marks["source_manifest"] == dict(path=protocol["input_manifest"], sha256=digest(manifest_path)),
            "RGB-only annotation manifest must bind this exact anonymous input manifest")
    audit_path = ROOT / marks["annotation_audit_path"]
    require(audit_path.resolve() == anchor_path.resolve().parent / "annotation-audit.json",
            "Annotation timing must use this input bundle's audit record")
    annotation_audit = read(audit_path)
    require(annotation_audit["marker_manifest"] == dict(path=protocol["anchors_manifest"], sha256=digest(anchor_path))
            and annotation_audit["elapsed_seconds"] >= 0
            and annotation_audit["model_inference_calls"] == 0,
            "Annotation audit must bind the frozen marks and measured annotation time")
    cad_path = ROOT / manifest["declared_cad"]["path"]
    require(digest(cad_path) == manifest["declared_cad"]["sha256"], "Supplied CAD hash differs")
    cad = read(cad_path)
    g2.upstream.rgb.validate_cad(cad)
    prepared_path = ROOT / ".runtime/experiments" / protocol["scene_run_id"] / "prepared.json"
    prepared = read(prepared_path)
    require(set(prepared) == {"run_id", "source_sha256", "config_sha256", "protocol_sha256", "input_sha256",
            "truth_sha256", "truth_artifacts_sha256", "declared_cad_sha256", "generation_freeze_sha256",
            "generation_checks_sha256", "frame_count", "independent_ray_samples", "surface_id_mismatches",
            "acquisition_kind", "independent_capture", "full_raster_gt_arrays", "render_commands",
            "blender_version", "opencv_version", "numpy_version", "elapsed_seconds"}
            and prepared["run_id"] == protocol["scene_run_id"] and prepared["input_sha256"] == digest(manifest_path)
            and prepared["declared_cad_sha256"] == digest(cad_path) and prepared["frame_count"] == 10
            and isinstance(prepared["truth_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", prepared["truth_sha256"]),
            "Scene metadata receipt or frozen anonymous-input/truth identities differ")
    method_path = ROOT / protocol["method_source"]
    method = read(method_path)["method"]
    g2.upstream.rgb.narrow_method_policy(method)
    lock_path = ROOT / "configs/models.lock.json"
    lock = read(lock_path)
    locked_model = next(m for m in lock["models"] if m["name"] == protocol["model"])
    require(locked_model["revision"] == protocol["model_revision"] and lock["upstream_commit"] == protocol["upstream_commit"],
            "Model lock and fixed inference source differ")
    paths = {protocol_path.resolve(), manifest_path, anchor_path, audit_path, prepared_path, cad_path, method_path, lock_path,
             ROOT / "backends/da3/uv.lock", ROOT / "backends/da3/pyproject.toml"}
    for case in manifest["cases"]:
        for frame in case["frames"]:
            path = ROOT / frame["rgb"]
            require(path.resolve().is_relative_to((ROOT / "data/inputs").resolve())
                    and digest(path) == frame["rgb_sha256"], "RGB path or byte identity differs")
            paths.add(path)
    sources = g2.source_paths() | {Path(__file__).resolve()}
    source_hashes = {g2.relative(path): digest(path) for path in sorted(sources)}
    jobs = [dict(case_id=cid, process_res=res, source_folder=g2.relative(run / "rgb" / cid),
                 input_case_sha256=g2.point.canonical_hash(next(c for c in manifest["cases"] if c["case_id"] == cid)))
            for cid in CASES for res in RESOLUTIONS]
    plan = dict(run_id=run.name, runner_version=RUNNER_VERSION, created_at=g2.now(),
        protocol_sha256=digest(protocol_path), cases=manifest["cases"], cad=cad, method=method, anchors=anchors,
        annotation_failures={c["case_id"]: c["failure"] for c in marks["cases"] if c.get("annotation_state") == "failed"},
        annotation_audit_path=g2.relative(audit_path), annotation_elapsed_seconds=annotation_audit["elapsed_seconds"],
        declared_truth_sha256=prepared["truth_sha256"], scene_receipt_sha256=digest(prepared_path),
        jobs=jobs, inventory=inventory(), expected_rows=48, planned_new_da3_calls=4, planned_rgb_calibration_calls=2,
        source_hashes=source_hashes, direct_input_hashes={g2.relative(path): digest(path) for path in sorted(paths)},
        scoring_source_hashes={name: source_hashes[name] for name in g2.SCORING_SOURCES},
        method_policy=g2.method.POLICY, physical_policy=g2.PHYSICAL_POLICY, gt_read=False, **FLAGS)
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(protocol_path, run / "frozen-protocol.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", run_id=run.name, plan_sha256=digest(run / "plan.json"),
        protocol_sha256=plan["protocol_sha256"], gt_read=False))
    print("G2_NEW_OBJECTS_FROZEN", run.name, "rows48/planned_DA3_4", flush=True)


def frozen_plan(run):
    plan, frozen, protocol = [read(run / name) for name in ("plan.json", "frozen-manifest.json", "frozen-protocol.json")]
    validate_protocol(protocol)
    require(plan["run_id"] == run.name and not plan["gt_read"] and frozen["state"] == "frozen"
            and digest(run / "plan.json") == frozen["plan_sha256"]
            and digest(run / "frozen-protocol.json") == frozen["protocol_sha256"] == plan["protocol_sha256"]
            and plan["method_policy"] == g2.method.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY,
            "Frozen new-object plan/protocol/policies changed")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, protocol, frozen


def prepare_rgb(case, cad, method, folder):
    """Use the existing RGB-only functions once, without an unused preliminary fit."""
    started = time.perf_counter()
    images = g2.upstream.rgb.load_images(case)
    detections = [dict(view_id=f["view_id"], size_wh=f["size_wh"], rgb_sha256=f["rgb_sha256"],
                       state="complete", detection=g2.upstream.rgb.detect_markers(image, cad))
                  for f, image in zip(case["frames"], images)]
    write(folder / "calibration-call.json", dict(pid=os.getpid(), started_at=g2.now(), case_id=case["case_id"], count=1))
    calibration_started = time.perf_counter()
    calibration = g2.upstream.rgb.calibrate_case(detections, cad)
    calibration_elapsed = time.perf_counter()-calibration_started
    calibration["frames"] = detections
    write(folder / "calibration.json", calibration)
    require(calibration["state"] == "validated", "RGB calibration withheld: " + str(calibration.get("solver_error")))
    frames = g2.upstream.rgb.extract_fixture_narrow_evidence(case["frames"], images, method)
    result = dict(case_id=case["case_id"], state="complete", frames=frames, cameras=calibration["cameras"],
        calibration=calibration, input_case_sha256=g2.point.canonical_hash(case),
        method_sha256=g2.point.canonical_hash(method), camera_case_sha256=g2.point.canonical_hash(calibration),
        calibration_elapsed_seconds=calibration_elapsed, elapsed_seconds=time.perf_counter()-started,
        preliminary_native_reconstruction_calls=0, gt_read_during_inference=False)
    write(folder / "rgb.json", result)
    return result


def validate_completed_worker(capture, data, started, call, returned, job, plan_sha256):
    worker_pid, launcher_pid = data.get("pid"), capture.get("launcher_pid")
    require(capture.get("exit_code") == 0 and capture.get("timed_out") is False and capture.get("termination") is None
            and type(worker_pid) is int and worker_pid > 0 and type(launcher_pid) is int and launcher_pid > 0
            and all(r.get("pid") == worker_pid for r in (started, call, returned)), "Successful launcher and matching actual Python receipts required")
    require(data.get("gt_read") is False and data.get("plan_sha256") == started.get("plan_sha256") == plan_sha256
            and all(r.get("source_binding") == job and r.get("case_id") == job["case_id"]
                    and r.get("process_res") == job["process_res"] for r in (capture, data, started)),
            "Worker case/resolution, plan or shared RGB source binding differs")
    require(capture.get("fresh_da3_calls") == capture.get("returned_da3_calls") == data.get("fresh_da3_calls") == call.get("count") == 1
            and call.get("process_res") == job["process_res"], "Exactly one actual inference call per planned job required")
    validate_rows(data["rows"], job["case_id"], job["process_res"])
    return dict(launcher_pid=launcher_pid, worker_pid=worker_pid, all_worker_receipt_pids_match=True)


def integrate_matched(folder, case, source, plan, report, process_res):
    require(report["process_res"] == process_res and process_res in RESOLUTIONS, "Actual model report resolution differs")
    shape = report["outputs"]["depth"]["shape"]
    require(len(shape) == 3 and shape[0] == len(case["frames"]) and max(shape[1:]) == process_res,
            "Actual exported depth raster is not the requested processing resolution")
    with np.load(folder / "depth/prediction.npz", allow_pickle=False) as prediction:
        require(list(prediction["depth"].shape) == shape, "Reported and actual saved depth shapes differ")
    rows = g2.integrate(folder, case, source, plan, report)
    for row in rows:
        require(row["case_id"] == case["case_id"], "Integrator changed object identity")
        row["process_res"] = process_res
    validate_rows(rows, case["case_id"], process_res)
    return rows


def worker(run, case_id, process_res):
    plan, protocol, frozen = frozen_plan(run)
    require((run / "normal-started.json").exists(), "Worker requires the normal dispatch stage")
    label = f"{case_id}-{process_res}"
    job = read(run / "requests" / (label + ".json"))
    planned = next(j for j in plan["jobs"] if j["case_id"] == case_id and j["process_res"] == process_res)
    require(all(job.get(k) == v for k, v in planned.items()) and job["plan_sha256"] == frozen["plan_sha256"],
            "Worker request differs from its frozen job")
    folder = run / label
    folder.mkdir(exist_ok=False)
    started, stage = time.perf_counter(), "shared_rgb_identity"
    write(folder / "started.json", dict(pid=os.getpid(), started_at=g2.now(), case_id=case_id, process_res=process_res,
        plan_sha256=frozen["plan_sha256"], source_binding=job))
    try:
        source_path = ROOT / job["source_folder"] / "rgb.json"
        require(digest(source_path) == job["rgb_sha256"], "Shared calibration/evidence record changed")
        source = read(source_path)
        require(source["state"] == "complete" and not source["gt_read_during_inference"]
                and source["input_case_sha256"] == job["input_case_sha256"]
                and source["method_sha256"] == g2.point.canonical_hash(plan["method"]), "Shared RGB identity differs")
        write(folder / "rgb.json", source)
        case = next(c for c in plan["cases"] if c["case_id"] == case_id)
        edge, extrinsics = g2.point.camera_inputs(source["cameras"])
        observer = dict(frames=[dict(K_edge=k.tolist(), width=f["size_wh"][0], height=f["size_wh"][1])
                               for k, f in zip(edge, case["frames"])])
        depth_folder = folder / "depth"
        depth_folder.mkdir()
        audit, raw = {}, {}

        def context(model):
            return g2.observed_inference(model, folder=folder, audit=audit, raw=raw, cameras=observer)

        stage = "fresh_da3"
        report = g2.smoke_da3.run(argparse.Namespace(images=[ROOT / f["rgb"] for f in case["frames"]],
            model="large", process_res=process_res, use_ray_pose=False), ROOT, depth_folder,
            inference_options=dict(extrinsics=extrinsics, intrinsics=edge, align_to_input_ext_scale=True), inference_context=context)
        require(set(raw) == {"depth", "intrinsics", "extrinsics"} and bool(audit), "Actual input-camera API observation required")
        require(report["model_revision"] == protocol["model_revision"] and report["upstream_commit"] == protocol["upstream_commit"],
                "Actual model/source lock differs")
        with (depth_folder / "raw-before-api.npz").open("xb") as stream:
            np.savez_compressed(stream, **raw)
        report.update(prediction_sha256=digest(depth_folder / "prediction.npz"), raw_sha256=digest(depth_folder / "raw-before-api.npz"),
            api_observation=audit, camera_input_sha256=g2.point.canonical_hash(source["cameras"]), source_binding=job,
            input_total_pixels=sum(f["size_wh"][0]*f["size_wh"][1] for f in case["frames"]),
            processed_total_pixels=int(np.prod(report["outputs"]["depth"]["shape"])),
            gpu_memory_measurement="PyTorch process allocator peak allocated/reserved", gt_read=False)
        write(depth_folder / "report.json", report)
        stage = "matched_snapshot_and_six_arm_integration"
        before = time.perf_counter()
        rows = integrate_matched(folder, case, source, plan, report, process_res)
        integration_elapsed = time.perf_counter()-before
        write(folder / "normal.json", dict(rows=rows, pid=os.getpid(), case_id=case_id, process_res=process_res,
            plan_sha256=frozen["plan_sha256"], source_binding=job, fresh_da3_calls=1,
            integration_elapsed_seconds=integration_elapsed, elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS))
        print("G2_INDEPENDENT_WORKER_COMPLETE", label, "rows", len(rows), flush=True)
    except Exception as exc:
        write(folder / "failure.json", dict(case_id=case_id, process_res=process_res, pid=os.getpid(), stage=stage,
            reason=repr(exc), source_binding=job, elapsed_seconds=time.perf_counter()-started,
            fresh_da3_calls=int((folder / "inference-call.json").exists()), gt_read=False))
        raise


def failed_rows(case_id, process_res, reason):
    return [dict(row, kind="object", cached_control=False, graph=dict(state="error", reason=reason, segments=[]),
        native_state="error", native_segments=[], native_source_state="worker_or_input_failed", error=reason,
        reader_elapsed_seconds=None) for row in inventory() if row["case_id"] == case_id and row["process_res"] == process_res]


def normal(run):
    plan, protocol, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), plan_sha256=frozen["plan_sha256"]))
    started = time.perf_counter()
    calibrations = {}
    for case in plan["cases"]:
        cid, folder = case["case_id"], run / "rgb" / case["case_id"]
        folder.mkdir(parents=True, exist_ok=False)
        before = time.perf_counter()
        try:
            require(cid not in plan["annotation_failures"], "Frozen annotation failure: " + repr(plan["annotation_failures"].get(cid)))
            source = prepare_rgb(case, plan["cad"], plan["method"], folder)
            capture = dict(case_id=cid, state="complete", rgb_sha256=digest(folder / "rgb.json"),
                           calibration_elapsed_seconds=source["calibration_elapsed_seconds"])
        except Exception as exc:
            failure = plan["annotation_failures"].get(cid, dict(stage="rgb_calibration_or_evidence", reason=repr(exc)))
            write(folder / "failure.json", failure)
            capture = dict(case_id=cid, state="failed", failure=failure)
        capture.update(elapsed_seconds=time.perf_counter()-before, calibration_calls=int((folder / "calibration-call.json").exists()))
        calibrations[cid] = capture
        write(folder / "capture.json", capture)
        print("G2_NEW_RGB", cid, capture["state"], flush=True)
    (run / "requests").mkdir()
    rows, workers = [], []
    for planned in plan["jobs"]:
        cid, res = planned["case_id"], planned["process_res"]
        label, folder = f"{cid}-{res}", run / f"{cid}-{res}"
        job = dict(planned, plan_sha256=frozen["plan_sha256"], rgb_sha256=calibrations[cid].get("rgb_sha256"))
        write(run / "requests" / (label + ".json"), job)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--run-id", run.name,
                   "--case", cid, "--process-res", str(res)]
        try:
            require(calibrations[cid]["state"] == "complete", "Shared RGB preparation failed: " + repr(calibrations[cid].get("failure")))
            require(not any(w["termination"] is not None and not w["termination"]["tree_termination_confirmed"] for w in workers),
                    "Previous worker-tree termination unconfirmed; later GPU jobs remain unstarted")
            with (run / (label+".stdout.log")).open("xb") as stdout, (run / (label+".stderr.log")).open("xb") as stderr:
                dispatch = g2.dispatch_worker(command, stdout, stderr, protocol["worker_timeout_seconds"])
        except (OSError, ValueError) as exc:
            dispatch = dict(pid=None, exit_code=None, timed_out=False, termination=None,
                            elapsed_seconds=0.0, dispatch_error=repr(exc))
        capture = dict(case_id=cid, process_res=res, command=command, source_binding=job, **dispatch,
            fresh_da3_calls=int((folder / "inference-call.json").exists()), returned_da3_calls=int((folder / "inference-return.json").exists()),
            stdout=label+".stdout.log" if (run / (label+".stdout.log")).exists() else None,
            stderr=label+".stderr.log" if (run / (label+".stderr.log")).exists() else None, timeout_seconds=900)
        capture["launcher_pid"] = capture.pop("pid")
        if capture["exit_code"] == 0 and not capture["timed_out"]:
            try:
                data = read(folder / "normal.json")
                receipts = [read(folder / name) for name in ("started.json", "inference-call.json", "inference-return.json")]
                capture.update(validate_completed_worker(capture, data, *receipts, job, frozen["plan_sha256"]))
                capture.update(normal_sha256=digest(folder / "normal.json"), integration_sha256=digest(folder / "integration.json"),
                    model_report_sha256=digest(folder / "depth/report.json"),
                    receipt_sha256={name: digest(folder / name) for name in ("started.json", "inference-call.json", "inference-return.json")})
                rows.extend(data["rows"])
            except Exception as exc:
                capture["failure"] = dict(stage="collect", reason=repr(exc))
                rows.extend(failed_rows(cid, res, capture["failure"]))
        else:
            capture["failure"] = dict(stage="dispatch_or_worker", reason="worker_timeout" if capture["timed_out"] else
                capture.get("dispatch_error", "worker_exit_"+str(capture["exit_code"])),
                worker_failure=read(folder / "failure.json") if (folder / "failure.json").exists() else None)
            rows.extend(failed_rows(cid, res, capture["failure"]))
        workers.append(capture)
        write(run / (label+"-capture.json"), capture)
        print("G2_INDEPENDENT_JOB", label, "exit", capture["exit_code"], flush=True)
    validate_rows(rows)
    frozen_plan(run)
    data = dict(run_id=run.name, rows=rows, workers=workers, calibrations=calibrations,
        plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        planned_new_da3_calls=4, fresh_da3_calls=sum(w["fresh_da3_calls"] for w in workers),
        returned_da3_calls=sum(w["returned_da3_calls"] for w in workers),
        rgb_calibration_calls=sum(c["calibration_calls"] for c in calibrations.values()),
        annotation_elapsed_seconds=plan["annotation_elapsed_seconds"], annotation_audit_path=plan["annotation_audit_path"],
        failed_jobs=sum("failure" in w for w in workers), all_workers_complete=all("failure" not in w for w in workers),
        elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=48, normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], all_workers_complete=data["all_workers_complete"], gt_read=False))
    print("G2_INDEPENDENT_NORMAL_COMPLETE", len(rows), "actual_DA3", data["fresh_da3_calls"], "failed_jobs", data["failed_jobs"], flush=True)
    if not data["all_workers_complete"]:
        raise SystemExit(1)


def evaluate(run):
    if (run / "evaluation.json").exists():
        raise FileExistsError("Previous independent-object scores are immutable")
    plan, protocol, frozen = frozen_plan(run)
    manifest, data = read(run / "manifest.json"), read(run / "normal.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
            and digest(run / "normal.json") == manifest["normal_sha256"]
            and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Complete unchanged normal inventory must precede GT")
    validate_rows(data["rows"])
    g2.upstream.verify_hashes(plan["scoring_source_hashes"])
    from run_g1_object_stroke_chain_readout import score_geometry

    started = time.perf_counter()
    scene_id = protocol["scene_run_id"]
    truth_path = ROOT / "data/eval_gt" / scene_id / "manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "New complete truth package differs from the frozen predeclared identity")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    require(set(truths) == set(CASES), "Both new-object truth cases required")
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    summary = dict(total_rows=48, complete_rows=sum(r["graph"]["state"] == "complete" for r in data["rows"]),
        failed_rows=sum(r["graph"]["state"] != "complete" for r in data["rows"]),
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]),
        fresh_da3_calls=data["fresh_da3_calls"], returned_da3_calls=data["returned_da3_calls"], failed_jobs=data["failed_jobs"])
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], summary=summary, evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_INDEPENDENT_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "worker", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_independent_objects_test_v1.json")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process-res", type=int, choices=RESOLUTIONS)
    args = parser.parse_args()
    if ((args.stage == "worker" and (args.case is None or args.process_res is None))
            or (args.stage != "worker" and (args.case is not None or args.process_res is not None))):
        parser.error("worker requires both --case and --process-res; other stages accept neither")
    run = g2.upstream.run_path(args.run_id)
    if args.stage != "evaluate":
        protocol = read(args.protocol if args.stage == "freeze" else run / "frozen-protocol.json")
        sys.addaudithook(normal_guard(protocol))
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
