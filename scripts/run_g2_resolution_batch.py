"""Frozen G2 development comparison: cached LARGE504 versus two fresh LARGE756 jobs.

Freeze is input-only; normal never reads GT. Every attempted job remains in the
48-row inventory, including timeout/OOM failures. No existing run is resumed.
"""

import argparse
import copy
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import run_boundary_patch_sprint as boundary
import run_g1_end_to_end as upstream
import run_g1_object_point_patch as point
import run_readout_sprint as sprint
import smoke_da3
from creator_eval import rod_boundary_patch as method
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from creator_eval.rgb_bracketed_occupancy_readout import BracketedOccupancyReadout
from creator_eval.rgb_stroke_chain_support import build_context
from thin_pack_oracle_worker import observe_oracle_inference

ROOT = upstream.ROOT
RUNNER_VERSION = "g2-resolution-batch-2"
read, write, digest = upstream.read, upstream.write, upstream.digest
CASES = ("chair01", "aframe01")
ARMS = ("base", "baseline", "cylinder_support", "depth_tls_single_span",
        "depth_ransac_single_span", "baseline_boundary")
SCALES = (.0025, .005)
CONTRACT = dict(schema_version=1, cases=list(CASES), model="large",
    process_res_reference=504, process_res_candidate=756, use_ray_pose=False,
    align_to_input_ext_scale=True, reference_run_id="g1-stable-replay-20261017-001",
    upstream_run_id="g1-end-to-end-20261013-001", reference_repeat=0,
    arms=list(ARMS), scales=list(SCALES), worker_timeout_seconds=900)
FIXED_OPTIONS = {
    ("seed",): 0, ("ref_view_strategy",): "saddle_balanced",
    ("process_res_method",): "upper_bound_resize", ("infer_gs",): False,
    ("model_revision",): "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c",
    ("upstream_commit",): "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4",
    ("comparison_policy", "expected_rows"): 48,
    ("comparison_policy", "expected_reused_rows"): 24,
    ("comparison_policy", "expected_new_rows"): 24,
    ("comparison_policy", "planned_new_da3_calls"): 2,
    ("comparison_policy", "new_repeats_per_case"): 1,
    ("cost_policy", "gpu_concurrency"): 1,
    ("cost_policy", "automatic_retry"): False,
    ("cost_policy", "fallback_resolution"): None,
}
SCORING_SOURCES = ("scripts/run_g1_object_stroke_chain_readout.py",
    "scripts/run_fixture_challenges.py", "experiments/src/creator_eval/fixture_physical_metrics.py",
    "experiments/src/creator_eval/line_controls.py")
FLAGS = dict(development_run=True, blind_evaluation=False, independent_real_capture=False,
    g2_qualified=False, fresh_rgb_calibration_calls=0, extra_annotations=0,
    resolution_scope="Same original RGB information; 756 includes upsampling, not new captured detail")


def now():
    return datetime.now(timezone.utc).isoformat()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def validate_protocol(protocol):
    for key, value in CONTRACT.items():
        if key not in protocol or protocol[key] != value:
            raise ValueError("Frozen G2 contract mismatch: " + key)
    if not protocol.get("protocol_id") or not protocol.get("scope"):
        raise ValueError("Protocol identity and development scope are required")
    if protocol.get("physical_policy") != PHYSICAL_POLICY:
        raise ValueError("Protocol physical scoring policy differs from the fixed implementation")
    for path, expected in FIXED_OPTIONS.items():
        actual = protocol
        for key in path:
            if not isinstance(actual, dict) or key not in actual:
                raise ValueError("Missing fixed protocol option: " + ".".join(path))
            actual = actual[key]
        if actual != expected:
            raise ValueError("Frozen G2 option mismatch: " + ".".join(path))


def row_key(row):
    return row["case_id"], row["process_res"], row["variant"], row["fraction"]


def inventory(resolutions=(504, 756)):
    return [dict(case_id=case, process_res=res, variant=arm, fraction=scale,
                 cached_control=res == 504)
            for res in resolutions for case in CASES for arm in ARMS for scale in SCALES]


def validate_rows(rows, resolutions=(504, 756), case_id=None):
    expected = {row_key(row) for row in inventory(resolutions)
                if case_id is None or row["case_id"] == case_id}
    keys = [row_key(row) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Complete unique frozen case/resolution/arm/scale inventory required")


def select_cached_rows(reference, source_run_id, source_normal_sha256):
    rows = [dict(copy.deepcopy(row), process_res=504, cached_control=True,
        source_run_id=source_run_id, source_repeat=0, source_normal_sha256=source_normal_sha256)
        for row in reference["rows"] if row["repeat"] == 0]
    validate_rows(rows, (504,))
    return rows


def false_predicted_length(state, physical):
    """Derived sampled-precision length proxy; missing scores never become success."""
    if state != "complete" or physical is None:
        return None
    length, precision = physical["total_length_m"], physical["precision_fraction"]
    if length == 0:
        return 0.0
    return None if precision is None else length * (1.0 - precision)


def dispatch_worker(command, stdout, stderr, timeout_seconds):
    before, timed_out = time.perf_counter(), False
    process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
    termination = None
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            kill_command = ["taskkill", "/PID", str(process.pid), "/T", "/F"]
            try:
                outcome = subprocess.run(kill_command, capture_output=True, text=True, timeout=20)
                termination = dict(command=kill_command, exit_code=outcome.returncode,
                    stdout=outcome.stdout, stderr=outcome.stderr, tree_termination_confirmed=outcome.returncode == 0)
            except (OSError, subprocess.TimeoutExpired) as exc:
                termination = dict(command=kill_command, error=repr(exc), tree_termination_confirmed=False)
        else:
            termination = dict(command="kill_this_worker", tree_termination_confirmed=False)
        if process.poll() is None:
            process.kill()
        process.wait()
        termination["worker_exited"] = process.returncode is not None
    return dict(pid=process.pid, exit_code=process.returncode, timed_out=timed_out,
                termination=termination, elapsed_seconds=time.perf_counter()-before)


def validate_completed_worker(capture, data, started, call, returned, job, plan_sha256):
    """Bind actual Python receipts; a Windows venv launcher may have another PID."""
    launcher_pid = capture.get("launcher_pid", capture.get("pid"))
    worker_pid = data.get("pid")
    if (capture.get("exit_code") != 0 or capture.get("timed_out") is not False
            or capture.get("termination") is not None or "failure" in capture
            or type(launcher_pid) is not int or launcher_pid <= 0
            or type(worker_pid) is not int or worker_pid <= 0
            or any(record.get("pid") != worker_pid for record in (started, call, returned))):
        raise ValueError("Successful launcher and consistent actual worker PID receipts required")
    if (data.get("gt_read") is not False or data.get("plan_sha256") != plan_sha256
            or started.get("plan_sha256") != plan_sha256
            or any(record.get("source_binding") != job for record in (capture, data, started))
            or any(record.get("case_id") != job["case_id"] for record in (capture, data, started))
            or capture.get("process_res") != job["process_res"]):
        raise ValueError("Worker result, frozen plan or job source binding mismatch")
    if (capture.get("fresh_da3_calls") != 1 or capture.get("returned_da3_calls") != 1
            or data.get("fresh_da3_calls") != 1 or call.get("count") != 1
            or call.get("process_res") != job["process_res"]):
        raise ValueError("Exactly one completed inference call for this job is required")
    validate_rows(data["rows"], (756,), job["case_id"])
    return dict(launcher_pid=launcher_pid, worker_pid=worker_pid,
                all_worker_receipt_pids_match=True)


def source_paths():
    paths = {ROOT / name for name in SCORING_SOURCES}
    paths.update((Path(__file__).resolve(), ROOT / "scripts/environment_paths.py"))
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                paths.add(path)
    return paths


def freeze(run, protocol_path):
    if run.exists():
        raise FileExistsError("Use a new run ID; frozen runs and failed attempts are immutable")
    protocol_path = protocol_path.resolve()
    protocol = read(protocol_path)
    validate_protocol(protocol)
    lock = read(ROOT / "configs/models.lock.json")
    model_lock = next(entry for entry in lock["models"] if entry["name"] == "large")
    if (model_lock["revision"] != protocol["model_revision"]
            or lock["upstream_commit"] != protocol["upstream_commit"]):
        raise ValueError("Protocol model/source revision differs from the current model lock")
    reference = ROOT / ".runtime/experiments" / protocol["reference_run_id"]
    old = ROOT / ".runtime/experiments" / protocol["upstream_run_id"]
    ref_manifest, ref_normal, ref_plan = [read(reference / name) for name in
                                        ("manifest.json", "normal.json", "plan.json")]
    old_manifest, old_normal, old_plan = [read(old / name) for name in
                                        ("manifest.json", "normal.json", "plan.json")]
    for folder, manifest in ((reference, ref_manifest), (old, old_manifest)):
        if (manifest["state"] != "normal_complete" or not manifest["all_workers_complete"]
                or digest(folder / "normal.json") != manifest["normal_sha256"]
                or digest(folder / "plan.json") != manifest["plan_sha256"]):
            raise ValueError("Complete unchanged reference normal/plan required")
    if (ref_normal["gt_read"] or ref_normal["adapter"] != boundary.ADAPTER
            or ref_normal["method_policy"] != method.POLICY
            or ref_plan["upstream_normal_sha256"] != old_manifest["normal_sha256"]
            or old_normal["fresh_da3_calls"] != 4):
        raise ValueError("Reference must bind the current stable method to the specified upstream")
    if (old_plan["anchors"] != ref_plan["anchors"]
            or digest(upstream.ANCHORS) != old_plan["direct_hashes"][relative(upstream.ANCHORS)]):
        raise ValueError("Shared original annotations changed")
    upstream.rgb.narrow_method_policy(old_plan["method"])
    cases = [case for case in old_plan["cases"] if case["case_id"] in CASES]
    if [case["case_id"] for case in cases] != list(CASES):
        raise ValueError("Both original cases in fixed order are required")
    paths = {protocol_path, upstream.ANCHORS, ROOT / "configs/models.lock.json",
             ROOT / "backends/da3/uv.lock", ROOT / "backends/da3/pyproject.toml"}
    paths.update(folder / name for folder in (reference, old)
                 for name in ("manifest.json", "normal.json", "plan.json"))
    jobs = []
    for case in cases:
        cid = case["case_id"]
        folder = old / "repeat-0" / cid
        ref_folder = reference / "repeat-0" / cid
        source, report, integration = [read(folder / name) for name in
                                      ("rgb.json", "depth/report.json", "integration.json")]
        upstream_worker = next(w for w in old_normal["workers"] if w["repeat"] == 0 and w["case_id"] == cid)
        cached_worker = next(w for w in ref_normal["workers"] if w["repeat"] == 0 and w["case_id"] == cid)
        cached_item = next(w for w in ref_plan["workers"] if w["repeat"] == 0 and w["case_id"] == cid)
        cached_local = read(ref_folder / "normal.json")
        if (upstream_worker["exit_code"] != 0 or cached_worker["exit_code"] != 0
                or digest(folder / "normal.json") != upstream_worker["normal_sha256"]
                or digest(folder / "integration.json") != upstream_worker["integration_sha256"]
                or digest(ref_folder / "normal.json") != cached_worker["normal_sha256"]
                or digest(ref_folder / "integration.json") != cached_worker["integration_sha256"]
                or cached_local["upstream_binding"] != cached_item
                or cached_item["upstream_folder"] != relative(folder)
                or cached_item["upstream_normal_sha256"] != upstream_worker["normal_sha256"]
                or cached_item["upstream_integration_sha256"] != upstream_worker["integration_sha256"]):
            raise ValueError("Cached 504 worker is not bound to this repeat-0 upstream")
        expected_rows = [r for r in ref_normal["rows"] if r["repeat"] == 0 and r["case_id"] == cid]
        if cached_local["rows"] != expected_rows:
            raise ValueError("Cached aggregate rows differ from their own worker")
        if (source["state"] != "complete" or source["gt_read_during_inference"]
                or source["input_case_sha256"] != point.canonical_hash(case)
                or source["method_sha256"] != point.canonical_hash(old_plan["method"])
                or report["process_res"] != 504 or report["use_ray_pose"]
                or report["model"] != "depth-anything/DA3-LARGE-1.1"
                or report["model_revision"] != model_lock["revision"]
                or report["upstream_commit"] != lock["upstream_commit"]
                or report["camera_input_sha256"] != point.canonical_hash(source["cameras"])
                or integration["source_frame_sha256"] != point.canonical_hash(source["frames"])):
            raise ValueError("Original RGB, calibration, model or method identity mismatch")
        prediction_sha = digest(folder / "depth/prediction.npz")
        rods = read(folder / "rods.json")
        base_metadata = read(folder / "bundle/base/manifest.json")["metadata"]
        if not (prediction_sha == report["prediction_sha256"] == rods["prediction_sha256"]
                == base_metadata["source_prediction_sha256"]):
            raise ValueError("Cached base and native baseline have different prediction identities")
        for frame in case["frames"]:
            image = ROOT / frame["rgb"]
            if digest(image) != frame["rgb_sha256"]:
                raise ValueError("Original RGB changed: " + frame["rgb"])
            paths.add(image)
        paths.update(folder / name for name in ("rgb.json", "depth/report.json", "depth/prediction.npz",
                     "rods.json", "integration.json", "normal.json", "bundle/base/manifest.json"))
        paths.update(ref_folder / name for name in ("normal.json", "integration.json"))
        jobs.append(dict(case_id=cid, process_res=756, source_folder=relative(folder),
            source_rgb_sha256=digest(folder / "rgb.json"), upstream_binding=cached_item,
            cached_worker_normal_sha256=cached_worker["normal_sha256"],
            camera_input_sha256=point.canonical_hash(source["cameras"]),
            reference_depth_shape=report["outputs"]["depth"]["shape"],
            reference_processed_total_pixels=int(np.prod(report["outputs"]["depth"]["shape"])),
            input_total_pixels=sum(f["size_wh"][0] * f["size_wh"][1] for f in case["frames"])))
    sources = source_paths()
    hashes = {relative(p): digest(p) for p in sorted(sources)}
    changed = [name for name, sha in hashes.items() if name in ref_plan["direct_hashes"]
               and ref_plan["direct_hashes"][name] != sha]
    if changed:
        raise ValueError("Cached comparison uses different shared algorithm sources: " + repr(changed))
    cached_rows = select_cached_rows(ref_normal, reference.name, ref_manifest["normal_sha256"])
    plan = dict(run_id=run.name, runner_version=RUNNER_VERSION, created_at=now(), protocol_source=relative(protocol_path),
        protocol_sha256=digest(protocol_path), protocol_id=protocol["protocol_id"], jobs=jobs,
        cases=cases, cad=old_plan["cad"], method=old_plan["method"], anchors=old_plan["anchors"],
        method_policy=method.POLICY, physical_policy=PHYSICAL_POLICY, adapter=boundary.ADAPTER,
        arms=list(ARMS), scales=list(SCALES), inventory=inventory(), expected_rows=48,
        expected_cached_rows=24, expected_new_rows=24, expected_fresh_da3_calls=2,
        source_hashes=hashes, direct_input_hashes={relative(p): digest(p) for p in sorted(paths)},
        scoring_source_hashes={name: hashes[name] for name in SCORING_SOURCES},
        cached_source=dict(run_id=reference.name, repeat=0, normal_sha256=ref_manifest["normal_sha256"],
                           upstream_run_id=old.name, upstream_normal_sha256=old_manifest["normal_sha256"]),
        git_head=subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}",
            "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), gt_read=False, **FLAGS)
    run.mkdir(parents=True, exist_ok=False)
    with (run / "frozen-protocol.json").open("xb") as stream:
        stream.write(protocol_path.read_bytes())
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run / "cached-reference-normal.json", dict(rows=cached_rows, gt_read=False, source=plan["cached_source"]))
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", run_id=run.name,
        plan_sha256=digest(run / "plan.json"), protocol_sha256=plan["protocol_sha256"],
        cached_rows_sha256=digest(run / "cached-reference-normal.json"), gt_read=False))
    print("G2_FROZEN", run.name, "rows", 48, "new_DA3_budget", 2, flush=True)


def frozen_plan(run):
    manifest, plan = read(run / "frozen-manifest.json"), read(run / "plan.json")
    protocol = read(run / "frozen-protocol.json")
    validate_protocol(protocol)
    if (manifest["state"] != "frozen" or plan["run_id"] != run.name or plan["gt_read"]
            or digest(run / "plan.json") != manifest["plan_sha256"]
            or digest(run / "frozen-protocol.json") != manifest["protocol_sha256"]
            or plan["protocol_sha256"] != manifest["protocol_sha256"]
            or digest(run / "cached-reference-normal.json") != manifest["cached_rows_sha256"]
            or plan["method_policy"] != method.POLICY or plan["physical_policy"] != PHYSICAL_POLICY):
        raise ValueError("Frozen protocol/plan/cache/policy changed")
    upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, protocol, manifest


@contextmanager
def observed_inference(model, *, folder, audit, raw, cameras):
    original = model.inference

    def invoke(*args, **kwargs):
        write(folder / "inference-call.json", dict(pid=os.getpid(), started_at=now(),
            process_res=kwargs["process_res"], count=1, meaning="actual model.inference entered"))
        before = time.perf_counter()
        try:
            result = original(*args, **kwargs)
        except Exception as exc:
            write(folder / "inference-error.json", dict(reason=repr(exc), elapsed_seconds=time.perf_counter()-before))
            raise
        write(folder / "inference-return.json", dict(pid=os.getpid(), returned_at=now(),
            elapsed_seconds=time.perf_counter()-before))
        return result

    model.inference = invoke
    try:
        with observe_oracle_inference(model, audit=audit, raw_arrays=raw, cameras=cameras):
            yield
    finally:
        model.inference = original


def integrate(folder, case, source, plan, report):
    with np.load(folder / "depth/prediction.npz", allow_pickle=False) as native:
        depth = native["depth"].copy()
        prediction_arrays = {name: upstream.array_hash(native[name]) for name in native.files}
        k, e, cameras = point.exported_cameras(native, source["cameras"], case["frames"][0]["size_wh"])
    rods = upstream.rgb.reconstruct_fixture_narrow(source["frames"], cameras, plan["method"])
    if ([r["method"] for r in rods["methods"]] != ["baseline", "cylinder_support"]
            or any(r["state"] not in ("accepted", "rejected") for r in rods["methods"])):
        raise ValueError("Both native RGB methods must complete, including rejected outcomes")
    write(folder / "rods.json", dict(cameras=cameras, result=rods, gt_read=False,
        prediction_sha256=report["prediction_sha256"], cameras_recomputed_from_prediction_export=True))
    points, ids = point.materialize(depth, k, e)
    roundtrip = point.source_roundtrip(points, ids, depth, k, e)
    frames = [dict(frame_id=f["view_id"], image_sha256=f["rgb_sha256"],
                   prediction_size_wh=[depth.shape[2], depth.shape[1]]) for f in case["frames"]]
    bundle = folder / "bundle"
    point.write_snapshot(bundle / "base", points, ids, frames=frames,
        world_frame_id="fixture-conditioned-prediction:" + report["prediction_sha256"], length_unit="meter",
        source_prediction_sha256=report["prediction_sha256"],
        point_policy="All finite positive fresh conditioned depth pixels; no suppression or confidence filter")
    base = point.compose(bundle / "base")
    base_hashes = {p.name: digest(p) for p in (bundle / "base").iterdir() if p.is_file()}
    patches = []
    for result in rods["methods"]:
        patches.append(point.persist_patch(bundle, base, frames, result["method"], result["segments"],
            source_sha256=digest(folder / "rods.json"), selection_sha256=point.canonical_hash(case["frames"]),
            method_sha256=point.canonical_hash(plan["method"]), seed=plan["method"]["image_hypotheses"]["seed"],
            reasons=result["rejection_reasons"], source_state=result["state"]))
    votes = point.support_votes(points, point.support_views(source["frames"], cameras), point.POLICY)
    mask, span = votes >= point.POLICY["minimum_views"], point.camera_span(e)
    for fit in point.controls.fit_controls(points, ids, span, mask):
        if fit["state"] != "complete" or fit["gt_read"] or fit["input_support_count"] != int(mask.sum()):
            raise ValueError("Simple fit failed or changed the shared support domain")
        record = folder / (fit["method"] + "-fit.json")
        write(record, fit)
        patches.append(point.persist_patch(bundle, base, frames, fit["method"], fit["segments"],
            source_sha256=digest(record), selection_sha256=fit["input_support_sha256"],
            method_sha256=point.canonical_hash(point.controls.DEFAULTS), seed=point.controls.DEFAULTS["seed"],
            reasons=[fit["reason"]] if fit["reason"] else [], source_state=fit["outcome"],
            evidence_view_ids=[frames[int(i)]["frame_id"] for i, count in fit["source_view_counts"].items() if count]))
    if [p["method"] for p in patches] != list(ARMS[1:-1]):
        raise ValueError("All four original native arms are required")
    context = build_context(source["frames"], cameras, plan["anchors"][case["case_id"]])
    baseline = point.open_candidate_view(ROOT / patches[0]["enabled_path"])["segments"]
    before = time.perf_counter()
    refinement = method.refine_boundary(baseline, context)
    record = folder / "refinement.json"
    write(record, dict(original_native_segments=baseline, refinement=refinement, policy=method.POLICY,
        context_sha256=context["sha256"], elapsed_seconds=time.perf_counter()-before, gt_read=False))
    patches.append(boundary.persist(bundle, base, refinement, context, record, method.POLICY))
    adapter = BracketedOccupancyReadout(base["points"], context)
    rows = []
    for arm in ARMS:
        patch = next((p for p in patches if p["method"] == arm), None)
        segments = np.empty((0, 2, 3)) if patch is None else point.open_candidate_view(ROOT / patch["enabled_path"])["segments"]
        for fraction in SCALES:
            before, error = time.perf_counter(), None
            try:
                graph = sprint.compact(adapter(segments, dict(voxel_size=span*fraction, origin=[0., 0., 0.])))
            except Exception as exc:
                error = repr(exc)
                graph = dict(state="error", reason=error, segments=[])
            rows.append(dict(kind="object", case_id=case["case_id"], process_res=756, variant=arm,
                fraction=fraction, cached_control=False, graph=graph, native_segments=segments,
                native_state="complete", native_source_state="base" if patch is None else patch["source_state"],
                error=error, reader_elapsed_seconds=time.perf_counter()-before))
    if base_hashes != {p.name: digest(p) for p in (bundle / "base").iterdir() if p.is_file()}:
        raise ValueError("Persisting candidates changed base bytes")
    write(folder / "integration.json", dict(patches=patches, full_point_count=len(points), roundtrip=roundtrip,
        points_sha256=upstream.array_hash(points), point_ids_sha256=upstream.array_hash(ids),
        prediction_array_sha256=prediction_arrays, prediction_sha256=report["prediction_sha256"],
        camera_sha256=point.canonical_hash(cameras), source_frame_sha256=point.canonical_hash(source["frames"]),
        context_sha256=context["sha256"], camera_span_m=span, base_file_sha256=base_hashes,
        base_bytes_preserved=True, withdrawn_bytes_equal=True, saved_views_reopened=True, gt_read=False))
    return rows


def worker(run, case_id):
    plan, protocol, frozen = frozen_plan(run)
    if not (run / "normal-started.json").exists():
        raise ValueError("Workers may only run after the frozen normal batch starts")
    job = next(j for j in plan["jobs"] if j["case_id"] == case_id)
    folder = run / (case_id + "-756")
    folder.mkdir(exist_ok=False)
    started, stage = time.perf_counter(), "input_identity"
    write(folder / "started.json", dict(pid=os.getpid(), started_at=now(), case_id=case_id,
        plan_sha256=frozen["plan_sha256"], source_binding=job))
    try:
        source = read(ROOT / job["source_folder"] / "rgb.json")
        case = next(c for c in plan["cases"] if c["case_id"] == case_id)
        write(folder / "rgb.json", source)
        edge, extrinsics = point.camera_inputs(source["cameras"])
        observer = dict(frames=[dict(K_edge=k.tolist(), width=f["size_wh"][0], height=f["size_wh"][1])
                               for k, f in zip(edge, case["frames"])])
        audit, raw = {}, {}
        depth_folder = folder / "depth"
        depth_folder.mkdir()
        stage = "fresh_da3"

        def context(model):
            return observed_inference(model, folder=folder, audit=audit, raw=raw, cameras=observer)

        report = smoke_da3.run(argparse.Namespace(images=[ROOT / f["rgb"] for f in case["frames"]],
            model=protocol["model"], process_res=756, use_ray_pose=False), ROOT, depth_folder,
            inference_options=dict(extrinsics=extrinsics, intrinsics=edge, align_to_input_ext_scale=True),
            inference_context=context)
        if set(raw) != {"depth", "intrinsics", "extrinsics"} or not audit:
            raise ValueError("Actual API observation and pre-API arrays are required")
        with (depth_folder / "raw-before-api.npz").open("xb") as stream:
            np.savez_compressed(stream, **raw)
        shape = report["outputs"]["depth"]["shape"]
        report.update(prediction_sha256=digest(depth_folder / "prediction.npz"), api_observation=audit,
            raw_sha256=digest(depth_folder / "raw-before-api.npz"), camera_input_sha256=job["camera_input_sha256"],
            input_total_pixels=job["input_total_pixels"], processed_total_pixels=int(np.prod(shape)),
            gpu_memory_measurement="torch CUDA process peak allocated/reserved; not total device occupancy",
            source_binding=job, scope=FLAGS["resolution_scope"], gt_read=False)
        write(depth_folder / "report.json", report)
        stage = "matched_snapshot_native_patches_and_current_readout"
        integration_started = time.perf_counter()
        rows = integrate(folder, case, source, plan, report)
        integration_elapsed = time.perf_counter() - integration_started
        validate_rows(rows, (756,), case_id)
        write(folder / "normal.json", dict(rows=rows, case_id=case_id, pid=os.getpid(), source_binding=job,
            plan_sha256=frozen["plan_sha256"], fresh_da3_calls=1, elapsed_seconds=time.perf_counter()-started,
            integration_elapsed_seconds=integration_elapsed,
            gt_read=False, **FLAGS))
        print("G2_WORKER_COMPLETE", case_id, "rows", len(rows), "depth_shape", shape, flush=True)
    except Exception as exc:
        write(folder / "failure.json", dict(stage=stage, reason=repr(exc), pid=os.getpid(), case_id=case_id,
            elapsed_seconds=time.perf_counter()-started, fresh_da3_calls=int((folder / "inference-call.json").exists()),
            source_binding=job, gt_read=False))
        raise


def failed_rows(case_id, reason):
    return [dict(row, kind="object", graph=dict(state="error", reason=reason, segments=[]),
        native_state="error", native_segments=[], native_source_state="worker_failed", error=reason,
        reader_elapsed_seconds=None) for row in inventory((756,)) if row["case_id"] == case_id]


def normal(run):
    plan, protocol, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(started_at=now(), pid=os.getpid(), plan_sha256=frozen["plan_sha256"]))
    started = time.perf_counter()
    rows = read(run / "cached-reference-normal.json")["rows"]
    workers = []
    for job in plan["jobs"]:
        cid, label = job["case_id"], job["case_id"] + "-756"
        folder = run / label
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--run-id", run.name, "--case", cid]
        with (run / (label + ".stdout.log")).open("xb") as stdout, (run / (label + ".stderr.log")).open("xb") as stderr:
            uncertain_termination = any(w["termination"] is not None
                and not w["termination"]["tree_termination_confirmed"] for w in workers)
            try:
                if uncertain_termination:
                    raise OSError("Previous worker tree termination unconfirmed; do not start another GPU job")
                dispatch = dispatch_worker(command, stdout, stderr, protocol["worker_timeout_seconds"])
            except OSError as exc:
                dispatch = dict(pid=None, exit_code=None, timed_out=False, termination=None,
                                elapsed_seconds=0.0, dispatch_error=repr(exc))
        capture = dict(case_id=cid, process_res=756, command=command, **dispatch,
            timeout_seconds=protocol["worker_timeout_seconds"], stdout=label+".stdout.log", stderr=label+".stderr.log",
            fresh_da3_calls=int((folder / "inference-call.json").exists()),
            returned_da3_calls=int((folder / "inference-return.json").exists()), source_binding=job)
        capture["launcher_pid"] = capture.pop("pid")
        if capture["exit_code"] == 0 and not capture["timed_out"]:
            try:
                data = read(folder / "normal.json")
                receipt_names = ("started.json", "inference-call.json", "inference-return.json")
                receipts = [read(folder / name) for name in receipt_names]
                capture.update(validate_completed_worker(capture, data, *receipts, job, frozen["plan_sha256"]))
                capture.update(normal_sha256=digest(folder / "normal.json"),
                    integration_sha256=digest(folder / "integration.json"),
                    model_report_sha256=digest(folder / "depth/report.json"),
                    worker_receipt_sha256={name: digest(folder / name) for name in receipt_names})
                rows.extend(data["rows"])
            except Exception as exc:
                capture["failure"] = dict(stage="collect", reason=repr(exc))
                rows.extend(failed_rows(cid, capture["failure"]))
        else:
            failure = read(folder / "failure.json") if (folder / "failure.json").exists() else {}
            capture["failure"] = dict(reason="worker_timeout" if capture["timed_out"] else
                capture.get("dispatch_error", "worker_exit_"+str(capture["exit_code"])),
                                      worker_failure=failure)
            rows.extend(failed_rows(cid, capture["failure"]))
        workers.append(capture)
        write(run / (label + "-capture.json"), capture)
        print("G2_JOB", cid, "exit", capture["exit_code"], "timeout", capture["timed_out"], flush=True)
    frozen_plan(run)
    validate_rows(rows)
    fresh_calls = sum(w["fresh_da3_calls"] for w in workers)
    complete = all("failure" not in w for w in workers)
    data = dict(run_id=run.name, rows=rows, workers=workers, adapter=boundary.ADAPTER,
        method_policy=method.POLICY, physical_policy=PHYSICAL_POLICY, plan_sha256=frozen["plan_sha256"],
        protocol_sha256=frozen["protocol_sha256"], cached_rows=24, fresh_rows=24,
        fresh_da3_calls=fresh_calls, returned_da3_calls=sum(w["returned_da3_calls"] for w in workers),
        all_workers_complete=complete, failed_jobs=sum("failure" in w for w in workers),
        elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=48,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"],
        all_workers_complete=complete, gt_read=False))
    print("G2_NORMAL_COMPLETE", len(rows), "actual_DA3_calls", fresh_calls, "failed_jobs", data["failed_jobs"], flush=True)
    if not complete:
        raise SystemExit(1)


def evaluate(run):
    plan, _, frozen = frozen_plan(run)
    if (run / "evaluation.json").exists():
        raise FileExistsError("Previous evaluation is immutable")
    manifest, data = read(run / "manifest.json"), read(run / "normal.json")
    if (manifest["state"] != "normal_complete" or data["gt_read"]
            or digest(run / "normal.json") != manifest["normal_sha256"]
            or manifest["plan_sha256"] != frozen["plan_sha256"]):
        raise ValueError("Full unchanged normal inventory must precede GT")
    validate_rows(data["rows"])
    upstream.verify_hashes(plan["scoring_source_hashes"])
    from run_g1_object_stroke_chain_readout import score_geometry

    if plan["physical_policy"] != PHYSICAL_POLICY:
        raise ValueError("Physical scoring policy changed")
    started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt/g1-object-scenes-v1-20261006/manifest.json"
    truth_sha = read(upstream.rgb.SCENE / "prepared.json")["truth_sha256"]
    if digest(truth_path) != truth_sha:
        raise ValueError("Original complete object GT changed")
    truths = {case["case_id"]: case["declared"] for case in read(truth_path)["cases"]}
    if set(truths) != set(CASES):
        raise ValueError("Both original complete GT objects required")
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    lookup = {row_key(row): row for row in data["rows"]}
    comparisons = []
    for cid in CASES:
        for arm in ARMS:
            for fraction in SCALES:
                first, second = [lookup[(cid, res, arm, fraction)] for res in (504, 756)]
                comparison = dict(case_id=cid, variant=arm, fraction=fraction)
                for metric in ("physical", "native_physical"):
                    a, b = first[metric], second[metric]
                    comparison[metric] = dict(reference_504=a, candidate_756=b, delta_756_minus_504={
                        key: b[key]-a[key] for key in a
                        if isinstance(a[key], (float, int)) and isinstance(b.get(key), (float, int))} if a and b else None)
                comparisons.append(comparison)
    summary = dict(total_rows=len(data["rows"]), cached_rows=24, fresh_rows=24,
        complete_common_rows=sum(row["graph"]["state"] == "complete" for row in data["rows"]),
        failed_common_rows=sum(row["graph"]["state"] != "complete" for row in data["rows"]),
        scoring_errors=sum(bool(row["scoring_error"] or row["native_scoring_error"]) for row in data["rows"]),
        fresh_da3_calls=data["fresh_da3_calls"], failed_jobs=data["failed_jobs"])
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=truth_sha,
        normal_sha256=manifest["normal_sha256"], comparisons=comparisons, summary=summary,
        evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "worker", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_resolution_dev_v1.json")
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if (args.stage == "worker") != (args.case is not None):
        parser.error("--case is required only for worker")
    run = upstream.run_path(args.run_id)
    if args.stage != "evaluate":
        sys.addaudithook(upstream.rgb.block_truth)
    if args.stage == "freeze":
        freeze(run, args.protocol)
    elif args.stage == "normal":
        normal(run)
    elif args.stage == "worker":
        worker(run, args.case)
    else:
        evaluate(run)


if __name__ == "__main__":
    main()
