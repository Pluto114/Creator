"""Frozen held-out synthetic objects: 504 repeats and 756 control; no scoring."""

import argparse
import ctypes
import functools
import importlib.metadata
import importlib.util
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import g2_limited_synthetic_inputs as inputs
import g2_source_aware_rgb_gap_pipeline as pipeline
import numpy as np
import smoke_da3
from creator_eval import rod_source_aware_pipeline as native_flow
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from creator_recon.infrastructure.process_supervisor import OwnedProcess
from environment_paths import require_project_environment
from thin_pack_oracle_worker import observe_oracle_inference

ROOT, rgb, point = pipeline.ROOT, pipeline.rgb, pipeline.point
read, write, digest = rgb.read, rgb.write, rgb.digest
RUN_ID = "g2-limited-synthetic-acceptance-20261110-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
CONFIG = ROOT / "configs/g2_limited_synthetic_acceptance_20261110.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-10-g2-limited-synthetic-acceptance-protocol.md"
TORCH_RUNTIME_PSEUDO_FILES = {"torch.classes": "_classes.py", "torch.ops": "_ops.py"}
CASES = ("coatstand01", "plantstand01")
SCHEDULE = ((504, 0), (504, 1), (756, 0))
REPEATS = (0, 1)
ARMS, SCALES = pipeline.ARMS, pipeline.SCALES
FLAGS = dict(development_run=False, blind_evaluation=True, independent_confirmation=False,
    synthetic_heldout_objects=True,
    independent_capture=False, repeatability_verified=False, stable_promotion_allowed=False,
    inference_cache_used=False, profiler_enabled=False, historical_parent_rows_used=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def normal_guard(event, arguments):
    rgb.block_truth(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(arguments[0]))
        if "evaluation" in path.name or (path.suffix == ".json" and "generation" in path.name):
            raise PermissionError("Normal may not read evaluation or generation target artifacts")


def validate_config(config):
    fixed = dict(run_id=RUN_ID, case_ids=list(CASES), schedule=[list(x) for x in SCHEDULE],
        arms=list(ARMS), scales=list(SCALES), model="large", primary_process_res=504,
        pipeline_version=pipeline.VERSION, native_flow_version=native_flow.VERSION, maximum_iterations=32,
        expected_workers=6, expected_parent_rows=72, expected_strategy_rows=72, expected_total_rows=144,
        worker_timeout_seconds=1800, sequential_workers=True, automatic_retry=False, inference_cache=False,
        historical_parent_rows_used=False, seed=0, pythonhashseed="0", normal_gt_or_score_reads=False,
        evaluate_only_after_complete_normal_inventory=True, comparison_tolerance=0,
        protocol_path=relative(PROTOCOL), method_freeze_sha256=inputs.METHOD_SHA)
    require(all(config.get(k) == v for k, v in fixed.items()), "Fixed limited synthetic protocol differs")


def verify(hashes):
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Frozen source/input changed: " + name)


def runtime_environment():
    """Record existing settings, without enabling a new deterministic algorithm."""
    import torch

    require_project_environment(ROOT)
    require(os.name == "nt" and torch.cuda.is_available(), "Windows owned workers and CUDA required")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
        "--format=csv,noheader"], capture_output=True, text=True, timeout=15, check=True)
    packages = {}
    for name in ("numpy", "scipy", "torch", "torchvision", "depth-anything-3",
                 "opencv-python", "opencv-contrib-python", "Pillow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python_version=platform.python_version(), python_executable=str(Path(sys.executable).resolve()),
        platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
        logical_cpu_count=os.cpu_count(), packages=packages, cuda_runtime=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), nvidia_driver_inventory=driver.stdout.strip().splitlines(),
        cuda_devices=[dict(index=i, name=torch.cuda.get_device_name(i),
            capability=list(torch.cuda.get_device_capability(i)),
            total_memory_bytes=torch.cuda.get_device_properties(i).total_memory)
            for i in range(torch.cuda.device_count())], selected_cuda_device=0,
        torch_num_threads=torch.get_num_threads(), torch_num_interop_threads=torch.get_num_interop_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        environment={key: os.environ.get(key) for key in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES")},
        seeds=dict(python=0, numpy=0, torch=0), os_disk_cache_state="not_controlled")


def source_paths(config):
    # Old complete inventory is source binding only; no historical test is rerun.
    method = read(inputs.METHOD)
    paths = {ROOT/name for name in method["source_hashes"]}
    paths.update((Path(__file__).resolve(), Path(inputs.__file__).resolve(), CONFIG, PROTOCOL,
        ROOT/"scripts/evaluate_g2_limited_synthetic_acceptance.py"))
    return paths


def prepare():
    started = time.perf_counter()
    require(not RUN.exists(), "New immutable acceptance run required")
    config = read(CONFIG)
    validate_config(config)
    plan = inputs.prepare_inputs()
    require(tuple(case["case_id"] for case in plan["cases"]) == CASES
        and plan["expected_frames"] == 10 and plan["extra_annotations"] == 12,
        "Both unseen cases and pre-inference marks required")
    environment = runtime_environment()
    paths = source_paths(config)
    hashes = {relative(path): digest(path) for path in sorted(paths)}
    RUN.mkdir(parents=True, exist_ok=False)
    shutil.copy2(CONFIG, RUN / "frozen-config.json")
    for path in paths:
        target = RUN / "source_snapshot" / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(RUN / "environment.json", environment)
    plan.update(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=hashes,
        environment=environment, environment_sha256=rgb.canonical_hash(environment),
        environment_file_sha256=digest(RUN / "environment.json"), created_at=now(), gt_read=False,
        physical_policy=PHYSICAL_POLICY,
        **FLAGS)
    write(RUN / "plan.json", plan)
    write(RUN / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(RUN / "plan.json"),
        config_sha256=digest(CONFIG), source_count=len(paths), direct_input_count=len(plan["direct_hashes"]),
        elapsed_seconds=time.perf_counter()-started, gt_read=False, real_model_runs=0))
    print("ACCEPTANCE_PREPARED", len(paths), "sources", "144 slots", flush=True)
    return 0


def frozen_plan():
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    validate_config(plan["config"])
    require(frozen["state"] == "frozen" and plan["run_id"] == RUN_ID
        and digest(RUN / "plan.json") == frozen["plan_sha256"]
        and digest(CONFIG) == digest(RUN / "frozen-config.json") == plan["config_sha256"]
        and digest(RUN / "environment.json") == plan["environment_file_sha256"]
        and rgb.canonical_hash(plan["environment"]) == plan["environment_sha256"]
        and plan["physical_policy"] == PHYSICAL_POLICY, "Frozen plan changed")
    verify(plan["source_hashes"])
    verify(plan["direct_hashes"])
    for name, sha in plan["source_hashes"].items():
        require(digest(RUN / "source_snapshot" / name) == sha, "Frozen source snapshot changed: " + name)
    return plan, frozen


def inventory(rows, batches=SCHEDULE, cases=CASES):
    expected = {(res, rep, cid, arm, scale) for res, rep in batches for cid in cases for arm in ARMS for scale in SCALES}
    actual = {(r["process_res"], r["repeat"], r["case_id"], r["variant"], r["fraction"]) for r in rows}
    require(len(rows) == len(expected) and actual == expected, "Complete unique batch/case/arm/scale inventory required")


def case_folder(process_res, repeat, case_id):
    require((process_res, repeat) in SCHEDULE and case_id in CASES, "Invalid planned worker identity")
    return RUN/str(process_res)/f"rep-{repeat:02d}"/"cases"/case_id


def input_semantics(plan, case):
    return dict(case=case, cad=plan["cad"], method=plan["method"], anchors=plan["anchors"][case["case_id"]],
        process_res=plan["process_res"], model=plan["local_model"], seeds=plan["environment"]["seeds"],
        method_sha256=plan["method_sha256"], source_hashes=plan["source_hashes"],
        direct_input_hashes=plan["direct_hashes"])


def integrate_observed(folder, case, source, plan, report, receipts, receipt):
    """Observe the existing JSON object before its one unchanged native write."""
    original_write = pipeline.write
    observations = 0

    def observed_write(path, document):
        nonlocal observations
        if Path(path) == folder / "native-flow.json":
            require(observations == 0, "Native flow may be observed only once")
            receipts["native_flow"] = receipt(document, "native_flow", relative(folder))
            observations += 1
        return original_write(path, document)

    pipeline.write = observed_write
    try:
        result = pipeline.integrate(folder, case, source, plan, report)
        require(observations == 1, "Native flow receipt missing")
        return result
    finally:
        pipeline.write = original_write


def bind_output_files(folder, integration):
    """Bind the new output files; never rescan the large native-flow payload."""
    paths = {path for path in folder.rglob("*") if path.is_file()
             and path.name not in ("native-flow.json", "completed.json", "output-binding.json")}
    files = {relative(path): dict(bytes=path.stat().st_size, sha256=digest(path)) for path in sorted(paths)}
    native = integration["source_binding"]["native_flow"]
    require((ROOT / native["path"]).resolve() == folder / "native-flow.json", "Native binding escaped this worker")
    return dict(files=files, native_flow=dict(path=native["path"], sha256=native["sha256"],
        hash_source="unchanged_pipeline_digest_after_native_write", rescanned_by_runner=False), gt_read=False)


def verify_output_binding(folder, binding):
    folder = Path(folder).resolve()
    actual_paths = {relative(path) for path in folder.rglob("*") if path.is_file()
                    and path.name not in ("native-flow.json", "completed.json", "output-binding.json")}
    require(set(binding["files"]) == actual_paths, "Worker artifact inventory changed")
    required = {relative(folder / name) for name in ("rgb.json", "normal.json", "environment.json",
        "context.json", "integration.json", "depth/prediction.npz", "depth/report.json", "depth/raw-before-api.npz",
        "bundle/base/manifest.json", "repeatability-case.json", "parent-rows.json", "native-inputs.json", "boundary.json")}
    require(required.issubset(actual_paths), "Required worker artifact is missing")
    for name, record in binding["files"].items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(folder) and path.name != "native-flow.json"
            and path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
            "New worker artifact changed: " + name)
    integration = read(folder / "integration.json")
    native = binding["native_flow"]
    require(native["path"] == integration["source_binding"]["native_flow"]["path"]
        and native["sha256"] == integration["source_binding"]["native_flow"]["sha256"]
        and (ROOT / native["path"]).resolve() == folder / "native-flow.json"
        and (ROOT / native["path"]).is_file(), "Native flow binding changed")
    return True


def worker(process_res, repeat, case_id):
    from creator_eval.g2_acceptance_repeatability import semantic_receipt

    plan, frozen = frozen_plan()
    plan = dict(plan, process_res=process_res)
    folder = case_folder(process_res, repeat, case_id)
    folder.mkdir(parents=True, exist_ok=False)
    started, stage, counts, timings = time.perf_counter(), "input_identity", Counter(), {}
    write(folder / "started.json", dict(process_res=process_res, repeat=repeat, case_id=case_id, pid=os.getpid(),
        started_at=now(), plan_sha256=frozen["plan_sha256"], gt_read=False))
    try:
        observed_environment = runtime_environment()
        write(folder / "environment.json", observed_environment)
        require(observed_environment == plan["environment"], "Worker environment differs from frozen environment")
        random.seed(0)
        np.random.seed(0)
        case = next(case for case in plan["cases"] if case["case_id"] == case_id)
        stage, before = "fresh_rgb_calibration", time.perf_counter()
        counts["fresh_rgb_calls"] += 1
        source = pipeline.fresh_rgb(case, plan["cad"], plan["method"])
        write(folder / "rgb.json", source)
        require(source["state"] == "complete", "Fresh RGB stage failed")
        counts["fresh_rgb_completed"] += 1
        timings[stage] = time.perf_counter()-before
        print("ACCEPTANCE_FRESH_RGB", process_res, repeat, case_id, timings[stage], flush=True)
        stage, before = "fresh_da3", time.perf_counter()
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
        timings[stage] = time.perf_counter()-before
        print("ACCEPTANCE_FRESH_DA3", process_res, repeat, case_id, report["inference_seconds"], flush=True)
        stage, before = "fresh_parent_and_source_aware_strategy", time.perf_counter()
        receipts = {}
        result = integrate_observed(folder, case, source, plan, report, receipts, semantic_receipt)
        timings[stage] = time.perf_counter()-before
        rows = [dict(row, repeat=repeat) for row in result["rows"]]
        parent_rows = [dict(row, repeat=repeat) for row in result["parent_rows"]]
        inventory(rows, ((process_res, repeat),), (case_id,))
        inventory(parent_rows, ((process_res, repeat),), (case_id,))
        integration = read(folder / "integration.json")
        counts.update(integration["counts"])
        failed = sum(row.get("error") is not None or row["graph"]["state"] != "complete"
                     for row in rows + parent_rows)
        data = dict(rows=rows, parent_rows=parent_rows, process_res=process_res, repeat=repeat, case_id=case_id, pid=os.getpid(),
            counts=dict(counts), integration_sha256=digest(folder / "integration.json"),
            rgb_sha256=digest(folder / "rgb.json"), depth_report_sha256=digest(depth_folder / "report.json"),
            environment_sha256=digest(folder / "environment.json"), plan_sha256=frozen["plan_sha256"],
            stage_elapsed_seconds=timings, elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS)
        write(folder / "normal.json", data)
        for kind, document in (("rgb", read(folder / "rgb.json")), ("context", read(folder / "context.json")),
                ("integration", integration), ("case_normal", read(folder / "normal.json")),
                ("prediction_arrays", dict(array_sha256=integration["prediction_array_sha256"], outputs=report["outputs"]))):
            receipts[kind] = semantic_receipt(document, kind, relative(folder))
        comparison = dict(process_res=process_res, repeat=repeat, case_id=case_id, environment_semantics=observed_environment,
            input_semantics=input_semantics(plan, case), artifact_receipts=receipts)
        write(folder / "repeatability-case.json", comparison)
        write(folder / "output-binding.json", bind_output_files(folder, integration))
        write(folder / "completed.json", dict(process_res=process_res, repeat=repeat, case_id=case_id, pid=os.getpid(),
            normal_sha256=digest(folder / "normal.json"), repeatability_case_sha256=digest(folder / "repeatability-case.json"),
            output_binding_sha256=digest(folder / "output-binding.json"),
            complete_execution=failed == 0, failed_rows=failed, elapsed_seconds=time.perf_counter()-started,
            plan_sha256=frozen["plan_sha256"], gt_read=False))
        print("ACCEPTANCE_WORKER_COMPLETE", process_res, repeat, case_id, "24 slots", "failed", failed, flush=True)
        return int(bool(failed))
    except Exception as exc:
        write(folder / "failure.json", dict(stage=stage, reason=repr(exc), repeat=repeat,
            case_id=case_id, pid=os.getpid(), counts=dict(counts), stage_elapsed_seconds=timings,
            elapsed_seconds=time.perf_counter()-started, gt_read=False))
        raise


class _JobAccounting(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("user", "kernel", "period_user", "period_kernel")] + [
        (name, ctypes.c_uint32) for name in ("faults", "total", "active", "terminated")]


def active_job_processes(child):
    fn = child.kernel.QueryInformationJobObject
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    info = _JobAccounting()
    child._check(fn(child.job, 1, ctypes.byref(info), ctypes.sizeof(info), None))
    return int(info.active)


def supervise(command, log_path, owner_path, timeout_seconds):
    """Wait for the entire owned tree, including the Windows venv launcher."""
    started = time.perf_counter()
    capture = dict(command=command, exit_code=None, timed_out=False, process_tree_drained=False)
    with OwnedProcess(command, cwd=ROOT, log_path=log_path) as child:
        capture["launcher_pid"] = child.pid
        write(owner_path, dict(launcher_pid=child.pid, command=command, started_at=now(),
            ownership="Windows_Job_Object_suspended_launch_kill_on_close"))
        while True:
            code, active = child.poll(), active_job_processes(child)
            if code is not None and active == 0:
                capture.update(exit_code=code, process_tree_drained=True)
                break
            if time.perf_counter()-started >= timeout_seconds:
                capture["timed_out"] = True
                child.terminate()
                deadline = time.perf_counter()+10.
                while active_job_processes(child) and time.perf_counter() < deadline:
                    time.sleep(.05)
                capture.update(exit_code=child.poll(), process_tree_drained=active_job_processes(child) == 0)
                break
            time.sleep(.1)
    capture["elapsed_seconds"] = time.perf_counter()-started
    return capture


def error_rows(case, process_res, repeat, failure):
    return [dict(repeat=repeat, case_id=case["case_id"], kind=case["kind"], cohort=case["cohort"],
        process_res=process_res, variant=arm, fraction=scale, graph=dict(state="error", reason=failure, segments=[]),
        error=failure, native_state="error", native_segments=[], native_source_state="worker_failed", gt_read=False)
        for arm in ARMS for scale in SCALES]


def collect_case(plan, frozen, process_res, repeat, case, capture):
    """Preserve valid partial rows; supervisor failure still blocks the batch."""
    plan = dict(plan, process_res=process_res)
    folder = case_folder(process_res, repeat, case["case_id"])
    capture.update(process_res=process_res, repeat=repeat, case_id=case["case_id"], case_path=relative(folder))
    comparison = dict(process_res=process_res, repeat=repeat, case_id=case["case_id"], environment_semantics={},
        input_semantics=input_semantics(plan, case), artifact_receipts={})
    try:
        data = read(folder / "normal.json")
        inventory(data["rows"], ((process_res, repeat),), (case["case_id"],))
        inventory(data["parent_rows"], ((process_res, repeat),), (case["case_id"],))
        require(data["process_res"] == process_res and data["repeat"] == repeat and data["case_id"] == case["case_id"]
            and data["gt_read"] is False and data["plan_sha256"] == frozen["plan_sha256"], "Detached worker output")
        for key, name in (("integration_sha256", "integration.json"), ("rgb_sha256", "rgb.json"),
                          ("depth_report_sha256", "depth/report.json"), ("environment_sha256", "environment.json")):
            require(digest(folder / name) == data[key], "Worker output changed: " + name)
            capture[key] = data[key]
        capture.update(normal_sha256=digest(folder / "normal.json"), counts=data["counts"], pid=data["pid"])
        rows, parent_rows = data["rows"], data["parent_rows"]
    except Exception as exc:
        failure = dict(reason=repr(exc), counts={})
        if (folder / "failure.json").exists():
            try:
                failure = read(folder / "failure.json")
                require(isinstance(failure, dict), "Malformed worker failure artifact")
            except Exception as failure_error:
                failure = dict(reason=repr(exc), counts={}, failure_artifact_path=relative(folder / "failure.json"),
                    failure_artifact_parse_error=repr(failure_error))
        capture.update(failure=failure, counts=failure.get("counts", {}))
        rows, parent_rows = error_rows(case, process_res, repeat, failure), error_rows(case, process_res, repeat, failure)
    try:
        completion = read(folder / "completed.json")
        require(completion["normal_sha256"] == digest(folder / "normal.json")
            and completion["repeatability_case_sha256"] == digest(folder / "repeatability-case.json")
            and completion["output_binding_sha256"] == digest(folder / "output-binding.json")
            and completion["plan_sha256"] == frozen["plan_sha256"]
            and completion["process_res"] == process_res and completion["repeat"] == repeat and completion["case_id"] == case["case_id"], "Detached completion")
        comparison = read(folder / "repeatability-case.json")
        require(comparison["process_res"] == process_res and comparison["repeat"] == repeat and comparison["case_id"] == case["case_id"], "Detached comparison evidence")
        verify_output_binding(folder, read(folder / "output-binding.json"))
        capture.update(completion_sha256=digest(folder / "completed.json"),
            repeatability_case_sha256=digest(folder / "repeatability-case.json"),
            output_binding_sha256=digest(folder / "output-binding.json"), artifact_bindings_verified=True,
            worker_elapsed_seconds=completion["elapsed_seconds"])
    except Exception as exc:
        capture.setdefault("failure", dict(reason=repr(exc)))
    capture["success"] = (capture["exit_code"] == 0 and not capture["timed_out"]
        and capture["process_tree_drained"] and "failure" not in capture
        and all(row.get("error") is None and row["graph"]["state"] == "complete" for row in rows+parent_rows))
    return rows, parent_rows, comparison


def normal():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    require(not (RUN / "normal-started.json").exists(), "No automatic retries or resume")
    require(runtime_environment() == plan["environment"], "Supervisor environment changed")
    write(RUN / "normal-started.json", dict(pid=os.getpid(), started_at=now(), plan_sha256=frozen["plan_sha256"], gt_read=False))
    rows, parents, workers, comparisons, summaries, counts = [], [], [], [], [], Counter()
    tree_safe = True
    for process_res, repeat in SCHEDULE:
        (RUN/str(process_res)/f"rep-{repeat:02d}").mkdir(parents=True, exist_ok=False)
        rep_rows, rep_parents, rep_workers = [], [], []
        rep_started = time.perf_counter()
        for case in plan["cases"]:
            cid = case["case_id"]
            label = f"{process_res}-rep-{repeat:02d}-{cid}"
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--process-res", str(process_res), "--repeat", str(repeat), "--case", cid]
            capture = dict(command=command, exit_code=None, timed_out=False, process_tree_drained=False,
                           elapsed_seconds=0., failure=dict(reason="not_dispatched_due_to_process_cleanup_failure"))
            if tree_safe:
                print("ACCEPTANCE_WORKER_START", process_res, repeat, cid, flush=True)
                dispatch_started = time.perf_counter()
                try:
                    capture = supervise(command, RUN / (label+".log"), RUN / (label+"-owner.json"),
                                        plan["config"]["worker_timeout_seconds"])
                    capture["log_path"] = relative(RUN / (label+".log"))
                    tree_safe = capture["process_tree_drained"]
                except Exception as exc:
                    capture["failure"] = dict(reason=repr(exc), stage="supervision")
                    capture["elapsed_seconds"] = time.perf_counter()-dispatch_started
                    tree_safe = False
            local_rows, local_parents, comparison = collect_case(plan, frozen, process_res, repeat, case, capture)
            rep_rows.extend(local_rows)
            rep_parents.extend(local_parents)
            rep_workers.append(capture)
            comparisons.append(comparison)
            counts.update(capture.get("counts", {}))
            write(RUN / (label+"-capture.json"), capture)
            print("ACCEPTANCE_WORKER_COLLECTED", process_res, repeat, cid, capture["exit_code"], capture["success"], flush=True)
        inventory(rep_rows, ((process_res, repeat),))
        inventory(rep_parents, ((process_res, repeat),))
        rows.extend(rep_rows)
        parents.extend(rep_parents)
        workers.extend(rep_workers)
        summary = dict(process_res=process_res, repeat=repeat, rows=rep_rows, parent_rows=rep_parents, workers=rep_workers,
            row_count=len(rep_rows), parent_row_count=len(rep_parents),
            complete=all(capture["success"] for capture in rep_workers), elapsed_seconds=time.perf_counter()-rep_started,
            plan_sha256=frozen["plan_sha256"], gt_read=False)
        write(RUN / str(process_res) / f"rep-{repeat:02d}" / "normal.json", summary)
        summaries.append({key: value for key, value in summary.items() if key not in ("rows", "parent_rows", "workers")})
    inventory(rows)
    inventory(parents)
    integrity_error = None
    try:
        frozen_plan()
    except Exception as exc:
        integrity_error = repr(exc)
    counts["failed_rows"] = sum(row.get("error") is not None or row["graph"]["state"] != "complete" for row in rows)
    counts["failed_parent_rows"] = sum(row.get("error") is not None or row["graph"]["state"] != "complete" for row in parents)
    counts["worker_failures"] = sum(not capture["success"] for capture in workers)
    complete = (len(workers) == 6 and counts["worker_failures"] == 0 and integrity_error is None
                and counts["fresh_rgb_completed"] == 6 and counts["fresh_da3_completed"] == 6
                and counts["fresh_base_snapshots"] == 6)
    data = dict(run_id=RUN_ID, rows=rows, parent_rows=parents, workers=workers, repeat_summaries=summaries,
        repeatability_cases=comparisons, counts=dict(counts), expected_total_slots=144,
        all_workers_complete=all(capture["success"] for capture in workers), execution_complete=complete,
        evaluation_allowed=complete, integrity_error=integrity_error, gt_read=False,
        plan_sha256=frozen["plan_sha256"], elapsed_seconds=time.perf_counter()-started, **FLAGS)
    write(RUN / "normal.json", data)
    write(RUN / "manifest.json", dict(state="normal_complete" if complete else "normal_failed",
        normal_sha256=digest(RUN / "normal.json"), plan_sha256=frozen["plan_sha256"], expected_rows=72,
        expected_parent_rows=72, expected_total_rows=144, all_workers_complete=data["all_workers_complete"],
        execution_complete=complete, evaluation_allowed=complete, gt_read=False))
    write(RUN / "normal-timing.json", dict(elapsed_seconds=time.perf_counter()-started, complete=complete,
        host_peak_memory_bytes=None, host_peak_memory_reason="not_measured",
        cold_process_workers=sum("launcher_pid" in capture for capture in workers),
        cold_os_disk_cache=False, profiler_enabled=False))
    print("ACCEPTANCE_NORMAL_COMPLETE", "144 slots", "execution_complete", complete, dict(counts), flush=True)
    return int(not complete)


def verify_complete():
    plan, frozen = frozen_plan()
    normal, manifest = read(RUN/"normal.json"), read(RUN/"manifest.json")
    require(manifest["state"] == "normal_complete" and normal["gt_read"] is False
        and manifest["normal_sha256"] == digest(RUN/"normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == frozen["plan_sha256"]
        and all(v.get(k) is True for v in (manifest, normal) for k in
            ("all_workers_complete", "execution_complete", "evaluation_allowed")), "Complete sealed normal required")
    for field in ("rows", "parent_rows"):
        inventory(normal[field])
        require(all(r.get("error") is None and r["graph"]["state"] == "complete" for r in normal[field]), "Failed row")
    require(len(normal["workers"]) == 6 and len(normal["repeatability_cases"]) == 6, "All six workers required")
    for worker in normal["workers"]:
        folder = case_folder(worker["process_res"], worker["repeat"], worker["case_id"])
        require(worker["success"] and worker["artifact_bindings_verified"]
            and digest(folder/"completed.json") == worker["completion_sha256"]
            and digest(folder/"normal.json") == worker["normal_sha256"]
            and digest(folder/"output-binding.json") == worker["output_binding_sha256"]
            and digest(folder/"repeatability-case.json") == worker["repeatability_case_sha256"], "Worker binding differs")
        verify_output_binding(folder, read(folder/"output-binding.json"))
    return plan, normal, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "normal", "worker"))
    parser.add_argument("--process-res", type=int, choices=(504,756))
    parser.add_argument("--repeat", type=int, choices=REPEATS)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    os.environ["PYTHONHASHSEED"] = "0"
    sys.addaudithook(normal_guard)
    if args.stage == "worker":
        require(args.process_res is not None and args.repeat is not None and args.case is not None, "Worker requires repeat and case")
        return worker(args.process_res, args.repeat, args.case)
    return globals()[args.stage]()


if __name__ == "__main__":
    raise SystemExit(main())
