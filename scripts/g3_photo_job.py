"""Fresh fixture-conditioned photo jobs using the unchanged source-aware method.

No saved reconstruction, target geometry or quality scores enter this runner.
The frozen pipeline still computes its two same-input tracks; the requested
display row is fixed before computation, and remains UNASSESSED.
"""

import argparse
import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "reconstruction/src")]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def status(folder, stage):
    temporary = folder / "status.tmp"
    write(temporary, dict(state="running", stage=stage, pid=os.getpid(), updated=time.time()))
    os.replace(temporary, folder / "status.json")
    print("PHOTO_STAGE", stage, flush=True)
    if (folder / "cancel.request").exists():
        raise InterruptedError("Cancellation requested")


@contextmanager
def gpu_lease():
    """OS-owned byte lock, released even when an owned worker is terminated."""
    import msvcrt

    lock = ROOT / ".runtime/locks/photo-gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another photo job holds the project GPU lease") from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def check_loaded_sources(request):
    """Require every loaded project algorithm/adapter to be in the binding."""
    roots = [ROOT / name for name in ("scripts", "experiments/src", "reconstruction/src")]
    loaded = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix == ".py" and any(path.is_relative_to(base) for base in roots):
            name = path.relative_to(ROOT).as_posix()
            if request["sources"].get(name) != sha(path):
                raise ValueError("Loaded source missing or changed: " + name)
            loaded.add(name)
    return sorted(loaded)


def execute(folder, expected_sha):
    import g3_photo_inputs as inputs
    from environment_paths import require_project_environment

    require_project_environment(ROOT)
    folder = Path(folder).resolve()
    status(folder, "verify_inputs")
    request, case, plan = inputs.load_inputs(folder, expected_sha)
    import g2_source_aware_rgb_gap_pipeline as pipeline
    import numpy as np
    import smoke_da3
    from thin_pack_oracle_worker import observe_oracle_inference

    # The observer only records raw model arrays before API camera replacement;
    # supplied cameras below are freshly calibrated RGB, never oracle cameras.
    sys.addaudithook(pipeline.rgb.block_truth)
    check_loaded_sources(request)
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("The photo worker requires PYTHONHASHSEED=0")
    random.seed(0)
    np.random.seed(0)
    work = folder / "work"
    work.mkdir(exist_ok=False)
    timings = {}
    started = time.perf_counter()
    write(work / "environment.json", dict(python=platform.python_version(),
        executable=sys.executable, packages={name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "torch", "depth-anything-3", "Pillow")},
        pythonhashseed=os.environ["PYTHONHASHSEED"], gt_read=False))
    with gpu_lease():
        status(folder, "rgb_calibration")
        before = time.perf_counter()
        source = pipeline.fresh_rgb(case, plan["cad"], plan["method"])
        if source["state"] != "complete":
            raise ValueError("RGB fixture calibration failed")
        pipeline.write(work / "rgb.json", source)
        timings["rgb_calibration"] = time.perf_counter() - before
        status(folder, "da3_inference")
        before = time.perf_counter()
        edge, extrinsics = pipeline.point.camera_inputs(source["cameras"])
        observer = dict(frames=[dict(K_edge=k.tolist(), width=f["size_wh"][0],
            height=f["size_wh"][1]) for k, f in zip(edge, case["frames"])])
        audit, raw = {}, {}
        depth = work / "depth"
        depth.mkdir(exist_ok=False)
        report = smoke_da3.run(argparse.Namespace(
            images=[ROOT / f["rgb"] for f in case["frames"]], model="large",
            process_res=plan["process_res"], use_ray_pose=False), ROOT, depth,
            inference_options=dict(extrinsics=extrinsics, intrinsics=edge,
                align_to_input_ext_scale=True),
            inference_context=functools.partial(observe_oracle_inference,
                audit=audit, raw_arrays=raw, cameras=observer))
        if set(raw) != {"depth", "intrinsics", "extrinsics"} or not audit:
            raise ValueError("Raw DA3 observation is incomplete")
        with (depth / "raw-before-api.npz").open("xb") as stream:
            np.savez_compressed(stream, **raw)
        report.update(prediction_sha256=sha(depth / "prediction.npz"),
            api_observation=audit, raw_sha256=sha(depth / "raw-before-api.npz"),
            camera_input_sha256=canonical(source["cameras"]), gt_read=False,
            scope="Fresh RGB-calibrated public fixture; no oracle camera or quality evaluation")
        pipeline.write(depth / "report.json", report)
        timings["da3_inference"] = time.perf_counter() - before
        status(folder, "source_aware_native_common_unified")
        before = time.perf_counter()
        result = pipeline.integrate(work, case, source, plan, report)
        timings["source_aware_native_common_unified"] = time.perf_counter() - before
    status(folder, "verify_outputs")
    rows = result["rows"] + result["parent_rows"]
    if len(rows) != 24 or any(r.get("error") is not None or r["graph"]["state"] != "complete" for r in rows):
        raise ValueError("Source-aware pipeline has failed or missing rows")
    selection = request["selection"]
    selected = next(r for r in result["rows"] if r["variant"] == selection["variant"]
        and r["fraction"] == selection["fraction"])
    control = next(r for r in result["rows"] if r["variant"] == "base"
        and r["fraction"] == selection["fraction"])
    inputs.load_inputs(folder, expected_sha)
    loaded = check_loaded_sources(request)
    pipeline.write(work / "normal.json", dict(**result, gt_read=False,
        input_manifest_sha256=request["manifest"]["sha256"], request_sha256=expected_sha,
        stage_elapsed_seconds=timings, elapsed_seconds=time.perf_counter()-started,
        loaded_project_sources=loaded, gate_status="UNASSESSED",
        quality_scoring_calls=0, new_model_calls=1,
        quality_claim="Execution receipt only; no quality or generalization assessment"))
    pipeline.write(folder / "result.json", selected["graph"])
    result_sha = sha(folder / "result.json")
    payload = dict(schema="creator-live-review-1", run_id=request["job_id"],
        document_id=request["document_id"], row_key=request["row_key"],
        control_label="same-input base common readout", gate_status="UNASSESSED",
        coordinate_space="saved_method_coordinates_without_display_transform",
        research_status="G2_NOT_ACCEPTED_RESEARCH_ONLY", source_result_sha256=result_sha)
    for role, row in (("candidate", selected), ("control", control)):
        graph = pipeline.rgb.json_ready(row["graph"])
        payload[role] = dict(state=graph["state"], segments=graph["segments"],
            geometry_sha256=canonical(graph["segments"]))
    write(folder / "review.json", payload)
    # Hash every produced artifact once before publication. Small ready/terminal
    # receipts allow host polling without loading native arrays or models.
    inventory = {p.relative_to(work).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(work.rglob("*")) if p.is_file()}
    write(folder / "artifacts.json", dict(files=inventory, gt_read=False,
        normal_sha256=sha(work / "normal.json"), request_sha256=expected_sha))
    status(folder, "ready")
    write(folder / "ready.json", dict(job_id=request["job_id"], document_id=request["document_id"],
        request_sha256=expected_sha, result_sha256=result_sha, review_sha256=sha(folder / "review.json")))
    return 0
