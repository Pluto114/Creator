"""Isolated 0.3.0 host: one fresh photo run, explicit import/reopen/recovery, cancel.

No sealed normal, truth, scores or final graphs are used as references. This
checks integration and provenance, not reconstruction quality or human UX.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

FORBIDDEN = ("torch", "pydantic", "pydantic_core", "creator_eval", "depth_anything_3")
NAMES = ("complete", "cancel")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def completed(folder, host):
    completion, ready = read(folder / "completion.json"), read(folder / "ready.json")
    identities = {key: host[key] for key in ("job_id", "document_id", "request_sha256")}
    require(completion.get("schema") == "creator-photo-completion-1" and completion.get("state") == "complete"
        and completion.get("exit_code") == 0 and completion.get("error") is None
        and not (folder / "cancel.request").exists(), "Photo task did not complete cleanly")
    require(all(completion.get(key) == value for key, value in identities.items())
        and sha(folder / "request.json") == host["request_sha256"], "Completion/request identity differs")
    hashes = {name + "_sha256": sha(folder / (name + ".json")) for name in ("result", "review")}
    require(ready == dict(identities, **hashes)
        and all(completion.get(key) == value for key, value in hashes.items()), "Completed output binding differs")
    result, payload = read(folder / "result.json"), read(folder / "review.json")
    require(payload["schema"] == "creator-live-review-1" and payload["run_id"] == host["job_id"]
        and payload["document_id"] == host["document_id"] and payload["source_result_sha256"] == hashes["result_sha256"],
        "Live review is detached from its computed result")
    require(payload["gate_status"] == "UNASSESSED" and payload["research_status"] == "G2_NOT_ACCEPTED_RESEARCH_ONLY"
        and "acceptance_scope" not in payload and "source_normal_sha256" not in payload,
        "Fresh photo task inherited saved-example quality acceptance")
    require(payload["candidate"]["segments"] == result["segments"], "Live candidate differs from result")
    return completion, result, payload


def driver(args):
    workspace, receipt = args.workspace.resolve(), args.receipt.resolve()
    root, jobs, package, blender = (getattr(args, key).resolve() for key in ("root", "jobs", "zip", "blender"))
    require(all(path.drive.lower() == "d:" for path in (workspace, receipt, root, jobs, package, blender)),
        "All runtime paths must stay on D:")
    require(not workspace.exists() and not receipt.exists(), "Preserve earlier verification attempts")
    require(package.is_file() and blender.is_file(), "Release ZIP and Blender required")
    hosts = {}
    for name in NAMES:
        folder = jobs / name
        hosts[name] = read(folder / "host-request.json")
        require(hosts[name]["schema"] == "creator-photo-host-1"
            and not any((folder / item).exists() for item in ("started.json", "completion.json", "cancel.request", "host.log")),
            "Two fresh photo tasks required")
    require(len({host["document_id"] for host in hosts.values()}) == 1
        and len({host["job_id"] for host in hosts.values()}) == 2, "Two independent jobs in one document required")
    workspace.mkdir(parents=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    request = dict(root=str(root), jobs=str(jobs), zip=str(package), zip_sha256=sha(package), hosts=hosts)
    write(workspace / "verification-request.json", request)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for variable, name in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
            ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles"), ("TEMP", "tmp"), ("TMP", "tmp")):
        folder = workspace / name
        folder.mkdir(exist_ok=True)
        environment[variable] = str(folder)
    command = [str(blender), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
        "--python", str(Path(__file__).resolve()), "--", "--worker", "--workspace", str(workspace)]
    began, error, host_receipt, exit_code, completion = time.perf_counter(), None, None, None, None
    try:
        with (workspace / "blender.log").open("x", encoding="utf-8") as output:
            process = subprocess.run(command, cwd=workspace, env=environment, stdout=output,
                stderr=subprocess.STDOUT, timeout=900, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        exit_code = process.returncode
        host_receipt = read(workspace / "blender-receipt.json")
        require(exit_code == 0 and host_receipt["passed"], "Real Blender photo task checks failed")
        completion, _, _ = completed(jobs / "complete", hosts["complete"])
        require(sha(package) == request["zip_sha256"], "Release ZIP changed")
    except Exception as failure:
        error = dict(type=type(failure).__name__, message=str(failure), traceback=traceback.format_exc())
    outcome = dict(passed=error is None, error=error, command=command, blender_exit_code=exit_code,
        zip_sha256=request["zip_sha256"], host=host_receipt, completion=completion,
        elapsed_seconds=time.perf_counter()-began, gt_read=False, quality_score_calls=0,
        scope="Existing synthetic RGB integration replay; full calibrated-photo task, history and cancellation",
        manual_ui_validation=False, second_machine_validation=False)
    write(receipt, outcome)
    print("G3_PHOTO_JOBS", json.dumps(dict(passed=outcome["passed"], receipt=str(receipt), sha256=sha(receipt))))
    return 0 if outcome["passed"] else 1


def worker(workspace):
    import addon_utils
    import bpy

    request = read(workspace / "verification-request.json")
    root, jobs = Path(request["root"]), Path(request["jobs"])
    checks, host_reads = [], []
    outcome = dict(passed=False, checks=checks, blender=bpy.app.version_string)
    runtime, record_reads = None, False

    def audit(event, values):
        if record_reads and event == "open" and values and isinstance(values[0], (str, bytes)):
            host_reads.append(os.fsdecode(values[0]))

    sys.addaudithook(audit)
    try:
        require("creator_recon" not in sys.modules and sha(request["zip"]) == request["zip_sha256"], "Release differs")
        require(bpy.ops.preferences.addon_install(filepath=request["zip"], overwrite=False) == {"FINISHED"}, "Install failed")
        addon = addon_utils.enable("creator_recon", default_set=True)
        addon_root = (workspace / "scripts/addons/creator_recon").resolve()
        require(addon is not None and tuple(addon.bl_info["version"]) == (0, 3, 0)
            and Path(addon.__file__).resolve() == addon_root / "__init__.py", "Installed host differs")
        from creator_recon.bridge import job_runtime as runtime
        from creator_recon.importing import review

        scene = bpy.context.scene
        scene["creator_document_id"] = request["hosts"]["complete"]["document_id"]
        preferences = bpy.context.preferences.addons["creator_recon"].preferences
        preferences.core_python = str(root / "backends/da3/.venv/Scripts/python.exe")
        preferences.project_root = str(root)
        require(runtime.controller.status == "idle" and review.current_collection(scene) is None, "Host auto-started")

        def submit(name):
            nonlocal record_reads
            scene.creator_recon.prepared_job_folder = str(jobs / name)
            record_reads = True
            try:
                require(bpy.ops.creator.submit_offline_job() == {"FINISHED"}, "Submission failed: " + name)
            finally:
                record_reads = False

        def terminal():
            nonlocal record_reads
            deadline = time.monotonic() + 700
            while runtime.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
                record_reads = True
                try:
                    runtime.tick()
                finally:
                    record_reads = False
                if runtime.controller.status in ("running", "cancelling"):
                    time.sleep(.05)
            require(runtime.controller.status not in ("running", "cancelling"), "Task timeout")

        submit("complete")
        terminal()
        require(runtime.controller.ready and review.current_collection(scene) is None,
            "Photo task failed or auto-imported: " + str(runtime.controller.error))
        completion, result, payload = completed(jobs / "complete", request["hosts"]["complete"])
        require(bpy.ops.creator.import_job_result() == {"FINISHED"}, "Explicit photo import failed")
        collection = review.current_collection(scene)
        require(collection is not None and len(collection.objects) == 2, "Missing imported control/candidate")
        metadata = json.loads(collection["creator_review_metadata"])
        require(metadata["source_result_sha256"] == completion["result_sha256"]
            and metadata["gate_status"] == "UNASSESSED", "Imported metadata differs")
        for obj in collection.objects:
            item = payload[obj["creator_review_role"]]
            require(obj["creator_review_source_geometry_sha256"] == item["geometry_sha256"]
                and len(obj.data.edges) == len(item["segments"]), "Imported geometry differs")
        for mode in ("CANDIDATE", "CONTROL", "BOTH"):
            require(bpy.ops.creator.compare_saved_review(mode=mode) == {"FINISHED"}, "Comparison failed")
        checks.append("fresh_photo_compute_then_explicit_bound_import_and_comparison")
        outcome["result"] = dict(job_id=completion["job_id"], result_sha256=completion["result_sha256"],
            segments=len(result["segments"]), gate_status=metadata["gate_status"])
        saved = workspace / "photo-history.blend"
        require(bpy.ops.wm.save_as_mainfile(filepath=str(saved)) == {"FINISHED"}, "Save failed")
        require(bpy.ops.wm.open_mainfile(filepath=str(saved)) == {"FINISHED"}, "Reopen failed")
        scene = bpy.context.scene
        require(runtime.controller.status == "idle" and not runtime.controller.ready
            and review.current_collection(scene) is not None, "Reopen ownership or saved review differs")
        require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}, "Withdrawal after reopen failed")
        require(bpy.ops.creator.restore_photo_job() == {"FINISHED"}
            and runtime.controller.ready and runtime.controller._process is None
            and review.current_collection(scene) is None, "Explicit history restoration failed")
        require(bpy.ops.creator.import_job_result() == {"FINISHED"}, "Restored explicit import failed")
        require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}, "Restored withdrawal failed")
        checks.append("save_reopen_retains_geometry_but_requires_explicit_history_recovery_and_import")

        submit("cancel")
        owner = jobs / "cancel/owner.json"
        deadline = time.monotonic() + 30
        while not owner.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        require(owner.exists(), "No real cancellation worker owner")
        import _winapi

        pid = read(owner)["pid"]
        handle = _winapi.OpenProcess(0x00100000, False, pid)
        try:
            require(_winapi.WaitForSingleObject(handle, 0) == 258, "Cancellation worker already exited")
            require(bpy.ops.creator.cancel_offline_job() == {"FINISHED"}, "Cancellation operator failed")
            terminal()
            require(runtime.controller.status == "cancelled" and _winapi.WaitForSingleObject(handle, 10000) == 0,
                "Cancelled worker survived or did not cancel")
            require(not runtime.controller.ready and not bpy.ops.creator.import_job_result.poll(), "Cancelled task importable")
            try:
                runtime.controller.restore(jobs / "cancel", project_root=root,
                    document_id=runtime.document_identity(scene), context_token=runtime.context_token())
            except (ValueError, OSError):
                pass
            else:
                raise AssertionError("Cancelled task was restored")
            outcome["cancellation"] = dict(status="covered", worker_pid=pid, importable=False, restorable=False)
        finally:
            _winapi.CloseHandle(handle)
        require(not any(Path(path).name in ("request.json", "result.json", "review.json", "normal.json")
            or path.lower().endswith((".npy", ".npz")) for path in host_reads), "Submit/poll opened large task inputs")
        for name, loaded in list(sys.modules.items()):
            require(not any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN), "Core module loaded")
            if name == "creator_recon" or name.startswith("creator_recon."):
                require(Path(loaded.__file__).resolve().is_relative_to(addon_root), "Checkout/core loaded inside Blender")
        checks.append("real_running_photo_worker_cancelled_not_importable_or_restorable")
        checks.append("host_submit_poll_small_metadata_only_and_no_core_dependencies")
        outcome.update(passed=True, host_metadata_opens=len(host_reads))
    except Exception as failure:
        outcome["error"] = dict(type=type(failure).__name__, message=str(failure), traceback=traceback.format_exc())
    finally:
        if runtime is not None:
            runtime.controller.shutdown()
        write(workspace / "blender-receipt.json", outcome)
    if not outcome["passed"]:
        raise RuntimeError(outcome["error"]["message"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", required=True, type=Path)
    for argument in ("zip", "root", "jobs", "blender", "receipt"):
        parser.add_argument("--" + argument, type=Path)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    sys.dont_write_bytecode = True
    if arguments.worker:
        worker(arguments.workspace.resolve())
    else:
        require(all(getattr(arguments, name) is not None for name in ("zip", "root", "jobs", "blender", "receipt")),
            "Driver requires --zip --root --jobs --blender --receipt")
        raise SystemExit(driver(arguments))
