"""Run two saved-input jobs and one cancellation through an isolated release ZIP.

Only the stdlib driver reads the sealed normal, after Blender exits and both
completion receipts verify. This checks the saved-input tail, not reconstruction
from photographs or G2 quality. Every attempt preserves its own artifacts.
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

NAMES = ("admitted", "passthrough", "cancel")
FORBIDDEN = ("torch", "pydantic", "pydantic_core", "creator_eval", "depth_anything_3")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def completed(folder, host):
    completion, ready = read(folder / "completion.json"), read(folder / "ready.json")
    identities = {key: host[key] for key in ("job_id", "document_id", "request_sha256")}
    require(completion.get("state") == "complete" and completion.get("exit_code") == 0
        and completion.get("error") is None and not (folder / "cancel.request").exists(), "Task did not complete cleanly")
    require(all(completion.get(key) == value for key, value in identities.items())
        and sha(folder / "request.json") == host["request_sha256"], "Completion/request identity differs")
    hashes = {name + "_sha256": sha(folder / (name + ".json")) for name in ("result", "review")}
    require(ready == dict(identities, **hashes)
        and all(completion.get(key) == value for key, value in hashes.items()), "Completed output binding differs")
    result, payload = read(folder / "result.json"), read(folder / "review.json")
    require(payload["schema"] == "creator-live-review-1" and payload["run_id"] == host["job_id"]
        and payload["document_id"] == host["document_id"] and payload["source_result_sha256"] == hashes["result_sha256"],
        "Live review is detached from its completed result")
    require(payload["gate_status"] == "UNASSESSED" and payload["research_status"] == "G2_NOT_ACCEPTED_RESEARCH_ONLY"
        and "acceptance_scope" not in payload and "source_normal_sha256" not in payload,
        "Live task inherited saved-sample acceptance")
    require(payload["candidate"]["segments"] == result["segments"], "Live candidate differs from computed result")
    for role in ("candidate", "control"):
        require(canonical(payload[role]["segments"]) == payload[role]["geometry_sha256"], "Live geometry hash differs")
    return completion, result, payload


def compare_fields(actual, expected, path="$", differences=None):
    differences = [] if differences is None else differences
    if len(differences) >= 12:
        return differences
    if type(actual) is not type(expected):
        differences.append(path + ": type")
    elif isinstance(actual, dict):
        if actual.keys() != expected.keys():
            differences.append(path + ": keys")
        for key in sorted(actual.keys() & expected.keys()):
            compare_fields(actual[key], expected[key], path + "." + key, differences)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            differences.append(path + ": length")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare_fields(left, right, path + "[" + str(index) + "]", differences)
    elif actual != expected:
        differences.append(path + ": value")
    return differences


def driver(args):
    workspace, receipt = args.workspace.resolve(), args.receipt.resolve()
    root, jobs, package, blender = (getattr(args, key).resolve() for key in ("root", "jobs", "zip", "blender"))
    require(all(path.drive.lower() == "d:" for path in (workspace, receipt, root, jobs, package, blender)), "All paths must stay on D:")
    require(not workspace.exists() and not receipt.exists(), "Preserve earlier attempts")
    require(all(path.is_file() for path in (package, blender)), "Release ZIP and Blender required")
    hosts, preparations = {}, {}
    for name in NAMES:
        folder = jobs / name
        hosts[name] = read(folder / "host-request.json")
        preparations[name] = sha(folder / "preparation.json")
        require(hosts[name]["schema"] == "creator-offline-axis-host-1"
            and not any((folder / item).exists() for item in ("started.json", "completion.json", "cancel.request", "host.log")),
            "Exactly three fresh unified-axis tasks required")
    require(len({host["document_id"] for host in hosts.values()}) == 1
        and len({host["job_id"] for host in hosts.values()}) == 3, "Tasks require one document and three independent identities")
    workspace.mkdir(parents=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    request = dict(root=str(root), jobs=str(jobs), zip=str(package), zip_sha256=sha(package),
        hosts=hosts, preparation_sha256=preparations)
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
    began, comparisons, error, host_receipt, exit_code = time.perf_counter(), [], None, None, None
    try:
        with (workspace / "blender.log").open("x", encoding="utf-8") as output:
            process = subprocess.run(command, cwd=workspace, env=environment, stdout=output,
                stderr=subprocess.STDOUT, timeout=180, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        exit_code = process.returncode
        host_receipt = read(workspace / "blender-receipt.json")
        require(exit_code == 0 and host_receipt["passed"], "Real Blender task checks failed")
        verified = {name: completed(jobs / name, hosts[name]) for name in NAMES[:2]}
        # The sealed final graphs first become readable after both receipts verify.
        normals = {}
        for name in NAMES[:2]:
            folder = jobs / name
            require(sha(folder / "preparation.json") == preparations[name], "Preparation provenance changed")
            preparation = read(folder / "preparation.json")
            completion, result, payload = verified[name]
            prepared = read(folder / "request.json")
            fingerprint = canonical(preparation["provenance"])
            require(fingerprint == preparation["provenance_sha256"]
                and "provenance=" + fingerprint in prepared["row_key"]
                and preparation["request_sha256"] == hosts[name]["request_sha256"],
                "Outer preparation provenance is not request-bound")
            require(payload["row_key"] == prepared["row_key"]
                and preparation["source_normal_sha256"] in payload["row_key"]
                and preparation["track"] in payload["row_key"], "Live row provenance is not request-bound")
            require(prepared["route"] == ("admitted_seed" if name == "admitted" else "passthrough"), "Prepared route differs")
            run_id = preparation["source_run_id"]
            require(isinstance(run_id, str) and Path(run_id).name == run_id, "Normal run identity must be a directory name")
            field = {"strategy": "rows", "parent": "parent_rows"}[preparation["track"]]
            require(preparation["normal_field"] == field, "Track/normal field mapping differs")
            normal_path = root / ".runtime/experiments" / run_id / "normal.json"
            if run_id not in normals:
                normals[run_id] = (sha(normal_path), read(normal_path))
            normal_sha, normal = normals[run_id]
            require(normal_sha == preparation["source_normal_sha256"] and normal["run_id"] == run_id
                and normal["plan_sha256"] == preparation["source_plan_sha256"], "Sealed normal provenance differs")
            identity = preparation["row_identity"]
            matching = [row for row in normal[field] if [row[key] for key in
                ("process_res", "repeat", "case_id", "variant", "fraction")] == identity]
            require(len(matching) == 1, "Exactly one sealed reference row required")
            reference = matching[0]["graph"]
            differences = compare_fields(result, reference)
            item = dict(name=name, track=preparation["track"], row_identity=identity, source_normal_sha256=normal_sha,
                result_sha256=completion["result_sha256"], result_graph_sha256=canonical(result),
                reference_graph_sha256=canonical(reference), differing_paths=differences,
                outer_preparation_provenance_sha256=fingerprint,
                exact=not differences and canonical(result) == canonical(reference))
            comparisons.append(item)
            require(item["exact"], "Computed graph differs from sealed final: " + name)
        require(sha(package) == request["zip_sha256"], "Release ZIP changed")
    except Exception as failure:
        error = dict(type=type(failure).__name__, message=str(failure), traceback=traceback.format_exc())
    covered = bool(host_receipt and host_receipt.get("cancellation", {}).get("status") == "covered")
    status = "failed" if error else "passed" if covered else "not_covered"
    outcome = dict(passed=status == "passed", status=status, error=error, command=command, blender_exit_code=exit_code,
        zip_sha256=request["zip_sha256"], host=host_receipt, comparisons=comparisons,
        elapsed_seconds=time.perf_counter()-began, normal_read_stage="driver_after_blender_and_both_completions",
        scope="Saved-input source-aware unified tail only; no models, quality reevaluation or photo reconstruction",
        manual_ui_validation=False)
    write(receipt, outcome)
    print("G3_SOURCE_AWARE_JOBS", json.dumps(dict(status=status, receipt=str(receipt), sha256=sha(receipt))))
    return 0 if status == "passed" else 2 if status == "not_covered" else 1


def worker(workspace):
    import addon_utils
    import bpy

    request = read(workspace / "verification-request.json")
    root, jobs = Path(request["root"]), Path(request["jobs"])
    checks, results, host_reads = [], {}, []
    record_reads = False
    outcome = dict(passed=False, checks=checks, results=results, blender=bpy.app.version_string)

    def audit(event, values):
        if record_reads and event == "open" and values and isinstance(values[0], (str, bytes)):
            host_reads.append(os.fsdecode(values[0]))

    sys.addaudithook(audit)
    runtime = None
    try:
        require("creator_recon" not in sys.modules and sha(request["zip"]) == request["zip_sha256"], "Isolated release identity differs")
        require(bpy.ops.preferences.addon_install(filepath=request["zip"], overwrite=False) == {"FINISHED"}, "ZIP installation failed")
        addon = addon_utils.enable("creator_recon", default_set=True)
        addon_root = (workspace / "scripts/addons/creator_recon").resolve()
        require(addon is not None and tuple(addon.bl_info["version"]) == (0, 2, 0)
            and Path(addon.__file__).resolve() == addon_root / "__init__.py", "Installed release differs")
        from creator_recon.bridge import job_runtime as runtime
        from creator_recon.importing import review

        scene = bpy.context.scene
        scene["creator_document_id"] = request["hosts"]["admitted"]["document_id"]
        preferences = bpy.context.preferences.addons["creator_recon"].preferences
        preferences.core_python = str(root / "backends/da3/.venv/Scripts/python.exe")
        preferences.project_root = str(root)
        require(runtime.controller.status == "idle" and review.current_collection(scene) is None, "Add-on started a task automatically")

        def submit(name):
            nonlocal record_reads
            scene.creator_recon.prepared_job_folder = str(jobs / name)
            record_reads = True
            try:
                require(bpy.ops.creator.submit_offline_job() == {"FINISHED"}, "Task submission failed: " + name)
            finally:
                record_reads = False

        def terminal():
            nonlocal record_reads
            deadline = time.monotonic() + 60
            while runtime.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
                record_reads = True
                try:
                    runtime.tick()
                finally:
                    record_reads = False
                if runtime.controller.status in ("running", "cancelling"):
                    time.sleep(.02)
            require(runtime.controller.status not in ("running", "cancelling"), "Task timeout")

        for name in NAMES[:2]:
            submit(name)
            terminal()
            require(runtime.controller.ready and review.current_collection(scene) is None,
                "Task failed or imported automatically: " + str(runtime.controller.error))
            completion, result, payload = completed(jobs / name, request["hosts"][name])
            live = result["live_seed_axis"]
            calls = live["seed_axis_fit_calls"]
            require(type(calls) is int and (calls > 0 if name == "admitted" else calls == 0)
                and live["cached_seed_candidates"] is False, "Actual child fit receipt does not match the selected route")
            require(bpy.ops.creator.import_job_result() == {"FINISHED"}, "Explicit live import failed")
            collection = review.current_collection(scene)
            require(collection is not None and len(collection.objects) == 2, "Candidate/control were not imported")
            metadata = json.loads(collection["creator_review_metadata"])
            for key in ("schema", "run_id", "row_key", "document_id", "source_result_sha256", "gate_status", "research_status"):
                require(metadata[key] == payload[key], "Imported live provenance differs: " + key)
            require("acceptance_scope" not in metadata and "source_normal_sha256" not in metadata, "Live import inherited acceptance scope")
            for obj in collection.objects:
                item = payload[obj["creator_review_role"]]
                require(obj["creator_review_source_geometry_sha256"] == item["geometry_sha256"]
                    and len(obj.data.edges) == len(item["segments"])
                    and len(obj.data.vertices) == 2 * len(item["segments"]), "Imported live geometry differs")
            require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}
                and review.current_collection(scene) is None, "Live review withdrawal failed")
            results[name] = dict(job_id=completion["job_id"], result_sha256=completion["result_sha256"],
                seed_axis_fit_calls=calls, seed_status=live["seed_status"], gate_status=metadata["gate_status"])
        checks.append("two_real_tail_jobs_completed_without_auto_import_then_explicit_bound_import")

        submit("cancel")
        owner = jobs / "cancel/owner.json"
        deadline = time.monotonic() + 20
        while not owner.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        require(owner.exists(), "No real cancellation worker owner")
        import _winapi

        pid = read(owner)["pid"]
        cancellation = dict(status="not_covered", worker_pid=pid, reason="Worker completed before cancellation")
        outcome["cancellation"] = cancellation
        try:
            handle = _winapi.OpenProcess(0x00100000, False, pid)
        except OSError as failure:
            handle = None
            cancellation["reason"] = "Worker handle unavailable: " + str(failure)
        try:
            if handle is not None and _winapi.WaitForSingleObject(handle, 0) == 258:
                require(bpy.ops.creator.cancel_offline_job() == {"FINISHED"}, "Cancel operator failed")
                terminal()
                if runtime.controller.status == "cancelled":
                    require(_winapi.WaitForSingleObject(handle, 10000) == 0, "Cancelled worker survived")
                    require(not runtime.controller.ready and not bpy.ops.creator.import_job_result.poll()
                        and review.current_collection(scene) is None, "Cancelled task became importable")
                    cancellation.update(status="covered", reason=None, importable=False)
            if cancellation["status"] != "covered":
                terminal()
                require(runtime.controller.status == "complete", "Cancellation did not terminate cleanly: " + runtime.controller.status)
        finally:
            if handle is not None:
                _winapi.CloseHandle(handle)
        require(not any(Path(path).name in ("request.json", "result.json", "review.json", "normal.json")
            or path.lower().endswith((".npy", ".npz")) for path in host_reads), "Host submit/poll opened reconstruction data")
        for name, module in list(sys.modules.items()):
            require(not any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN), "Heavy/core module loaded: " + name)
            if name == "creator_recon" or name.startswith("creator_recon."):
                require(Path(module.__file__).resolve().is_relative_to(addon_root), "Checkout/core loaded in Blender: " + name)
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
