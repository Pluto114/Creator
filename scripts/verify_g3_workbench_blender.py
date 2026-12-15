"""Exercise the isolated workbench from an unconfigured desktop environment.

One real model run verifies the new environment launcher. No GT, previous
normal, quality scoring, or historical result comparison is used.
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

CACHE_KEYS = ("TEMP", "TMP", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "PIP_CACHE_DIR",
    "HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH",
    "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "IMAGEIO_USERDIR", "IPYTHONDIR",
    "JUPYTER_CONFIG_DIR", "PRE_COMMIT_HOME", "NUMBA_CACHE_DIR", "PYTHONHASHSEED", "PYTHONPATH")


def require(value, message):
    if not value:
        raise AssertionError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def driver(args):
    root, workspace, package = (getattr(args, key).resolve() for key in ("root", "workspace", "zip"))
    require(not workspace.exists() and not args.receipt.exists(), "Use a new verification directory")
    workspace.mkdir(parents=True)
    environment = os.environ.copy()
    for name in CACHE_KEYS:
        environment.pop(name, None)
    for key, folder in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
            ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles"),
            ("TEMP", "tmp"), ("TMP", "tmp")):
        path = workspace / folder
        path.mkdir(exist_ok=True)
        environment[key] = str(path)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    write(workspace / "verification-request.json", dict(root=str(root), package=str(package),
        package_sha256=sha(package), manifest=str(args.manifest.resolve())))
    command = [str(args.blender.resolve()), "--background", "--factory-startup", "--disable-autoexec",
        "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--worker",
        "--workspace", str(workspace)]
    started, error, receipt = time.perf_counter(), None, None
    try:
        with (workspace / "blender.log").open("x", encoding="utf-8") as stream:
            process = subprocess.run(command, cwd=workspace, env=environment, stdout=stream,
                stderr=subprocess.STDOUT, timeout=900, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        receipt = read(workspace / "blender-receipt.json")
        require(process.returncode == 0 and receipt["passed"], "Workbench host verification failed")
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
    result = dict(passed=error is None, error=error, host=receipt,
        elapsed_seconds=time.perf_counter()-started, package_sha256=sha(package),
        inherited_project_environment=False, cleared_cache_keys=list(CACHE_KEYS),
        scope="Single existing-synthetic integration replay; workbench preparation and editable-copy lifecycle",
        manual_user_experience=False, mouse_UI_validation=False, second_machine_validation=False,
        GT_reads=0, quality_scoring_calls=0)
    write(args.receipt, result)
    print(json.dumps(dict(passed=result["passed"], receipt=str(args.receipt), sha256=sha(args.receipt))))
    return 0 if result["passed"] else 1


def worker(workspace):
    import addon_utils
    import bpy

    request = read(workspace / "verification-request.json")
    root = Path(request["root"])
    checks, outcome, runtime, prep = [], {}, None, None
    try:
        require(not os.environ.get("HF_HOME") and not os.environ.get("PYTHONHASHSEED"),
            "Host inherited project settings unexpectedly")
        require(sha(request["package"]) == request["package_sha256"], "ZIP changed")
        require(bpy.ops.preferences.addon_install(filepath=request["package"], overwrite=False) == {"FINISHED"},
            "Installation failed")
        addon = addon_utils.enable("creator_recon", default_set=True)
        require(addon is not None and tuple(addon.bl_info["version"]) == (0, 4, 0), "Wrong host version")
        from creator_recon.bridge import job_runtime as runtime
        from creator_recon.bridge import photo_prepare_runtime as prep
        from creator_recon.importing import review

        scene = bpy.context.scene
        preferences = bpy.context.preferences.addons["creator_recon"].preferences
        preferences.core_python = str(root / "backends/da3/.venv/Scripts/python.exe")
        preferences.project_root = str(root)
        scene.creator_recon.photo_manifest_path = request["manifest"]
        scene.creator_recon.photo_fraction = "0.005"
        require(not scene.get("creator_document_id"), "Document ID should initially be absent")

        def await_preparation():
            deadline = time.monotonic() + 90
            while prep.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
                prep.tick()
                time.sleep(.05)
            require(prep.controller.status not in ("running", "cancelling"), "Preparation timeout")

        require(bpy.ops.creator.prepare_photo_manifest() == {"FINISHED"}, "Prepare operator failed")
        await_preparation()
        require(prep.controller.ready, "Preparation failed: " + str(prep.controller.error))
        folder = Path(scene.creator_recon.prepared_job_folder)
        operation = Path(prep.controller.folder)
        host = read(folder / "host-request.json")
        require(host["document_id"] == scene["creator_document_id"], "Automatic document binding differs")
        require(not (folder / "started.json").exists() and runtime.controller.status == "idle"
            and review.current_collection(scene) is None, "Preparation started computation or imported")
        outcome["prepared"] = dict(folder=str(folder), operation=str(operation), **host)
        checks.append("desktop_environment_manifest_preparation_auto_document_no_compute")
        require(bpy.ops.creator.submit_offline_job() == {"FINISHED"}, "Compute submission failed")
        deadline = time.monotonic() + 700
        while runtime.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
            runtime.tick()
            time.sleep(.05)
        require(runtime.controller.ready, "Compute failed: " + str(runtime.controller.error))
        completion = read(folder / "completion.json")
        require(completion["state"] == "complete" and completion["exit_code"] == 0, "Bad completion")
        require(bpy.ops.creator.import_job_result() == {"FINISHED"}, "Explicit import failed")
        collection = review.current_collection(scene)
        candidate = next(obj for obj in collection.objects if obj.get("creator_review_role") == "candidate")
        require(len(candidate.data.edges) > 0, "Integration example has no candidate")
        existing = set(bpy.data.objects)
        require(bpy.ops.creator.accept_candidate_copy() == {"FINISHED"}, "Accept candidate failed")
        copies = set(bpy.data.objects) - existing
        require(len(copies) == 1, "Expected exactly one working copy")
        accepted = copies.pop()
        require(accepted.data != candidate.data and not accepted.get(review.OWNER)
            and len(accepted.data.edges) == len(candidate.data.edges), "Working copy shares data or ownership")
        accepted_name = accepted.name
        accepted.data.vertices[0].co.x += .01
        accepted_hash = review.geometry_digest(accepted)
        count = len(bpy.data.objects)
        require(bpy.ops.creator.accept_candidate_copy() == {"FINISHED"}
            and len(bpy.data.objects) == count and review.geometry_digest(accepted) == accepted_hash,
            "Repeated accept overwrote or duplicated the edited copy")
        require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}
            and accepted.name in bpy.data.objects and review.geometry_digest(accepted) == accepted_hash,
            "Withdrawal lost the accepted editable version")
        saved = workspace / "workbench-accepted.blend"
        require(bpy.ops.wm.save_as_mainfile(filepath=str(saved)) == {"FINISHED"}, "Save failed")
        require(bpy.ops.wm.open_mainfile(filepath=str(saved)) == {"FINISHED"}, "Reopen failed")
        scene = bpy.context.scene
        require(accepted_name in bpy.data.objects
            and review.geometry_digest(bpy.data.objects[accepted_name]) == accepted_hash,
            "Reopen lost edited accepted geometry")
        require(bpy.ops.creator.restore_photo_job() == {"FINISHED"}, "Completed history recovery failed")
        require(bpy.ops.creator.import_job_result() == {"FINISHED"}, "Reimport after acceptance failed")
        require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}
            and review.geometry_digest(bpy.data.objects[accepted_name]) == accepted_hash,
            "Later comparison overwrote the accepted version")
        checks.append("fresh_full_compute_explicit_import_accept_edit_withdraw_save_reopen_recover")
        outcome["completion"] = completion
        outcome["accepted"] = dict(name=accepted_name, geometry_sha256=accepted_hash,
            independent_mesh=True, preserved_after_withdraw_and_reopen=True)

        # Start a new operation and actually cancel the owned prepare process.
        require(bpy.ops.creator.prepare_photo_manifest() == {"FINISHED"}, "Second preparation failed")
        cancel_operation = str(prep.controller.folder)
        require(bpy.ops.creator.cancel_photo_prepare() == {"FINISHED"}, "Preparation cancel failed")
        await_preparation()
        require(not prep.controller.ready and prep.controller.status == "cancelled", "Cancelled prepare became ready")
        checks.append("separate_preparation_cancel_not_ready")
        outcome["cancelled_preparation"] = dict(folder=cancel_operation, state=prep.controller.status)
        require(not os.environ.get("HF_HOME") and not os.environ.get("PYTHONHASHSEED"),
            "Launcher changed the Blender environment")
        for name in ("torch", "creator_eval", "depth_anything_3", "pydantic"):
            require(name not in sys.modules, "Core/model dependency loaded inside Blender")
        outcome.update(passed=True, checks=checks, Blender=bpy.app.version_string)
    except Exception as exc:
        outcome.update(passed=False, checks=checks,
            error=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
    finally:
        if prep is not None:
            prep.controller.shutdown()
        if runtime is not None:
            runtime.controller.shutdown()
        write(workspace / "blender-receipt.json", outcome)
    if not outcome["passed"]:
        raise RuntimeError(outcome["error"]["message"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--workspace", type=Path, required=True)
    for key in ("root", "zip", "manifest", "blender", "receipt"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if args.worker:
        worker(args.workspace.resolve())
    else:
        require(all(getattr(args, key) is not None for key in ("root", "zip", "manifest", "blender", "receipt")),
            "Driver arguments required")
        raise SystemExit(driver(args))
