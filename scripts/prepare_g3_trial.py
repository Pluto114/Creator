"""Prepare an isolated 0.4.0 user trial; no preparation, model or scoring calls.

The only visible launch is an explicit --mode open. Existing trial files are
never rewritten by the launcher, and failed workspaces remain for inspection.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE_SHA256 = "8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b"
SAMPLE_ID = "plantstand01-504-rep00-fine-common-vs-base"
DIRECTORIES = {"BLENDER_USER_CONFIG": "config", "BLENDER_USER_SCRIPTS": "scripts",
    "BLENDER_USER_EXTENSIONS": "extensions", "BLENDER_USER_DATAFILES": "datafiles",
    "TEMP": "tmp", "TMP": "tmp"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def package_inventory(package):
    require(sha(package) == PACKAGE_SHA256, "Expected the frozen local 0.4.0 ZIP; package SHA differs")
    receipt = read(package.with_suffix(".build.json"))
    require(receipt.get("schema") == "g3-workbench-addon-build-1"
        and receipt.get("zip_sha256") == PACKAGE_SHA256 and receipt.get("example_count") == 32,
        "Package build receipt differs")
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == set(receipt["files"]), "ZIP inventory differs")
        for name in names:
            path, data = PurePosixPath(name), archive.read(name)
            require(not path.is_absolute() and ".." not in path.parts and path.parts[0] == "creator_recon"
                and "\\" not in name, "Unsafe ZIP member")
            require(receipt["files"][name] == dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()),
                "ZIP member differs: " + name)
        catalog = json.loads(archive.read("creator_recon/examples/catalog.json"))
        require(len(catalog["entries"]) == 32, "Expected 32 frozen examples")
        selected = [item for item in catalog["entries"] if item["id"] == SAMPLE_ID]
        require(len(selected) == 1, "The fixed trial example is absent")
    return receipt, selected[0]


def isolated_environment(workspace):
    environment = os.environ.copy()
    # Explicit paths replace inherited Blender user paths. The parent process and
    # user's ordinary Blender environment remain unchanged.
    for key in tuple(environment):
        if key.startswith("BLENDER_USER_") or key in ("PYTHONPATH", "PYTHONHOME"):
            environment.pop(key)
    for key, relative in DIRECTORIES.items():
        environment[key] = str(workspace / relative)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def verify_installed(workspace, inventory):
    base = workspace / "scripts/addons"
    for member, expected in inventory["files"].items():
        path = base / member
        require(path.is_file() and sha(path) == expected["sha256"], "Isolated installed member differs: " + member)
    installed = base / "creator_recon"
    require({p.relative_to(base).as_posix() for p in installed.rglob("*.py")}
        == {name for name in inventory["files"] if name.endswith(".py")}, "Installed Python inventory differs")


def background(request, stage):
    workspace = Path(request["workspace"])
    command = [request["blender"], "--background", "--disable-autoexec"]
    command += ["--factory-startup"] if stage == "prepare" else [str(workspace / "trial.blend")]
    command += ["--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
        "--worker", stage, "--workspace", str(workspace)]
    with (workspace / (stage + "-blender.log")).open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=workspace, env=isolated_environment(workspace),
            stdout=stream, stderr=subprocess.STDOUT, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
    receipt = read(workspace / (stage + "-receipt.json"))
    require(result.returncode == 0 and receipt["passed"], "Background " + stage + " failed; inspect trial logs")
    return receipt


def driver(args):
    paths = {key: str(getattr(args, key).resolve()) for key in ("root", "blender", "python", "zip", "manifest", "workspace")}
    root, workspace = Path(paths["root"]), Path(paths["workspace"])
    require(os.name == "nt", "This local trial launcher currently supports Windows")
    require((root / "reconstruction/pyproject.toml").is_file(), "Project root is unavailable")
    require(all(Path(paths[key]).is_file() for key in ("blender", "python", "zip", "manifest")),
        "Blender, Python, ZIP and manifest must be existing files; supply the corresponding path option")
    require(Path(paths["manifest"]).is_relative_to(root / "data/inputs"), "Manifest must be under project data/inputs")
    require(workspace.is_relative_to(root / ".runtime") and workspace != root / ".runtime",
        "Use a new dedicated trial workspace inside the project's .runtime directory")
    inventory, sample = package_inventory(Path(paths["zip"]))
    request = dict(schema="creator-user-trial-1", **paths, package_sha256=PACKAGE_SHA256,
        manifest_sha256=sha(paths["manifest"]), helper_sha256=sha(__file__), sample=sample,
        isolation={key: str(workspace / value) for key, value in DIRECTORIES.items()},
        sample_origin="Existing frozen synthetic example, not a new result from this trial")
    if workspace.exists():
        require(args.mode != "prepare", "Workspace already exists; use a new path, or -Open to reuse a verified trial")
        require(read(workspace / "trial-request.json") == request, "Existing workspace is not this verified trial")
        require(read(workspace / "trial-receipt.json")["passed"], "Existing trial did not pass; retain it and use a new path")
        verify_installed(workspace, inventory)
        require((workspace / "trial.blend").is_file() and (workspace / "config/userpref.blend").is_file(),
            "Trial or isolated preferences are unavailable")
    if args.mode == "plan":
        print(json.dumps(dict(mode="plan", writes_trial=False, visible_window=False, request=request), ensure_ascii=False, indent=2))
        return 0
    if not workspace.exists():
        workspace.mkdir(parents=True, exist_ok=False)
        for relative in set(DIRECTORIES.values()):
            (workspace / relative).mkdir()
        write(workspace / "trial-request.json", request)
        started, result = time.perf_counter(), dict(passed=False)
        try:
            result["prepared"] = background(request, "prepare")
            verify_installed(workspace, inventory)
            result["reopened"] = background(request, "reopen")
            result.update(passed=True, trial_sha256=sha(workspace / "trial.blend"),
                preferences_sha256=sha(workspace / "config/userpref.blend"))
        except Exception as error:
            result["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        result.update(elapsed_seconds=time.perf_counter()-started, package_sha256=PACKAGE_SHA256,
            sample=sample, existing_user_configuration_touched=False, model_calls=0, prepare_calls=0,
            compute_calls=0, GT_reads=0, score_calls=0, manual_user_experience=False, visible_window=False)
        write(workspace / "trial-receipt.json", result)
        require(result["passed"], "Trial preparation failed; preserve workspace and inspect trial-receipt.json")
    if args.mode == "open":
        # Reuse only after source verification. Do not rewrite the user's trial
        # blend or preferences; their subsequent edits belong to them.
        verify_installed(workspace, inventory)
        process = subprocess.Popen([request["blender"], "--disable-autoexec", str(workspace / "trial.blend")],
            cwd=workspace, env=isolated_environment(workspace), close_fds=True)
        print(json.dumps(dict(mode="open", pid=process.pid, workspace=str(workspace), visible_window=True)))
    else:
        print(json.dumps(dict(mode="prepared", passed=True, workspace=str(workspace),
            receipt=str(workspace / "trial-receipt.json"), visible_window=False), ensure_ascii=False))
    return 0


def worker(stage, workspace):
    import addon_utils
    import bpy

    request = read(workspace / "trial-request.json")
    outcome = dict(passed=False, stage=stage)
    try:
        for key, value in request["isolation"].items():
            require(Path(os.environ[key]).resolve() == Path(value), "Blender isolation path differs: " + key)
        require(Path(bpy.utils.user_resource("CONFIG")).resolve() == workspace / "config", "Config isolation failed")
        if stage == "prepare":
            require(bpy.ops.preferences.addon_install(filepath=request["zip"], overwrite=False) == {"FINISHED"},
                "Add-on installation failed")
            addon = addon_utils.enable("creator_recon", default_set=True)
        else:
            require(addon_utils.check("creator_recon") == (True, True), "Saved add-on enable state was not restored")
            import creator_recon as addon
        require(addon is not None and tuple(addon.bl_info["version"]) == (0, 4, 0), "Wrong add-on version")
        require(Path(addon.__file__).resolve().is_relative_to(workspace / "scripts/addons"), "Add-on came from outside trial")
        from creator_recon.bridge import catalog, job_runtime, photo_prepare_runtime
        from creator_recon.importing import review

        preferences = bpy.context.preferences.addons["creator_recon"].preferences
        scene = bpy.context.scene
        if stage == "prepare":
            preferences.project_root, preferences.core_python = request["root"], request["python"]
            scene.creator_recon.photo_manifest_path = request["manifest"]
            scene.creator_recon.photo_fraction = "0.005"
            scene.creator_recon.acceptance_sample = SAMPLE_ID
            for obj in list(scene.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            require(bpy.ops.creator.import_acceptance_sample() == {"FINISHED"}, "Frozen example import failed")
            collection = review.current_collection(scene)
            vertices = [obj.matrix_world @ v.co for obj in collection.objects for v in obj.data.vertices]
            from mathutils import Vector
            center = sum(vertices, Vector()) / len(vertices)
            extent = max((v-center).length for v in vertices)
            for screen in bpy.data.screens:
                for area in screen.areas:
                    if area.type == "VIEW_3D":
                        area.spaces.active.show_region_ui = True
                        area.spaces.active.region_3d.view_location = center
                        area.spaces.active.region_3d.view_distance = max(0.1, extent * 3)
                        area.spaces.active.overlay.show_floor = False
            bpy.context.preferences.filepaths.save_version = 0
            require(bpy.ops.wm.save_userpref() == {"FINISHED"}, "Isolated preferences save failed")
            require(bpy.ops.wm.save_as_mainfile(filepath=str(workspace / "trial.blend")) == {"FINISHED"}, "Trial save failed")
        require(preferences.project_root == request["root"] and preferences.core_python == request["python"],
            "Saved preferences differ")
        require(scene.creator_recon.photo_manifest_path == request["manifest"]
            and scene.creator_recon.photo_fraction == "0.005"
            and scene.creator_recon.acceptance_sample == SAMPLE_ID, "Saved trial input controls differ")
        require(len(catalog.load_catalog()["entries"]) == 32, "Frozen catalog inventory differs")
        collection = review.current_collection(scene)
        require(collection is not None and collection["creator_review_file_sha256"] == request["sample"]["sha256"],
            "Saved comparison differs from selected frozen example")
        require(job_runtime.controller.status == "idle" and photo_prepare_runtime.controller.status == "idle"
            and job_runtime.controller._process is None and photo_prepare_runtime.controller._process is None
            and not scene.creator_recon.prepared_job_folder and not scene.get("creator_document_id"),
            "Trial unexpectedly prepared or started a photo task")
        require(not any(name in sys.modules for name in ("torch", "depth_anything_3", "creator_eval", "pydantic")),
            "External model/core dependencies loaded in Blender")
        outcome.update(passed=True, blender=bpy.app.version_string, addon_version=list(addon.bl_info["version"]),
            addon_path=addon.__file__, project_root=preferences.project_root, core_python=preferences.core_python,
            manifest=scene.creator_recon.photo_manifest_path, sample_id=SAMPLE_ID, sample_count=32,
            example_objects=len(collection.objects), preparation_state=photo_prepare_runtime.controller.status,
            computation_state=job_runtime.controller.status, prepared_task_folder=scene.creator_recon.prepared_job_folder,
            model_calls=0, prepare_calls=0, compute_calls=0, GT_reads=0, score_calls=0,
            manual_user_experience=False, mouse_UI_validation=False)
    except Exception as error:
        outcome["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    write(workspace / (stage + "-receipt.json"), outcome)
    require(outcome["passed"], outcome.get("error", {}).get("message", "Trial worker failed"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "prepare", "open"), default="plan")
    parser.add_argument("--worker", choices=("prepare", "reopen"))
    parser.add_argument("--workspace", type=Path, required=True)
    for name in ("root", "blender", "python", "zip", "manifest"):
        parser.add_argument("--" + name, type=Path)
    parsed = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if parsed.worker:
        worker(parsed.worker, parsed.workspace.resolve())
    else:
        require(all(getattr(parsed, name) is not None for name in ("root", "blender", "python", "zip", "manifest")),
            "Root, Blender, Python, package and manifest paths are required")
        raise SystemExit(driver(parsed))
