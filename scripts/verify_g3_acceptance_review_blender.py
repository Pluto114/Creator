"""Directed real-ZIP acceptance-review verification in two isolated Blender processes.

The driver only consumes a release ZIP and a real legacy review JSON. Blender
imports bundled saved geometry; no GT, evaluation file, core model or G2 task
is opened. Every attempt requires a fresh workspace and receipt path.
"""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path, PurePosixPath

VERSION = (0, 2, 0)
CASES = ("coatstand01", "plantstand01")
METADATA_FIELDS = (
    "schema", "run_id", "row_key", "control_label", "coordinate_space", "research_status", "gate_status",
    "source_normal_sha256", "source_decision_sha256", "source_evaluation_sha256",
    "case_id", "process_res", "repeat", "fraction", "representation", "comparison",
    "acceptance_scope", "scope_applies_to_configuration",
)
FORBIDDEN_MODULES = ("torch", "pydantic", "pydantic_core", "creator_eval", "depth_anything_3")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_zip(path):
    with zipfile.ZipFile(path) as archive:
        names = set()
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            require(not name.is_absolute() and ".." not in name.parts and "\\" not in item.filename
                and name.parts and name.parts[0] == "creator_recon", "ZIP member outside add-on package")
            require(not stat.S_ISLNK(item.external_attr >> 16), "ZIP symlink is not an isolated add-on file")
            require(item.filename not in names, "Duplicate ZIP entry")
            names.add(item.filename)
        require("creator_recon/__init__.py" in names and "creator_recon/examples/catalog.json" in names,
                "ZIP must contain the real add-on and bundled catalog")
        require(archive.testzip() is None, "ZIP integrity check failed")


def driver(arguments):
    workspace, receipt = arguments.workspace.resolve(), arguments.receipt.resolve()
    require(workspace.drive.lower() == "d:" and receipt.drive.lower() == "d:", "Verification artifacts must stay on D:")
    require(not workspace.exists() and not receipt.exists(), "Preserve earlier verification attempts")
    package, legacy, blender = arguments.zip.resolve(), arguments.legacy_sample.resolve(), arguments.blender.resolve()
    require(all(path.is_file() for path in (package, legacy, blender)), "Real ZIP, legacy review and Blender executable required")
    check_zip(package)
    workspace.mkdir(parents=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    request = dict(zip=str(package), zip_sha256=sha256(package), legacy_sample=str(legacy),
        legacy_sha256=sha256(legacy), blender=str(blender), expected_addon_version=list(VERSION),
        workspace=str(workspace), blend=str(workspace / "acceptance-review.blend"))
    write_new(workspace / "verification-request.json", request)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, directory in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                           ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles"),
                           ("TEMP", "temporary"), ("TMP", "temporary")):
        folder = workspace / directory
        folder.mkdir(exist_ok=True)
        environment[key] = str(folder)
    began, phases, commands, error = time.perf_counter(), [], [], None
    try:
        for phase in ("save", "reopen"):
            command = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
                "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
                "--worker-phase", phase, "--workspace", str(workspace)]
            before = time.perf_counter()
            with (workspace / (phase+".log")).open("x", encoding="utf-8") as output:
                process = subprocess.run(command, cwd=workspace, env=environment,
                    stdout=output, stderr=subprocess.STDOUT, check=False, timeout=180,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            commands.append(dict(phase=phase, command=command, exit_code=process.returncode,
                elapsed_seconds=time.perf_counter()-before, log=str(workspace / (phase+".log"))))
            phase_path = workspace / (phase+"-receipt.json")
            if phase_path.is_file():
                phases.append(read_json(phase_path))
            require(process.returncode == 0 and phases and phases[-1]["phase"] == phase
                    and phases[-1]["passed"], "Blender phase failed: " + phase)
        require(sha256(package) == request["zip_sha256"] and sha256(legacy) == request["legacy_sha256"],
                "ZIP or legacy source changed during verification")
    except Exception as failure:
        error = dict(type=type(failure).__name__, message=str(failure))
    result = dict(passed=error is None, addon_version=list(VERSION),
        zip=str(package), zip_sha256=request["zip_sha256"], legacy_sample_sha256=request["legacy_sha256"],
        workspace=str(workspace), blend=request["blend"], phases=phases, commands=commands,
        error=error, elapsed_seconds=time.perf_counter()-began, fresh_blender_processes=len(commands),
        new_model_calls=0 if error is None else None, g2_rerun=False if error is None else None,
        manual_ui_validation=False,
        scope="Real bundled saved-result import/compare/withdraw/edit/save/reopen; no reconstruction or quality reevaluation.")
    write_new(receipt, result)
    print("G3_ACCEPTANCE_REVIEW", json.dumps(dict(passed=result["passed"], receipt=str(receipt),
        sha256=sha256(receipt), fresh_blender_processes=len(commands), error=error)))
    return 0 if result["passed"] else 1


def worker(phase, workspace):
    import addon_utils
    import bpy

    sys.dont_write_bytecode = True
    request = read_json(workspace / "verification-request.json")
    checks, imported, spawned = [], [], []
    outcome = dict(phase=phase, passed=False, checks=checks, imported_samples=imported,
        blender=bpy.app.version_string, automatic_job_starts=0, manual_ui_validation=False)

    def no_process(event, values):
        if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn"):
            spawned.append(event)
            raise RuntimeError("Saved-review verification must not start external tasks")

    try:
        package, legacy = Path(request["zip"]), Path(request["legacy_sample"])
        require(sha256(package) == request["zip_sha256"] and sha256(legacy) == request["legacy_sha256"], "Bound input changed")
        require("creator_recon" not in sys.modules, "Add-on was loaded before isolated installation")
        if phase == "save":
            require(bpy.ops.preferences.addon_install(filepath=str(package), overwrite=False) == {"FINISHED"},
                    "Real ZIP installation failed")
        sys.addaudithook(no_process)
        addon = addon_utils.enable("creator_recon", default_set=True)
        require(addon is not None and tuple(addon.bl_info["version"]) == VERSION, "Installed version is not 0.2.0")
        addon_root = (workspace / "scripts/addons/creator_recon").resolve()
        require(Path(addon.__file__).resolve() == addon_root / "__init__.py", "Loaded checkout or non-isolated add-on")
        from creator_recon.bridge import job_runtime
        from creator_recon.importing import review

        def idle_and_isolated():
            controller = job_runtime.controller
            require(controller.status == "idle" and controller._process is None and controller.folder is None,
                    "Saved review started or retained a reconstruction job")
            require(not bpy.app.timers.is_registered(job_runtime.tick) and not spawned, "Unexpected job timer/process")
            forbidden = [name for name in sys.modules if any(name == prefix or name.startswith(prefix+".") for prefix in FORBIDDEN_MODULES)]
            require(not forbidden, "Heavy/core dependency loaded: " + ",".join(forbidden))
            for name, module in list(sys.modules.items()):
                if name == "creator_recon" or name.startswith("creator_recon."):
                    path = getattr(module, "__file__", None)
                    require(path is not None and Path(path).resolve().is_relative_to(addon_root), "Core/checkout module loaded: " + name)

        idle_and_isolated()
        checks.append("real_zip_install_or_reload_from_isolated_addons")
        catalog_path = addon_root / "examples/catalog.json"
        catalog = read_json(catalog_path)
        choices = []
        for entry in catalog["entries"]:
            require(Path(entry["path"]).name == entry["path"], "Catalog sample must be a bundled filename")
            path = addon_root / "examples" / entry["path"]
            require(sha256(path) == entry["sha256"], "Bundled sample checksum differs")
            payload = read_json(path)
            require(payload["schema"] == "creator-acceptance-review-1", "Catalog contains a different sample schema")
            choices.append(dict(entry=entry, path=path, payload=payload))

        def select(case, resolution, representation, comparison):
            matching = [item for item in choices if all(item["payload"][key] == value for key, value in (
                ("case_id", case), ("process_res", resolution), ("repeat", 0), ("fraction", .0025),
                ("representation", representation), ("comparison", comparison)))]
            require(len(matching) == 1, "Expected one fixed representative bundled sample")
            return matching[0]

        selected = [select(case, 504, representation, comparison) for case in CASES
                    for representation, comparison in (("common", "base"), ("native", "parent"))]
        sensitivity = [select(case, 756, "common", "base") for case in CASES]

        def inspect_import(item):
            scene = bpy.context.scene
            scene.creator_recon.acceptance_sample = item["entry"]["id"]
            require(bpy.ops.creator.import_acceptance_sample() == {"FINISHED"}, "Bundled sample operator failed")
            collection = review.current_collection(scene)
            require(collection is not None and len(collection.objects) == 2, "Candidate/control geometry not imported")
            metadata = json.loads(collection["creator_review_metadata"])
            payload = item["payload"]
            for name in METADATA_FIELDS:
                require(metadata[name] == payload[name], "Persisted sample metadata differs: " + name)
            require(metadata["scope_applies_to_configuration"] is (payload["process_res"] == 504), "Scope does not match declared resolution")
            require(metadata["gate_status"] == ("PASSED_FIXED_BATCH" if payload["process_res"] == 504 else "FAILED_FIXED_BATCH"),
                    "Sensitivity gate failure was relabeled")
            require(metadata["acceptance_scope"] == "limited_synthetic_default_504"
                    and metadata["research_status"] == "G2_LIMITED_SYNTHETIC_RESEARCH_ONLY", "Limited scope was broadened")
            require(collection["creator_review_file_sha256"] == item["entry"]["sha256"]
                and Path(collection["creator_review_source"]).resolve() == item["path"].resolve(), "Collection detached from bundled source")
            require(all(str(payload[key]) in scene.creator_recon.review_status
                for key in ("case_id", "process_res", "representation")), "Scene status omits sample identity")
            for obj in collection.objects:
                role = obj["creator_review_role"]
                segments = payload[role]["segments"]
                require(obj["creator_review_source_geometry_sha256"] == payload[role]["geometry_sha256"]
                    and len(obj.data.edges) == len(segments) and len(obj.data.vertices) == 2*len(segments), "Imported source geometry differs")
            idle_and_isolated()
            return collection, metadata

        def clean_withdraw(collection):
            name, objects = collection.name, [obj.name for obj in collection.objects]
            require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}, "Unchanged review withdrawal failed")
            require(review.current_collection(bpy.context.scene) is None and name not in bpy.data.collections
                and all(name not in bpy.data.objects for name in objects), "Unchanged imported objects remained")
            idle_and_isolated()

        if phase == "save":
            scene = bpy.context.scene
            initial = sorted(bpy.data.objects.keys())
            for item in selected+sensitivity:
                collection, metadata = inspect_import(item)
                for mode in ("CANDIDATE", "CONTROL", "BOTH"):
                    require(bpy.ops.creator.compare_saved_review(mode=mode) == {"FINISHED"}, "Comparison switch failed")
                    for obj in collection.objects:
                        expected_hidden = mode != "BOTH" and obj["creator_review_role"].upper() != mode
                        require(obj.hide_get() == expected_hidden and obj.hide_render == expected_hidden, "Comparison visibility differs")
                imported.append(dict(id=item["entry"]["id"], case_id=metadata["case_id"], process_res=metadata["process_res"],
                    representation=metadata["representation"], comparison=metadata["comparison"], gate_status=metadata["gate_status"],
                    scope_applies_to_configuration=metadata["scope_applies_to_configuration"], source_normal_sha256=metadata["source_normal_sha256"],
                    candidate_segments=len(item["payload"]["candidate"]["segments"]), control_segments=len(item["payload"]["control"]["segments"])))
                clean_withdraw(collection)
            checks.extend(["two_objects_common_native_import_and_comparison", "756_scope_false_and_failed_gate_preserved", "unchanged_withdrawal"])
            require(bpy.ops.creator.import_saved_review(filepath=str(legacy)) == {"FINISHED"}, "Real legacy saved review failed to import")
            collection = review.current_collection(scene)
            legacy_metadata = json.loads(collection["creator_review_metadata"])
            require(legacy_metadata["schema"] == "creator-saved-review-1"
                and legacy_metadata["research_status"] == "G2_NOT_ACCEPTED_RESEARCH_ONLY"
                and collection["creator_review_file_sha256"] == request["legacy_sha256"], "Legacy semantics changed")
            clean_withdraw(collection)
            checks.append("real_legacy_saved_review_compatibility")
            editable = next((item for item in selected if item["payload"]["representation"] == "common"
                             and item["payload"]["candidate"]["segments"]), None)
            require(editable is not None, "No nonempty real candidate exists for the required geometry edit test")
            collection, metadata = inspect_import(editable)
            user = bpy.data.objects.new("G3 acceptance user-owned sentinel", None)
            collection.objects.link(user)
            candidate = next(obj for obj in collection.objects if obj.get("creator_review_role") == "candidate")
            candidate.data.vertices[0].co.x += .0125
            candidate.data.update()
            bpy.context.view_layer.update()
            edited_sha = review.geometry_digest(candidate)
            require(edited_sha != candidate["creator_review_initial_geometry_sha256"], "Required user geometry edit did not occur")
            scene["g3_acceptance_saved_id"] = scene.creator_recon.review_id
            scene["g3_acceptance_expected_metadata"] = json.dumps(metadata, sort_keys=True)
            scene["g3_acceptance_edited_candidate"] = candidate.name
            scene["g3_acceptance_edited_sha256"] = edited_sha
            scene["g3_acceptance_initial_objects"] = json.dumps(initial)
            require(not Path(request["blend"]).exists(), "Preserve prior blend artifact")
            require(bpy.ops.wm.save_as_mainfile(filepath=request["blend"]) == {"FINISHED"}, "Real blend save failed")
            outcome["saved_sample_id"] = editable["entry"]["id"]
            outcome["saved_metadata"] = {name: metadata[name] for name in METADATA_FIELDS}
            checks.append("saved_with_real_geometry_edit_user_object_and_source_scope_metadata")
        else:
            require(bpy.ops.wm.open_mainfile(filepath=request["blend"]) == {"FINISHED"}, "Fresh-process blend reopen failed")
            scene = bpy.context.scene
            collection = review.current_collection(scene)
            require(collection is not None and scene.creator_recon.review_id == scene["g3_acceptance_saved_id"], "Review identity did not survive save/reopen")
            metadata = json.loads(collection["creator_review_metadata"])
            require(metadata == json.loads(scene["g3_acceptance_expected_metadata"]), "Source normal or scope metadata changed across reopen")
            saved = read_json(workspace / "save-receipt.json")
            require(all(metadata[name] == saved["saved_metadata"][name] for name in METADATA_FIELDS), "External save receipt differs after reopen")
            candidate = bpy.data.objects[scene["g3_acceptance_edited_candidate"]]
            require(review.geometry_digest(candidate) == scene["g3_acceptance_edited_sha256"], "Edited geometry did not survive file reopen")
            control_name = next(obj.name for obj in collection.objects if obj.get("creator_review_role") == "control")
            candidate_name = candidate.name
            require(bpy.ops.creator.withdraw_saved_review() == {"FINISHED"}, "Edited review withdrawal failed")
            require(control_name not in bpy.data.objects and candidate_name in bpy.data.objects
                and "G3 acceptance user-owned sentinel" in collection.objects and len(collection.objects) == 2,
                "Withdrawal did not preserve exactly the edited candidate and user object")
            require(scene.creator_recon.review_id == "" and set(bpy.data.objects.keys()) >= set(json.loads(scene["g3_acceptance_initial_objects"])),
                "Withdrawal affected unrelated scene data")
            require(review.geometry_digest(candidate) == scene["g3_acceptance_edited_sha256"], "Withdrawal changed the user edit")
            outcome["retained_metadata"] = {name: metadata[name] for name in METADATA_FIELDS}
            checks.extend(["fresh_process_reopen_preserves_source_normal_and_limited_scope", "withdraw_preserves_edited_geometry_and_user_object"])
        idle_and_isolated()
        require(sha256(package) == request["zip_sha256"] and sha256(legacy) == request["legacy_sha256"], "Original input artifact mutated")
        require(all(sha256(item["path"]) == item["entry"]["sha256"] for item in choices), "Bundled sample mutated")
        outcome.update(passed=True, addon_path=str(addon_root), addon_version=list(addon.bl_info["version"]),
            catalog_sha256=sha256(catalog_path), forbidden_dependencies_loaded=False, source_artifacts_mutated=False,
            automatic_job_starts=len(spawned), job_status=job_runtime.controller.status)
        checks.append("no_task_started_no_core_torch_or_pydantic_loaded")
    except Exception as failure:
        outcome["error"] = dict(type=type(failure).__name__, message=str(failure), traceback=traceback.format_exc())
        outcome["automatic_job_starts"] = len(spawned)
    write_new(workspace / (phase+"-receipt.json"), outcome)
    print("G3_ACCEPTANCE_PHASE", json.dumps(dict(phase=phase, passed=outcome["passed"], checks=checks)))
    if not outcome["passed"]:
        raise RuntimeError(outcome["error"]["message"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--legacy-sample", type=Path)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--worker-phase", choices=("save", "reopen"), help=argparse.SUPPRESS)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if args.worker_phase:
        worker(args.worker_phase, args.workspace.resolve())
        return 0
    require(all((args.zip, args.legacy_sample, args.blender, args.receipt)), "Driver requires --zip, --legacy-sample, --blender and --receipt")
    return driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
