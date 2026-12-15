"""Real Blender operators and document lifecycle around external worker jobs.

Background checks call the registered timer function explicitly. They do not
claim mouse-driven UI validation. Each supplied task directory is single-use.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import addon_utils
import bpy

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=("lifecycle", "exit"))
parser.add_argument("--zip", required=True, type=Path)
parser.add_argument("--root", required=True, type=Path)
parser.add_argument("--jobs", required=True, type=Path)
parser.add_argument("--receipt", required=True, type=Path)
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
args.root, args.jobs = args.root.resolve(), args.jobs.resolve()
sys.dont_write_bytecode = True
bpy.ops.preferences.addon_install(filepath=str(args.zip), overwrite=False)
addon_utils.enable("creator_recon", default_set=True)
from creator_recon.bridge import job_runtime as runtime  # noqa: E402
from creator_recon.importing import review  # noqa: E402

preferences = bpy.context.preferences.addons["creator_recon"].preferences
preferences.core_python = str(args.root / "backends/da3/.venv/Scripts/python.exe")
preferences.project_root = str(args.root)
scene = bpy.context.scene
scene["creator_document_id"] = "g3-host-validation-20261105"
checks = []
host_reads = []
record_reads = False


def audit(event, values):
    if record_reads and event == "open" and values and isinstance(values[0], (str, bytes)):
        host_reads.append(str(values[0]))


sys.addaudithook(audit)


def submit(name):
    global record_reads
    scene.creator_recon.prepared_job_folder = str(args.jobs / name)
    record_reads = True
    assert bpy.ops.creator.submit_offline_job() == {"FINISHED"}
    record_reads = False
    assert bpy.app.timers.is_registered(runtime.tick)


def until_terminal():
    global record_reads
    deadline = time.monotonic() + 60
    while runtime.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
        record_reads = True
        runtime.tick()
        record_reads = False
        time.sleep(.05)
    assert runtime.controller.status not in ("running", "cancelling"), "Worker timeout"


def worker_handle(name):
    import _winapi
    path = args.jobs / name / "owner.json"
    deadline = time.monotonic() + 20
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert path.exists(), "No running worker owner: " + name
    pid = json.loads(path.read_bytes())["pid"]
    return _winapi.OpenProcess(0x00100000, False, pid), pid


def assert_stopped(handle):
    import _winapi
    try:
        assert _winapi.WaitForSingleObject(handle, 10000) == 0
    finally:
        _winapi.CloseHandle(handle)


if args.phase == "exit":
    submit("exit")
    handle, pid = worker_handle("exit")
    import _winapi
    _winapi.CloseHandle(handle)
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(dict(phase="exit_started", worker_pid=pid, job=str(args.jobs / "exit")), stream)
    print("HOST_EXIT_WITH_ACTIVE_JOB", pid)
else:
    # Persist before submit so the task's file identity is stable.
    blend = args.jobs / "document.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    submit("complete")
    until_terminal()
    assert runtime.controller.ready, runtime.controller.status
    assert review.current_collection(scene) is None
    checks.append("completed_job_does_not_auto_import")
    try:
        review.import_review(scene, args.jobs / "complete/review.json", expected_job=dict(
            job_id="another-job", document_id=runtime.controller.document_id,
            request_sha256=runtime.controller.request_sha256))
    except ValueError:
        checks.append("final_import_rejects_another_submitted_job")
    else:
        raise AssertionError("Final import lost submitted job identity")
    assert bpy.ops.creator.import_job_result() == {"FINISHED"}
    assert review.current_collection(scene) is not None
    checks.append("explicit_import_from_real_worker")
    review.withdraw(scene)
    runtime.controller.cancel()
    assert not (args.jobs / "complete/cancel.request").exists()
    checks.append("late_cancel_does_not_poison_complete_result")

    submit("cancel")
    handle, _ = worker_handle("cancel")
    assert bpy.ops.creator.cancel_offline_job() == {"FINISHED"}
    until_terminal()
    assert runtime.controller.status == "cancelled", runtime.controller.status
    assert_stopped(handle)
    assert not runtime.controller.ready
    checks.append("explicit_cancel_kills_real_worker")

    submit("switch")
    handle, _ = worker_handle("switch")
    new_scene = bpy.data.scenes.new("Other document")
    bpy.context.window.scene = new_scene
    runtime.tick()
    assert not runtime.controller.ready
    assert_stopped(handle)
    assert review.current_collection(new_scene) is None
    checks.append("scene_switch_detaches_and_kills_old_job")
    bpy.context.window.scene = scene

    clone = scene.copy()
    try:
        runtime.document_identity(scene)
    except ValueError:
        checks.append("cloned_document_id_rejected")
    else:
        raise AssertionError("Duplicate scene identity accepted")
    try:
        review.import_review(scene, args.jobs / "complete/review.json")
    except ValueError:
        checks.append("manual_live_import_also_rejects_cloned_document_id")
    else:
        raise AssertionError("Manual saved-result path bypassed duplicate identity check")
    bpy.data.scenes.remove(clone)

    submit("reload")
    handle, _ = worker_handle("reload")
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    assert_stopped(handle)
    scene = bpy.context.scene
    assert not runtime.controller.ready
    assert not bpy.app.timers.is_registered(runtime.tick)
    checks.append("load_pre_cleans_job_timer_and_session")

    submit("disable")
    handle, _ = worker_handle("disable")
    addon_utils.disable("creator_recon", default_set=True)
    assert_stopped(handle)
    assert runtime.before_load not in bpy.app.handlers.load_pre
    assert not bpy.app.timers.is_registered(runtime.tick)
    checks.append("disable_cleans_job_handlers_and_timer")
    import creator_recon
    original_register = runtime.register
    def broken_register():
        original_register()
        raise RuntimeError("deliberate partial registration failure")
    runtime.register = broken_register
    try:
        try:
            creator_recon.register()
        except RuntimeError:
            assert not hasattr(bpy.types.Scene, "creator_recon")
            assert runtime.before_load not in bpy.app.handlers.load_pre
            assert not any(cls.is_registered for cls in creator_recon._CLASSES)
            checks.append("partial_registration_rolls_back_runtime_and_properties")
        else:
            raise AssertionError("Registration failure was swallowed")
    finally:
        runtime.register = original_register
    addon_utils.enable("creator_recon", default_set=True)
    assert bpy.app.handlers.load_pre.count(runtime.before_load) == 1
    checks.append("reenable_has_one_handler")
    assert not any(Path(p).name in ("request.json", "result.json", "review.json") or p.endswith(".npy") for p in host_reads)
    checks.append("submission_and_polling_read_only_small_metadata")
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(dict(passed=True, checks=checks, blender=bpy.app.version_string,
                       host_metadata_opens=len(host_reads), manual_ui_validation=False), stream, indent=2)
    print("HOST_LIFECYCLE_OK", checks)
