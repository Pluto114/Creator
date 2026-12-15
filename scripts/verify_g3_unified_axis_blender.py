"""Focused real Blender host checks for the new unified task schema.

Use isolated Blender user paths. Background timer calls do not verify mouse UI.
No old lifecycle matrix or reconstruction batch is repeated here.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import addon_utils
import bpy

parser = argparse.ArgumentParser()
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
scene["creator_document_id"] = "g3-unified-validation-20261105"
checks, results = [], {}
host_reads, record_reads = [], False


def audit(event, values):
    if record_reads and event == "open" and values and isinstance(values[0], (str, bytes)):
        host_reads.append(str(values[0]))


sys.addaudithook(audit)


def submit(name):
    global record_reads
    scene.creator_recon.prepared_job_folder = str(args.jobs / name)
    record_reads = True
    try:
        assert bpy.ops.creator.submit_offline_job() == {"FINISHED"}
    finally:
        record_reads = False


def until_terminal():
    global record_reads
    deadline = time.monotonic() + 60
    while runtime.controller.status in ("running", "cancelling") and time.monotonic() < deadline:
        record_reads = True
        try:
            runtime.tick()
        finally:
            record_reads = False
        time.sleep(.05)
    assert runtime.controller.status not in ("running", "cancelling"), "Unified worker timeout"


blend = args.jobs / "unified-review.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
for name, expected_key in (("rejected", "rejected_seed_axis"), ("admitted", "live_seed_axis")):
    submit(name)
    until_terminal()
    assert runtime.controller.ready, (runtime.controller.status, runtime.controller.error)
    assert review.current_collection(scene) is None
    checks.append(name + "_completed_without_auto_import")
    folder = args.jobs / name
    result = json.loads((folder / "result.json").read_bytes())
    completion = json.loads((folder / "completion.json").read_bytes())
    assert expected_key in result and len(result["segments"])
    if name == "rejected":
        assert result[expected_key]["status"] == "recovered"
    digest = hashlib.sha256((folder / "result.json").read_bytes()).hexdigest()
    assert completion["result_sha256"] == digest
    assert bpy.ops.creator.import_job_result() == {"FINISHED"}
    assert review.current_collection(scene) is not None
    checks.append(name + "_explicit_bound_import")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    assert review.current_collection(scene) is not None
    assert not runtime.controller.ready
    checks.append(name + "_saved_review_survives_reopen_without_task_resume")
    results[name] = dict(result_sha256=digest, segments=len(result["segments"]),
        job_id=completion["job_id"], elapsed_seconds=completion["elapsed_seconds"])
    review.withdraw(scene)

submit("cancel")
owner = args.jobs / "cancel/owner.json"
deadline = time.monotonic() + 20
while not owner.exists() and time.monotonic() < deadline:
    time.sleep(.02)
assert owner.exists(), "Missing real unified worker owner"
import _winapi  # noqa: E402

worker_pid = json.loads(owner.read_bytes())["pid"]
handle = _winapi.OpenProcess(0x00100000, False, worker_pid)
try:
    assert bpy.ops.creator.cancel_offline_job() == {"FINISHED"}
    until_terminal()
    assert runtime.controller.status == "cancelled", runtime.controller.status
    assert _winapi.WaitForSingleObject(handle, 10000) == 0
finally:
    _winapi.CloseHandle(handle)
assert not runtime.controller.ready and review.current_collection(scene) is None
checks.append("new_schema_cancel_stops_real_worker_and_cannot_import")
assert not any(Path(p).name in ("request.json", "result.json", "review.json") or p.endswith(".npy")
               for p in host_reads)
checks.append("host_submit_poll_reads_only_small_metadata")
with args.receipt.open("x", encoding="utf-8") as stream:
    json.dump(dict(passed=True, checks=checks, results=results, worker_cancel_pid=worker_pid,
        blender=bpy.app.version_string, host_metadata_opens=len(host_reads),
        manual_ui_validation=False), stream, indent=2)
print("UNIFIED_AXIS_HOST_OK", checks)
