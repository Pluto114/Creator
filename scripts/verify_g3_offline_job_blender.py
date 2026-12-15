"""Actual Blender import, document boundary and save/reopen of a live job."""

import argparse
import json
import sys
from pathlib import Path

import addon_utils
import bpy

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=("save", "reopen"))
parser.add_argument("--zip", required=True, type=Path)
parser.add_argument("--job", required=True, type=Path)
parser.add_argument("--blend", required=True, type=Path)
parser.add_argument("--receipt", required=True, type=Path)
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
sys.dont_write_bytecode = True
if args.phase == "save":
    bpy.ops.preferences.addon_install(filepath=str(args.zip), overwrite=False)
addon_utils.enable("creator_recon", default_set=True)
from creator_recon.importing import review  # noqa: E402

checks = []
request = json.loads((args.job / "request.json").read_bytes())
if args.phase == "save":
    scene = bpy.context.scene
    scene["creator_document_id"] = "wrong-document"
    try:
        review.import_review(scene, args.job / "review.json")
    except ValueError:
        checks.append("wrong_document_rejected")
    else:
        raise AssertionError("Wrong document accepted")
    assert review.current_collection(scene) is None
    scene["creator_document_id"] = request["document_id"]
    collection = review.import_review(scene, args.job / "review.json")
    assert len(collection.objects) == 2
    metadata = json.loads(collection["creator_review_metadata"])
    assert metadata["source_result_sha256"]
    assert "source_evaluation_sha256" not in metadata
    checks.append("complete_worker_result_imported_without_evaluation")
    review.compare(scene, "CANDIDATE")
    checks.append("comparison_switch")
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend))
    checks.append("document_and_source_saved")
else:
    bpy.ops.wm.open_mainfile(filepath=str(args.blend))
    scene = bpy.context.scene
    assert scene["creator_document_id"] == request["document_id"]
    assert review.current_collection(scene) is not None
    checks.append("fresh_process_document_and_result_reopened")
    review.withdraw(scene)
    assert review.current_collection(scene) is None
    checks.append("withdrawal")
    new_scene = bpy.data.scenes.new("Unrelated document")
    try:
        review.import_review(new_scene, args.job / "review.json")
    except ValueError:
        checks.append("new_document_rejected")
    else:
        raise AssertionError("Old job entered unrelated document")
with args.receipt.open("x", encoding="utf-8") as stream:
    json.dump(dict(phase=args.phase, passed=True, checks=checks, blender=bpy.app.version_string,
                   manual_ui_validation=False, job_id=request["job_id"]), stream, indent=2)
print("OFFLINE_JOB_BLENDER_OK", checks)
