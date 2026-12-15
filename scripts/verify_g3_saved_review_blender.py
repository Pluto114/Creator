"""Real ZIP installation, save/reopen, comparison and scoped withdrawal."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import addon_utils
import bpy

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["save", "reopen"])
parser.add_argument("--zip", type=Path, required=True)
parser.add_argument("--sample", type=Path, required=True)
parser.add_argument("--blend", type=Path, required=True)
parser.add_argument("--receipt", type=Path, required=True)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
sys.dont_write_bytecode = True

if args.phase == "save":
    bpy.ops.preferences.addon_install(filepath=str(args.zip), overwrite=False)
    addon_utils.enable("creator_recon", default_set=True)
else:
    addon_utils.enable("creator_recon", default_set=True)
    bpy.ops.wm.open_mainfile(filepath=str(args.blend))

from creator_recon.importing import review  # noqa: E402

scene = bpy.context.scene
source_sha = hashlib.sha256(args.sample.read_bytes()).hexdigest()
checks = []
if args.phase == "save":
    initial = set(bpy.data.objects.keys())
    assert bpy.ops.creator.import_saved_review(filepath=str(args.sample)) == {"FINISHED"}
    collection = review.current_collection(scene)
    assert len(collection.objects) == 2
    metadata = json.loads(collection["creator_review_metadata"])
    assert metadata["research_status"] == "G2_NOT_ACCEPTED_RESEARCH_ONLY"
    assert collection["creator_review_file_sha256"] == source_sha
    assert set(bpy.data.objects.keys()) >= initial
    checks.append("zip_install_and_import_source_bound")
    # Second import cannot replace a selected review, including direct API use.
    try:
        review.import_review(scene, args.sample)
    except ValueError:
        checks.append("active_version_replacement_blocked")
    else:
        raise AssertionError("Active review overwritten")
    assert bpy.ops.creator.compare_saved_review(mode="CANDIDATE") == {"FINISHED"}
    assert all(obj.hide_get() == (obj["creator_review_role"] == "control") for obj in collection.objects)
    bpy.ops.creator.compare_saved_review(mode="BOTH")
    checks.append("comparison_switch")
    # User-created content and edits survive withdrawal, including after reload.
    user = bpy.data.objects.new("G3 user-owned sentinel", None)
    collection.objects.link(user)
    candidate = next(obj for obj in collection.objects if obj.get("creator_review_role") == "candidate")
    candidate.location.x += .125
    scene["g3_review_saved_id"] = scene.creator_recon.review_id
    scene["g3_initial_objects"] = json.dumps(sorted(initial))
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend))
    checks.append("save_with_trace_and_user_edit")
else:
    assert scene.creator_recon.review_id == scene["g3_review_saved_id"]
    collection = review.current_collection(scene)
    assert collection["creator_review_file_sha256"] == source_sha
    checks.append("fresh_process_reopen_trace")
    removed, preserved = review.withdraw(scene)
    assert (removed, preserved) == (1, 1)
    assert "G3 user-owned sentinel" in collection.objects
    assert any(obj.get("creator_review_role") == "candidate" for obj in collection.objects)
    assert set(bpy.data.objects.keys()) >= set(json.loads(scene["g3_initial_objects"]))
    assert scene.creator_recon.review_id == ""
    checks.append("withdraw_preserves_edits_and_unrelated_objects")
    assert bpy.ops.creator.import_saved_review(filepath=str(args.sample)) == {"FINISHED"}
    assert review.withdraw(scene) == (2, 0)
    checks.append("clean_review_withdrawal")
    # A collection linked into another scene must not lose shared objects.
    collection = review.import_review(scene, args.sample)
    other_scene = bpy.data.scenes.new("G3 shared scene")
    other_scene.collection.children.link(collection)
    assert review.withdraw(scene) == (0, 2)
    assert len(collection.objects) == 2 and collection.name in other_scene.collection.children
    checks.append("shared_collection_preserved")
    # Parent/constraint/material edits and replaced data are also working copies.
    collection = review.import_review(scene, args.sample)
    objects = list(collection.objects)
    objects[0].constraints.new("COPY_LOCATION")
    objects[1].data.materials.append(bpy.data.materials.new("G3 user material"))
    assert review.withdraw(scene) == (0, 2)
    collection = review.import_review(scene, args.sample)
    objects = list(collection.objects)
    objects[0].parent = bpy.data.objects["G3 user-owned sentinel"]
    original_data = objects[1].data
    objects[1].data = None
    if objects[1].data is original_data:
        print("G3_HOST_NOTE mesh.data=None is ignored by Blender; testing replacement mesh instead")
        objects[1].data = bpy.data.meshes.new("G3 replacement mesh")
    assert review.withdraw(scene) == (0, 2)
    checks.append("constraints_materials_parent_replaced_data_preserved")
    import creator_recon
    creator_recon.unregister()
    assert not hasattr(bpy.types.Scene, "creator_recon")
    checks.append("clean_unregister")

assert hashlib.sha256(args.sample.read_bytes()).hexdigest() == source_sha
assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
assert "pydantic" not in sys.modules
receipt = dict(phase=args.phase, checks=checks, passed=True, blender=bpy.app.version_string,
               sample_sha256=source_sha, source_mutated=False, new_model_calls=0,
               manual_ui_validation=False)
with args.receipt.open("x", encoding="utf-8") as stream:
    json.dump(receipt, stream, indent=2)
print("G3_SAVED_REVIEW", json.dumps(receipt))
