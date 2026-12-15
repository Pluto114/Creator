"""Small real-Blender working-copy checks, with no model or scoring calls.

Panel draw is executed with a recording layout; this is not screenshot or mouse
validation. All geometry comes from the already published frozen small reviews.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def require(value, message):
    if not value:
        raise AssertionError(message)


class RecordingLayout:
    def __init__(self, calls):
        self.calls = calls

    def box(self):
        return self

    def row(self, **_kwargs):
        return self

    def label(self, **kwargs):
        self.calls.append(("label", kwargs.get("text")))

    def prop(self, value, name, **_kwargs):
        getattr(value, name)
        self.calls.append(("prop", name))

    def operator(self, name, **_kwargs):
        self.calls.append(("operator", name))
        return SimpleNamespace()


def worker(root, workspace):
    import addon_utils
    import bpy

    sys.path.insert(0, str(root / "blender_addon_versions/0.4.0"))
    module = addon_utils.enable("creator_recon", default_set=True)
    require(module is not None and module.bl_info["version"] == (0, 4, 0), "Wrong add-on")
    from creator_recon.importing import review, working_copy
    from creator_recon.ui import CREATOR_PT_reconstruction

    scene, checks = bpy.context.scene, []
    try:
        examples = root / "examples/acceptance"
        review.import_review(scene, examples / "coatstand01-504-rep00-fine-native-vs-parent.review.json")
        before = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.collections))
        try:
            working_copy.accept(scene)
        except ValueError as exc:
            require("no geometry" in str(exc), "Unexpected empty-candidate error")
        else:
            raise AssertionError("Empty candidate was retained as success")
        require(before == (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.collections)),
                "Empty acceptance leaked objects or data")
        review.withdraw(scene)
        checks.append("empty_candidate_rejected_without_new_geometry_or_leaks")

        review.import_review(scene, examples / "plantstand01-504-rep00-fine-common-vs-base.review.json")
        _, candidate = working_copy.candidate(scene)
        candidate.location = (3., 4., 5.)
        candidate.scale = (2., 1., 1.)
        array = candidate.modifiers.new("Explicit test duplicate", "ARRAY")
        array.count = 2
        array.use_relative_offset = False
        array.use_constant_offset = True
        array.constant_offset_displace = (1., 0., 0.)
        bpy.context.view_layer.update()
        evaluated = candidate.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated_mesh = evaluated.to_mesh()
        expected = [list(evaluated.matrix_world @ vertex.co) for vertex in evaluated_mesh.vertices]
        evaluated.to_mesh_clear()
        collection, created = working_copy.accept(scene)
        require(created and len(collection.objects) == 1, "Working copy missing")
        copy = collection.objects[0]
        actual = [list(copy.matrix_world @ vertex.co) for vertex in copy.data.vertices]
        require(actual == expected and len(copy.data.edges) == 2 * len(candidate.data.edges),
                "Modifier/transform not baked exactly once")
        require(copy.data is not candidate.data and not copy.modifiers and copy.parent is None,
                "Copy depends on source mesh or modifier stack")
        metadata = json.loads(collection["creator_working_copy_metadata"])
        require(metadata["edited_from_import"] and metadata["new_quality_assessment"] is False,
                "Working-copy provenance or quality label differs")
        fingerprint = review.geometry_digest(copy)
        candidate.location.x += 10
        candidate.data.vertices[0].co.x += .01
        array.count = 3
        bpy.context.view_layer.update()
        require(review.geometry_digest(copy) == fingerprint, "Source edit changed retained snapshot")
        checks.append("modified_transformed_candidate_snapshot_is_independent_and_not_double_transformed")

        calls = []
        CREATOR_PT_reconstruction.draw(SimpleNamespace(layout=RecordingLayout(calls)), bpy.context)
        for item in ("creator.prepare_photo_manifest", "creator.cancel_photo_prepare", "creator.accept_candidate_copy",
                     "creator.submit_offline_job", "creator.restore_photo_job"):
            require(("operator", item) in calls, "Missing panel operation: " + item)
        require(("prop", "photo_manifest_path") in calls and ("prop", "photo_fraction") in calls,
                "Missing manifest input controls")
        checks.append("panel_draw_function_reads_real_RNA_and_exposes_new_operations")
        write(workspace / "worker-receipt.json", dict(passed=True, blender=bpy.app.version_string,
            checks=checks, panel_layout="recording layout, not rendered pixels", model_calls=0,
            GT_reads=0, quality_score_calls=0, mouse_UI_validation=False))
    finally:
        addon_utils.disable("creator_recon", default_set=True)


def driver(args):
    root, workspace = args.root.resolve(), args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    for key, name in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
            ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles"),
            ("TEMP", "tmp"), ("TMP", "tmp")):
        path = workspace / name
        path.mkdir(exist_ok=True)
        environment[key] = str(path)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [str(args.blender.resolve()), "--background", "--factory-startup", "--disable-autoexec",
        "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--worker",
        "--root", str(root), "--workspace", str(workspace)]
    started = time.perf_counter()
    with (workspace / "blender.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=workspace, env=environment, stdout=stream,
            stderr=subprocess.STDOUT, timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    worker_path = workspace / "worker-receipt.json"
    receipt = dict(passed=result.returncode == 0, exit_code=result.returncode,
        elapsed_seconds=time.perf_counter() - started,
        worker=json.loads(worker_path.read_text(encoding="utf-8")) if worker_path.exists() else None)
    write(args.receipt, receipt)
    print(json.dumps(dict(passed=receipt["passed"], receipt=str(args.receipt),
        sha256=hashlib.sha256(args.receipt.read_bytes()).hexdigest())))
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if args.worker:
        worker(args.root.resolve(), args.workspace.resolve())
    else:
        require(args.blender is not None and args.receipt is not None, "Driver arguments missing")
        raise SystemExit(driver(args))
