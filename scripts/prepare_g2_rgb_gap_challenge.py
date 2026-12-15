"""Freeze and render one RGB gap family in two conditions without dense GT arrays."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from blender_g2_rgb_gap_challenge import (
    CASE_IDS,
    FIXED_GUIDE,
    GUIDE_SOURCE,
    RUN_ID,
    validate_request,
)
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/g2_rgb_gap_challenge_generation_v1.json"
ACQUISITION = ROOT / "configs/rod_fixture_v1.json"
FRAME_FIELDS = ("view_id", "rgb", "rgb_sha256", "size_wh", "guide_xyxy", "guide_source")
DIRECT_SOURCES = {
    "scripts/blender_g2_rgb_gap_challenge.py",
    "scripts/prepare_g2_rgb_gap_challenge.py",
    "scripts/blender_rod_fixture_pack.py",
    "scripts/blender_rod_height_pack.py",
    "scripts/blender_rod_reference_pack.py",
    "scripts/blender_rod_identity_pack.py",
    "scripts/blender_export_thin_pack.py",
    "scripts/thin_pack_gt.py",
    "scripts/environment_paths.py",
    "configs/g2_rgb_gap_challenge_generation_v1.json",
    "configs/rod_fixture_v1.json",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_config(config, acquisition):
    validate_request({"config": config})
    if [case["case_id"] for case in config["cases"]] != CASE_IDS:
        raise ValueError("Both fixed cases in their declared order are required")
    if config["generator"] != acquisition["generator"] or config["blender"] != acquisition["blender"]:
        raise ValueError("Keep the declared fixture acquisition unchanged")
    if config["declared_cad"] != "configs/rod_fixture_cad_v1.json":
        raise ValueError("Only the supplied metric fixture CAD is permitted")
    if config["generation_checks"] != {
        "full_raster_gt_arrays": False, "sparse_independent_ray_probes": True, "all_10_rgb_required": True,
    }:
        raise ValueError("Keep sparse checks and the entire ten-frame inventory")
    if len(config["generator"]["angles_degrees"]) != 5:
        raise ValueError("Five fixed views per case are required")
    for field in ("source_asset_id", "object_group_id", "reference_seed"):
        if len({case[field] for case in config["cases"]}) != 1:
            raise ValueError("One shared object family, asset and seed required: " + field)
    if len({case["capture_session_id"] for case in config["cases"]}) != 2:
        raise ValueError("Both condition capture sessions must be explicit")
    if config["annotation_policy"] != {
        "view_ids": ["view_00", "view_03"], "points_per_view": 3,
        "source": "Assistant visual inspection of published input RGB only; interior membership points, not endpoints or GT projections",
        "missing_visibility": "Record unavailable; do not replace views, conditions or coordinates after method/support/score results",
        "operation_timing": "Record actual time from first RGB inspection to saved initial coordinates, including any RGB-only revisions",
        "piece_coverage": "At least one interior mark on each visually identifiable target piece in each selected view; otherwise record unavailable",
    }:
        raise ValueError("Keep the predeclared RGB-only annotation procedure")
    if config["confirmation_method_version"] != "compatible-view-extension-1":
        raise ValueError("The intended method is fixed before RGB generation")


def verify_sources(run, hashes):
    for name, sha in hashes.items():
        if digest(ROOT / name) != sha or digest(run / "source_snapshot" / name) != sha:
            raise ValueError("Direct generation source changed: " + name)


def normal_manifest(cases, cad_path, cad_sha, artwork):
    """Build an allowlist, never copy and redact generation/target records."""
    if [case["case_id"] for case in cases] != CASE_IDS:
        raise ValueError("The input inventory must retain both cases")
    clean = []
    for case in cases:
        if [frame["view_id"] for frame in case["frames"]] != [f"view_{i:02d}" for i in range(5)]:
            raise ValueError("The input inventory must retain all five views")
        for frame in case["frames"]:
            if frame["guide_xyxy"] != FIXED_GUIDE or frame["guide_source"] != GUIDE_SOURCE:
                raise ValueError("Only fixed screen guides may enter inputs")
        clean.append({"case_id": case["case_id"], "frames": [
            {key: copy.deepcopy(frame[key]) for key in FRAME_FIELDS} for frame in case["frames"]
        ]})
    return dict(run_id=RUN_ID, cases=clean, declared_cad=dict(path=cad_path, sha256=cad_sha),
                fixture_artwork_sha256=dict(artwork),
                scope="RGB, fixed screen guides and supplied metric fixture CAD; target/camera truth excluded")


def validate_mesh(path):
    with np.load(path, allow_pickle=False) as mesh:
        vertices, triangles, labels = (mesh[name] for name in ("vertices", "triangles", "surface_ids"))
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or not np.isfinite(vertices).all() or triangles.ndim != 2 or triangles.shape[1] != 3
                or not len(triangles) or not np.issubdtype(triangles.dtype, np.integer)
                or triangles.min() < 0 or triangles.max() >= len(vertices)
                or labels.shape != (len(triangles),) or not np.issubdtype(labels.dtype, np.integer)):
            raise ValueError("Invalid exported mesh arrays")
        return dict(vertices=len(vertices), triangles=len(triangles), surface_ids=len(np.unique(labels)))


def validate_frame(frame, case_id, angle, staging, truth, size):
    frame_id = f"view_{angle:+03d}"
    relative = f"{case_id}/{frame_id}.png"
    if frame["frame_id"] != frame_id or frame["angle_degrees"] != angle or frame["rgb"] != relative:
        raise ValueError("Rendered view identity differs from the fixed inventory")
    camera = frame["camera"]
    if camera != read_json(truth / case_id / (frame_id + "-camera.json")) or camera["size_wh"] != size:
        raise ValueError("Camera record or dimensions disagree")
    for key, shape in (("K_edge", (3, 3)), ("K_index", (3, 3)), ("world_to_camera_cv", (4, 4))):
        array = np.asarray(camera[key], dtype=float)
        if array.shape != shape or not np.isfinite(array).all() or np.linalg.det(array) == 0:
            raise ValueError("Invalid camera matrix: " + key)
    projection = frame["projection_check_max_px"]
    if projection is None or not np.isfinite(projection) or projection > 0.01:
        raise ValueError("Independent projection check failed")
    if not frame["blender_ray_probes"]:
        raise ValueError("Missing independent ray probes")
    with Image.open(staging / relative) as image:
        if list(image.size) != size or image.mode != "RGB":
            raise ValueError("Rendered RGB format differs")
        image.verify()


def prepare(path=CONFIG):
    from thin_pack_gt import MeshRays, check_blender_rays

    if Path(path).resolve() != CONFIG.resolve():
        raise ValueError("This pack accepts only its predeclared configuration")
    config = read_json(path)
    validate_config(config, read_json(ACQUISITION))
    cad_path = ROOT / config["declared_cad"]
    if digest(cad_path) != config["declared_cad_sha256"]:
        raise ValueError("Supplied metric CAD changed")
    cad = read_json(cad_path)
    run = ROOT / ".runtime/experiments" / RUN_ID
    inputs, truth = (ROOT / "data" / name / RUN_ID for name in ("inputs", "eval_gt"))
    for folder in (run, inputs, truth, ROOT / "data/evaluation" / RUN_ID):
        if folder.exists():
            raise FileExistsError("Preserve earlier attempt: " + str(folder))
    for folder in (run, inputs, truth):
        folder.mkdir(parents=True)
    started, phase, current_case = time.perf_counter(), "freeze", None
    try:
        write_json(run / "protocol.json", config)
        hashes = {}
        for name in sorted(DIRECT_SOURCES | {config["declared_cad"]}):
            destination = run / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
            hashes[name] = digest(destination)
        write_json(run / "generation-freeze.json", dict(
            run_id=RUN_ID, source_sha256=hashes, config_sha256=digest(path),
            protocol_sha256=digest(run / "protocol.json"), declared_cad_sha256=digest(cad_path),
            declaration_precedes_render=True, created_at_utc=datetime.now(timezone.utc).isoformat(),
            scope=config["scope"], direct_sources_only=True, recursive_ancestor_audit=False))
        verify_sources(run, hashes)
        staging, assets = run / "rendered-rgb", inputs / "fixture-artwork"
        staging.mkdir()
        assets.mkdir()
        shutil.copy2(cad_path, inputs / "declared_cad.json")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        artwork = {}
        for marker in cad["markers"]:
            image = cv2.aruco.generateImageMarker(dictionary, marker["marker_id"], 224, borderBits=1)
            image_path = assets / (str(marker["marker_id"]) + ".png")
            Image.fromarray(np.pad(image, 28, constant_values=255)).save(image_path)
            artwork[image_path.relative_to(inputs).as_posix()] = digest(image_path)
        environment = os.environ.copy()
        for key in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
            folder = ROOT / ".local/blender-profile" / key.lower()
            folder.mkdir(parents=True, exist_ok=True)
            environment["BLENDER_USER_" + key] = str(folder)
        batches, render_commands = [], []
        for index, case in enumerate(config["cases"]):
            phase, current_case = "render", case["case_id"]
            verify_sources(run, hashes)
            generator = dict(config["generator"], reference_seed=case["reference_seed"],
                             lens_by_view_mm=case["lens_by_view_mm"])
            request = dict(root=str(ROOT), inputs=staging.relative_to(ROOT).as_posix(),
                           truth=truth.relative_to(ROOT).as_posix(), config=dict(config, generator=generator, cases=[case]),
                           declared_cad=cad, marker_assets=str(assets), render_manifest_name=f"render-{index:02d}.json")
            validate_request(request)
            request_path = run / f"case-{index:02d}-render_request.json"
            write_json(request_path, request)
            command = [config["blender"], "--background", "--factory-startup", "--disable-autoexec",
                       "--python-exit-code", "1", "--python",
                       str(run / "source_snapshot/scripts/blender_g2_rgb_gap_challenge.py"), "--", str(request_path)]
            before = time.perf_counter()
            with (run / f"blender-{index:02d}.log").open("x", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, check=False)
            receipt = dict(case_id=current_case, command=command, exit_code=result.returncode,
                           elapsed_seconds=time.perf_counter() - before)
            write_json(run / f"blender-{index:02d}-command.json", receipt)
            render_commands.append(receipt)
            if result.returncode:
                raise RuntimeError("Rendering failed; preserve this attempt without automatic retries")
            batches.append(read_json(truth / f"render-{index:02d}.json"))
            print("G2_RGB_GAP_RENDER", current_case, flush=True)
        phase, current_case = "validate_and_publish", None
        render = dict(batches[0], cases=[case for batch in batches for case in batch["cases"]])
        write_json(truth / "render_manifest.json", render)
        if [case["case_id"] for case in render["cases"]] != CASE_IDS:
            raise ValueError("Rendered case inventory differs")
        cases, truths, checks, meshes = [], [], [], []
        for rendered, declared in zip(render["cases"], config["cases"]):
            current_case = cid = declared["case_id"]
            if rendered["geometry"] != read_json(truth / cid / "geometry.json"):
                raise ValueError("Exported geometry records disagree")
            meshes.append(dict(case_id=cid, **validate_mesh(truth / cid / "mesh.npz")))
            rays = MeshRays(truth / cid / "mesh.npz")
            if len(rendered["frames"]) != 5:
                raise ValueError("All five rendered frames are required")
            frames, cameras, truth_frames = [], [], []
            for index, (frame, angle) in enumerate(zip(rendered["frames"], config["generator"]["angles_degrees"])):
                vid, camera = f"view_{index:02d}", frame["camera"]
                validate_frame(frame, cid, angle, staging, truth, config["generator"]["size_wh"])
                probe = check_blender_rays(rays, camera, frame["blender_ray_probes"], 0.0001)
                if not np.isfinite(probe["max_z_error_m"]):
                    raise ValueError("Nonfinite independent ray error")
                checks.append(dict(case_id=cid, view_id=vid, ray_check=probe,
                                   projection_max_px=frame["projection_check_max_px"]))
                rgb = inputs / cid / (vid + ".png")
                rgb.parent.mkdir(exist_ok=True)
                shutil.copy2(staging / frame["rgb"], rgb)
                if digest(rgb) != digest(staging / frame["rgb"]):
                    raise ValueError("Published RGB bytes changed")
                frames.append(dict(view_id=vid, rgb=rgb.relative_to(ROOT).as_posix(), rgb_sha256=digest(rgb),
                                   size_wh=camera["size_wh"], guide_xyxy=frame["guide_xyxy"], guide_source=frame["guide_source"]))
                cameras.append(dict(camera, view_id=vid))
                truth_frames.append(dict(view_id=vid, generation_frame_id=frame["frame_id"],
                                         rgb_sha256=digest(rgb), ray_check=probe,
                                         projection_max_px=frame["projection_check_max_px"],
                                         blender_ray_probes=frame["blender_ray_probes"]))
            cases.append(dict(case_id=cid, frames=frames))
            truths.append(dict(case_id=cid, declared=declared, cameras=cameras, frames=truth_frames,
                               mesh_path=f"{cid}/mesh.npz"))
        clean = normal_manifest(cases, (inputs / "declared_cad.json").relative_to(ROOT).as_posix(), digest(cad_path), artwork)
        write_json(inputs / "manifest.json", clean)
        write_json(truth / "manifest.json", dict(run_id=RUN_ID, cases=truths, input_sha256=digest(inputs / "manifest.json"),
                   declared_cad_sha256=digest(cad_path), camera_coordinate_system=cad["coordinate_system"],
                   generation_declaration=config, full_raster_gt_arrays=False))
        artifacts = {p.relative_to(truth).as_posix(): digest(p) for p in sorted(truth.rglob("*")) if p.is_file()}
        write_json(truth / "artifact_hashes.json", artifacts)
        write_json(run / "generation-checks.json", dict(state="passed", frame_count=len(checks), checks=checks,
                   meshes=meshes, known_fixture_condition=True, same_fixture_acquisition_as_parent=True,
                   synthetic_object_family_count=1, condition_count=2, independent_capture=False, full_raster_gt_arrays=False,
                   gt_used_only_for_data_generation=True))
        verify_sources(run, hashes)
        write_json(run / "prepared.json", dict(run_id=RUN_ID, source_sha256=hashes,
                   config_sha256=digest(path), protocol_sha256=digest(run / "protocol.json"),
                   input_sha256=digest(inputs / "manifest.json"), truth_sha256=digest(truth / "manifest.json"),
                   truth_artifacts_sha256=digest(truth / "artifact_hashes.json"), declared_cad_sha256=digest(cad_path),
                   generation_freeze_sha256=digest(run / "generation-freeze.json"),
                   generation_checks_sha256=digest(run / "generation-checks.json"), frame_count=len(checks),
                   independent_ray_samples=sum(c["ray_check"]["samples"] for c in checks),
                   surface_id_mismatches=sum(c["ray_check"]["surface_id_mismatches"] for c in checks),
                   acquisition_kind="controlled_synthetic_test", independent_capture=False,
                   synthetic_object_family_count=1, condition_count=2,
                   full_raster_gt_arrays=False, render_commands=render_commands,
                   blender_version=render["blender_version"], opencv_version=cv2.__version__, numpy_version=np.__version__,
                   elapsed_seconds=time.perf_counter() - started))
        print("G2_RGB_GAP_PREPARED", len(checks), "RGB views; one family/two conditions; no independent real capture", flush=True)
    except Exception as error:
        write_json(run / "generation-failed.json", dict(state="failed", phase=phase, case_id=current_case,
                   error_type=type(error).__name__, error=str(error), elapsed_seconds=time.perf_counter() - started,
                   artifacts_preserved=True, automatic_retry=False))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    from environment_paths import require_project_environment

    require_project_environment(ROOT)
    prepare(args.config)
