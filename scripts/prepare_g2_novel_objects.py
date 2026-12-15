"""Freeze producer declarations after method freeze, then render both new assets once."""

import argparse
import copy
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import prepare_g2_independent_pack as common
from blender_g2_novel_objects import validate_request
from g2_novel_asset_recipes import CASE_IDS, RUN_ID, TARGET_REQUESTS, expand_cases
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/g2_novel_objects_generation_20261110.json"
EXPECTED_METHOD_SHA = "56ba529335428533862cb674e35fa73d43c410f86f54582bd9c19b0c18a5bdc8"
FRAME_FIELDS = ("view_id", "rgb", "rgb_sha256", "size_wh")
DIRECT_SOURCES = {
    "scripts/g2_novel_asset_recipes.py", "scripts/blender_g2_novel_objects.py",
    "scripts/prepare_g2_novel_objects.py", "scripts/prepare_g2_independent_pack.py",
    "scripts/blender_g2_independent_pack.py", "scripts/blender_rod_fixture_pack.py",
    "scripts/blender_rod_height_pack.py", "scripts/blender_rod_reference_pack.py",
    "scripts/blender_rod_identity_pack.py", "scripts/blender_export_thin_pack.py",
    "scripts/thin_pack_gt.py", "scripts/environment_paths.py",
    "configs/g2_novel_objects_generation_20261110.json", "configs/rod_fixture_v1.json",
    "configs/rod_fixture_cad_v1.json",
    "docs/experiments/2026-11-10-g2-limited-synthetic-acceptance-protocol.md",
}


def clean_manifest(cases, cad_path, cad_sha, artwork, provenance):
    """Construct the normal package from an allowlist, never redact GT copies."""
    return dict(run_id=RUN_ID, cases=[dict(case_id=case["case_id"],
        target_request=TARGET_REQUESTS[case["case_id"]],
        frames=[{name: copy.deepcopy(frame[name]) for name in FRAME_FIELDS} for frame in case["frames"]])
        for case in cases], declared_cad=dict(path=cad_path, sha256=cad_sha),
        fixture_artwork_sha256=dict(artwork), provenance=copy.deepcopy(provenance),
        scope="Controlled synthetic RGB, public metric fixture CAD/artwork, natural-language target request and source provenance; no target/camera truth or projected image annotations.")


def check_structure_and_isolation(config, declared):
    """The single new structural/input-isolation check; no inference or scoring."""
    acquisition = common.read_json(ROOT / "configs/rod_fixture_v1.json")
    if config["generator"] != acquisition["generator"] or config["blender"] != acquisition["blender"]:
        raise ValueError("Keep the existing fixture acquisition unchanged")
    validate_request(dict(config=dict(config, cases=declared)))
    if [case["case_id"] for case in declared] != CASE_IDS or [len(case["distractors"]) for case in declared] != [15, 56]:
        raise ValueError("Fixed radial stand and two-tier stand topology inventory differs")
    for case in declared:
        members = [case["target"], *case["distractors"]]
        for member in members:
            endpoints = np.asarray(member["endpoints"], float)
            if endpoints.shape != (2, 3) or not np.isfinite(endpoints).all() or np.linalg.norm(endpoints[1]-endpoints[0]) <= 0 or member["radius"] <= 0:
                raise ValueError("Finite nondegenerate independently declared geometry required")
    # Deliberately insert producer-only fields into a fake frame/case. Only the
    # four allowed frame keys and natural-language request may survive.
    probe = dict(case_id=CASE_IDS[0], target=declared[0]["target"], frames=[dict(
        view_id="view_00", rgb="example.png", rgb_sha256="0"*64, size_wh=[640, 480],
        camera={"private": True}, guide_xyxy=[[1, 2], [3, 4]], target=declared[0]["target"],
        roi=[0, 0, 640, 480], marks=[[0, 0]])])
    allowed = clean_manifest([probe], "declared_cad.json", "0"*64, {}, {})
    assert set(allowed["cases"][0]) == {"case_id", "target_request", "frames"}
    assert set(allowed["cases"][0]["frames"][0]) == set(FRAME_FIELDS)
    return dict(passed=True, structural_and_input_isolation_check_count=1,
        object_count=2, planned_rgb_count=10, projected_roi_or_marks_in_normal_package=False)


def prepare(method_freeze, method_sha):
    from environment_paths import require_project_environment
    from thin_pack_gt import MeshRays, check_blender_rays

    require_project_environment(ROOT)
    method_freeze = method_freeze.resolve()
    if method_sha != EXPECTED_METHOD_SHA or common.digest(method_freeze) != method_sha:
        raise ValueError("The predeclared method must already be frozen before new assets are produced")
    config = common.read_json(CONFIG)
    declared = expand_cases(config)
    structure_check = check_structure_and_isolation(config, declared)
    cad_path = ROOT / config["declared_cad"]
    if common.digest(cad_path) != config["declared_cad_sha256"]:
        raise ValueError("Public reference CAD differs")
    cad = common.read_json(cad_path)
    run = ROOT / ".runtime/experiments" / RUN_ID
    inputs, truth = (ROOT / "data" / name / RUN_ID for name in ("inputs", "eval_gt"))
    for folder in (run, inputs, truth, ROOT / "data/evaluation" / RUN_ID):
        if folder.exists():
            raise FileExistsError("Preserve earlier generation attempt: " + str(folder))
    for folder in (run, inputs, truth):
        folder.mkdir(parents=True)
    started, phase, current_case = time.perf_counter(), "freeze", None
    try:
        declaration = dict(config, cases=declared, method_freeze_sha256=method_sha)
        common.write_json(truth / "generation-declaration.json", declaration)
        declaration_sha = common.digest(truth / "generation-declaration.json")
        hashes = {}
        for name in sorted(DIRECT_SOURCES):
            destination = run / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
            hashes[name] = common.digest(destination)
        source_manifest = dict(run_id=RUN_ID, producer_source_sha256=hashes,
            method_freeze_sha256=method_sha, generation_declaration_sha256=declaration_sha,
            acquisition_kind="controlled_synthetic_test", independent_capture=False,
            source_asset_ids=[case["source_asset_id"] for case in declared],
            no_target_parameters_or_camera_truth=True)
        common.write_json(inputs / "source-manifest.json", source_manifest)
        source_manifest_sha = common.digest(inputs / "source-manifest.json")
        common.write_json(run / "generation-freeze.json", dict(run_id=RUN_ID,
            method_freeze_path=method_freeze.relative_to(ROOT).as_posix(), method_freeze_sha256=method_sha,
            producer_source_sha256=hashes, config_sha256=common.digest(CONFIG),
            generation_declaration_sha256=declaration_sha, source_manifest_sha256=source_manifest_sha,
            created_at_utc=datetime.now(timezone.utc).isoformat(), method_freeze_verified_before_generation=True,
            declaration_precedes_render=True, direct_sources_only=True, structure_check=structure_check))
        common.verify_sources(run, hashes)
        print("NOVEL_GENERATION_FROZEN", RUN_ID, "two assets; no target coordinates in stdout", flush=True)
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
            artwork[image_path.relative_to(inputs).as_posix()] = common.digest(image_path)
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
            folder = ROOT / ".local/blender-profile" / key.lower()
            folder.mkdir(parents=True, exist_ok=True)
            environment["BLENDER_USER_"+key] = str(folder)
        batches, commands = [], []
        for index, case in enumerate(declared):
            phase, current_case = "render", case["case_id"]
            common.verify_sources(run, hashes)
            generator = dict(config["generator"], reference_seed=case["reference_seed"], lens_by_view_mm=case["lens_by_view_mm"])
            request = dict(root=str(ROOT), inputs=staging.relative_to(ROOT).as_posix(),
                truth=truth.relative_to(ROOT).as_posix(),
                config=dict(config, generator=generator, cases=[case]), declared_cad=cad,
                marker_assets=str(assets), render_manifest_name=f"render-{index:02d}.json")
            validate_request(request)
            request_path = run / f"case-{index:02d}-render_request.json"
            common.write_json(request_path, request)
            command = [config["blender"], "--background", "--factory-startup", "--disable-autoexec",
                "--python-exit-code", "1", "--python", str(run / "source_snapshot/scripts/blender_g2_novel_objects.py"),
                "--", str(request_path)]
            before = time.perf_counter()
            with (run / f"blender-{index:02d}.log").open("x", encoding="utf-8") as log:
                process = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                    stderr=subprocess.STDOUT, check=False)
            receipt = dict(case_id=current_case, command=command, exit_code=process.returncode,
                elapsed_seconds=time.perf_counter()-before)
            common.write_json(run / f"blender-{index:02d}-command.json", receipt)
            commands.append(receipt)
            if process.returncode:
                raise RuntimeError("Rendering failed; preserve attempt without automatic retry")
            batches.append(common.read_json(truth / f"render-{index:02d}.json"))
            print("NOVEL_OBJECT_RENDERED", current_case, flush=True)
        phase, current_case = "validate_and_publish", None
        render = dict(batches[0], cases=[case for batch in batches for case in batch["cases"]])
        common.write_json(truth / "render_manifest.json", render)
        if [case["case_id"] for case in render["cases"]] != CASE_IDS:
            raise ValueError("Rendered novel inventory differs")
        cases, truths, checks, meshes = [], [], [], []
        for rendered, case in zip(render["cases"], declared):
            current_case = cid = case["case_id"]
            if rendered["geometry"] != common.read_json(truth / cid / "geometry.json"):
                raise ValueError("Rendered geometry and export disagree")
            meshes.append(dict(case_id=cid, **common.validate_mesh(truth / cid / "mesh.npz")))
            rays = MeshRays(truth / cid / "mesh.npz")
            if len(rendered["frames"]) != 5:
                raise ValueError("All five fixed frames required")
            frames, cameras, truth_frames = [], [], []
            for index, (frame, angle) in enumerate(zip(rendered["frames"], config["generator"]["angles_degrees"])):
                vid, camera = f"view_{index:02d}", frame["camera"]
                common.validate_frame(frame, cid, angle, staging, truth, config["generator"]["size_wh"])
                probe = check_blender_rays(rays, camera, frame["blender_ray_probes"], .0001)
                if not np.isfinite(probe["max_z_error_m"]):
                    raise ValueError("Nonfinite independent ray error")
                checks.append(dict(case_id=cid, view_id=vid, ray_check=probe, projection_max_px=frame["projection_check_max_px"]))
                rgb = inputs / cid / (vid+".png")
                rgb.parent.mkdir(exist_ok=True)
                shutil.copy2(staging / frame["rgb"], rgb)
                if common.digest(rgb) != common.digest(staging / frame["rgb"]):
                    raise ValueError("Published RGB bytes changed")
                frames.append(dict(view_id=vid, rgb=rgb.relative_to(ROOT).as_posix(),
                    rgb_sha256=common.digest(rgb), size_wh=camera["size_wh"]))
                cameras.append(dict(camera, view_id=vid))
                truth_frames.append(dict(view_id=vid, generation_frame_id=frame["frame_id"],
                    rgb_sha256=common.digest(rgb), ray_check=probe,
                    projection_max_px=frame["projection_check_max_px"], blender_ray_probes=frame["blender_ray_probes"]))
            cases.append(dict(case_id=cid, frames=frames))
            truths.append(dict(case_id=cid, declared=case, cameras=cameras, frames=truth_frames, mesh_path=f"{cid}/mesh.npz"))
        provenance = dict(acquisition_kind="controlled_synthetic_test", independent_capture=False,
            method_freeze_sha256=method_sha, generation_declaration_sha256=declaration_sha,
            source_manifest_path=(inputs / "source-manifest.json").relative_to(ROOT).as_posix(),
            source_manifest_sha256=source_manifest_sha)
        clean = clean_manifest(cases, (inputs / "declared_cad.json").relative_to(ROOT).as_posix(),
            common.digest(cad_path), artwork, provenance)
        common.write_json(inputs / "manifest.json", clean)
        common.write_json(truth / "manifest.json", dict(run_id=RUN_ID, cases=truths,
            input_sha256=common.digest(inputs / "manifest.json"), declared_cad_sha256=common.digest(cad_path),
            camera_coordinate_system=cad["coordinate_system"], generation_declaration=declaration,
            full_raster_gt_arrays=False))
        artifacts = {path.relative_to(truth).as_posix(): common.digest(path)
                     for path in sorted(truth.rglob("*")) if path.is_file()}
        common.write_json(truth / "artifact_hashes.json", artifacts)
        common.write_json(run / "generation-checks.json", dict(state="passed", frame_count=len(checks),
            structure_check=structure_check, checks=checks, meshes=meshes,
            known_fixture_condition=True, same_fixture_acquisition_as_parent=True,
            new_synthetic_assembly_count=2, independent_capture=False, full_raster_gt_arrays=False))
        common.verify_sources(run, hashes)
        common.write_json(run / "prepared.json", dict(run_id=RUN_ID, state="prepared", source_sha256=hashes,
            method_freeze_sha256=method_sha, config_sha256=common.digest(CONFIG),
            input_manifest_path=(inputs / "manifest.json").relative_to(ROOT).as_posix(),
            input_sha256=common.digest(inputs / "manifest.json"),
            truth_manifest_path=(truth / "manifest.json").relative_to(ROOT).as_posix(),
            truth_sha256=common.digest(truth / "manifest.json"), generation_declaration_sha256=declaration_sha,
            truth_artifacts_sha256=common.digest(truth / "artifact_hashes.json"),
            generation_freeze_sha256=common.digest(run / "generation-freeze.json"),
            generation_checks_sha256=common.digest(run / "generation-checks.json"),
            declared_cad_sha256=common.digest(cad_path), frame_count=10,
            independent_ray_samples=sum(check["ray_check"]["samples"] for check in checks),
            surface_id_mismatches=sum(check["ray_check"]["surface_id_mismatches"] for check in checks),
            render_commands=commands, blender_version=render["blender_version"],
            opencv_version=cv2.__version__, numpy_version=np.__version__,
            acquisition_kind="controlled_synthetic_test", independent_capture=False,
            elapsed_seconds=time.perf_counter()-started))
        print("NOVEL_INPUTS_PREPARED", (inputs / "manifest.json").relative_to(ROOT).as_posix(),
              common.digest(inputs / "manifest.json"), flush=True)
    except Exception as error:
        common.write_json(run / "generation-failed.json", dict(state="failed", phase=phase,
            case_id=current_case, error_type=type(error).__name__, error=str(error),
            elapsed_seconds=time.perf_counter()-started, artifacts_preserved=True, automatic_retry=False))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-freeze", type=Path, required=True)
    parser.add_argument("--method-freeze-sha256", required=True)
    arguments = parser.parse_args()
    prepare(arguments.method_freeze, arguments.method_freeze_sha256)
