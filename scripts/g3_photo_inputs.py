"""Bound RGB/fixture/annotation inputs for the frozen photo workflow.

This is a new input contract, not a saved-result adapter. Its first version
explicitly retains the five-view 640x480 fixture protocol and fixed method.
No calibration, model inference, output lookup or scoring runs during prepare.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import re
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "creator-photo-request-1"
HOST_SCHEMA = "creator-photo-host-1"
INPUT_SCHEMA = "creator-photo-input-1"
MARKS_SCHEMA = "creator-photo-marks-1"
METHOD_VERSION = "source-aware-rgb-gap-pipeline-1+photo-job-1"
INPUT_STAGE = "original_rgb_public_fixture_explicit_marks"
METHOD_FREEZE_SHA = "56ba529335428533862cb674e35fa73d43c410f86f54582bd9c19b0c18a5bdc8"
METHOD_SHA = "b33ce471de3fbe6b7387d78494c7675108a68793fa9d68711a5eb6a1f4c3072e"
CAD_SHA = "98e4a41d83758e171aa72984258df7ade444570226a7234f0cc01d9c3d38bebd"
ROI = {"kind": "fixed_screen_band", "guide_xyxy": [[319.5, 20], [319.5, 459]]}
NEW_SOURCES = (
    "scripts/g3_photo_inputs.py", "scripts/prepare_photo_job.py",
    "scripts/g3_photo_job.py", "scripts/run_photo_job.py",
    "scripts/environment_paths.py", "scripts/smoke_da3.py", "scripts/thin_pack_oracle_worker.py",
    "scripts/thin_pack_gt.py",
    "reconstruction/src/creator_recon/infrastructure/process_supervisor.py",
    "blender_addon/creator_recon/__init__.py",
    "blender_addon/creator_recon/bridge/job_controller.py",
    "blender_addon/creator_recon/bridge/photo_history.py",
    "blender_addon/creator_recon/operators/jobs.py",
    "blender_addon/creator_recon/properties/__init__.py",
    "blender_addon/creator_recon/ui/__init__.py",
    "blender_addon/creator_recon/bridge/job_runtime.py",
    "blender_addon/creator_recon/bridge/configuration.py",
    "blender_addon/creator_recon/bridge/owned_process.py",
    "blender_addon/creator_recon/bridge/review_loader.py",
    "blender_addon/creator_recon/bridge/review_payload.py",
    "blender_addon/creator_recon/bridge/acceptance_payload.py",
    "blender_addon/creator_recon/importing/review.py", "configs/models.lock.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON field: " + key)
            result[key] = value
        return result

    def reject(value):
        raise ValueError("Nonfinite JSON value: " + value)

    raw = Path(path).read_bytes()
    require(len(raw) <= 2 * 1024 * 1024, "Input metadata exceeds 2 MiB")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=reject)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def project_path(name, *, input_only=False):
    require(isinstance(name, str) and "\\" not in name and ":" not in name
        and not PurePosixPath(name).is_absolute()
        and all(part not in ("", ".", "..") for part in name.split("/")), "Invalid project-relative path")
    path = ROOT.joinpath(*PurePosixPath(name).parts).resolve()
    allowed = ROOT / "data/inputs" if input_only else ROOT
    require(path.is_relative_to(allowed.resolve()), "Path escaped allowed input root")
    require(not any(part in ("eval_gt", "evaluation", "staging", "rendered-rgb") for part in path.parts)
        and path.name not in ("normal.json", "evaluation.json", "final-decision.json", "native-flow.json"),
        "Photo input cannot read ground truth, scores or reconstruction results")
    return path


def checked_ref(record, hashes, *, input_only=False):
    require(isinstance(record, dict) and set(record) == {"path", "sha256"}, "File reference requires path and SHA256")
    expected = record["sha256"]
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid SHA256")
    path = project_path(record["path"], input_only=input_only)
    actual = sha(path)
    require(actual == expected, "Input checksum differs: " + record["path"])
    hashes[record["path"]] = actual
    return path


def _identity(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value),
        label + " must contain 1-128 letters, digits, dots, underscores or hyphens")


def _fields(value, names, label):
    require(isinstance(value, dict) and set(value) == set(names.split()), label + " fields differ")


def _xy(value):
    return (isinstance(value, list) and len(value) == 2 and all(type(n) in (int, float)
        and math.isfinite(n) for n in value) and 0 <= value[0] < 640 and 0 <= value[1] < 480)


def source_hashes(frozen):
    """Bind frozen Python/backend configuration plus this job's own entry points."""
    hashes = {}
    for name, expected in frozen["source_hashes"].items():
        if (name.startswith(("experiments/src/", "reconstruction/src/", "scripts/", "backends/da3/"))
                and Path(name).suffix in (".py", ".yaml")):
            actual = sha(project_path(name))
            require(actual == expected, "Frozen method source changed: " + name)
            hashes[name] = actual
    for name in NEW_SOURCES:
        hashes[name] = sha(project_path(name))
    return dict(sorted(hashes.items()))


def _model(frozen, hashes):
    path = project_path("configs/models.lock.json")
    hashes["configs/models.lock.json"] = sha(path)
    lock = read_json(path)
    selected = [entry for entry in lock["models"] if entry["name"] == "large"]
    require(len(selected) == 1, "Exactly one large model lock entry required")
    entry, model = selected[0], copy.deepcopy(frozen["local_model"])
    require(entry["repo_id"] == model["repo_id"] and entry["revision"] == model["revision"]
        and lock["upstream_commit"] == model["upstream_commit"], "Pinned model identity differs")
    require([{key: item[key] for key in ("name", "bytes", "sha256")} for item in model["files"]]
        == entry["files"], "Pinned model file inventory differs")
    for item in model["files"]:
        expected_path = f"models/da3-large/{model['revision']}/{item['name']}"
        require(item["path"] == expected_path, "Model path differs from actual runner lookup")
        actual = project_path(item["path"])
        require(actual.is_file() and actual.stat().st_size == item["bytes"], "Pinned model file unavailable")
        if item["name"] != "model.safetensors":
            checked_ref({"path": item["path"], "sha256": item["sha256"]}, hashes)
    distribution = importlib.metadata.distribution("depth-anything-3")
    installed = json.loads(distribution.read_text("direct_url.json") or "{}")
    require(installed.get("vcs_info", {}).get("commit_id") == model["upstream_commit"],
        "Installed DA3 commit differs")
    return model


def validate_manifest(manifest_path):
    """Return (case, plan, frozen) from original input files only."""
    manifest_path = Path(manifest_path).resolve()
    require(manifest_path.is_relative_to((ROOT / "data/inputs").resolve()),
        "Photo manifests must be inside project data/inputs")
    hashes = {manifest_path.relative_to(ROOT).as_posix(): sha(manifest_path)}
    manifest = read_json(manifest_path)
    _fields(manifest, "schema input_id case_id target_request frames declared_cad marks method_freeze roi process_res model provenance",
        "Photo manifest")
    require(manifest["schema"] == INPUT_SCHEMA, "Unsupported photo input schema")
    _identity(manifest["input_id"], "Input identity")
    _identity(manifest["case_id"], "Case identity")
    require(isinstance(manifest["target_request"], str) and 0 < len(manifest["target_request"]) <= 2000,
        "Explicit local target description required")
    require(manifest["process_res"] == 504 and manifest["model"] == "large",
        "Photo v1 supports the frozen large/504 method only")
    require(manifest["roi"] == ROI, "Photo v1 requires the declared fixed screen band")
    provenance = manifest["provenance"]
    _fields(provenance, "kind source_note independent_capture", "Input provenance")
    require(provenance["kind"] in ("existing_synthetic_integration_replay", "user_capture")
        and type(provenance["independent_capture"]) is bool
        and isinstance(provenance["source_note"], str) and bool(provenance["source_note"]), "Input provenance required")
    require(provenance["kind"] != "existing_synthetic_integration_replay"
        or provenance["independent_capture"] is False, "Synthetic replay is not independent capture")
    method_ref = manifest["method_freeze"]
    require(method_ref.get("sha256") == METHOD_FREEZE_SHA, "Only the declared frozen method is supported")
    frozen = read_json(checked_ref(method_ref, hashes))
    require(canonical(frozen["method"]) == frozen["method_sha256"] == METHOD_SHA,
        "Original narrow method differs")
    cad_path = checked_ref(manifest["declared_cad"], hashes, input_only=True)
    require(manifest["declared_cad"]["sha256"] == CAD_SHA, "Same public metric fixture CAD required")
    cad = read_json(cad_path)
    require(cad == frozen["cad"], "Public fixture CAD differs from frozen method")
    frames = manifest["frames"]
    require(isinstance(frames, list) and len(frames) == 5, "Photo v1 requires exactly five ordered RGB frames")
    views, seen_paths, prepared_frames = {}, set(), []
    for frame in frames:
        _fields(frame, "view_id rgb rgb_sha256 size_wh", "RGB frame")
        _identity(frame["view_id"], "View identity")
        require(frame["view_id"] not in views and frame["rgb"] not in seen_paths, "Duplicate view or image path")
        require(frame["size_wh"] == [640, 480], "Photo v1 requires original 640x480 RGB")
        rgb_path = checked_ref({"path": frame["rgb"], "sha256": frame["rgb_sha256"]}, hashes, input_only=True)
        with Image.open(rgb_path) as image:
            require(image.size == (640, 480) and image.getexif().get(274, 1) == 1,
                "RGB dimensions/orientation differ; provide orientation-normalized originals")
            require(getattr(image, "n_frames", 1) == 1 and image.mode in ("RGB", "RGBA", "L"),
                "A static RGB-compatible image is required")
            image.verify()
        views[frame["view_id"]] = frame
        seen_paths.add(frame["rgb"])
        prepared_frames.append(dict(copy.deepcopy(frame), guide_xyxy=copy.deepcopy(ROI["guide_xyxy"]),
            guide_source="fixed_screen_coordinates_independent_of_target_geometry"))
    marks = read_json(checked_ref(manifest["marks"], hashes, input_only=True))
    _fields(marks, "schema case_id source gt_used method_outputs_used source_note anchors", "Target marks")
    require(marks["schema"] == MARKS_SCHEMA and marks["case_id"] == manifest["case_id"]
        and marks["source"] == "explicit_rgb_annotation" and marks["gt_used"] is False
        and marks["method_outputs_used"] is False and isinstance(marks["source_note"], str)
        and bool(marks["source_note"]), "RGB-only target marks with declared provenance required")
    groups = {}
    require(isinstance(marks["anchors"], list), "Explicit marks must be a list")
    for anchor in marks["anchors"]:
        _fields(anchor, "view_id xy uncertainty_xy_px rgb_sha256", "Target mark")
        require(anchor["view_id"] in views and anchor["rgb_sha256"] == views[anchor["view_id"]]["rgb_sha256"]
            and anchor["uncertainty_xy_px"] == [.5, .5] and _xy(anchor["xy"]), "Target mark detached from original RGB")
        groups.setdefault(anchor["view_id"], []).append(anchor)
    require(len(groups) == 2 and all(len(group) == 3 and len({a["xy"][1] for a in group}) == 3
        for group in groups.values()), "Two marked views with three distinct rows each are required")
    model = _model(frozen, hashes)
    sources = source_hashes(frozen)
    case = dict(case_id=manifest["case_id"], frames=prepared_frames,
        kind="photo_job", cohort="photo_job", target_request=manifest["target_request"])
    plan = dict(cases=[case], method=copy.deepcopy(frozen["method"]), method_sha256=METHOD_SHA,
        cad=cad, anchors={case["case_id"]: copy.deepcopy(marks["anchors"])}, process_res=504,
        model="large", config={"model": "large"}, local_model=model, source_hashes=sources,
        direct_hashes=hashes, method_freeze_sha256=METHOD_FREEZE_SHA, input_id=manifest["input_id"],
        provenance=provenance, roi=copy.deepcopy(ROI), gt_read=False,
        previous_outputs_used_as_reconstruction_inputs=False)
    return case, plan, frozen


def input_binding(case, plan):
    return canonical({key: plan[key] for key in ("method_sha256", "cad", "anchors", "process_res", "model",
        "local_model", "direct_hashes", "input_id", "provenance", "roi")} | {"case": case})


def load_inputs(folder, expected_sha):
    folder = Path(folder).resolve()
    require(folder.is_relative_to(ROOT), "Photo job must be inside the project")
    require(sha(folder / "request.json") == expected_sha, "Request checksum differs")
    request = read_json(folder / "request.json")
    _fields(request, "schema job_id document_id row_key method_version model sources manifest selection input_binding input_stage gt_read",
        "Photo request")
    require(request["schema"] == SCHEMA and request["method_version"] == METHOD_VERSION
        and request["input_stage"] == INPUT_STAGE and request["gt_read"] is False, "Unsupported photo request")
    _identity(request["job_id"], "Job identity")
    require(isinstance(request["document_id"], str) and 0 < len(request["document_id"]) <= 128,
        "Document identity required")
    require(isinstance(request["row_key"], str) and 0 < len(request["row_key"]) <= 512, "Row identity required")
    selection = request["selection"]
    _fields(selection, "track variant fraction", "Photo selection")
    require(selection["track"] == "strategy" and selection["variant"] == "baseline"
        and selection["fraction"] in (.0025, .005), "Unsupported photo selection")
    manifest_path = checked_ref(request["manifest"], {}, input_only=True)
    case, plan, _ = validate_manifest(manifest_path)
    require(request["model"] == plan["local_model"] and request["sources"] == plan["source_hashes"],
        "Bound method/model source changed")
    require(request["input_binding"] == input_binding(case, plan), "Photo input binding differs")
    snapshots = folder / "source_snapshot"
    require(snapshots.is_dir(), "Prepared source snapshot is missing")
    require({path.relative_to(snapshots).as_posix() for path in snapshots.rglob("*") if path.is_file()}
        == set(request["sources"]), "Prepared source snapshot inventory differs")
    for name, expected in request["sources"].items():
        snapshot = (snapshots / name).resolve()
        require(snapshot.is_relative_to(snapshots.resolve()) and sha(snapshot) == expected,
            "Prepared source snapshot changed: " + name)
    return request, case, plan
