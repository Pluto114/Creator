"""Anonymous two-condition RGB inputs; truth identity only, never truth content."""

import copy
import importlib.metadata
import json
import math
from pathlib import Path

import run_g1_object_rgb as rgb

ROOT = Path(__file__).resolve().parents[1]
VERSION = "source-aware-rgb-gap-inputs-1"
SCENE_ID = "g2-rgb-gap-scenes-v1-20261030"
CASES = ("gap01", "gap02")
VIEW_IDS = [f"view_{i:02d}" for i in range(5)]
MARKS = ROOT / "data/inputs/g2-source-aware-gap-marks-20261107-001/manifest.json"
METHOD = ROOT / ".runtime/experiments/rod-fixture-narrow-v1-20260929/method_config.json"
METHOD_SHA256 = "b33ce471de3fbe6b7387d78494c7675108a68793fa9d68711a5eb6a1f4c3072e"
CAD_SHA256 = "98e4a41d83758e171aa72984258df7ade444570226a7234f0cc01d9c3d38bebd"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_inputs():
    """Bind ten fresh images, fixed metric CAD and twelve RGB-only marks."""
    hashes = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), "Input must remain inside this project")
        name, value = path.relative_to(ROOT).as_posix(), rgb.digest(path)
        require(expected is None or value == expected, "Input changed: " + name)
        require(name not in hashes or hashes[name] == value, "Conflicting input: " + name)
        hashes[name] = value
        return value

    bind(METHOD)
    method = rgb.read(METHOD)["method"]
    require(rgb.canonical_hash(method) == METHOD_SHA256, "Original method differs")
    rgb.narrow_method_policy(method)
    receipt_path = ROOT / ".runtime/experiments" / SCENE_ID / "prepared.json"
    bind(receipt_path)
    receipt = rgb.read(receipt_path)
    require(receipt["run_id"] == SCENE_ID and receipt["frame_count"] == 10
        and receipt["acquisition_kind"] == "controlled_synthetic_test"
        and receipt["independent_capture"] is False
        and receipt["synthetic_object_family_count"] == 1 and receipt["condition_count"] == 2,
        "Complete two-condition synthetic generation receipt required")
    scene_root = ROOT / "data/inputs" / SCENE_ID
    bind(scene_root / "manifest.json", receipt["input_sha256"])
    manifest = rgb.read(scene_root / "manifest.json")
    require(set(manifest) == rgb.ROOT_FIELDS and manifest["run_id"] == SCENE_ID
        and [c["case_id"] for c in manifest["cases"]] == list(CASES),
        "Complete ordered anonymous input inventory required")
    cad_record = manifest["declared_cad"]
    require(set(cad_record) == {"path", "sha256"}
        and cad_record["path"] == f"data/inputs/{SCENE_ID}/declared_cad.json"
        and cad_record["sha256"] == receipt["declared_cad_sha256"] == CAD_SHA256,
        "Only original metric fixture CAD is permitted")
    bind(ROOT / cad_record["path"], CAD_SHA256)
    cad = rgb.read(ROOT / cad_record["path"])
    rgb.validate_cad(cad)
    bind(MARKS)
    marks = rgb.read(MARKS)
    require(marks["run_id"] == MARKS.parent.name
        and [c["case_id"] for c in marks["cases"]] == list(CASES),
        "Both fixed RGB-only annotation cases required")
    anchors, cases = {}, []
    for case, mark_case in zip(manifest["cases"], marks["cases"]):
        require(set(case) == {"case_id", "frames"}
            and [f.get("view_id") for f in case["frames"]] == VIEW_IDS,
            "Five ordered anonymous frames required")
        for frame in case["frames"]:
            require(set(frame) == rgb.FRAME_FIELDS
                and frame["rgb"] == f"data/inputs/{SCENE_ID}/{case['case_id']}/{frame['view_id']}.png"
                and frame["size_wh"] == [640, 480]
                and frame["guide_xyxy"] == [[319.5, 20], [319.5, 459]]
                and frame["guide_source"] == "fixed_screen_coordinates_independent_of_target_geometry",
                "RGB frame or fixed screen guide schema differs")
            bind(ROOT / frame["rgb"], frame["rgb_sha256"])
        frames = {f["view_id"]: f for f in case["frames"]}
        require(mark_case["state"] in ("available", "unavailable"), "Explicit visual annotation state required")
        if mark_case["state"] == "unavailable":
            anchors[case["case_id"]] = []
            cases.append(dict(copy.deepcopy(case), cohort="rgb_gap", kind="rgb_gap", scene_run_id=SCENE_ID,
                annotation_state="unavailable", annotation_reason=mark_case.get("reason")))
            continue
        groups = {}
        for anchor in mark_case["anchors"]:
            require(set(anchor) == {"view_id", "xy", "uncertainty_xy_px", "rgb_sha256"}
                and anchor["view_id"] in ("view_00", "view_03")
                and anchor["rgb_sha256"] == frames[anchor["view_id"]]["rgb_sha256"]
                and anchor["uncertainty_xy_px"] == [.5, .5]
                and len(anchor["xy"]) == 2 and all(math.isfinite(float(x)) for x in anchor["xy"])
                and 0 <= anchor["xy"][0] < 640 and 0 <= anchor["xy"][1] < 480,
                "Visual interior mark detached from its image")
            groups.setdefault(anchor["view_id"], []).append(anchor)
        require(set(groups) == {"view_00", "view_03"}
            and all(len(group) == 3 and len({a["xy"][1] for a in group}) == 3 for group in groups.values()),
            "Exactly three distinct mark rows in each fixed annotation view required")
        anchors[case["case_id"]] = copy.deepcopy(mark_case["anchors"])
        cases.append(dict(copy.deepcopy(case), cohort="rgb_gap", kind="rgb_gap", scene_run_id=SCENE_ID,
            annotation_state="available"))
    lock_path = ROOT / "configs/models.lock.json"
    bind(lock_path)
    lock = rgb.read(lock_path)
    model = next(m for m in lock["models"] if m["name"] == "large")
    model_root = ROOT / "models/da3-large" / model["revision"]
    model_files = []
    for item in model["files"]:
        path = model_root / item["name"]
        require(path.is_file() and path.stat().st_size == item["bytes"], "Missing pinned local model: " + str(path))
        if item["name"] != "model.safetensors":
            bind(path, item["sha256"])
        model_files.append(dict(path=path.relative_to(ROOT).as_posix(), **item))
    installed = json.loads(importlib.metadata.distribution("depth-anything-3").read_text("direct_url.json") or "{}")
    require(installed.get("vcs_info", {}).get("commit_id") == lock["upstream_commit"], "DA3 source commit differs")
    return dict(cases=cases, cad=cad, method=method, method_sha256=METHOD_SHA256,
        anchors=anchors, process_res=504, model="large", direct_hashes=hashes,
        truths=dict(rgb_gap=dict(scene_run_id=SCENE_ID, path=f"data/eval_gt/{SCENE_ID}/manifest.json",
            sha256=receipt["truth_sha256"], identity_source=receipt_path.relative_to(ROOT).as_posix(), truth_read=False)),
        inputs_version=VERSION, original_case_ids=list(CASES), expected_frames=10,
        inherited_annotations=0, expected_annotations=12, extra_annotations=sum(map(len, anchors.values())),
        annotation_provenance=copy.deepcopy(marks),
        source_policy="Published anonymous RGB, original fixture CAD and new RGB-only marks; one fresh camera/depth/base per condition shared across both tracks",
        local_model=dict(repo_id=model["repo_id"], revision=model["revision"], files=model_files,
            upstream_commit=lock["upstream_commit"], weight_hash_verification="smoke_da3 verifies before each model load"),
        acquisition_kind="controlled_synthetic_test", independent_capture=False,
        synthetic_object_family_count=1, condition_count=2,
        gt_read=False, previous_outputs_used_as_reconstruction_inputs=False)
