"""Direct normal inputs for the five-case fresh dual-family pipeline.

No saved camera, prediction, candidate pool or evaluation is a reconstruction
input. Scene receipts supply only the predeclared truth identity for a later
evaluation process; this loader never opens the truth artifact.
"""

import copy
import importlib.metadata
import json
from pathlib import Path

import run_g1_object_rgb as rgb

ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "fixture": ("rod-fixture-scenes-v1-20260927", ("r01", "r02", "r03")),
    "g1_object": ("g1-object-scenes-v1-20261006", ("chair01", "aframe01")),
}
VIEW_IDS = [f"view_{i:02d}" for i in range(5)]
MARKS = ROOT / "data/inputs/rgb-foreground-strokes-v1-20261009/manifest.json"
METHOD = ROOT / ".runtime/experiments/rod-fixture-narrow-v1-20260929/method_config.json"
METHOD_SHA256 = "b33ce471de3fbe6b7387d78494c7675108a68793fa9d68711a5eb6a1f4c3072e"
CAD_SHA256 = "98e4a41d83758e171aa72984258df7ade444570226a7234f0cc01d9c3d38bebd"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_inputs():
    """Validate 25 images and 30 existing marks, without creating a run."""
    hashes = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), "Direct input must remain inside the project")
        name, value = path.relative_to(ROOT).as_posix(), rgb.digest(path)
        require(expected is None or value == expected, "Direct input changed: " + name)
        require(name not in hashes or hashes[name] == value, "Conflicting direct input: " + name)
        hashes[name] = value
        return name, value

    method_record = rgb.read(METHOD)
    method = method_record["method"]
    require(rgb.canonical_hash(method) == METHOD_SHA256, "Original narrow method differs")
    rgb.narrow_method_policy(method)
    bind(METHOD)
    bind(MARKS)
    marks = rgb.read(MARKS)
    expected_ids = [cid for _, ids in SCENES.values() for cid in ids]
    require([c["case_id"] for c in marks["cases"]] == expected_ids, "Complete ordered five-case marks required")
    anchors = {c["case_id"]: copy.deepcopy(c["anchors"]) for c in marks["cases"]}
    cases, truths, cad = [], {}, None
    for cohort, (scene_id, case_ids) in SCENES.items():
        scene_root = ROOT / "data/inputs" / scene_id
        receipt_path = ROOT / ".runtime/experiments" / scene_id / "prepared.json"
        bind(receipt_path)
        receipt = rgb.read(receipt_path)
        require(receipt["run_id"] == scene_id, "Scene receipt identity differs")
        manifest_path = scene_root / "manifest.json"
        bind(manifest_path, receipt["input_sha256"])
        manifest = rgb.read(manifest_path)
        require(set(manifest) == rgb.ROOT_FIELDS and manifest["run_id"] == scene_id
            and [c["case_id"] for c in manifest["cases"]] == list(case_ids), "Anonymous five-case scene inventory differs")
        declared_cad = manifest["declared_cad"]
        require(set(declared_cad) == {"path", "sha256"}
            and declared_cad["path"] == f"data/inputs/{scene_id}/declared_cad.json"
            and declared_cad["sha256"] == receipt["declared_cad_sha256"] == CAD_SHA256,
            "Only the original shared metric fixture CAD is allowed")
        bind(ROOT / declared_cad["path"], CAD_SHA256)
        scene_cad = rgb.read(ROOT / declared_cad["path"])
        rgb.validate_cad(scene_cad)
        require(cad is None or cad == scene_cad, "Both scenes must use identical CAD")
        cad = scene_cad
        truths[cohort] = dict(scene_run_id=scene_id, declared_truth_sha256=receipt["truth_sha256"],
            path=f"data/eval_gt/{scene_id}/manifest.json", sha256=receipt["truth_sha256"],
            identity_source=receipt_path.relative_to(ROOT).as_posix(), truth_read=False)
        for case in manifest["cases"]:
            require(set(case) == {"case_id", "frames"}
                and [f.get("view_id") for f in case["frames"]] == VIEW_IDS, "Five ordered normal RGB frames required")
            for frame in case["frames"]:
                require(set(frame) == rgb.FRAME_FIELDS
                    and frame["rgb"] == f"data/inputs/{scene_id}/{case['case_id']}/{frame['view_id']}.png"
                    and frame["size_wh"] == [640, 480]
                    and frame["guide_xyxy"] == [[319.5, 20], [319.5, 459]]
                    and frame["guide_source"] == "fixed_screen_coordinates_independent_of_target_geometry",
                    "Original screen-coordinate guide or frame schema differs")
                bind(ROOT / frame["rgb"], frame["rgb_sha256"])
            frames = {f["view_id"]: f for f in case["frames"]}
            groups = {}
            for anchor in anchors[case["case_id"]]:
                require(set(anchor) == {"view_id", "xy", "uncertainty_xy_px", "rgb_sha256"}
                    and anchor["view_id"] in frames and anchor["rgb_sha256"] == frames[anchor["view_id"]]["rgb_sha256"]
                    and anchor["uncertainty_xy_px"] == [.5, .5]
                    and len(anchor["xy"]) == 2 and 0 <= anchor["xy"][0] < 640 and 0 <= anchor["xy"][1] < 480,
                    "Frozen visual stroke mark detached from its image")
                groups.setdefault(anchor["view_id"], []).append(anchor)
            require(len(groups) == 2 and all(len(v) == 3 and len({a["xy"][1] for a in v}) == 3
                for v in groups.values()), "Two independent views with three distinct frozen mark rows required")
            cases.append(dict(copy.deepcopy(case), cohort=cohort, kind=cohort, scene_run_id=scene_id))
    require([c["case_id"] for c in cases] == expected_ids, "Five-case input inventory differs")
    model_lock_path = ROOT / "configs/models.lock.json"
    bind(model_lock_path)
    lock = rgb.read(model_lock_path)
    model = next(m for m in lock["models"] if m["name"] == "large")
    model_root = ROOT / "models/da3-large" / model["revision"]
    model_files = []
    for item in model["files"]:
        path = model_root / item["name"]
        require(path.is_file() and path.stat().st_size == item["bytes"], "Missing or incomplete pinned local model: " + str(path))
        if item["name"] != "model.safetensors":
            bind(path, item["sha256"])
        model_files.append(dict(path=path.relative_to(ROOT).as_posix(), **item))
    distribution = importlib.metadata.distribution("depth-anything-3")
    installed = json.loads(distribution.read_text("direct_url.json") or "{}")
    require(installed.get("vcs_info", {}).get("commit_id") == lock["upstream_commit"], "Installed DA3 source commit differs")
    return dict(cases=cases, cad=cad, method=method, method_sha256=METHOD_SHA256,
        anchors=anchors, process_res=504, model="large", direct_hashes=hashes, truths=truths,
        original_case_ids=expected_ids, expected_frames=25, inherited_annotations=30, extra_annotations=0,
        source_policy="Only original scene RGB, known fixture CAD, frozen method and existing visual marks; fresh cameras/prediction/pools",
        local_model=dict(repo_id=model["repo_id"], revision=model["revision"], files=model_files,
            upstream_commit=lock["upstream_commit"], weight_hash_verification="smoke_da3 worker verifies before each model load"),
        gt_read=False, previous_outputs_used_as_reconstruction_inputs=False)
