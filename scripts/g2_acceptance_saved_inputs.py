"""Restore sealed refiner inputs without depth inference or reader regrouping."""

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))

import numpy as np  # noqa: E402
from creator_eval import live_seed_axis, rgb_chain_support, unified_seed_axis  # noqa: E402
from creator_eval.rgb_candidate_readout import support_views  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash, json_ready  # noqa: E402

CASES = ("r01", "r02", "r03", "chair01", "aframe01")
ARMS = ("base", "baseline", "cylinder_support", "depth_tls_single_span",
        "depth_ransac_single_span", "baseline_boundary")
SCALES = (.0025, .005)
SOURCE_RUNS = {504: "g2-acceptance-replay-dev-20261109-002",
               756: "g2-acceptance-756-dev-20261109-001"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(json_ready(value), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def source_folder(resolution, case_id):
    require(resolution in SOURCE_RUNS and case_id in CASES, "Unknown saved-input identity")
    return ROOT / ".runtime/experiments" / SOURCE_RUNS[resolution] / "rep-00/cases" / case_id


def restore_context(source, saved, prediction, base_manifest):
    """Rebuild array views only, retaining the original saved association."""
    frames = source["frames"]
    binding, association = saved["source_binding"], saved["association"]
    require(saved["gt_read"] is False and canonical_hash(association) == saved["sha256"]
            == binding["context_sha256"], "Saved association changed")
    require(canonical_hash(frames) == association["evidence_sha256"]
            == binding["evidence_sha256"], "Original RGB evidence changed")
    sizes = [f["prediction_size_wh"] for f in base_manifest["metadata"]["frames"]]
    require(len(sizes) == 5 and all(size == sizes[0] for size in sizes), "Five matching processed sizes required")
    require([f["frame_id"] for f in base_manifest["metadata"]["frames"]]
            == [f["view_id"] for f in frames], "Original frame order changed")
    with np.load(prediction, allow_pickle=False) as archive:
        # Never materialize depth, confidence or image members.
        k, e = archive["intrinsics"], archive["extrinsics"]
    require(k.dtype == e.dtype == np.dtype("float32") and k.shape == (5, 3, 3)
            and e.shape == (5, 3, 4), "Original float32 exported cameras required")
    require(all(f["size_wh"] == frames[0]["size_wh"] for f in frames), "Equal original RGB sizes required")
    scale = np.asarray(sizes[0], float) / np.asarray(frames[0]["size_wh"], float)
    lifted = np.diag([*(1 / scale), 1.]) @ k.astype(float)
    lifted[:, :2, 2] -= .5
    cameras = copy.deepcopy(source["cameras"])
    for camera, calibration, extrinsic in zip(cameras, lifted, e.astype(float)):
        camera.update(K_index=calibration.tolist(), world_to_camera_cv=extrinsic.tolist(),
                      camera_source="exact_conditioned_prediction_export_lifted_to_original_RGB")
    require(canonical_hash(cameras) == association["cameras_sha256"]
            == binding["cameras_sha256"], "Restored exported cameras differ")
    views = support_views(frames, cameras)
    members = []
    for frame, view in zip(frames, views):
        require(canonical_hash(frame["observations"]) == frame["observation_sha256"]
                and canonical_hash(frame["pool"]) == frame["pool_sha256"], "Original observations or line pool changed")
        if not association["fallback_to_raw_union"]:
            lines = np.asarray([item["line"] for item in frame["pool"]["candidates"]], float).reshape(-1, 3)
            norms = np.linalg.norm(lines[:, :2], axis=1)
            require(np.isfinite(lines).all() and np.all(norms > 1e-12), "Finite image lines required")
            members.append(rgb_chain_support._row_members(frame, lines / norms[:, None], view,
                association["policy"]["row_inlier_distance_px"]))
    return dict(views=views, row_members=members, association=association,
                sha256=saved["sha256"], raw_frames=frames)


class SavedCase:
    """One case at a time; every used file is checked against its sealed receipt."""

    def __init__(self, resolution, case_id):
        self.resolution, self.case_id = resolution, case_id
        self.folder = source_folder(resolution, case_id)
        self.hashes, self.cache = {}, {}
        self.completed = self.load("completed.json", sealed=False)
        self.output_binding = self.load("output-binding.json", sealed=False)
        require(self.hashes[relative(self.folder / "output-binding.json")]
                == self.completed["output_binding_sha256"] and self.completed["complete_execution"] is True
                and self.completed["failed_rows"] == 0, "Complete sealed source worker required")
        self.normal = self.load("normal.json")
        require(self.hashes[relative(self.folder / "normal.json")] == self.completed["normal_sha256"]
                and self.normal["gt_read"] is False, "Saved normal changed")
        self.saved = self.load("context.json")
        self.source = self.load("rgb.json")
        self.native = self.load("native-inputs.json")
        self.integration = self.load("integration.json")
        self.base_manifest = self.load("bundle/base/manifest.json")
        self.report = self.load("depth/report.json")
        prediction = self.check(self.folder / "depth/prediction.npz")
        require(self.base_manifest["metadata"]["source_prediction_sha256"] == self.hashes[relative(prediction)]
                and self.saved["source_binding"]["base_snapshot_id"] == self.base_manifest["content_id"],
                "Original camera/base binding differs")
        self.context = restore_context(self.source, self.saved, prediction, self.base_manifest)
        for track, name in (("strategy", "rows"), ("parent", "parent_rows")):
            rows = self.normal[name]
            require(len(rows) == 12 and {(r["variant"], r["fraction"]) for r in rows}
                    == {(arm, scale) for arm in ARMS for scale in SCALES}, "Complete twelve-slot track required")
            for row in rows:
                require(row["process_res"] == resolution and row["case_id"] == case_id
                        and row["repeat"] == 0 and row["error"] is None and row["native_state"] == "complete",
                        "Successful source row identity required")
                require(row["native_segments"] == self.native[track][row["variant"]]["segments"],
                        "Saved native segments differ")

    def check(self, path, sealed=True):
        path = Path(path).resolve()
        require(path.is_relative_to(self.folder) and path.name != "native-flow.json", "Saved input escaped allowed case")
        key = relative(path)
        sha = digest(path)
        if sealed:
            item = self.output_binding["files"][key]
            require(item["sha256"] == sha and item["bytes"] == path.stat().st_size, "Sealed saved input changed: " + key)
        self.hashes[key] = sha
        return path

    def load(self, name, sealed=True):
        return read(self.check(self.folder / name, sealed))

    def restore(self, row):
        graph, pre = row["pre_unified_graph"], row["pre_admission_graph"]
        require(canonical_hash(graph) == row["quantized_graph_sha256"]
                and canonical_hash(pre) == row["pre_admission_sha256"], "Saved graph hash differs")
        branch = unified_seed_axis.route(graph, pre)
        require(branch == row["unified_route"], "Saved route differs")
        reference = row["seed_recovery"]
        seeds = actual = local = None
        if branch == "passthrough":
            require(reference is None, "Passthrough has unexpected seeds")
            restored = unified_seed_axis.input_binding(graph, pre)
        else:
            require(isinstance(reference, dict), "Active route missing saved seed receipt")
            path = self.check(ROOT / reference["receipt_path"])
            require(self.hashes[relative(path)] == reference["receipt_sha256"], "Seed receipt changed")
            key = reference["scope_sha256"]
            if key not in self.cache:
                receipt = read(path)
                require(canonical_hash(receipt["scope"]) == receipt["scope_sha256"] == key
                        and receipt["source_binding"] == self.saved["source_binding"]
                        and receipt["gt_read"] is False, "Original seed scope differs")
                arrays = {}
                for name, item in receipt["artifacts"].items():
                    array_path = self.check(ROOT / item["path"])
                    require(self.hashes[relative(array_path)] == item["file_sha256"], "Seed array bytes changed")
                    arrays[name] = np.load(array_path, allow_pickle=False)
                seeds, actual, packed = [arrays[name] for name in ("seed-points", "actual-points", "packed-seed-mask")]
                for name, array, count in (("seed_points", seeds, "seed_count"), ("actual_points", actual, "actual_point_count")):
                    require(array.dtype == np.dtype("float64") and array.shape == (receipt[count], 3)
                            and np.isfinite(array).all() and canonical_hash(array) == receipt[name + "_sha256"],
                            "Exact saved coordinates required")
                require(packed.dtype == np.dtype("uint8") and packed.ndim == 1
                        and hashlib.sha256(packed.tobytes()).hexdigest() == receipt["support_set_sha256"], "Saved seed mask changed")
                assignments = receipt["selected_assignments"]
                require(canonical_hash(assignments) == receipt["selected_assignments_sha256"], "Saved assignments changed")
                local = dict(self.context, association=dict(self.context["association"],
                    assignments=assignments, chain_count=len(assignments)))
                self.cache[key] = (seeds, actual, local, receipt, live_seed_axis.context_digest(local))
            seeds, actual, local, receipt, local_sha = self.cache[key]
            scope = receipt["scope"]
            selected_graph = pre if branch == "rejected_seed" else graph
            selected = selected_graph["selected_readout"]
            require(all(scope[k] == row[k] for k in ("cohort", "case_id", "process_res", "base_snapshot_id"))
                    and scope["native_segments_sha256"] == canonical_hash(row["native_segments"])
                    and scope["voxel_size_m"] == selected_graph["voxel_size"]
                    and scope["support_set_sha256"] == selected["support_set_sha256"]
                    and scope["actual_points_sha256"] == selected["actual_points_sha256"], "Seed receipt selected scope differs")
            require(all(reference[k] == receipt[k] for k in ("seed_count", "actual_point_count",
                "seed_points_sha256", "actual_points_sha256", "support_set_sha256")), "Saved seed reference differs")
            restored = dict(method_version=unified_seed_axis.VERSION, route=branch,
                pre_admission_graph_sha256=canonical_hash(pre), parent_graph_sha256=canonical_hash(graph),
                seed_points_sha256=canonical_hash(seeds), actual_points_sha256=canonical_hash(actual),
                local_context_content_sha256=local_sha)
        require(restored == row["unified_input_binding"], "Complete original refiner input binding differs")
        return dict(pre_admission_graph=pre, seed_points=seeds, actual_points=actual, local_context=local)

    def inventory(self):
        records = []
        for track, field in (("parent", "parent_rows"), ("strategy", "rows")):
            for row in self.normal[field]:
                self.restore(row)
                records.append(dict(track=track, variant=row["variant"], fraction=row["fraction"],
                    route=row["unified_route"], source_row_sha256=canonical_hash(row),
                    input_binding=row["unified_input_binding"], seed_recovery=row["seed_recovery"]))
        return dict(process_res=self.resolution, case_id=self.case_id, source_folder=relative(self.folder),
            rows=records, unique_seed_receipts=len(self.cache), direct_hashes=dict(self.hashes),
            all_original_input_bindings_verified=True, no_new_reader_or_fit=True, gt_read=False)
