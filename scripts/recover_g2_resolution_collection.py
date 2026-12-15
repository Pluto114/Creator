"""Collect completed G2 workers rejected only by Windows launcher/worker PID mismatch.

This recovery never launches a worker, calls DA3, changes geometry, or edits the
source run. Its own evaluation uses the original frozen physical scorer.
"""

import argparse
import copy
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import run_g2_resolution_batch as g2
from creator_recon.domain.point_patch import VERSION, content_hash

ROOT = g2.ROOT
read, write, digest = g2.read, g2.write, g2.digest
COLLECT_FAILURE = dict(stage="collect", reason="ValueError('Worker result/binding/PID/call count mismatch')")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_worker_receipts(capture, started, normal, call, returned, job, plan_sha256):
    """Accept only the launcher-PID rejection, with all original other checks valid."""
    worker_pid, launcher_pid = normal.get("pid"), capture.get("pid")
    require(capture.get("exit_code") == 0 and capture.get("timed_out") is False
            and capture.get("termination") is None and capture.get("failure") == COLLECT_FAILURE,
            "Only an exit-0 collection PID mismatch is recoverable")
    require(type(worker_pid) is int and worker_pid > 0 and type(launcher_pid) is int
            and launcher_pid > 0 and worker_pid != launcher_pid
            and all(record.get("pid") == worker_pid for record in (started, call, returned)),
            "The four worker receipts must agree and differ only from the launcher PID")
    require(normal.get("gt_read") is False and normal.get("plan_sha256") == plan_sha256
            and started.get("plan_sha256") == plan_sha256
            and all(record.get("source_binding") == job for record in (capture, started, normal))
            and all(record.get("case_id") == job["case_id"] for record in (capture, started, normal)),
            "Worker plan, case or input source binding differs")
    require(capture.get("fresh_da3_calls") == capture.get("returned_da3_calls") == 1
            and normal.get("fresh_da3_calls") == 1 and call.get("count") == 1
            and call.get("process_res") == capture.get("process_res") == job["process_res"] == 756,
            "Exactly one completed original 756 inference call is required")
    g2.validate_rows(normal["rows"], (756,), job["case_id"])
    return dict(launcher_pid=launcher_pid, worker_pid=worker_pid,
                launcher_and_worker_pids_differ=True, all_worker_receipt_pids_match=True)


def artifact_hash(path, hashes, expected=None):
    sha = digest(path)
    if expected is not None:
        require(sha == expected, "Direct worker artifact changed: " + str(path))
    hashes[g2.relative(path)] = sha
    return sha


def bundle_identity(folder, kind, hashes):
    manifest_path = folder / "manifest.json"
    manifest = read(manifest_path)
    require(manifest["schema_version"] == VERSION and manifest["kind"] == kind
            and manifest["content_id"] == content_hash({k: v for k, v in manifest.items() if k != "content_id"}),
            "Worker bundle manifest identity changed")
    artifact_hash(manifest_path, hashes)
    for name, array in manifest["arrays"].items():
        require(array["file"] == name + ".npy", "Noncanonical bundle payload reference")
        artifact_hash(folder / array["file"], hashes, array["sha256"])
    return manifest


def validate_worker_artifacts(folder, job, normal, plan, hashes):
    """Check direct output identities; do not rerun inference, fitting or readout."""
    integration, report, source, rods = [read(folder / name) for name in
        ("integration.json", "depth/report.json", "rgb.json", "rods.json")]
    artifact_hash(folder / "rgb.json", hashes, job["source_rgb_sha256"])
    prediction_sha = artifact_hash(folder / "depth/prediction.npz", hashes, report["prediction_sha256"])
    artifact_hash(folder / "depth/raw-before-api.npz", hashes, report["raw_sha256"])
    require(integration["gt_read"] is False and report["gt_read"] is False and rods["gt_read"] is False
            and prediction_sha == integration["prediction_sha256"] == rods["prediction_sha256"]
            and report["source_binding"] == job
            and report["camera_input_sha256"] == job["camera_input_sha256"] == g2.point.canonical_hash(source["cameras"])
            and integration["source_frame_sha256"] == g2.point.canonical_hash(source["frames"])
            and integration["camera_sha256"] == g2.point.canonical_hash(rods["cameras"]),
            "Prediction, camera, RGB evidence or integration source identity differs")
    protocol = read(ROOT / plan["protocol_source"])
    require(report["ok"] is True and report["process_res"] == 756 and report["use_ray_pose"] is False
            and report["model"] == "depth-anything/DA3-LARGE-1.1"
            and report["model_revision"] == protocol["model_revision"]
            and report["upstream_commit"] == protocol["upstream_commit"],
            "Original worker used a different model or processing policy")
    bundle = folder / "bundle"
    base = bundle_identity(bundle / "base", "point_snapshot", hashes)
    require(base["metadata"]["source_prediction_sha256"] == prediction_sha
            and base["metadata"]["world_frame_id"] == "fixture-conditioned-prediction:" + prediction_sha
            and base["metadata"]["length_unit"] == "meter", "Base snapshot is not bound to this prediction")
    actual_base_hashes = {p.name: artifact_hash(p, hashes) for p in (bundle / "base").iterdir() if p.is_file()}
    require(actual_base_hashes == integration["base_file_sha256"], "Base snapshot bytes differ from integration")
    for name, field in (("points", "points_sha256"), ("point_ids", "point_ids_sha256")):
        array = np.load(bundle / "base" / (name + ".npy"), allow_pickle=False, mmap_mode="r")
        require(g2.upstream.array_hash(array) == integration[field], "Base array identity differs")
        del array
    case = next(c for c in plan["cases"] if c["case_id"] == job["case_id"])
    shape = report["outputs"]["depth"]["shape"]
    expected_frames = [dict(frame_id=f["view_id"], image_sha256=f["rgb_sha256"],
                            prediction_size_wh=[shape[2], shape[1]]) for f in case["frames"]]
    require(base["metadata"]["frames"] == expected_frames, "Base raster/RGB frame identity differs")
    patches = integration["patches"]
    require([p["method"] for p in patches] == list(g2.ARMS[1:]), "All five original native patches required")
    native = {"base": np.empty((0, 2, 3))}
    for patch in patches:
        arm = patch["method"]
        patch_folder = bundle / ("patch-" + arm)
        manifest = bundle_identity(patch_folder, "curve_patch", hashes)
        meta = manifest["metadata"]
        require(manifest["content_id"] == patch["patch_id"] and meta["base_snapshot_id"] == base["content_id"]
                and all(meta[k] == base["metadata"][k] for k in ("world_frame_id", "length_unit"))
                and meta["method"]["id"] == arm and meta["selection_sha256"] == patch["selection_sha256"]
                and manifest["arrays"]["suppressed_ids"]["shape"] == [0, 3], "Patch/base identity differs")
        segments = np.load(patch_folder / "segments.npy", allow_pickle=False)
        require(np.array_equal(segments, np.asarray(patch["native_segments"]).reshape(-1, 2, 3)),
                "Saved patch geometry differs from integration")
        native[arm] = segments
        source_name = ("refinement.json" if arm == "baseline_boundary" else "rods.json"
                       if arm in ("baseline", "cylinder_support") else arm + "-fit.json")
        artifact_hash(folder / source_name, hashes, patch["source_sha256"])
        require(all(e["source_sha256"] == patch["source_sha256"] for e in meta["evidence"]),
                "Native patch evidence source differs")
        for state, enabled in (("enabled", True), ("withdrawn", False)):
            path = ROOT / patch[state + "_path"]
            require(path.resolve() == (bundle / f"{arm}-{state}.json").resolve(), "Cross-worker candidate substitution")
            candidate = read(path)
            require(candidate["kind"] == "point_candidate_view" and candidate["schema_version"] == VERSION
                    and candidate["content_id"] == content_hash({k: v for k, v in candidate.items() if k != "content_id"})
                    and candidate["references"] == dict(snapshot="base", patch="patch-"+arm)
                    and candidate["base_snapshot_id"] == base["content_id"]
                    and candidate["patch_id"] == patch["patch_id"] and candidate["enabled"] is enabled,
                    "Candidate identity, base, patch or enabled state differs")
            artifact_hash(path, hashes)
    for row in normal["rows"]:
        require(np.array_equal(np.asarray(row["native_segments"]).reshape(-1, 2, 3), native[row["variant"]]),
                "Normal native geometry is not its own saved candidate")
    refinement = read(folder / "refinement.json")
    require(refinement["policy"] == plan["method_policy"]
            and refinement["context_sha256"] == integration["context_sha256"], "Boundary policy/context differs")
    for name in ("started.json", "normal.json", "inference-call.json", "inference-return.json",
                 "integration.json", "depth/report.json"):
        artifact_hash(folder / name, hashes)
    return dict(prediction_sha256=prediction_sha, base_snapshot_id=base["content_id"],
        normal_sha256=hashes[g2.relative(folder / "normal.json")],
        integration_sha256=hashes[g2.relative(folder / "integration.json")],
        model_report_sha256=hashes[g2.relative(folder / "depth/report.json")])


def collect(source_run, recovery_run):
    if recovery_run.exists():
        raise FileExistsError("Recovery run already exists; no source or destination files may be overwritten")
    require(source_run.resolve() != recovery_run.resolve(), "Recovery needs a new run directory")
    started = time.perf_counter()
    plan, _, frozen = g2.frozen_plan(source_run)
    manifest, original = read(source_run / "manifest.json"), read(source_run / "normal.json")
    require(manifest["state"] == "normal_complete" and manifest["plan_sha256"] == frozen["plan_sha256"]
            and digest(source_run / "normal.json") == manifest["normal_sha256"]
            and original["plan_sha256"] == frozen["plan_sha256"] and original["gt_read"] is False
            and original["fresh_da3_calls"] == original["returned_da3_calls"] == 2
            and original["failed_jobs"] == 2 and original["all_workers_complete"] is False,
            "Original full two-worker failed collection must be complete and unchanged")
    g2.validate_rows(original["rows"])
    cached = read(source_run / "cached-reference-normal.json")
    require([r for r in original["rows"] if r["process_res"] == 504] == cached["rows"], "Original 504 rows changed")
    rows, workers, hashes = copy.deepcopy(cached["rows"]), [], {}
    for job in plan["jobs"]:
        cid, label = job["case_id"], job["case_id"] + "-756"
        folder = source_run / label
        capture = read(source_run / (label + "-capture.json"))
        require(next(w for w in original["workers"] if w["case_id"] == cid) == capture,
                "Original aggregate capture differs from its saved capture")
        receipts = [read(folder / name) for name in
                    ("started.json", "normal.json", "inference-call.json", "inference-return.json")]
        identity = validate_worker_receipts(capture, *receipts, job, frozen["plan_sha256"])
        normal = receipts[1]
        failed = [r for r in original["rows"] if r["process_res"] == 756 and r["case_id"] == cid]
        require(failed == g2.failed_rows(cid, COLLECT_FAILURE), "Only original collection-failure placeholder rows may be recovered")
        identities = validate_worker_artifacts(folder, job, normal, plan, hashes)
        for name in (label + "-capture.json", label + ".stdout.log", label + ".stderr.log"):
            artifact_hash(source_run / name, hashes)
        rows.extend(dict(copy.deepcopy(row), recovered_worker_output=True, source_run_id=source_run.name,
                         source_worker_normal_sha256=identities["normal_sha256"]) for row in normal["rows"])
        workers.append(dict(case_id=cid, process_res=756, **identity, **identities,
            source_run_id=source_run.name, source_worker_folder=g2.relative(folder), source_binding=job,
            source_worker_plan_sha256=frozen["plan_sha256"], source_capture=capture,
            source_worker_elapsed_seconds=normal["elapsed_seconds"],
            source_integration_elapsed_seconds=normal["integration_elapsed_seconds"],
            fresh_da3_calls=0, source_756_calls=1, recovered=True))
    g2.validate_rows(rows)
    for name in ("normal.json", "manifest.json", "plan.json", "frozen-manifest.json",
                 "frozen-protocol.json", "cached-reference-normal.json"):
        artifact_hash(source_run / name, hashes)
    collector_path = Path(__file__).resolve()
    recovery_plan = copy.deepcopy(plan)
    recovery_plan.update(run_id=recovery_run.name, created_at=g2.now(), expected_fresh_da3_calls=0,
        expected_cached_rows=48, expected_new_rows=0, reference_504_rows=24, reused_756_rows=24,
        source_756_calls=2, new_da3_calls=0, recovery_of_run_id=source_run.name,
        source_plan_sha256=frozen["plan_sha256"], source_normal_sha256=manifest["normal_sha256"],
        collector_source=g2.relative(collector_path), recovery_reason="Windows venv launcher PID differs from its actual Python worker",
        recovery_source_artifact_hashes=hashes)
    recovery_plan["source_hashes"][g2.relative(collector_path)] = digest(collector_path)
    recovery_plan["direct_input_hashes"].update(hashes)
    recovery_run.mkdir(parents=True, exist_ok=False)
    for name in ("frozen-protocol.json", "cached-reference-normal.json"):
        shutil.copy2(source_run / name, recovery_run / name)
    for name in recovery_plan["source_hashes"]:
        target = recovery_run / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    write(recovery_run / "plan.json", recovery_plan)
    recovery_plan_sha = digest(recovery_run / "plan.json")
    write(recovery_run / "frozen-manifest.json", dict(state="frozen", run_id=recovery_run.name,
        plan_sha256=recovery_plan_sha, protocol_sha256=frozen["protocol_sha256"],
        cached_rows_sha256=digest(recovery_run / "cached-reference-normal.json"), gt_read=False))
    data = dict(run_id=recovery_run.name, rows=rows, workers=workers, adapter=plan["adapter"],
        method_policy=plan["method_policy"], physical_policy=plan["physical_policy"], plan_sha256=recovery_plan_sha,
        protocol_sha256=frozen["protocol_sha256"], reference_504_rows=24, reused_756_rows=24,
        reused_756_workers=2, new_da3_calls=0, fresh_da3_calls=0, source_756_calls=2,
        original_attempt_calls=2, returned_da3_calls=0, all_workers_complete=True, failed_jobs=0,
        source_run_id=source_run.name, source_normal_sha256=manifest["normal_sha256"],
        recovery_collection_elapsed_seconds=time.perf_counter()-started,
        timing_scope="Only recovery validation/collection; original worker/model costs remain in source receipts",
        gt_read=False, **g2.FLAGS)
    write(recovery_run / "normal.json", data)
    write(recovery_run / "manifest.json", dict(state="normal_complete", expected_rows=48,
        normal_sha256=digest(recovery_run / "normal.json"), plan_sha256=recovery_plan_sha,
        all_workers_complete=True, gt_read=False, recovery_of_run_id=source_run.name))
    print("G2_COLLECTION_RECOVERED", recovery_run.name, "rows", 48, "new_DA3", 0, "source_DA3", 2, flush=True)


def evaluate(run):
    if (run / "evaluation.json").exists():
        raise FileExistsError("Previous recovery evaluation is immutable")
    plan, _, frozen = g2.frozen_plan(run)
    manifest, data = read(run / "manifest.json"), read(run / "normal.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
            and digest(run / "normal.json") == manifest["normal_sha256"]
            and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"]
            and data["new_da3_calls"] == 0 and data["source_756_calls"] == 2,
            "Complete unchanged recovery normal must precede GT")
    g2.validate_rows(data["rows"])
    g2.upstream.verify_hashes(plan["scoring_source_hashes"])
    from run_g1_object_stroke_chain_readout import score_geometry

    require(plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen physical scoring policy changed")
    started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt/g1-object-scenes-v1-20261006/manifest.json"
    truth_sha = read(g2.upstream.rgb.SCENE / "prepared.json")["truth_sha256"]
    require(digest(truth_path) == truth_sha, "Original object GT changed")
    truths = {case["case_id"]: case["declared"] for case in read(truth_path)["cases"]}
    require(set(truths) == set(g2.CASES), "Both complete original GT objects required")
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    lookup = {g2.row_key(row): row for row in data["rows"]}
    comparisons = []
    for cid in g2.CASES:
        for arm in g2.ARMS:
            for fraction in g2.SCALES:
                first, second = [lookup[(cid, res, arm, fraction)] for res in (504, 756)]
                comparison = dict(case_id=cid, variant=arm, fraction=fraction)
                for metric in ("physical", "native_physical"):
                    a, b = first[metric], second[metric]
                    comparison[metric] = dict(reference_504=a, candidate_756=b, delta_756_minus_504={
                        key: b[key]-a[key] for key in a
                        if isinstance(a[key], (float, int)) and isinstance(b.get(key), (float, int))} if a and b else None)
                comparisons.append(comparison)
    summary = dict(total_rows=48, reference_504_rows=24, reused_756_rows=24, new_da3_calls=0, source_756_calls=2,
        complete_common_rows=sum(row["graph"]["state"] == "complete" for row in data["rows"]),
        failed_common_rows=sum(row["graph"]["state"] != "complete" for row in data["rows"]),
        scoring_errors=sum(bool(row["scoring_error"] or row["native_scoring_error"]) for row in data["rows"]))
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=truth_sha,
        normal_sha256=manifest["normal_sha256"], comparisons=comparisons, summary=summary,
        evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_RECOVERY_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "evaluate"))
    parser.add_argument("--source-run-id", default="g2-resolution-dev-20261018-001")
    parser.add_argument("--run-id", default="g2-resolution-dev-20261018-002")
    args = parser.parse_args()
    run = g2.upstream.run_path(args.run_id)
    if args.stage == "collect":
        sys.addaudithook(g2.upstream.rgb.block_truth)
        collect(g2.upstream.run_path(args.source_run_id), run)
    else:
        evaluate(run)


if __name__ == "__main__":
    main()
