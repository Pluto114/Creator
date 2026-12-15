"""Immutable, GT-free context diagnosis of all four completed independent-object jobs."""

import shutil
import sys
import time
from itertools import combinations
from pathlib import Path

import run_g2_independent_objects as batch

g2 = batch.g2
ROOT, read, write, digest = batch.ROOT, batch.read, batch.write, batch.digest
SOURCE_ID = "g2-independent-objects-20261022-001"
RUN_ID = "g2-independent-failure-diagnostic-20261022-001"
JOBS = tuple((cid, res) for cid in batch.CASES for res in batch.RESOLUTIONS)
ZERO_COST = dict(new_da3_calls=0, new_rgb_calibration_calls=0, annotation_revisions=0,
                native_refit_calls=0, boundary_refinement_calls=0, common_readout_calls=0,
                scoring_calls=0, gt_read=False, physical_deepseek_calls=0)
JOB_FILES = ("rgb.json", "depth/report.json", "rods.json", "depth_tls_single_span-fit.json",
             "depth_ransac_single_span-fit.json", "refinement.json", "integration.json", "normal.json",
             "failure.json", "started.json", "inference-call.json", "inference-return.json",
             "bundle/base/manifest.json") + tuple(
    name for arm in batch.ARMS[1:] for name in
    (f"bundle/{arm}-enabled.json", f"bundle/{arm}-withdrawn.json", f"bundle/patch-{arm}/manifest.json"))


def load_optional(path):
    return read(path) if path.is_file() else None


def metadata_native(folder, rods, failure):
    """Summarize saved outcomes and declared array metadata, without loading arrays."""
    base = load_optional(folder / "bundle/base/manifest.json")
    output = [dict(variant="base", native_state="not_applicable", segment_count=None,
        base_metadata_available=base is not None, base_content_id=base["content_id"] if base else None,
        declared_point_count=base["arrays"]["points"]["shape"][0] if base else None,
        base_arrays_loaded=False)]
    native = {row["method"]: row for row in rods["result"]["methods"]} if rods else {}
    for arm in batch.ARMS[1:]:
        row = dict(variant=arm, native_state="unavailable", segment_count=None, reasons=[],
                   geometry_recomputed=False, metadata_binding_checked=False)
        if arm in ("baseline", "cylinder_support"):
            result = native.get(arm)
            if result is not None:
                row.update(native_state=result["state"], segment_count=len(result["segments"]),
                           reasons=result["rejection_reasons"])
        elif arm == "baseline_boundary":
            record = load_optional(folder / "refinement.json")
            if record is not None:
                result = record["refinement"]
                row.update(native_state=result["state"], segment_count=len(result["segments"]),
                           reasons=result["rejection_reasons"], context_sha256=record["context_sha256"])
            elif failure is not None:
                row.update(native_state="error", reasons=[failure["reason"]],
                           source_failure_stage=failure["stage"], boundary_output_absent=True)
        else:
            record = load_optional(folder / (arm + "-fit.json"))
            if record is not None:
                batch.require(record["method"] == arm and record["gt_read"] is False, "Native fit identity differs")
                row.update(native_state=record["state"], native_outcome=record.get("outcome"),
                           segment_count=len(record["segments"]), reasons=[record["reason"]] if record["reason"] else [])
        patch = load_optional(folder / f"bundle/patch-{arm}/manifest.json")
        enabled = load_optional(folder / f"bundle/{arm}-enabled.json")
        withdrawn = load_optional(folder / f"bundle/{arm}-withdrawn.json")
        row["patch_metadata_available"] = patch is not None
        if patch is not None and base is not None:
            batch.require(patch["metadata"]["base_snapshot_id"] == base["content_id"]
                and patch["metadata"]["method"]["id"] == arm
                and patch["arrays"]["segments"]["shape"] == [row["segment_count"], 2, 3],
                "Saved native result and matching base/patch metadata differ")
            for candidate, expected_enabled in ((enabled, True), (withdrawn, False)):
                batch.require(candidate is not None and candidate["base_snapshot_id"] == base["content_id"]
                    and candidate["patch_id"] == patch["content_id"] and candidate["enabled"] is expected_enabled,
                    "Saved candidate metadata differs from its native patch/base")
            row.update(metadata_binding_checked=True, patch_content_id=patch["content_id"],
                declared_segments_sha256=patch["arrays"]["segments"]["sha256"],
                patch_outcome=patch["metadata"]["outcome"], native_arrays_loaded=False)
        if row["native_state"] == "unavailable":
            row["reasons"] = ["corresponding_saved_native_source_absent"]
        output.append(row)
    return output


def inspect_job(source, source_plan, source_normal, item):
    started = time.perf_counter()
    cid, res = item["case_id"], item["process_res"]
    folder = source / f"{cid}-{res}"
    capture = read(source / f"{cid}-{res}-capture.json")
    failure = load_optional(folder / "failure.json")
    result = dict(case_id=cid, process_res=res, state="unavailable", source_exit_code=capture["exit_code"],
        source_failure=failure, source_capture_failure=capture.get("failure"),
        source_common_row_states=[dict(variant=r["variant"], fraction=r["fraction"], state=r["graph"]["state"],
            reason=r["graph"].get("reason")) for r in source_normal["rows"]
            if r["case_id"] == cid and r["process_res"] == res],
        missing_source_files=item["missing_source_files"], context_reconstruction_calls=0, **ZERO_COST)
    try:
        rgb, report, rods = [load_optional(folder / name) for name in ("rgb.json", "depth/report.json", "rods.json")]
        result["saved_native_summary"] = metadata_native(folder, rods, failure)
        if rgb is None or report is None or rods is None:
            result["reason"] = "saved_rgb_report_or_exported_camera_record_absent"
            return result
        planned = next(job for job in source_plan["jobs"] if job["case_id"] == cid and job["process_res"] == res)
        binding = capture["source_binding"]
        batch.require(all(binding.get(key) == value for key, value in planned.items())
            and binding["plan_sha256"] == digest(source / "plan.json")
            and digest(folder / "rgb.json") == binding["rgb_sha256"]
            and rgb["input_case_sha256"] == binding["input_case_sha256"]
            and not rgb["gt_read_during_inference"] and not rods["gt_read"]
            and rods["cameras_recomputed_from_prediction_export"] is True
            and rods["prediction_sha256"] == report["prediction_sha256"] and report["process_res"] == res
            and report["source_binding"] == binding, "Saved context inputs no longer match their own frozen job")
        pools = [len(frame["pool"]["candidates"]) for frame in rgb["frames"]]
        pair_count = sum(a*b for a, b in combinations(pools, 2))
        result["context_reconstruction_calls"] = 1
        context_started = time.perf_counter()
        context = g2.build_context(rgb["frames"], rods["cameras"], source_plan["anchors"][cid])
        association = context["association"]
        batch.require(association["pool_counts"] == pools and association["pair_count"] == pair_count,
                      "Reconstructed context counters differ from saved RGB pools")
        integration = load_optional(folder / "integration.json")
        if capture["exit_code"] == 0:
            batch.require(integration is not None and integration["context_sha256"] == context["sha256"]
                and integration["camera_sha256"] == g2.point.canonical_hash(rods["cameras"])
                and integration["source_frame_sha256"] == g2.point.canonical_hash(rgb["frames"]),
                "Successful source job's saved integration context differs")
        result.update(state="diagnosed", context_sha256=context["sha256"], association=association,
            pool_counts=pools, pair_count=pair_count, maximum_pairs=association["policy"]["maximum_pairs"],
            pair_budget_exceeded=pair_count > association["policy"]["maximum_pairs"],
            maximum_chains=association["policy"]["maximum_chains"],
            fallback_to_raw_union=association["fallback_to_raw_union"], context_reason=association["reason"],
            original_success_context_sha_verified=capture["exit_code"] == 0,
            context_elapsed_seconds=time.perf_counter()-context_started,
            common_readout_recovery_claimed=False)
    except Exception as exc:
        result.update(state="diagnostic_error", diagnostic_error=repr(exc))
    finally:
        result["elapsed_seconds"] = time.perf_counter()-started
    return result


def main():
    source = g2.upstream.run_path(SOURCE_ID)
    run = g2.upstream.run_path(RUN_ID)
    batch.require(not run.exists(), "Existing diagnosis is immutable; no overwrite or rerun")
    protocol = read(source / "frozen-protocol.json")
    sys.addaudithook(batch.normal_guard(protocol))
    batch.require((source / "normal.json").is_file() and (source / "manifest.json").is_file(),
                  "All four source jobs and the complete normal inventory must finish first")
    source_plan, _, frozen = batch.frozen_plan(source)
    normal, manifest = read(source / "normal.json"), read(source / "manifest.json")
    batch.require(manifest["state"] == "normal_complete" and manifest["normal_sha256"] == digest(source / "normal.json")
        and normal["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"] and normal["gt_read"] is False,
        "Unchanged complete source normal inventory required")
    batch.validate_rows(normal["rows"])
    batch.require([(w["case_id"], w["process_res"]) for w in normal["workers"]] == list(JOBS),
                  "All four ordered source jobs required, including failures")
    paths = {source / name for name in ("plan.json", "frozen-protocol.json", "frozen-manifest.json", "normal.json", "manifest.json")}
    items = []
    for cid, res in JOBS:
        folder = source / f"{cid}-{res}"
        capture_path = source / f"{cid}-{res}-capture.json"
        capture = read(capture_path)
        batch.require(capture == next(w for w in normal["workers"] if (w["case_id"], w["process_res"]) == (cid, res)),
                      "Source normal and saved worker capture differ")
        paths.add(capture_path)
        paths.add(source / "rgb" / cid / "capture.json")
        shared = source / "rgb" / cid / "rgb.json"
        if shared.is_file():
            paths.add(shared)
        available = [name for name in JOB_FILES if (folder / name).is_file()]
        paths.update(folder / name for name in available)
        items.append(dict(case_id=cid, process_res=res, available_source_files=available,
                          missing_source_files=[name for name in JOB_FILES if name not in available]))
    started = time.perf_counter()
    plan = dict(run_id=RUN_ID, source_run_id=SOURCE_ID, created_at=g2.now(), actor="Codex internal runner",
        source_plan_sha256=frozen["plan_sha256"], source_normal_sha256=manifest["normal_sha256"],
        source_original_da3_calls=normal["fresh_da3_calls"], source_original_returned_da3_calls=normal["returned_da3_calls"],
        source_original_elapsed_seconds=normal["elapsed_seconds"], source_cost_owner=SOURCE_ID,
        jobs=items, expected_job_count=4, source_common_inventory_preserved_rows=48,
        direct_source_hashes={g2.relative(path): digest(path) for path in sorted(paths)},
        original_algorithm_source_hashes=source_plan["source_hashes"],
        inspector_source_sha256=digest(Path(__file__)), protocol="saved_context_diagnosis_only_no_method_change",
        common_readout_recovery_claimed=False, **ZERO_COST)
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), run / Path(__file__).name)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen_diagnostic", plan_sha256=digest(run / "plan.json"),
                                             inspector_source_sha256=plan["inspector_source_sha256"], gt_read=False))
    results = []
    for item in items:
        result = inspect_job(source, source_plan, normal, item)
        write(run / f"{item['case_id']}-{item['process_res']}.json", result)
        results.append(result)
        print("G2_CONTEXT_DIAGNOSTIC", item["case_id"], item["process_res"], result["state"], flush=True)
    g2.upstream.verify_hashes(plan["direct_source_hashes"])
    g2.upstream.verify_hashes(plan["original_algorithm_source_hashes"])
    batch.require(digest(Path(__file__)) == plan["inspector_source_sha256"], "Diagnostic source changed")
    write(run / "diagnostic.json", dict(run_id=RUN_ID, source_run_id=SOURCE_ID, jobs=results,
        plan_sha256=digest(run / "plan.json"), total_jobs=len(results),
        diagnosed_jobs=sum(row["state"] == "diagnosed" for row in results),
        context_reconstruction_calls=sum(row["context_reconstruction_calls"] for row in results),
        source_original_da3_calls=normal["fresh_da3_calls"], source_cost_owner=SOURCE_ID,
        elapsed_seconds=time.perf_counter()-started, common_readout_recovery_claimed=False, **ZERO_COST))
    write(run / "manifest.json", dict(state="diagnostic_complete", expected_jobs=4,
        diagnostic_sha256=digest(run / "diagnostic.json"), plan_sha256=digest(run / "plan.json"), **ZERO_COST))


if __name__ == "__main__":
    main()
