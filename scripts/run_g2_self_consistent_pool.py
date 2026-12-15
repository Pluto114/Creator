"""Normalize 20 saved pools, record 40 slots, then inspect eight native snapshots."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_native_stroke_identity as native
import run_g2_quantized_band_admission as prior
from creator_eval import rod_all_assignment_association as association
from creator_eval import rod_compatible_evidence_identity as identity
from creator_eval import rod_fixture_finite as finite
from creator_eval import rod_foreground_identity as foreground
from creator_eval import rod_self_consistent_pool as method
from creator_eval.rod_cylinder_support import select_supported_cylinders

ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
g2, canonical_hash, json_ready = prior.g2, finite.canonical_hash, finite.json_ready
RUN_ID = "g2-self-consistent-pool-dev-20261105-001"
CONFIG = ROOT / "configs/g2_self_consistent_pool_dev_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-05-g2-self-consistent-pool-protocol.md"
REFERENCE = ROOT / ".runtime/experiments/g2-unified-seed-axis-dev-20261105-001/normal.json"
REFERENCE_SHA256 = "c954f04f4fe6386978b7f04db08091710fc16bb085ed02ecd9cf1480a5879efb"
ARMS = ("baseline", "cylinder_support")
NATIVE_SCOPE = "normalized_supplied_original_retained_pool_cap8_not_all_image_explanations"
FLAGS = dict(new_model_calls=0, new_da3_calls=0, new_scores=0, original_pool_recomputation_calls=0,
    image_extraction_calls=0, context_build_calls=0, boundary_refinement_calls=0, common_readout_calls=0,
    downstream_96_calls=0, profiler_enabled=False, gt_read=False)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def input_identity(frame, settings, maximum):
    return canonical_hash(dict(source_pool=frame["pool"], observations=frame["observations"],
        image_config=settings, maximum_iterations=maximum))


def native_control(row):
    return dict(native_state=row["native_state"], state=row["native_source_state"],
        segments=row["native_segments"], source_native_sha256=prior.native_hash(row))


def freeze(run):
    started = time.perf_counter()
    require(not run.exists() and run.name == RUN_ID, "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION
        and config["maximum_iterations"] == 32 and config["reference_normal_path"] == g2.relative(REFERENCE)
        and config["reference_normal_sha256"] == REFERENCE_SHA256, "Fixed normalization protocol differs")
    source = source_dir(config["source_run_id"])
    require(digest(source / "plan.json") == config["source_plan_sha256"]
        and digest(source / "normal.json") == config["source_normal_sha256"], "Complete source replay changed")
    source_plan, source_normal = read(source / "plan.json"), read(source / "normal.json")
    require(source_normal["gt_read"] is False and source_normal["complete_pool_equality_passed"]
        and len(source_normal["rows"]) == 40, "Complete exact historical pool replay required")
    require(digest(REFERENCE) == REFERENCE_SHA256, "Latest unified native reference changed")
    reference = read(REFERENCE)
    require(reference["gt_read"] is False and len(reference["rows"]) == 96, "Complete normal reference required")
    paths = {CONFIG, PROTOCOL, REFERENCE, source / "plan.json", source / "normal.json"}
    records, snapshots = [], []
    for cohort, run_id in config["method_run_ids"].items():
        plan_path = source_dir(run_id) / "plan.json"
        require(digest(plan_path) == config["method_plan_sha256"][cohort], "Original method plan changed")
        old = read(plan_path)
        require(canonical_hash(old["method"]) == config["original_method_sha256"]
            and old["method"]["image_hypotheses"] == config["image_hypotheses"], "Frozen original method changed")
        paths.add(plan_path)
        for binding in old["bindings"]:
            snapshot = {k: copy.deepcopy(binding[k]) for k in
                ("case_id", "process_res", "raw_path", "rods_path", "anchors")}
            snapshot.update(cohort=cohort, method=old["method"], controls={})
            raw_path, rods_path = (ROOT / snapshot[k] for k in ("raw_path", "rods_path"))
            for path in (raw_path, rods_path):
                require(digest(path) == old["direct_input_hashes"][g2.relative(path)], "Direct original input changed")
                paths.add(path)
            raw, rods = read(raw_path), read(rods_path)
            require(raw["gt_read_during_inference"] is False and rods["gt_read"] is False
                and raw["method_sha256"] == config["original_method_sha256"]
                and rods["result"]["evidence_input_sha256"] == canonical_hash(raw["frames"])
                and rods["result"]["camera_input_sha256"] == canonical_hash(rods["cameras"]), "Raw/camera binding changed")
            for arm in ARMS:
                controls = [r for r in reference["rows"] if all(r[k] == snapshot[k]
                    for k in ("cohort", "case_id", "process_res")) and r["variant"] == arm]
                require(len(controls) == 2 and native_control(controls[0]) == native_control(controls[1]),
                    "Native reference must agree across the two readout scales")
                snapshot["controls"][arm] = native_control(controls[0])
                if cohort == "guard":
                    original = next(m for m in rods["result"]["methods"] if m["method"] == arm)
                    require(original["state"] == controls[0]["native_source_state"]
                        and original["segments"] == controls[0]["native_segments"], "Current guard is not original native")
            for index, frame in enumerate(raw["frames"]):
                previous = [r for r in source_plan["records"] if r["raw_path"] == snapshot["raw_path"]
                    and r["frame_index"] == index]
                require(len(previous) == 1 and frame["view_id"] == previous[0]["view_id"]
                    and canonical_hash(frame["pool"]) == previous[0]["original_pool_sha256"]
                    and canonical_hash(frame["observations"]) == previous[0]["observation_sha256"], "Source frame differs")
                record = copy.deepcopy(previous[0])
                record["input_sha256"] = input_identity(frame, config["image_hypotheses"], config["maximum_iterations"])
                records.append(record)
            snapshots.append(snapshot)
    unique = {r["input_sha256"]: r for r in records}
    require(len(records) == 40 and len(unique) == 20 and len(snapshots) == 8
        and sum(r["original_candidate_count"] for r in unique.values()) == 3028, "Fixed complete source inventory differs")
    modules = ("rod_self_consistent_pool", "rod_candidate_pool", "rod_fixture_finite", "rod_multiview_candidates",
        "rod_all_assignment_association", "rod_candidate_association", "rod_candidate_extent", "rod_cylinder_support",
        "rod_cylinder_gate", "rod_radius_consistency", "rod_evidence", "line_controls", "native_diagnostics",
        "rod_foreground_identity", "rod_stroke_identity", "rod_compatible_evidence_identity",
        "rod_evidence_dominance_identity", "rod_observations")
    sources = {ROOT / "experiments/src/creator_eval" / (name + ".py") for name in modules}
    sources.update((Path(__file__).resolve(), Path(native.__file__).resolve(), Path(prior.__file__).resolve(),
        ROOT / "scripts/run_g1_object_rgb.py", ROOT / "scripts/run_g2_resolution_batch.py",
        ROOT / "tests/test_g2_self_consistent_pool.py"))
    hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    shutil.copy2(PROTOCOL, run / "protocol.md")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    plan = dict(run_id=RUN_ID, created_at=g2.now(), config=config, config_sha256=digest(CONFIG),
        protocol_sha256=digest(PROTOCOL), records=records, snapshots=snapshots, source_hashes=hashes,
        reference_normal_path=g2.relative(REFERENCE), reference_normal_sha256=REFERENCE_SHA256,
        direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)}, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter() - started))
    print("SELF_CONSISTENT_POOL_FROZEN", len(records), len(unique), flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-config.json") == plan["config_sha256"]
        and digest(run / "protocol.md") == plan["protocol_sha256"], "Frozen protocol changed")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha and digest(run / "source_snapshot" / name) == sha, "Frozen source changed: " + name)
    return plan, frozen


def native_snapshot(snapshot, raw, rods, cache, rows, counts):
    records = [r for r in rows if all(r[k] == snapshot[k] for k in ("cohort", "case_id", "process_res"))]
    result = {k: snapshot[k] for k in ("cohort", "case_id", "process_res")}
    result.update(state="blocked", error=None, reference_native=snapshot["controls"],
        arms={arm: dict(state="blocked", segments=None) for arm in ARMS},
        cap8_changed=any(r.get("cap8_changed", False) for r in records),
        image_pool_method_version=method.VERSION, native_input_scope=NATIVE_SCOPE,
        downstream_finite_parameter_sha256=canonical_hash(snapshot["method"]))
    require(len(records) == 5, "Five complete frame slots required before native work")
    if any(r["error"] is not None or not r["normalization_complete"] for r in records):
        result["reason"] = "one_or_more_pool_slots_failed_or_normalization_incomplete"
        counts["blocked_native_snapshots"] += 1
        return result
    if not result["cap8_changed"]:
        result.update(state="cached", reason="identical_full_cap8_candidates_with_same_cameras_observations_and_policies",
            arms=copy.deepcopy(snapshot["controls"]))
        counts["cached_native_snapshots"] += 1
        return result
    derived = copy.deepcopy(raw)
    for record in records:
        frame = derived["frames"][record["frame_index"]]
        frame["pool"] = cache[record["input_sha256"]]["result"]["pool"]
        frame["pool_sha256"] = canonical_hash(frame["pool"])
        frame["full_pool_count"] = len(frame["pool"]["candidates"])
        frame["retained_pool_count"] = min(frame["full_pool_count"], snapshot["method"]["candidate_cap"])
    result["derived_frames_sha256"] = canonical_hash(derived["frames"])
    result["camera_sha256"] = canonical_hash(rods["cameras"])
    counts["rebuilt_native_snapshots"] += 1
    if snapshot["cohort"] == "guard":
        counts["guard_fixture_reconstruction_calls"] += 1
        rebuilt = finite.reconstruct_fixture_narrow(derived["frames"], rods["cameras"], snapshot["method"])
        rebuilt["pool_budget"]["search_scope"] = NATIVE_SCOPE
        rebuilt["image_pool_method_version"] = method.VERSION
        rebuilt["method_sha256_scope"] = "unchanged_downstream_finite_parameters_not_complete_image_generator"
        counts["guard_association_attempted_seeds"] += rebuilt["association"]["attempted_combination_count"]
        result["native_artifact"] = rebuilt
        result["arms"] = {r["method"]: dict(state=r["state"], segments=r["segments"])
            for r in rebuilt["methods"]}
    else:
        views = native.native_views(derived, rods, snapshot["method"])
        observations = [f["observations"] for f in derived["frames"]]
        counts["legacy_association_calls"] += 1
        baseline = association.associate_all_assignments(views, snapshot["method"]["association_common"])
        result["association"] = baseline
        counts["legacy_association_attempted_seeds"] += baseline["attempted_combination_count"]
        require(baseline["search_complete"], "Incomplete new native association")
        counts["legacy_cylinder_selection_calls"] += 1
        cylinder = select_supported_cylinders(baseline, views, observations,
            snapshot["method"]["extent"], snapshot["method"]["cylinder_screen"])
        result["cylinder_proposal"] = cylinder
        require(cylinder["search_complete"], "Incomplete new cylinder selection")
        result["bundles"] = {}
        for arm, proposal in (("baseline", baseline), ("cylinder_support", cylinder)):
            counts["legacy_bundle_build_calls"] += 1
            bundle = foreground.build_anchor_proposals(proposal, views, observations, snapshot["method"]["extent"],
                snapshot["method"]["cylinder_screen"] if arm == "cylinder_support" else None)
            result["bundles"][arm] = bundle
            counts["legacy_finite_proposals"] += len(bundle["proposals"])
        for arm in ARMS:
            counts["legacy_identity_calls"] += 1
            result["arms"][arm] = identity.select_stroke_identity(result["bundles"][arm], views, observations,
                snapshot["anchors"])
    for arm in ARMS:
        current, control = result["arms"][arm], snapshot["controls"][arm]
        require(current["state"] in ("accepted", "rejected", "unresolved", "ambiguous")
            and (current["state"] == "accepted" or len(current["segments"]) == 0), "Invalid native output state")
        current["same_reference_geometry"] = canonical_hash(current["segments"]) == canonical_hash(control["segments"])
        current["same_reference_state"] = current["state"] == control["state"]
    result.update(state="complete", reason="new_pool_native_structure_only_no_common_context")
    return result


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal cannot be retried")
    write(run / "normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    for name, sha in plan["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Direct input changed: " + name)
    config, cache, rows, counts, raws = plan["config"], {}, [], Counter(), {}
    for record in plan["records"]:
        before = time.perf_counter()
        if record["raw_path"] not in raws:
            raws[record["raw_path"]] = read(ROOT / record["raw_path"])
        frame = raws[record["raw_path"]]["frames"][record["frame_index"]]
        key = input_identity(frame, config["image_hypotheses"], config["maximum_iterations"])
        require(key == record["input_sha256"], "Bound frame changed")
        reused = key in cache
        if not reused:
            entry = dict(error=None)
            try:
                counts["refine_pool_calls"] += 1
                output = method.refine_pool(frame["pool"], frame["observations"], config["image_hypotheses"],
                    maximum_iterations=config["maximum_iterations"])
                target = run / "unique-inputs" / key / "pool.json"
                target.parent.mkdir(parents=True, exist_ok=False)
                write(target, output)
                entry.update(result=json_ready(output), result_path=str(target.relative_to(run)), result_sha256=digest(target))
                require(output["source_pool_sha256"] == record["original_pool_sha256"]
                    and output["observations_sha256"] == record["observation_sha256"]
                    and output["config_sha256"] == canonical_hash(config["image_hypotheses"])
                    and output["maximum_iterations"] == 32 and output["policy"] == method.POLICY
                    and len(output["lineage"]) == len(output["pool"]["candidates"])
                    and output["normalization_complete"] == output["pool"]["normalization_complete"]
                    and output["normalization_complete"] == (not output["unresolved_sources"]), "New pool receipt binding differs")
                counts.update({"unique_" + k: v for k, v in output["counts"].items()})
            except Exception as exc:
                entry["error"] = repr(exc)
            cache[key] = entry
        else:
            counts["exact_input_reuses"] += 1
        entry, source_candidates = cache[key], frame["pool"]["candidates"]
        output = entry.get("result")
        candidates = output["pool"]["candidates"] if output else []
        row = dict(record, reused_input=reused, error=entry["error"], result_path=entry.get("result_path"),
            result_sha256=entry.get("result_sha256"), normalization_complete=bool(output and output["normalization_complete"]),
            source_candidate_count=len(source_candidates), output_candidate_count=len(candidates),
            new_pool_sha256=canonical_hash(output["pool"]) if output else None,
            full_candidates_exact=bool(output and source_candidates == candidates),
            source_candidates_sha256=canonical_hash(source_candidates),
            new_candidates_sha256=canonical_hash(candidates) if output else None,
            cap8_changed=output is None or source_candidates[:8] != candidates[:8],
            source_cap8_sha256=canonical_hash(source_candidates[:8]), new_cap8_sha256=canonical_hash(candidates[:8]) if output else None,
            counts=output["counts"] if output else None, elapsed_seconds=time.perf_counter() - before)
        rows.append(row)
        print("SELF_CONSISTENT_POOL_FRAME", record["case_id"], record["process_res"], record["view_id"],
            "complete", row["normalization_complete"], "reused", reused, "error", row["error"], flush=True)
    require(len(rows) == 40 and counts["refine_pool_calls"] == 20 and counts["exact_input_reuses"] == 20,
        "Complete fixed pool inventory required before native work")
    pool_elapsed = time.perf_counter() - started
    write(run / "pool-normal.json", dict(run_id=RUN_ID, rows=rows, counts=dict(counts),
        elapsed_seconds=pool_elapsed, plan_sha256=frozen["plan_sha256"], **FLAGS))
    snapshots = []
    for snapshot in plan["snapshots"]:
        before = time.perf_counter()
        try:
            result = native_snapshot(snapshot, raws[snapshot["raw_path"]], read(ROOT / snapshot["rods_path"]),
                cache, rows, counts)
        except Exception as exc:
            result = {k: snapshot[k] for k in ("cohort", "case_id", "process_res")}
            result.update(state="error", error=repr(exc),
                arms={arm: dict(state="error", segments=None) for arm in ARMS})
            counts["failed_native_snapshots"] += 1
        result["elapsed_seconds"] = time.perf_counter() - before
        target = run / "native" / f"{snapshot['case_id']}-{snapshot['process_res']}.json"
        target.parent.mkdir(exist_ok=True)
        write(target, finite._export_diagnostics(result))
        summary = {k: result[k] for k in ("cohort", "case_id", "process_res", "state", "error", "elapsed_seconds")}
        summary.update(result_path=str(target.relative_to(run)), result_sha256=digest(target),
            reference_native_states={arm: value["state"] for arm, value in snapshot["controls"].items()},
            arms={arm: {k: json_ready(value[k]) for k in
                ("state", "segments", "same_reference_state", "same_reference_geometry") if k in value}
                for arm, value in result["arms"].items()})
        snapshots.append(summary)
        print("SELF_CONSISTENT_NATIVE", snapshot["case_id"], snapshot["process_res"], result["state"], flush=True)
    counts["failed_pool_slots"] = sum(r["error"] is not None for r in rows)
    counts["incomplete_pool_slots"] = sum(not r["normalization_complete"] for r in rows)
    counts["complete_pool_slots"] = 40 - counts["incomplete_pool_slots"]
    counts["native_snapshot_slots"] = len(snapshots)
    counts["native_arm_slots"] = sum(len(s["arms"]) for s in snapshots)
    chair_changes = [s for s in snapshots if s["case_id"] == "chair01" and s["process_res"] == 504
        and s["state"] == "complete" and s["reference_native_states"]["baseline"] != "accepted"
        and s["arms"].get("baseline", {}).get("state") == "accepted"]
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, snapshots=snapshots, counts=dict(counts),
        pool_normal_sha256=digest(run / "pool-normal.json"),
        chair_accepted_native_snapshots=[s["process_res"] for s in chair_changes],
        downstream_decision="stop_at_normal_structure_pending_review" if chair_changes else "stop_no_legal_chair_identity_gain",
        quality_acceptance_claimed=False, source_inventory_scope=method.POLICY["scope"],
        count_basis="entrypoint counters and core declared TLS counts; no profiler; nested finite arithmetic is not separately counted",
        stage_elapsed_seconds=dict(pool=pool_elapsed, native=sum(s["elapsed_seconds"] for s in snapshots)),
        elapsed_seconds=time.perf_counter() - started, plan_sha256=frozen["plan_sha256"], **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_pool_slots=40, expected_native_snapshots=8, gt_read=False))
    write(run / "run-timing.json", dict(elapsed_seconds=time.perf_counter() - started, **FLAGS))
    print("SELF_CONSISTENT_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_pool_slots"] or counts["failed_native_snapshots"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal"))
    args = parser.parse_args()
    sys.addaudithook(prior.normal_guard)
    return globals()[args.stage](source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
