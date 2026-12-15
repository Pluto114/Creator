"""Output-only mark admission on saved safe-pruned graphs; no search or readout rerun."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_independent_objects as batch
from creator_eval import rgb_mark_admissibility_readout as admission

g2 = batch.g2
ROOT, read, write, digest, require = batch.ROOT, batch.read, batch.write, batch.digest, batch.require
RUN_ID = "g2-mark-admission-dev-20261027-001"
SOURCE_ID = "g2-safe-pruned-search-dev-20261024-001"
SOURCE_TRACK = "safe_pruned_search"
TRACKS = ("cached_parent", "mark_admission")
FLAGS = dict(development_run=True, previously_seen_objects=True, blind_evaluation=False,
    independent_real_capture=False, g2_qualified=False, output_admission_only=True,
    new_da3_calls=0, new_rgb_calibration_calls=0, original_native_refit_calls=0,
    boundary_refinement_calls=0, full_reader_calls=0, context_search_calls=0,
    annotation_revisions=0, physical_deepseek_calls=0)


def inventory(tracks=TRACKS):
    return [dict(item, track=track) for track in tracks for item in batch.inventory()]


def row_key(row):
    return (row["track"], *batch.row_key(row))


def validate_rows(rows, tracks=TRACKS):
    expected = {row_key(r) for r in inventory(tracks)}
    require(len(rows) == len(expected) and {row_key(r) for r in rows} == expected,
            "Complete unique row inventory required, including unavailable and empty results")


def native_identity(row):
    return g2.point.canonical_hash({k: v for k, v in row.items() if k.startswith("native_")})


def validate_protocol(protocol):
    expected = dict(schema_version=1, run_id=RUN_ID, source_run_id=SOURCE_ID, source_track=SOURCE_TRACK,
        scene_run_id="g2-independent-scenes-v1-20261022", cases=list(batch.CASES),
        resolutions=list(batch.RESOLUTIONS), arms=list(batch.ARMS), scales=list(batch.SCALES),
        expected_rows=96, expected_cached_rows=48, expected_fresh_rows=48, planned_admission_calls=48,
        planned_projection_view_restores=4, admission_version=admission.VERSION,
        admission_policy=admission.POLICY, physical_policy=g2.PHYSICAL_POLICY,
        adapter="creator_eval.rgb_mark_admissibility_readout:admit_graph")
    require(all(protocol.get(k) == v for k, v in expected.items()), "Fixed mark-admission protocol differs")
    require(protocol["cost_policy"] == dict(automatic_retry=False, new_annotations=0, new_rgb_calibrations=0,
        new_da3_calls=0, new_native_fits=0, new_boundary_refinements=0, new_context_searches=0,
        new_full_readouts=0), "Only cached-graph admission is permitted")


def freeze(run, protocol_path):
    require(not run.exists(), "Existing attempt is immutable")
    started = time.perf_counter()
    protocol = read(protocol_path)
    validate_protocol(protocol)
    require(run.name == RUN_ID, "Fixed new run identity required")
    source = g2.upstream.run_path(SOURCE_ID)
    old_plan, old_frozen, old_manifest, data = [read(source / n) for n in
        ("plan.json", "frozen-manifest.json", "manifest.json", "normal.json")]
    require(old_frozen["state"] == "frozen" and old_manifest["state"] == "normal_complete"
        and old_plan["run_id"] == data["run_id"] == SOURCE_ID and data["gt_read"] is False
        and old_manifest["normal_sha256"] == digest(source / "normal.json")
        and data["plan_sha256"] == old_manifest["plan_sha256"] == old_frozen["plan_sha256"] == digest(source / "plan.json")
        and old_frozen["protocol_sha256"] == old_plan["protocol_sha256"] == digest(source / "frozen-protocol.json")
        and old_plan["physical_policy"] == data["physical_policy"] == g2.PHYSICAL_POLICY,
        "Complete unchanged source normal and frozen plan identities required")
    validate_rows(data["rows"], ("cached_original", SOURCE_TRACK))
    parent = [r for r in data["rows"] if r["track"] == SOURCE_TRACK]
    validate_rows(parent, (SOURCE_TRACK,))
    cached = [dict(copy.deepcopy(r), track="cached_parent", cached_readout=True,
                   parent_track=SOURCE_TRACK, parent_source_run_id=SOURCE_ID) for r in parent]
    paths = {protocol_path.resolve()} | {source / n for n in
        ("plan.json", "frozen-manifest.json", "frozen-protocol.json", "manifest.json", "normal.json")}
    bindings = []
    for cid in batch.CASES:
        for res in batch.RESOLUTIONS:
            folder = source / f"{cid}-{res}"
            binding = next(b for b in old_plan["bindings"] if (b["case_id"], b["process_res"]) == (cid, res))
            raw_path, rods_path, context_path = ROOT / binding["raw_path"], ROOT / binding["rods_path"], folder / "context.json"
            require(digest(raw_path) == old_plan["direct_input_hashes"][g2.relative(raw_path)]
                and digest(rods_path) == old_plan["direct_input_hashes"][g2.relative(rods_path)],
                "Only actual reused RGB/exported-camera files are verified; their identity must match the source plan")
            raw, rods, saved = read(raw_path), read(rods_path), read(context_path)
            selected = [r for r in parent if (r["case_id"], r["process_res"]) == (cid, res)]
            association = saved["association"]
            require(saved["gt_read"] is False and saved["sha256"] == g2.point.canonical_hash(association)
                and association["evidence_sha256"] == g2.point.canonical_hash(raw["frames"])
                and association["cameras_sha256"] == g2.point.canonical_hash(rods["cameras"])
                and all(r["context_sha256"] == saved["sha256"]
                    and r["graph"].get("chain_context_sha256") == saved["sha256"] for r in selected)
                and raw["gt_read_during_inference"] is False and rods["gt_read"] is False,
                "Saved compact graphs must use their exact original context/RGB/cameras")
            paths.update((raw_path, rods_path, context_path))
            bindings.append(dict(case_id=cid, process_res=res, raw_path=g2.relative(raw_path),
                rods_path=g2.relative(rods_path), context_path=g2.relative(context_path), context_sha256=saved["sha256"],
                native_identity_sha256={str(r["variant"])+":"+str(r["fraction"]): native_identity(r) for r in selected}))
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(admission.__file__).resolve()}
    source_hashes = {g2.relative(path): digest(path) for path in sorted(sources)}
    for name, actual in source_hashes.items():
        if name in old_plan["source_hashes"]:
            require(actual == old_plan["source_hashes"][name], "Reused normal/scoring source changed: " + name)
    historical = [r for r in data["rows"] if r["track"] == "cached_original"]
    plan = dict(run_id=run.name, source_run_id=SOURCE_ID, source_track=SOURCE_TRACK, created_at=g2.now(),
        protocol_sha256=digest(protocol_path), source_normal_sha256=old_manifest["normal_sha256"],
        source_plan_sha256=old_frozen["plan_sha256"], scene_run_id=old_plan["scene_run_id"],
        declared_truth_sha256=old_plan["declared_truth_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        admission_version=admission.VERSION, admission_policy=admission.POLICY, bindings=bindings, inventory=inventory(),
        source_hashes=source_hashes, direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)},
        scoring_source_hashes={name: source_hashes[name] for name in g2.SCORING_SOURCES},
        history_reference=dict(source_run_id=SOURCE_ID, excluded_track="cached_original", excluded_rows=len(historical),
            excluded_unavailable_rows=sum(r["graph"]["state"] != "complete" for r in historical), copied=False),
        parent_cost=dict(owner=SOURCE_ID, normal_elapsed_seconds=data["elapsed_seconds"],
            context_calls=data["context_calls"], boundary_refinement_calls=data["boundary_refinement_calls"],
            readout_calls=data["readout_calls"]),
        expected_rows=96, planned_admission_calls=48, planned_projection_view_restores=4, gt_read=False, **FLAGS)
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(protocol_path, run / "frozen-protocol.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run / "cached-normal.json", dict(rows=cached, gt_read=False))
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        protocol_sha256=plan["protocol_sha256"], cached_normal_sha256=digest(run / "cached-normal.json")))
    write(run / "freeze-timing.json", dict(elapsed_seconds=time.perf_counter()-started,
        recursive_ancestor_audit=False, unused_base_arrays_hashed=False, gt_read=False))
    print("G2_MARK_ADMISSION_FROZEN", run.name, "cached48/new48/no_geometry_recomputation", flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    validate_protocol(read(run / "frozen-protocol.json"))
    require(plan["run_id"] == run.name and plan["gt_read"] is False and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-protocol.json") == frozen["protocol_sha256"] == plan["protocol_sha256"]
        and digest(run / "cached-normal.json") == frozen["cached_normal_sha256"]
        and plan["admission_version"] == admission.VERSION and plan["admission_policy"] == admission.POLICY
        and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen admission plan/protocol/cache differs")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, frozen


def normal(run):
    total_started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), plan_sha256=frozen["plan_sha256"]))
    execution_started = time.perf_counter()
    cached = read(run / "cached-normal.json")["rows"]
    rows, snapshots = list(cached), []
    for binding in plan["bindings"]:
        cid, res = binding["case_id"], binding["process_res"]
        before = time.perf_counter()
        context, restore_error = None, None
        capture = dict(case_id=cid, process_res=res, projection_view_restore_calls=0, admission_calls=0)
        try:
            raw, rods, saved = [read(ROOT / binding[name]) for name in ("raw_path", "rods_path", "context_path")]
            require(saved["sha256"] == binding["context_sha256"] == g2.point.canonical_hash(saved["association"]),
                    "Saved context identity changed")
            capture["projection_view_restore_calls"] = 1
            context = dict(views=g2.point.support_views(raw["frames"], rods["cameras"]),
                           association=saved["association"], sha256=saved["sha256"])
        except Exception as exc:
            restore_error = repr(exc)
        capture["projection_view_restore_elapsed_seconds"] = time.perf_counter()-before
        if restore_error is not None:
            capture["restore_error"] = restore_error
        for parent in cached:
            if (parent["case_id"], parent["process_res"]) != (cid, res):
                continue
            call_started = time.perf_counter()
            row = copy.deepcopy(parent)
            row.update(track="mark_admission", cached_readout=False, parent_source_run_id=SOURCE_ID,
                       parent_track=SOURCE_TRACK, parent_graph_sha256=g2.point.canonical_hash(parent["graph"]))
            row["parent_reader_elapsed_seconds"] = row.pop("reader_elapsed_seconds", None)
            try:
                require(restore_error is None, "Projection-view restoration failed: " + str(restore_error))
                capture["admission_calls"] += 1
                row["graph"] = admission.admit_graph(parent["graph"], context)
                row["admission_error"] = None
            except Exception as exc:
                row["admission_error"] = repr(exc)
                row["graph"] = dict(state="error", reason=repr(exc), segments=[],
                    axis_admission=dict(status="error", accepted=None, parent_state=parent["graph"]["state"]))
            row["admission_elapsed_seconds"] = time.perf_counter()-call_started
            expected = binding["native_identity_sha256"][str(row["variant"])+":"+str(row["fraction"])]
            require(native_identity(row) == native_identity(parent) == expected, "Admission changed original native fields")
            rows.append(row)
        capture.update(elapsed_seconds=time.perf_counter()-before,
            admission_status_counts=dict(Counter(r["graph"]["axis_admission"]["status"] for r in rows
                if r["track"] == "mark_admission" and (r["case_id"], r["process_res"]) == (cid, res))))
        write(run / f"{cid}-{res}-capture.json", capture)
        snapshots.append(capture)
        print("G2_MARK_ADMISSION_JOB", cid, res, capture["admission_status_counts"], flush=True)
    validate_rows(rows)
    execution_elapsed = time.perf_counter()-execution_started
    frozen_plan(run)
    admitted_rows = [r for r in rows if r["track"] == "mark_admission"]
    data = dict(run_id=run.name, rows=rows, snapshots=snapshots, cached_rows=48, new_rows=48,
        projection_view_restore_calls=sum(s["projection_view_restore_calls"] for s in snapshots),
        admission_calls=sum(s["admission_calls"] for s in snapshots),
        admission_status_counts=dict(Counter(r["graph"]["axis_admission"]["status"] for r in admitted_rows)),
        admission_errors=sum(r["admission_error"] is not None for r in admitted_rows),
        execution_elapsed_seconds=execution_elapsed, total_normal_elapsed_seconds=time.perf_counter()-total_started,
        parent_cost=plan["parent_cost"], history_reference=plan["history_reference"], physical_policy=g2.PHYSICAL_POLICY,
        plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"], gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("G2_MARK_ADMISSION_NORMAL_COMPLETE", len(rows), "actual_admission_calls", data["admission_calls"], flush=True)
    if data["admission_errors"]:
        raise SystemExit(1)


def evaluate(run):
    total_started = time.perf_counter()
    require(not (run / "evaluation.json").exists(), "Existing evaluation is immutable")
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and digest(run / "normal.json") == manifest["normal_sha256"]
        and data["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"],
        "Complete unchanged normal inventory required before GT")
    validate_rows(data["rows"])
    from run_g1_object_stroke_chain_readout import score_geometry

    scoring_started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt" / plan["scene_run_id"] / "manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "Predeclared original truth identity differs")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    require(set(truths) == set(batch.CASES), "Both complete original truths required")
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        if row["native_state"] == "not_applicable":
            row["native_physical"], row["native_scoring_error"] = None, None
        else:
            row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    summary = {track: dict(rows=48,
        complete_rows=sum(r["graph"]["state"] == "complete" for r in data["rows"] if r["track"] == track),
        failed_rows=sum(r["graph"]["state"] != "complete" for r in data["rows"] if r["track"] == track),
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"] if r["track"] == track))
        for track in TRACKS}
    summary["mark_admission"]["admission_status_counts"] = data["admission_status_counts"]
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], summary=summary,
        scoring_elapsed_seconds=time.perf_counter()-scoring_started,
        total_evaluation_elapsed_seconds=time.perf_counter()-total_started))
    print("G2_MARK_ADMISSION_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_mark_admission_dev_v1.json")
    args = parser.parse_args()
    run = g2.upstream.run_path(args.run_id)
    if args.stage != "evaluate":
        sys.addaudithook(batch.normal_guard(dict(scene_run_id="g2-independent-scenes-v1-20261022")))
    if args.stage == "freeze":
        freeze(run, args.protocol)
    elif args.stage == "normal":
        normal(run)
    else:
        evaluate(run)


if __name__ == "__main__":
    main()
