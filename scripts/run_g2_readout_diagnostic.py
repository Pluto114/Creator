"""Frozen 48-row readout diagnostic on saved, matched G2 geometry; no model calls."""

import argparse
import copy
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import run_g2_resolution_batch as g2
from creator_eval.g2_readout_interventions import read_intervention

ROOT = g2.ROOT
read, write, digest = g2.read, g2.write, g2.digest
PATCH_ARMS = ("baseline", "baseline_boundary")
CACHED_ARMS = ("base", *PATCH_ARMS)
FLAGS = dict(development_run=True, diagnostic_only=True, blind_evaluation=False,
             independent_real_capture=False, g2_qualified=False, fresh_da3_calls=0,
             new_da3_calls=0, native_reconstruction_calls=0, extra_annotations=0)


def inventory():
    rows = []
    for cid in g2.CASES:
        for res in (504, 756):
            for intervention, arms, scales in (("cached_original", CACHED_ARMS, g2.SCALES),
                    ("native_only", PATCH_ARMS, g2.SCALES),
                    ("matched_base_fixed_fine_sampling", PATCH_ARMS, (.005,))):
                for arm in arms:
                    for fraction in scales:
                        rows.append(dict(case_id=cid, process_res=res, intervention=intervention,
                            variant=arm, fraction=fraction, sampling_fraction=.0025
                            if intervention == "matched_base_fixed_fine_sampling" else fraction))
    return rows


def row_key(row):
    return tuple(row[k] for k in ("case_id", "process_res", "intervention", "variant", "fraction", "sampling_fraction"))


def validate_rows(rows):
    expected = {row_key(r) for r in inventory()}
    keys = [row_key(r) for r in rows]
    if len(keys) != 48 or set(keys) != expected:
        raise ValueError("Complete unique 24 cached plus 24 intervention rows required")


def validate_protocol(protocol):
    expected = dict(schema_version=1, source_run_id="g2-resolution-dev-20261018-002",
        source_inference_run_id="g2-resolution-dev-20261018-001", reference_run_id="g1-stable-replay-20261017-001",
        upstream_run_id="g1-end-to-end-20261013-001", reference_repeat=0, cases=list(g2.CASES),
        resolutions=[504, 756], cached_arms=list(CACHED_ARMS), patch_arms=list(PATCH_ARMS),
        scales=list(g2.SCALES), interventions=["native_only", "matched_base_fixed_fine_sampling"],
        expected_rows=48, expected_cached_rows=24, expected_fresh_readouts=24, planned_new_da3_calls=0,
        fixed_sampling_fraction=.0025, coarse_reader_fraction=.005, physical_policy=g2.PHYSICAL_POLICY)
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("Fixed readout diagnostic protocol differs")


def freeze(run, protocol_path):
    if run.exists():
        raise FileExistsError("Use a new immutable diagnostic run ID")
    protocol = read(protocol_path)
    validate_protocol(protocol)
    source_run = ROOT / ".runtime/experiments" / protocol["source_run_id"]
    source_manifest, source, old_plan = [read(source_run / name) for name in ("manifest.json", "normal.json", "plan.json")]
    if (source_manifest["state"] != "normal_complete" or source["gt_read"]
            or digest(source_run / "normal.json") != source_manifest["normal_sha256"]
            or digest(source_run / "plan.json") != source_manifest["plan_sha256"]):
        raise ValueError("Complete unchanged source normal and plan required")
    g2.validate_rows(source["rows"])
    paths = {protocol_path.resolve(), source_run / "normal.json", source_run / "manifest.json", source_run / "plan.json"}
    cached = [dict(copy.deepcopy(r), intervention="cached_original", sampling_fraction=r["fraction"],
                  cached_readout=True, diagnostic_source_run_id=source_run.name,
                  diagnostic_source_normal_sha256=source_manifest["normal_sha256"])
              for r in source["rows"] if r["variant"] in CACHED_ARMS]
    expected_cached = {row_key(r) for r in inventory() if r["intervention"] == "cached_original"}
    if len(cached) != 24 or {row_key(r) for r in cached} != expected_cached:
        raise ValueError("All 24 unique frozen cached rows are required")
    bindings = []
    for cid in g2.CASES:
        for res in (504, 756):
            upstream = ROOT / ".runtime/experiments" / protocol["upstream_run_id"] / "repeat-0" / cid
            if res == 504:
                folder = ROOT / ".runtime/experiments" / protocol["reference_run_id"] / "repeat-0" / cid
                integration = read(folder / "integration.json")
                source_integration = read(upstream / "integration.json")
                native = {p["method"]: p for p in source_integration["patches"] if p["method"] == "baseline"}
                native["baseline_boundary"] = integration["patch"]
                raw_path, rods_path, prediction = upstream / "rgb.json", upstream / "rods.json", upstream / "depth/prediction.npz"
                base_path = folder / "bundle/base"
                span = source_integration["camera_span_m"]
                expected = old_plan["direct_input_hashes"]
                for path in (folder / "integration.json", upstream / "integration.json"):
                    if digest(path) != expected[g2.relative(path)]:
                        raise ValueError("Saved 504 integration identity differs")
                paths.add(upstream / "integration.json")
            else:
                folder = ROOT / ".runtime/experiments" / protocol["source_inference_run_id"] / (cid + "-756")
                integration = read(folder / "integration.json")
                native = {p["method"]: p for p in integration["patches"] if p["method"] in PATCH_ARMS}
                raw_path, rods_path, prediction = folder / "rgb.json", folder / "rods.json", folder / "depth/prediction.npz"
                base_path, span = folder / "bundle/base", integration["camera_span_m"]
                worker = next(w for w in source["workers"] if w["case_id"] == cid)
                if (g2.relative(folder) != worker["source_worker_folder"]
                        or digest(folder / "integration.json") != worker["integration_sha256"]):
                    raise ValueError("Saved 756 worker integration identity differs")
            raw, rods, base_manifest = read(raw_path), read(rods_path), read(base_path / "manifest.json")
            if (g2.point.canonical_hash(raw["frames"]) != integration["source_frame_sha256"]
                    or g2.point.canonical_hash(rods["cameras"]) != integration["camera_sha256"]
                    or base_manifest["metadata"]["source_prediction_sha256"] != integration["prediction_sha256"]
                    or digest(prediction) != integration["prediction_sha256"]
                    or rods["prediction_sha256"] != integration["prediction_sha256"]):
                raise ValueError("Saved RGB/cameras/base/prediction do not match")
            selected = [r for r in cached if r["case_id"] == cid and r["process_res"] == res]
            for arm in PATCH_ARMS:
                patch = native[arm]
                for row in selected:
                    if row["variant"] == arm and row["native_segments"] != patch["native_segments"]:
                        raise ValueError("Cached native geometry differs from its saved patch")
                candidate_path = ROOT / patch["enabled_path"]
                candidate = read(candidate_path)
                if candidate["base_snapshot_id"] != base_manifest["content_id"] or candidate["patch_id"] != patch["patch_id"]:
                    raise ValueError("Cross-snapshot candidate binding is forbidden")
                paths.add(candidate_path)
                for key in ("snapshot", "patch"):
                    directory = candidate_path.parent / candidate["references"][key]
                    paths.update(path for path in directory.iterdir() if path.is_file())
            paths.update((folder / "integration.json", raw_path, rods_path, prediction))
            paths.update(path for path in base_path.iterdir() if path.is_file())
            for case in old_plan["cases"]:
                if case["case_id"] == cid:
                    paths.update(ROOT / f["rgb"] for f in case["frames"])
            bindings.append(dict(case_id=cid, process_res=res, raw_path=g2.relative(raw_path),
                rods_path=g2.relative(rods_path), base_path=g2.relative(base_path),
                base_snapshot_id=base_manifest["content_id"], prediction_sha256=integration["prediction_sha256"],
                context_sha256=integration["context_sha256"], points_sha256=integration["points_sha256"],
                point_ids_sha256=integration["point_ids_sha256"], camera_span_m=span,
                patches=native, anchors=old_plan["anchors"][cid]))
    sources = g2.source_paths() | {Path(__file__).resolve(), ROOT / "experiments/src/creator_eval/g2_readout_interventions.py"}
    source_hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    for name, sha in source_hashes.items():
        if name.startswith(("experiments/src/", "reconstruction/src/")) and name in old_plan["source_hashes"]:
            if sha != old_plan["source_hashes"][name]:
                raise ValueError("Shared geometric/readout/scoring source changed: " + name)
    plan = dict(run_id=run.name, created_at=g2.now(), protocol_sha256=digest(protocol_path),
        protocol_id=protocol["protocol_id"], source_run_id=source_run.name, source_normal_sha256=source_manifest["normal_sha256"],
        bindings=bindings, inventory=inventory(), physical_policy=g2.PHYSICAL_POLICY,
        source_hashes=source_hashes, direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)},
        scoring_source_hashes={name: source_hashes[name] for name in g2.SCORING_SOURCES},
        expected_rows=48, expected_cached_rows=24, expected_fresh_readouts=24, gt_read=False, **FLAGS)
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(protocol_path, run / "frozen-protocol.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run / "cached-normal.json", dict(rows=cached, gt_read=False))
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", run_id=run.name,
        plan_sha256=digest(run / "plan.json"), protocol_sha256=plan["protocol_sha256"],
        cached_normal_sha256=digest(run / "cached-normal.json")))
    print("G2_READOUT_FROZEN", run.name, "cached24/new24/no_DA3", flush=True)


def frozen_plan(run):
    plan, manifest = read(run / "plan.json"), read(run / "frozen-manifest.json")
    validate_protocol(read(run / "frozen-protocol.json"))
    if (plan["run_id"] != run.name or plan["gt_read"] or manifest["state"] != "frozen"
            or digest(run / "plan.json") != manifest["plan_sha256"]
            or digest(run / "frozen-protocol.json") != manifest["protocol_sha256"]
            or digest(run / "cached-normal.json") != manifest["cached_normal_sha256"]
            or plan["physical_policy"] != g2.PHYSICAL_POLICY):
        raise ValueError("Frozen diagnostic protocol, plan or cache changed")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, manifest


def compact_graph(graph):
    result = g2.sprint.compact(graph)
    for name in ("model", "selected_group", "selected_model"):
        if name in graph:
            result[name] = graph[name]
    selected = graph.get("selected_candidate")
    readouts = graph.get("readouts", [])
    if isinstance(selected, (int, np.integer)) and 0 <= selected < len(readouts):
        result["selected_readout"] = readouts[int(selected)]
    else:
        result["selected_readout"] = None
    return result


def failed_row(item, reason):
    return dict(item, kind="object", cached_readout=False, error=reason,
        graph=dict(state="error", reason=reason, segments=[]), native_state="error", native_segments=[],
        native_source_state="source_or_context_failed", reader_elapsed_seconds=None)


def normal(run):
    plan, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), plan_sha256=frozen["plan_sha256"]))
    started = time.perf_counter()
    rows, snapshots = read(run / "cached-normal.json")["rows"], []
    actual_readout_calls = 0
    for binding in plan["bindings"]:
        cid, res = binding["case_id"], binding["process_res"]
        items = [item for item in plan["inventory"] if item["case_id"] == cid and item["process_res"] == res
                 and item["intervention"] != "cached_original"]
        before = time.perf_counter()
        snapshot = dict(case_id=cid, process_res=res, source_binding=binding)
        snapshot_rows = []
        try:
            raw, rods = read(ROOT / binding["raw_path"]), read(ROOT / binding["rods_path"])
            base = g2.point.compose(ROOT / binding["base_path"])
            if (base["base_snapshot_id"] != binding["base_snapshot_id"]
                    or g2.upstream.array_hash(base["points"]) != binding["points_sha256"]
                    or g2.upstream.array_hash(base["point_ids"]) != binding["point_ids_sha256"]):
                raise ValueError("Saved base identity differs")
            context = g2.build_context(raw["frames"], rods["cameras"], binding["anchors"])
            if context["sha256"] != binding["context_sha256"]:
                raise ValueError("Rebuilt per-snapshot RGB context differs")
            native = {}
            for arm, patch in binding["patches"].items():
                candidate = g2.point.open_candidate_view(ROOT / patch["enabled_path"])
                segments = np.asarray(patch["native_segments"]).reshape(-1, 2, 3)
                g2.point.validate_candidate(base, candidate, segments, enabled=True)
                native[arm] = candidate["segments"]
            adapter = g2.BracketedOccupancyReadout(base["points"], context)
            snapshot.update(state="complete", context_sha256=context["sha256"],
                            supported_base_point_count=len(adapter.points))
            for item in items:
                call_started, error = time.perf_counter(), None
                try:
                    actual_readout_calls += 1
                    graph = compact_graph(read_intervention(adapter, native[item["variant"]],
                        dict(voxel_size=binding["camera_span_m"]*item["fraction"], origin=[0., 0., 0.]), item["intervention"]))
                except Exception as exc:
                    error = repr(exc)
                    graph = dict(state="error", reason=error, segments=[])
                snapshot_rows.append(dict(item, kind="object", cached_readout=False, graph=graph,
                    native_segments=native[item["variant"]], native_state="complete",
                    native_source_state=binding["patches"][item["variant"]]["source_state"],
                    context_sha256=context["sha256"], base_snapshot_id=base["base_snapshot_id"],
                    error=error, reader_elapsed_seconds=time.perf_counter()-call_started))
        except Exception as exc:
            reason = repr(exc)
            snapshot.update(state="error", reason=reason)
            snapshot_rows = [failed_row(item, reason) for item in items]
        rows.extend(snapshot_rows)
        snapshot["elapsed_seconds"] = time.perf_counter()-before
        snapshots.append(snapshot)
        write(run / f"{cid}-{res}-capture.json", snapshot)
        print("G2_READOUT_SNAPSHOT", cid, res, snapshot["state"], flush=True)
    validate_rows(rows)
    frozen_plan(run)
    data = dict(run_id=run.name, rows=rows, snapshots=snapshots, cached_readout_rows=24,
        planned_fresh_readouts=24, fresh_readout_rows=actual_readout_calls, physical_policy=g2.PHYSICAL_POLICY,
        plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"],
        elapsed_seconds=time.perf_counter()-started, gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=48,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("G2_READOUT_NORMAL_COMPLETE", len(rows), "no_DA3", flush=True)


def evaluate(run):
    if (run / "evaluation.json").exists():
        raise FileExistsError("Previous scores are immutable")
    plan, frozen = frozen_plan(run)
    manifest, data = read(run / "manifest.json"), read(run / "normal.json")
    if (manifest["state"] != "normal_complete" or data["gt_read"]
            or digest(run / "normal.json") != manifest["normal_sha256"]
            or data["plan_sha256"] != manifest["plan_sha256"] or manifest["plan_sha256"] != frozen["plan_sha256"]):
        raise ValueError("Complete unchanged normal inventory must precede GT")
    validate_rows(data["rows"])
    g2.upstream.verify_hashes(plan["scoring_source_hashes"])
    from run_g1_object_stroke_chain_readout import score_geometry

    started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt/g1-object-scenes-v1-20261006/manifest.json"
    truth_sha = read(g2.upstream.rgb.SCENE / "prepared.json")["truth_sha256"]
    if digest(truth_path) != truth_sha:
        raise ValueError("Original complete GT changed")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    if set(truths) != set(g2.CASES):
        raise ValueError("Both complete original object truths required")
    for row in data["rows"]:
        declared, target = truths[row["case_id"]], truths[row["case_id"]]["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
        row["native_physical"], row["native_scoring_error"] = score_geometry(row["native_state"], row["native_segments"], truth, gaps)
        for metric, state, output in (("physical", row["graph"]["state"], "false_predicted_length_m"),
                ("native_physical", row["native_state"], "native_false_predicted_length_m")):
            row[output] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[output]
    summary = dict(total_rows=48, cached_readout_rows=24, planned_fresh_readouts=24,
        fresh_readout_rows=data["fresh_readout_rows"], new_da3_calls=0,
        complete_rows=sum(r["graph"]["state"] == "complete" for r in data["rows"]),
        failed_rows=sum(r["graph"]["state"] != "complete" for r in data["rows"]),
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]))
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=truth_sha,
        normal_sha256=manifest["normal_sha256"], summary=summary,
        evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_READOUT_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_readout_diagnostic_v1.json")
    args = parser.parse_args()
    run = g2.upstream.run_path(args.run_id)
    if args.stage != "evaluate":
        sys.addaudithook(g2.upstream.rgb.block_truth)
    if args.stage == "freeze":
        freeze(run, args.protocol)
    elif args.stage == "normal":
        normal(run)
    else:
        evaluate(run)


if __name__ == "__main__":
    main()
