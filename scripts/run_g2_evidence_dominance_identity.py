"""Change identity selection on cached complete finite proposals; no search or refit."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_all_assignment_identity as previous
from creator_eval import rod_evidence_dominance_identity as identity
from creator_eval import rod_foreground_identity as foreground
from creator_eval.rod_fixture_finite import _export_diagnostics, narrow_method_policy

parent = previous.parent
batch, g2, admission = parent.batch, parent.g2, parent.admission
ROOT, read, write, digest, require = parent.ROOT, parent.read, parent.write, parent.digest, parent.require
RUN_ID = "g2-evidence-dominance-identity-dev-20261029-002"
SOURCE_ID = "g2-all-assignment-identity-dev-20261029-001"
SOURCE_TRACK = "all_assignment_identity"
TRACKS = ("cached_parent", "evidence_dominance_identity")
METHOD_PATH = ".runtime/experiments/g1-object-rgb-v1-20261006/method_config.json"
NATIVE_ARMS = ("baseline", "cylinder_support")
AFFECTED = (*NATIVE_ARMS, "baseline_boundary")
FLAGS = dict(development_run=True, previously_seen_objects=True, blind_evaluation=False,
    independent_real_capture=False, g2_qualified=False, new_da3_calls=0,
    new_rgb_calibration_calls=0, image_evidence_extraction_calls=0,
    context_search_calls=0, depth_control_refit_calls=0, association_search_calls=0,
    cylinder_selection_calls=0, bundle_build_calls=0, finite_proposal_builds=0,
    annotation_revisions=0, physical_deepseek_calls=0)


def inventory(tracks=TRACKS):
    return parent.inventory(tracks)


def validate_rows(rows, tracks=TRACKS):
    parent.validate_rows(rows, tracks)


def validate_protocol(protocol):
    expected = dict(schema_version=1, run_id=RUN_ID, source_run_id=SOURCE_ID, source_track=SOURCE_TRACK,
        scene_run_id="g2-independent-scenes-v1-20261022", cases=list(batch.CASES),
        resolutions=list(batch.RESOLUTIONS), arms=list(batch.ARMS), scales=list(batch.SCALES),
        expected_rows=96, expected_cached_rows=48, expected_new_track_rows=48,
        method_source=METHOD_PATH, identity_version=identity.VERSION, identity_policy=identity.POLICY,
        admission_version=admission.VERSION, admission_policy=admission.POLICY,
        boundary_policy=g2.method.POLICY, physical_policy=g2.PHYSICAL_POLICY,
        expected_cached_bundle_count=8, expected_cached_finite_proposals=186,
        planned_identity_calls=8, planned_boundary_calls=4,
        maximum_new_full_readouts=24, maximum_new_admission_calls=24,
        planned_context_restores=4, cache_rule="exact_native_segment_equality_with_same_snapshot_context_and_policies")
    require(all(protocol.get(k) == v for k, v in expected.items()), "Fixed evidence-dominance protocol differs")
    require(protocol["cost_policy"] == dict(automatic_retry=False, new_annotations=0, new_da3_calls=0,
        new_rgb_calibrations=0, new_image_pool_searches=0, new_association_searches=0,
        new_cylinder_selections=0, new_finite_proposal_builds=0, new_context_searches=0, new_tls_ransac_refits=0),
        "Only cached finite identity selection and affected downstream stages may run")


restore_context = previous.restore_context
native_views = previous.native_views


def validate_bundle(artifact, count):
    """Keep the complete serialized finite inventory, including rejected proposals."""
    bundle = artifact["bundle"]
    require(artifact["gt_read"] is False and bundle["search_complete"] is True
        and not artifact.get("nonfinite_diagnostic_fields") and len(bundle["proposals"]) == count,
        "Complete finite cache with its original proposal count required")
    ordinals = [p["ordinal"] for p in bundle["proposals"]]
    require(len(set(ordinals)) == len(ordinals) and all(type(i) is int and i >= 0 for i in ordinals),
        "Original unique integer proposal ordinals required")
    for proposal in bundle["proposals"]:
        finite = proposal["finite"]
        geometry = np.asarray(finite["segments"], float).reshape(-1, 2, 3)
        require(finite["state"] in ("accepted", "rejected") and np.isfinite(geometry).all()
            and (finite["state"] == "accepted" or len(geometry) == 0), "Invalid cached finite geometry")


def freeze(run, protocol_path):
    require(not run.exists() and run.name == RUN_ID, "Use the fixed new immutable run")
    started = time.perf_counter()
    protocol = read(protocol_path)
    validate_protocol(protocol)
    source = g2.upstream.run_path(SOURCE_ID)
    old_plan, old_frozen, manifest, data = [read(source / n) for n in
        ("plan.json", "frozen-manifest.json", "manifest.json", "normal.json")]
    require(old_frozen["state"] == "frozen" and manifest["state"] == "normal_complete"
        and old_plan["run_id"] == data["run_id"] == SOURCE_ID and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(source / "normal.json")
        and data["plan_sha256"] == manifest["plan_sha256"] == old_frozen["plan_sha256"] == digest(source / "plan.json")
        and old_frozen["protocol_sha256"] == old_plan["protocol_sha256"] == digest(source / "frozen-protocol.json")
        and old_plan["physical_policy"] == data["physical_policy"] == g2.PHYSICAL_POLICY
        and old_plan["admission_policy"] == admission.POLICY
        and old_plan["boundary_policy"] == g2.method.POLICY, "Source normal/policy identity differs")
    validate_rows(data["rows"], ("cached_parent", SOURCE_TRACK))
    controls = [r for r in data["rows"] if r["track"] == SOURCE_TRACK]
    validate_rows(controls, (SOURCE_TRACK,))
    cached = [dict(copy.deepcopy(r), track="cached_parent", cached_readout=True,
        parent_track=SOURCE_TRACK, parent_source_run_id=SOURCE_ID) for r in controls]
    paths = {protocol_path.resolve(), ROOT / METHOD_PATH} | {source / n for n in
        ("plan.json", "frozen-manifest.json", "frozen-protocol.json", "manifest.json", "normal.json")}
    method = narrow_method_policy(read(ROOT / METHOD_PATH)["method"])
    bindings = []
    for old in old_plan["bindings"]:
        cid, res = old["case_id"], old["process_res"]
        raw_path, rods_path, context_path = [ROOT / old[k] for k in ("raw_path", "rods_path", "context_path")]
        for path in (raw_path, rods_path, context_path):
            require(digest(path) == old_plan["direct_input_hashes"][g2.relative(path)], "Direct parent input changed")
        raw, rods, saved = read(raw_path), read(rods_path), read(context_path)
        association = saved["association"]
        selected = [r for r in controls if (r["case_id"], r["process_res"]) == (cid, res)]
        base_path = rods_path.parent / "bundle/base"
        base = read(base_path / "manifest.json")
        require(raw["gt_read_during_inference"] is False and rods["gt_read"] is False and saved["gt_read"] is False
            and raw["method_sha256"] == rods["result"]["method_sha256"] == g2.point.canonical_hash(method)
            and saved["sha256"] == old["context_sha256"] == g2.point.canonical_hash(association)
            and association["evidence_sha256"] == rods["result"]["evidence_input_sha256"] == g2.point.canonical_hash(raw["frames"])
            and association["cameras_sha256"] == rods["result"]["camera_input_sha256"] == g2.point.canonical_hash(rods["cameras"])
            and base["metadata"]["source_prediction_sha256"] == rods["prediction_sha256"]
            and old["anchors"] == association["anchors"]
            and old["anchors_sha256"] == association["anchors_sha256"] == g2.point.canonical_hash(old["anchors"])
            and all(r["context_sha256"] == saved["sha256"] and r["base_snapshot_id"] == base["content_id"] for r in selected),
            "Exact original method/RGB/cameras/context/base binding required")
        paths.update((raw_path, rods_path, context_path, base_path / "manifest.json"))
        for array in base["arrays"].values():
            path = base_path / array["file"]
            require(path.parent == base_path and digest(path) == array["sha256"], "Potentially used base array changed")
            paths.add(path)
        folder = source / f"{cid}-{res}"
        capture_path = folder / "capture.json"
        capture = read(capture_path)
        require(capture == next(s for s in data["snapshots"] if (s["case_id"], s["process_res"]) == (cid, res))
            and capture["gt_read"] is False and not capture["failures"], "Original finite stage capture differs")
        paths.add(capture_path)
        bundles = {}
        for arm in NATIVE_ARMS:
            bundle_path = folder / (arm+"-proposals.json")
            proposal_path = folder / ("all-assignment-association.json" if arm == "baseline" else "all-assignment-cylinder.json")
            artifact, proposal_record = read(bundle_path), read(proposal_path)
            count = capture["finite_proposal_counts"][arm]
            validate_bundle(artifact, count)
            proposal = proposal_record["association" if arm == "baseline" else "proposal"]
            require(proposal_record["gt_read"] is False
                and artifact["source_proposal_sha256"] == g2.point.canonical_hash(proposal)
                and artifact["candidate_source_scope"] == old_plan["association_policy"]["scope"],
                "Finite cache source proposal or candidate scope differs")
            bundles[arm] = dict(path=g2.relative(bundle_path), sha256=digest(bundle_path), proposal_count=count,
                source_proposal_sha256=artifact["source_proposal_sha256"])
            paths.update((bundle_path, proposal_path))
        bindings.append(dict(case_id=cid, process_res=res, raw_path=g2.relative(raw_path),
            rods_path=g2.relative(rods_path), context_path=g2.relative(context_path), context_sha256=saved["sha256"],
            base_path=g2.relative(base_path), base_snapshot_id=base["content_id"],
            anchors=association["anchors"], anchors_sha256=association["anchors_sha256"], bundles=bundles,
            camera_span_m=g2.point.camera_span(np.asarray([c["world_to_camera_cv"] for c in rods["cameras"]]))))
    cached_bundle_count = sum(len(b["bundles"]) for b in bindings)
    cached_finite_proposals = sum(v["proposal_count"] for b in bindings for v in b["bundles"].values())
    require(cached_bundle_count == 8 and cached_finite_proposals == data["finite_proposal_builds"] == 186,
        "All eight original finite bundles and 186 proposals are required")
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(identity.__file__).resolve(),
        Path(foreground.__file__).resolve(), Path(previous.__file__).resolve()}
    source_hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    for name, actual in source_hashes.items():
        if name in old_plan["source_hashes"]:
            require(actual == old_plan["source_hashes"][name], "Reused source changed: " + name)
    plan = dict(run_id=run.name, source_run_id=SOURCE_ID, source_track=SOURCE_TRACK, created_at=g2.now(),
        protocol_sha256=digest(protocol_path), source_normal_sha256=manifest["normal_sha256"],
        source_plan_sha256=old_frozen["plan_sha256"], scene_run_id=old_plan["scene_run_id"],
        declared_truth_sha256=old_plan["declared_truth_sha256"], method=method, bindings=bindings,
        physical_policy=g2.PHYSICAL_POLICY, identity_policy=identity.POLICY,
        candidate_source_policy=old_plan["association_policy"],
        cached_bundle_count=cached_bundle_count, cached_finite_proposals=cached_finite_proposals,
        admission_policy=admission.POLICY, boundary_policy=g2.method.POLICY, inventory=inventory(),
        source_hashes=source_hashes, direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)},
        scoring_source_hashes={n: source_hashes[n] for n in g2.SCORING_SOURCES}, expected_rows=96,
        history_reference=old_plan["history_reference"],
        parent_cost=dict(owner=SOURCE_ID, elapsed_seconds=data["total_normal_elapsed_seconds"],
            admission_calls=data["admission_calls"], finite_proposal_builds=data["finite_proposal_builds"],
            boundary_refinement_calls=data["boundary_refinement_calls"], full_reader_calls=data["full_reader_calls"],
            upstream_cost=data["parent_cost"]), gt_read=False, **FLAGS)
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
        recursive_ancestor_audit=False, gt_read=False))
    print("G2_EVIDENCE_DOMINANCE_FROZEN", run.name, flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    validate_protocol(read(run / "frozen-protocol.json"))
    require(plan["run_id"] == run.name and plan["gt_read"] is False and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-protocol.json") == frozen["protocol_sha256"] == plan["protocol_sha256"]
        and digest(run / "cached-normal.json") == frozen["cached_normal_sha256"]
        and plan["physical_policy"] == g2.PHYSICAL_POLICY and plan["identity_policy"] == identity.POLICY
        and plan["admission_policy"] == admission.POLICY and plan["boundary_policy"] == g2.method.POLICY,
        "Frozen evidence-dominance plan/protocol/cache differs")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, frozen


compact = previous.compact
segments = previous.segments


def run_snapshot(run, binding, cached, plan):
    started = time.perf_counter()
    cid, res = binding["case_id"], binding["process_res"]
    folder = run / f"{cid}-{res}"
    folder.mkdir(exist_ok=False)
    capture = dict(case_id=cid, process_res=res, context_restore_calls=0,
        cached_bundle_count=0, cached_finite_proposals=0, cached_finite_proposal_counts={},
        identity_calls=0, boundary_refinement_calls=0,
        full_reader_calls=0, admission_calls=0, cached_graph_rows=0, stage_elapsed_seconds={})
    results, bundles, failures, context = {}, {}, {}, None
    before = time.perf_counter()
    try:
        raw, rods, saved = [read(ROOT / binding[k]) for k in ("raw_path", "rods_path", "context_path")]
        views = native_views(raw, rods, plan["method"])
        observations = [f["observations"] for f in raw["frames"]]
        capture["context_restore_calls"] += 1
        context = restore_context(raw, rods, saved)
        require(context["sha256"] == binding["context_sha256"]
            and g2.point.canonical_hash(binding["anchors"]) == binding["anchors_sha256"], "Context/marks changed")
        write(folder / "context-receipt.json", dict(context_sha256=context["sha256"],
            association_sha256=g2.point.canonical_hash(context["association"]),
            row_members_sha256=[g2.upstream.array_hash(a) for a in context["row_members"]],
            context_search_calls=0, gt_read=False))
    except Exception as exc:
        failures.update({arm: repr(exc) for arm in AFFECTED})
    capture["stage_elapsed_seconds"]["restore"] = time.perf_counter()-before
    # Load every complete frozen finite bundle before consulting marks.
    for arm in NATIVE_ARMS:
        if arm in failures:
            continue
        before = time.perf_counter()
        try:
            artifact_path = ROOT / binding["bundles"][arm]["path"]
            require(digest(artifact_path) == binding["bundles"][arm]["sha256"], "Cached finite bundle changed")
            artifact = read(artifact_path)
            validate_bundle(artifact, binding["bundles"][arm]["proposal_count"])
            bundles[arm] = artifact["bundle"]
            capture["cached_bundle_count"] += 1
            capture["cached_finite_proposals"] += len(bundles[arm]["proposals"])
            capture["cached_finite_proposal_counts"][arm] = len(bundles[arm]["proposals"])
            write(folder / (arm+"-bundle-receipt.json"), dict(source_path=g2.relative(artifact_path),
                source_sha256=binding["bundles"][arm]["sha256"], proposal_count=len(bundles[arm]["proposals"]),
                finite_rebuilt=False, candidate_source_scope=plan["candidate_source_policy"]["scope"], gt_read=False))
        except Exception as exc:
            failures[arm] = repr(exc)
        capture["stage_elapsed_seconds"][arm+"_bundle_load"] = time.perf_counter()-before
    for arm in NATIVE_ARMS:
        if arm in failures:
            continue
        before = time.perf_counter()
        try:
            bundle_before = g2.point.canonical_hash(bundles[arm])
            capture["identity_calls"] += 1
            results[arm] = identity.select_stroke_identity(bundles[arm], views, observations, binding["anchors"])
            require(g2.point.canonical_hash(bundles[arm]) == bundle_before, "Selector mutated cached finite proposals")
            result = results[arm]
            require(result["state"] in ("accepted", "rejected", "unresolved"), "Invalid selector execution state")
            if result["state"] == "accepted":
                selected = next(p for p in bundles[arm]["proposals"] if p["ordinal"] == result["selected_ordinal"])
                require(selected["finite"]["state"] == "accepted"
                    and np.array_equal(segments(result["segments"]), segments(selected["finite"]["segments"])),
                    "Selector must return an unchanged original accepted finite candidate")
            else:
                require(len(segments(result["segments"])) == 0, "Nonaccepted identity must remain empty")
            write(folder / (arm+"-identity.json"), _export_diagnostics(dict(result=results[arm],
                anchors_sha256=binding["anchors_sha256"], proposal_count=len(bundles[arm]["proposals"]),
                source_bundle_sha256=binding["bundles"][arm]["sha256"], cached_bundle_unchanged=True,
                candidate_source_scope=plan["candidate_source_policy"]["scope"],
                selector_policy_scope_is_historical=False, downstream_identity_rule_unchanged=False,
                identity_selection_changed=True, per_proposal_finite_and_mark_gates_unchanged=True, gt_read=False)))
        except Exception as exc:
            failures[arm] = repr(exc)
        capture["stage_elapsed_seconds"][arm+"_identity"] = time.perf_counter()-before
    before = time.perf_counter()
    try:
        require("baseline" in results and "baseline" not in failures, "Baseline finite/identity stage failed")
        capture["boundary_refinement_calls"] += 1
        results["baseline_boundary"] = g2.method.refine_boundary(segments(results["baseline"]["segments"]), context)
        write(folder / "refinement.json", dict(refinement=results["baseline_boundary"], gt_read=False))
    except Exception as exc:
        failures["baseline_boundary"] = repr(exc)
    capture["stage_elapsed_seconds"]["boundary"] = time.perf_counter()-before
    rows, adapter, adapter_error, initialization_attempted = [], None, None, False
    for old in cached:
        arm, call_started = old["variant"], time.perf_counter()
        row = copy.deepcopy(old)
        historical_timings = {k: row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
        row.update(track="evidence_dominance_identity", parent_graph_sha256=g2.point.canonical_hash(old["graph"]),
            parent_native_sha256=g2.point.canonical_hash(old["native_segments"]),
            parent_stage_elapsed_seconds=historical_timings, parent_error=row.get("error"),
            parent_admission_error=row.pop("admission_error", None),
            cached_readout=True, new_reader_elapsed_seconds=0., new_admission_elapsed_seconds=0.)
        row.pop("graph_reuse_reason", None)
        if arm in AFFECTED:
            row.update(native_identity_scope=identity.POLICY["scope"],
                selector_policy_scope_is_historical=False, downstream_identity_rule_unchanged=False,
                identity_selection_changed=True, per_proposal_finite_and_mark_gates_unchanged=True)
        if arm not in AFFECTED:
            row["graph_reuse_reason"] = "unaffected_arm"
            capture["cached_graph_rows"] += 1
        else:
            try:
                require(arm not in failures, "Native stage failed: " + str(failures.get(arm)))
                result = results[arm]
                native = segments(result["segments"])
                row.update(native_segments=native, native_state="complete", native_source_state=result["state"],
                    native_rejection_reasons=result.get("rejection_reasons",
                        [result["reason"]] if result["state"] != "accepted" and result.get("reason") else []),
                    native_identity_scope=identity.POLICY["scope"],
                    native_candidate_source_scope=plan["candidate_source_policy"]["scope"],
                    selector_policy_scope_is_historical=False, downstream_identity_rule_unchanged=False, error=None)
                if old["native_state"] == "complete" and np.array_equal(native, segments(old["native_segments"])):
                    row["graph_reuse_reason"] = "identical_native_segments_snapshot_context_and_reader"
                    capture["cached_graph_rows"] += 1
                else:
                    row["cached_readout"] = False
                    if not initialization_attempted:
                        initialization_attempted = True
                        before = time.perf_counter()
                        try:
                            base = g2.point.compose(ROOT / binding["base_path"])
                            require(base["base_snapshot_id"] == binding["base_snapshot_id"], "Base identity differs")
                            adapter = g2.BracketedOccupancyReadout(base["points"], context)
                        except Exception as exc:
                            adapter_error = repr(exc)
                        capture["stage_elapsed_seconds"]["base_and_reader_initialization"] = time.perf_counter()-before
                    require(adapter_error is None, "Reader initialization failed: " + str(adapter_error))
                    before = time.perf_counter()
                    capture["full_reader_calls"] += 1
                    graph = compact(adapter(native, dict(voxel_size=binding["camera_span_m"]*row["fraction"], origin=[0., 0., 0.])))
                    row["new_reader_elapsed_seconds"] = time.perf_counter()-before
                    before = time.perf_counter()
                    capture["admission_calls"] += 1
                    row["graph"] = admission.admit_graph(graph, context)
                    row["new_admission_elapsed_seconds"] = time.perf_counter()-before
                row["admission_error"] = None
            except Exception as exc:
                row.update(graph=dict(state="error", reason=repr(exc), segments=[]), error=repr(exc),
                    cached_readout=False, admission_error=repr(exc))
                if arm in failures:
                    row.update(native_state="error", native_segments=[], native_source_state="stage_failed")
        row["new_row_elapsed_seconds"] = time.perf_counter()-call_started
        rows.append(row)
        write(folder / f"row-{arm}-{row['fraction']}.json", row)
    capture.update(failures=failures, elapsed_seconds=time.perf_counter()-started,
        association_search_calls=0, cylinder_selection_calls=0, bundle_build_calls=0, finite_proposal_builds=0,
        admission_status_counts=dict(Counter(r["graph"].get("axis_admission", {}).get("status", "unavailable") for r in rows)),
        failed_rows=sum(r["graph"]["state"] != "complete" or r["native_state"] == "error" for r in rows), gt_read=False)
    write(folder / "capture.json", capture)
    return rows, capture


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=g2.now(), plan_sha256=frozen["plan_sha256"]))
    execution_started = time.perf_counter()
    cached = read(run / "cached-normal.json")["rows"]
    rows, snapshots = list(cached), []
    for binding in plan["bindings"]:
        selected = [r for r in cached if (r["case_id"], r["process_res"]) == (binding["case_id"], binding["process_res"])]
        output, capture = run_snapshot(run, binding, selected, plan)
        rows.extend(output)
        snapshots.append(capture)
        print("G2_EVIDENCE_DOMINANCE_JOB", binding["case_id"], binding["process_res"],
            "cached_finite", capture["cached_finite_proposals"], "readouts", capture["full_reader_calls"], flush=True)
    validate_rows(rows)
    execution_elapsed = time.perf_counter()-execution_started
    frozen_plan(run)
    counts = {k: sum(s[k] for s in snapshots) for k in ("context_restore_calls", "cached_bundle_count",
        "cached_finite_proposals", "identity_calls", "boundary_refinement_calls", "full_reader_calls", "admission_calls", "cached_graph_rows", "failed_rows")}
    new = [r for r in rows if r["track"] == "evidence_dominance_identity"]
    data = dict(run_id=run.name, rows=rows, snapshots=snapshots, cached_rows=48, new_track_rows=48,
        **counts, admission_status_counts=dict(Counter(r["graph"].get("axis_admission", {}).get("status", "unavailable") for r in new)),
        execution_elapsed_seconds=execution_elapsed, total_normal_elapsed_seconds=time.perf_counter()-started,
        parent_cost=plan["parent_cost"], history_reference=plan["history_reference"], physical_policy=g2.PHYSICAL_POLICY,
        plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"], gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("G2_EVIDENCE_DOMINANCE_NORMAL_COMPLETE", counts, flush=True)
    if data["failed_rows"]:
        raise SystemExit(1)


def evaluate(run):
    started = time.perf_counter()
    require(not (run / "evaluation.json").exists(), "Existing evaluation is immutable")
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and digest(run / "normal.json") == manifest["normal_sha256"]
        and data["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"], "Complete normal inventory required before GT")
    validate_rows(data["rows"])
    from run_g1_object_stroke_chain_readout import score_geometry

    scoring_started = time.perf_counter()
    truth_path = ROOT / "data/eval_gt" / plan["scene_run_id"] / "manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "Predeclared truth identity differs")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    require(set(truths) == set(batch.CASES), "Complete truths required")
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
        failed_rows=sum(r["graph"]["state"] != "complete" or r["native_state"] == "error" for r in data["rows"] if r["track"] == track),
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"] if r["track"] == track)) for track in TRACKS}
    summary["evidence_dominance_identity"]["admission_status_counts"] = data["admission_status_counts"]
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], summary=summary,
        scoring_elapsed_seconds=time.perf_counter()-scoring_started, total_evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_EVIDENCE_DOMINANCE_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_evidence_dominance_identity_dev_v1.json")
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
