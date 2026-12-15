"""Expand native retention to exact assignments; preserve downstream finite identity gates."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_native_stroke_identity as previous
from creator_eval import rod_all_assignment_association as all_assignments
from creator_eval import rod_foreground_identity as foreground
from creator_eval import rod_stroke_identity as identity
from creator_eval.rod_cylinder_support import select_supported_cylinders
from creator_eval.rod_fixture_finite import _export_diagnostics, narrow_method_policy

parent = previous.parent
batch, g2, admission = parent.batch, parent.g2, parent.admission
ROOT, read, write, digest, require = parent.ROOT, parent.read, parent.write, parent.digest, parent.require
RUN_ID = "g2-all-assignment-identity-dev-20261029-001"
SOURCE_ID = "g2-native-stroke-identity-dev-20261028-001"
SOURCE_TRACK = "native_stroke_identity"
TRACKS = ("cached_parent", "all_assignment_identity")
METHOD_PATH = ".runtime/experiments/g1-object-rgb-v1-20261006/method_config.json"
NATIVE_ARMS = ("baseline", "cylinder_support")
AFFECTED = (*NATIVE_ARMS, "baseline_boundary")
FLAGS = dict(development_run=True, previously_seen_objects=True, blind_evaluation=False,
    independent_real_capture=False, g2_qualified=False, new_da3_calls=0,
    new_rgb_calibration_calls=0, image_evidence_extraction_calls=0,
    context_search_calls=0, depth_control_refit_calls=0,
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
        association_version=all_assignments.VERSION, association_policy=all_assignments.POLICY,
        admission_version=admission.VERSION, admission_policy=admission.POLICY,
        boundary_policy=g2.method.POLICY, physical_policy=g2.PHYSICAL_POLICY,
        planned_association_search_calls=4, planned_cylinder_selection_calls=4,
        planned_bundle_build_calls=8, planned_identity_calls=8, planned_boundary_calls=4,
        maximum_new_full_readouts=24, maximum_new_admission_calls=24,
        planned_context_restores=4, cache_rule="exact_native_segment_equality_with_same_snapshot_context_and_policies")
    require(all(protocol.get(k) == v for k, v in expected.items()), "Fixed all-assignment protocol differs")
    require(protocol["cost_policy"] == dict(automatic_retry=False, new_annotations=0, new_da3_calls=0,
        new_rgb_calibrations=0, new_image_pool_searches=0, new_association_searches=4,
        new_cylinder_selections=4, new_context_searches=0, new_tls_ransac_refits=0),
        "Only expanded native retention and its affected downstream stages may run")


restore_context = previous.restore_context
native_views = previous.native_views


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
        and old_plan["admission_policy"] == admission.POLICY, "Source normal/policy identity differs")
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
            and all(r["context_sha256"] == saved["sha256"] and r["base_snapshot_id"] == base["content_id"] for r in selected),
            "Exact original method/RGB/cameras/context/base binding required")
        paths.update((raw_path, rods_path, context_path, base_path / "manifest.json"))
        for array in base["arrays"].values():
            path = base_path / array["file"]
            require(path.parent == base_path and digest(path) == array["sha256"], "Potentially used base array changed")
            paths.add(path)
        bindings.append(dict(case_id=cid, process_res=res, raw_path=g2.relative(raw_path),
            rods_path=g2.relative(rods_path), context_path=g2.relative(context_path), context_sha256=saved["sha256"],
            base_path=g2.relative(base_path), base_snapshot_id=base["content_id"],
            anchors=association["anchors"], anchors_sha256=association["anchors_sha256"],
            camera_span_m=g2.point.camera_span(np.asarray([c["world_to_camera_cv"] for c in rods["cameras"]]))))
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(identity.__file__).resolve(),
        Path(foreground.__file__).resolve(), Path(all_assignments.__file__).resolve(), Path(previous.__file__).resolve()}
    source_hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    for name, actual in source_hashes.items():
        if name in old_plan["source_hashes"]:
            require(actual == old_plan["source_hashes"][name], "Reused source changed: " + name)
    plan = dict(run_id=run.name, source_run_id=SOURCE_ID, source_track=SOURCE_TRACK, created_at=g2.now(),
        protocol_sha256=digest(protocol_path), source_normal_sha256=manifest["normal_sha256"],
        source_plan_sha256=old_frozen["plan_sha256"], scene_run_id=old_plan["scene_run_id"],
        declared_truth_sha256=old_plan["declared_truth_sha256"], method=method, bindings=bindings,
        physical_policy=g2.PHYSICAL_POLICY, identity_policy=identity.POLICY,
        association_version=all_assignments.VERSION, association_policy=all_assignments.POLICY,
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
    print("G2_ALL_ASSIGNMENT_FROZEN", run.name, flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    validate_protocol(read(run / "frozen-protocol.json"))
    require(plan["run_id"] == run.name and plan["gt_read"] is False and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-protocol.json") == frozen["protocol_sha256"] == plan["protocol_sha256"]
        and digest(run / "cached-normal.json") == frozen["cached_normal_sha256"]
        and plan["physical_policy"] == g2.PHYSICAL_POLICY and plan["identity_policy"] == identity.POLICY
        and plan["association_version"] == all_assignments.VERSION and plan["association_policy"] == all_assignments.POLICY
        and plan["admission_policy"] == admission.POLICY and plan["boundary_policy"] == g2.method.POLICY,
        "Frozen all-assignment plan/protocol/cache differs")
    g2.upstream.verify_hashes({**plan["source_hashes"], **plan["direct_input_hashes"]})
    return plan, frozen


compact = previous.compact
segments = previous.segments


def hypotheses(proposal):
    return ([proposal["selected"]] if proposal.get("selected") is not None else []) + proposal.get("alternatives", [])


def inclusion_receipt(original, expanded):
    """Compare downstream assignments, never floating seed-model byte identity."""
    original_keys = sorted({all_assignments.assignment_key(h) for h in hypotheses(original)})
    expanded_keys = sorted({all_assignments.assignment_key(h) for h in hypotheses(expanded)})
    missing = sorted(set(original_keys)-set(expanded_keys))
    return dict(original_candidate_count=len(hypotheses(original)), original_assignment_count=len(original_keys),
        expanded_candidate_count=len(hypotheses(expanded)), expanded_assignment_count=len(expanded_keys),
        original_assignment_keys=original_keys, expanded_assignment_keys=expanded_keys,
        original_assignments_sha256=g2.point.canonical_hash(original_keys),
        expanded_assignments_sha256=g2.point.canonical_hash(expanded_keys),
        missing_assignment_keys=missing, missing_assignment_count=len(missing), all_original_assignments_included=not missing,
        comparison="exact_supporting_view_candidate_index_tuples_not_seed_model_bytes")


def run_snapshot(run, binding, cached, plan):
    started = time.perf_counter()
    cid, res = binding["case_id"], binding["process_res"]
    folder = run / f"{cid}-{res}"
    folder.mkdir(exist_ok=False)
    capture = dict(case_id=cid, process_res=res, context_restore_calls=0, bundle_build_calls=0,
        association_search_calls=0, cylinder_selection_calls=0, association_counts={},
        parent_assignment_inclusion={}, finite_proposal_counts={},
        finite_proposal_builds=0, identity_calls=0, boundary_refinement_calls=0,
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
    proposals = {}
    before = time.perf_counter()
    if "baseline" not in failures:
        try:
            original = next(m["proposal"] for m in rods["result"]["methods"] if m["method"] == "baseline")
            capture["association_search_calls"] += 1
            expanded = all_assignments.associate_all_assignments(views, plan["method"]["association_common"])
            write(folder / "all-assignment-association.json", _export_diagnostics(dict(association=expanded,
                source_camera_sha256=rods["result"]["camera_input_sha256"],
                source_evidence_sha256=rods["result"]["evidence_input_sha256"], gt_read=False)))
            capture["association_counts"] = {k: expanded[k] for k in ("distinct_assignment_count",
                "generated_hypothesis_count", "exact_assignment_duplicates", "attempted_combination_count",
                "total_combination_count", "search_complete")}
            receipt = inclusion_receipt(original, expanded)
            receipt.update(original_attempted_combinations=original["attempted_combination_count"],
                original_total_combinations=original["total_combination_count"],
                original_generated_hypotheses=original["generated_hypothesis_count"], gt_read=False)
            capture["parent_assignment_inclusion"]["baseline"] = receipt
            write(folder / "baseline-parent-inclusion.json", receipt)
            require(expanded["search_complete"] and receipt["all_original_assignments_included"]
                and expanded["attempted_combination_count"] == original["attempted_combination_count"]
                and expanded["total_combination_count"] == original["total_combination_count"]
                and expanded["generated_hypothesis_count"] == original["generated_hypothesis_count"],
                "Complete unchanged native seed generation and inclusion of every original baseline assignment required")
            proposals["baseline"] = expanded
        except Exception as exc:
            failures.update({arm: repr(exc) for arm in AFFECTED})
    capture["stage_elapsed_seconds"]["native_association"] = time.perf_counter()-before
    before = time.perf_counter()
    if "cylinder_support" not in failures:
        try:
            capture["cylinder_selection_calls"] += 1
            expanded = select_supported_cylinders(proposals["baseline"], views, observations,
                plan["method"]["extent"], plan["method"]["cylinder_screen"])
            write(folder / "all-assignment-cylinder.json", _export_diagnostics(dict(proposal=expanded,
                candidate_source_scope=all_assignments.POLICY["scope"], gt_read=False)))
            original = next(m["proposal"] for m in rods["result"]["methods"] if m["method"] == "cylinder_support")
            receipt = inclusion_receipt(original, expanded)
            capture["parent_assignment_inclusion"]["cylinder_support"] = receipt
            write(folder / "cylinder-parent-inclusion.json", dict(receipt, gt_read=False))
            require(expanded["search_complete"] and receipt["all_original_assignments_included"],
                "Every original cylinder assignment must survive the unchanged expanded cylinder gate")
            proposals["cylinder_support"] = expanded
        except Exception as exc:
            failures["cylinder_support"] = repr(exc)
    capture["stage_elapsed_seconds"]["cylinder_selection"] = time.perf_counter()-before
    # All finite candidates are formed before any call to the mark selector.
    for arm in NATIVE_ARMS:
        if arm in failures:
            continue
        before = time.perf_counter()
        try:
            proposal = proposals[arm]
            capture["bundle_build_calls"] += 1
            bundle = foreground.build_anchor_proposals(proposal, views, observations, plan["method"]["extent"],
                plan["method"]["cylinder_screen"] if arm == "cylinder_support" else None)
            bundles[arm] = bundle
            capture["finite_proposal_builds"] += len(bundle["proposals"])
            capture["finite_proposal_counts"][arm] = len(bundle["proposals"])
            write(folder / (arm+"-proposals.json"), _export_diagnostics(dict(bundle=bundle,
                source_proposal_sha256=g2.point.canonical_hash(proposal),
                candidate_source_scope=all_assignments.POLICY["scope"],
                downstream_identity_rule_unchanged=True, gt_read=False)))
        except Exception as exc:
            failures[arm] = repr(exc)
        capture["stage_elapsed_seconds"][arm+"_finite"] = time.perf_counter()-before
    for arm in NATIVE_ARMS:
        if arm in failures:
            continue
        before = time.perf_counter()
        try:
            capture["identity_calls"] += 1
            results[arm] = identity.select_stroke_identity(bundles[arm], views, observations, binding["anchors"])
            write(folder / (arm+"-identity.json"), _export_diagnostics(dict(result=results[arm],
                anchors_sha256=binding["anchors_sha256"], proposal_count=len(bundles[arm]["proposals"]),
                candidate_source_scope=all_assignments.POLICY["scope"],
                selector_policy_scope_is_historical=True, downstream_identity_rule_unchanged=True, gt_read=False)))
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
        row.update(track="all_assignment_identity", parent_graph_sha256=g2.point.canonical_hash(old["graph"]),
            parent_native_sha256=g2.point.canonical_hash(old["native_segments"]),
            parent_stage_elapsed_seconds=historical_timings, parent_error=row.get("error"),
            parent_admission_error=row.pop("admission_error", None),
            cached_readout=True, new_reader_elapsed_seconds=0., new_admission_elapsed_seconds=0.)
        row.pop("graph_reuse_reason", None)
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
                    native_candidate_source_scope=all_assignments.POLICY["scope"],
                    selector_policy_scope_is_historical=True, downstream_identity_rule_unchanged=True, error=None)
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
        print("G2_ALL_ASSIGNMENT_JOB", binding["case_id"], binding["process_res"],
            "finite", capture["finite_proposal_builds"], "readouts", capture["full_reader_calls"], flush=True)
    validate_rows(rows)
    execution_elapsed = time.perf_counter()-execution_started
    frozen_plan(run)
    counts = {k: sum(s[k] for s in snapshots) for k in ("context_restore_calls", "bundle_build_calls",
        "association_search_calls", "cylinder_selection_calls",
        "finite_proposal_builds", "identity_calls", "boundary_refinement_calls", "full_reader_calls", "admission_calls", "cached_graph_rows", "failed_rows")}
    new = [r for r in rows if r["track"] == "all_assignment_identity"]
    data = dict(run_id=run.name, rows=rows, snapshots=snapshots, cached_rows=48, new_track_rows=48,
        **counts, admission_status_counts=dict(Counter(r["graph"].get("axis_admission", {}).get("status", "unavailable") for r in new)),
        execution_elapsed_seconds=execution_elapsed, total_normal_elapsed_seconds=time.perf_counter()-started,
        parent_cost=plan["parent_cost"], history_reference=plan["history_reference"], physical_policy=g2.PHYSICAL_POLICY,
        plan_sha256=frozen["plan_sha256"], protocol_sha256=plan["protocol_sha256"], gt_read=False, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", expected_rows=96,
        normal_sha256=digest(run / "normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("G2_ALL_ASSIGNMENT_NORMAL_COMPLETE", counts, flush=True)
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
    summary["all_assignment_identity"]["admission_status_counts"] = data["admission_status_counts"]
    write(run / "evaluation.json", dict(**data, evaluation_gt_read=True, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], summary=summary,
        scoring_elapsed_seconds=time.perf_counter()-scoring_started, total_evaluation_elapsed_seconds=time.perf_counter()-started))
    print("G2_ALL_ASSIGNMENT_EVALUATED", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/g2_all_assignment_identity_dev_v1.json")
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
