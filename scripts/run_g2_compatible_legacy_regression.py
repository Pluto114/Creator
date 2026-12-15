"""Full current-method regression on the four frozen legacy RGB snapshots."""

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
from creator_eval import rod_compatible_evidence_identity as identity
from creator_eval.rod_fixture_finite import (
    _export_diagnostics,
    canonical_hash,
    narrow_method_policy,
)

g2, admission = previous.g2, previous.admission
ROOT, read, write, digest, require = g2.ROOT, g2.read, g2.write, g2.digest, previous.require
RUN_ID = "g2-compatible-legacy-regression-20261030-002"
SOURCE_ID = "g2-resolution-dev-20261018-002"
BINDING_ID = "g2-readout-diagnostic-20261019-001"
CONFIG = ROOT / "configs/g2_compatible_legacy_regression_v1.json"
TRACK = "compatible_legacy_regression"
CASES, RESOLUTIONS = ("chair01", "aframe01"), (504, 756)
ARMS, SCALES = g2.ARMS, g2.SCALES
NATIVE_ARMS, AFFECTED = previous.NATIVE_ARMS, previous.AFFECTED
METHOD_PATH = previous.METHOD_PATH
FLAGS = dict(new_da3_calls=0, new_rgb_calibrations=0, new_annotations=0,
    physical_deepseek_calls=0, independent_confirmation=False, previously_seen_objects=True,
    single_factor_ablation=False, new_depth_control_refits=0)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def key(row):
    return tuple(row[k] for k in ("case_id", "process_res", "variant", "fraction"))


def validate_rows(rows):
    expected = {(c, r, a, s) for c in CASES for r in RESOLUTIONS for a in ARMS for s in SCALES}
    require(len(rows) == len(expected) == 48 and {key(row) for row in rows} == expected,
        "Complete unique 48-row inventory required including failures")


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["identity_version"] == identity.VERSION
        and config["cases"] == list(CASES) and config["arms"] == list(ARMS)
        and config["resolutions"] == list(RESOLUTIONS) and config["scales"] == list(SCALES), "Fixed protocol differs")
    source, binding_source = source_dir(SOURCE_ID), source_dir(BINDING_ID)
    old_plan, old_normal, old_manifest = [read(source/n) for n in ("plan.json", "normal.json", "manifest.json")]
    bp = read(binding_source/"plan.json")
    require(old_normal["gt_read"] is False and old_manifest["state"] == "normal_complete"
        and old_manifest["normal_sha256"] == digest(source/"normal.json")
        and old_manifest["plan_sha256"] == digest(source/"plan.json")
        and bp["source_normal_sha256"] == old_manifest["normal_sha256"]
        and bp["physical_policy"] == old_plan["physical_policy"] == g2.PHYSICAL_POLICY,
        "Historical complete normal/binding source differs")
    validate_rows(old_normal["rows"])
    method = narrow_method_policy(read(ROOT/METHOD_PATH)["method"])
    paths = {CONFIG, ROOT/METHOD_PATH, binding_source/"plan.json"}
    paths.update(source/n for n in ("plan.json", "normal.json", "manifest.json"))
    bindings = []
    for old in bp["bindings"]:
        binding = {k: copy.deepcopy(v) for k, v in old.items() if k != "patches"}
        raw_path, rods_path = (ROOT/binding[k] for k in ("raw_path", "rods_path"))
        for path in (raw_path, rods_path):
            require(digest(path) == bp["direct_input_hashes"][g2.relative(path)], "Historical direct input changed")
            paths.add(path)
        raw, rods = read(raw_path), read(rods_path)
        require(raw["gt_read_during_inference"] is False and rods["gt_read"] is False
            and raw["method_sha256"] == rods["result"]["method_sha256"] == canonical_hash(method)
            and rods["result"]["evidence_input_sha256"] == canonical_hash(raw["frames"])
            and rods["result"]["camera_input_sha256"] == canonical_hash(rods["cameras"]), "Raw/camera/method binding differs")
        base_path = ROOT/binding["base_path"]
        base = read(base_path/"manifest.json")
        require(base["content_id"] == binding["base_snapshot_id"]
            and base["metadata"]["source_prediction_sha256"] == binding["prediction_sha256"] == rods["prediction_sha256"],
            "Historical base snapshot differs")
        paths.add(base_path/"manifest.json")
        for array in base["arrays"].values():
            path = base_path/array["file"]
            require(path.parent == base_path and digest(path) == array["sha256"], "Base array changed")
            paths.add(path)
        binding["anchors_sha256"] = canonical_hash(binding["anchors"])
        bindings.append(binding)
    require({(b["case_id"], b["process_res"]) for b in bindings} == {(c, r) for c in CASES for r in RESOLUTIONS},
        "Four complete snapshot bindings required")
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(identity.__file__).resolve(), Path(previous.__file__).resolve()}
    hashes = {g2.relative(path): digest(path) for path in sorted(sources)}
    for name, sha in hashes.items():
        if name in bp["source_hashes"] and name.startswith(("experiments/src/", "reconstruction/src/")):
            require(sha == bp["source_hashes"][name], "Shared context/reader algorithm changed: "+name)
    prepared = g2.upstream.rgb.SCENE/"prepared.json"
    paths.add(prepared)
    truth_sha = read(prepared)["truth_sha256"]
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run/"frozen-protocol.json")
    for path in sources:
        target = run/"source_snapshot"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run/"cached-normal.json", dict(rows=old_normal["rows"], gt_read=False))
    plan = dict(run_id=RUN_ID, source_run_id=SOURCE_ID, binding_run_id=BINDING_ID,
        created_at=g2.now(), method=method, bindings=bindings,
        source_normal_sha256=old_manifest["normal_sha256"], config_sha256=digest(CONFIG),
        identity_policy=identity.POLICY, association_policy=previous.all_assignments.POLICY,
        admission_policy=admission.POLICY, boundary_policy=g2.method.POLICY,
        physical_policy=g2.PHYSICAL_POLICY, declared_truth_sha256=truth_sha,
        source_hashes=hashes, direct_input_hashes={g2.relative(p):digest(p) for p in sorted(paths)},
        expected_new_rows=48, expected_cached_control_rows=48, gt_read=False, **FLAGS)
    write(run/"plan.json", plan)
    write(run/"frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run/"plan.json"),
        cached_normal_sha256=digest(run/"cached-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("LEGACY_FROZEN", RUN_ID, flush=True)


def frozen_plan(run):
    plan, frozen = read(run/"plan.json"), read(run/"frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run/"plan.json")
        and plan["config_sha256"] == digest(run/"frozen-protocol.json")
        and frozen["cached_normal_sha256"] == digest(run/"cached-normal.json")
        and plan["identity_policy"] == identity.POLICY and plan["admission_policy"] == admission.POLICY
        and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen protocol/cache differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT/name) == sha, "Frozen source changed: "+name)
    return plan, frozen


def run_snapshot(run, binding, cached, plan):
    started = time.perf_counter()
    cid, res = binding["case_id"], binding["process_res"]
    folder = run / f"{cid}-{res}"
    folder.mkdir(exist_ok=False)
    capture = dict(case_id=cid, process_res=res, context_build_calls=0, bundle_build_calls=0,
        association_search_calls=0, cylinder_selection_calls=0, association_counts={},
        parent_assignment_inclusion={}, finite_proposal_counts={},
        finite_proposal_builds=0, identity_calls=0, boundary_refinement_calls=0,
        full_reader_calls=0, admission_calls=0, cached_graph_rows=0, stage_elapsed_seconds={})
    results, bundles, failures, context = {}, {}, {}, None
    before = time.perf_counter()
    try:
        raw, rods = [read(ROOT / binding[k]) for k in ("raw_path", "rods_path")]
        views = previous.native_views(raw, rods, plan["method"])
        observations = [f["observations"] for f in raw["frames"]]
        capture["context_build_calls"] += 1
        context = g2.build_context(raw["frames"], rods["cameras"], binding["anchors"])
        require(context["sha256"] == binding["context_sha256"]
            and g2.point.canonical_hash(binding["anchors"]) == binding["anchors_sha256"], "Context/marks changed")
        write(folder / "context.json", _export_diagnostics(dict(association=context["association"], sha256=context["sha256"], gt_read=False)))
        write(folder / "context-receipt.json", dict(context_sha256=context["sha256"],
            association_sha256=g2.point.canonical_hash(context["association"]),
            row_members_sha256=[g2.upstream.array_hash(a) for a in context["row_members"]],
            context_search_calls=1, gt_read=False))
    except Exception as exc:
        context = None
        failures.update({arm: repr(exc) for arm in AFFECTED})
    capture["stage_elapsed_seconds"]["context_build"] = time.perf_counter()-before
    proposals = {}
    before = time.perf_counter()
    if "baseline" not in failures:
        try:
            original = next(m["proposal"] for m in rods["result"]["methods"] if m["method"] == "baseline")
            capture["association_search_calls"] += 1
            expanded = previous.all_assignments.associate_all_assignments(views, plan["method"]["association_common"])
            write(folder / "all-assignment-association.json", _export_diagnostics(dict(association=expanded,
                source_camera_sha256=rods["result"]["camera_input_sha256"],
                source_evidence_sha256=rods["result"]["evidence_input_sha256"], gt_read=False)))
            capture["association_counts"] = {k: expanded[k] for k in ("distinct_assignment_count",
                "generated_hypothesis_count", "exact_assignment_duplicates", "attempted_combination_count",
                "total_combination_count", "search_complete")}
            receipt = previous.inclusion_receipt(original, expanded)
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
            expanded = previous.select_supported_cylinders(proposals["baseline"], views, observations,
                plan["method"]["extent"], plan["method"]["cylinder_screen"])
            write(folder / "all-assignment-cylinder.json", _export_diagnostics(dict(proposal=expanded,
                candidate_source_scope=previous.all_assignments.POLICY["scope"], gt_read=False)))
            original = next(m["proposal"] for m in rods["result"]["methods"] if m["method"] == "cylinder_support")
            receipt = previous.inclusion_receipt(original, expanded)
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
            bundle = previous.foreground.build_anchor_proposals(proposal, views, observations, plan["method"]["extent"],
                plan["method"]["cylinder_screen"] if arm == "cylinder_support" else None)
            bundles[arm] = bundle
            capture["finite_proposal_builds"] += len(bundle["proposals"])
            capture["finite_proposal_counts"][arm] = len(bundle["proposals"])
            write(folder / (arm+"-proposals.json"), _export_diagnostics(dict(bundle=bundle,
                source_proposal_sha256=g2.point.canonical_hash(proposal),
                candidate_source_scope=previous.all_assignments.POLICY["scope"],
                downstream_identity_rule_unchanged=False, gt_read=False)))
        except Exception as exc:
            failures[arm] = repr(exc)
        capture["stage_elapsed_seconds"][arm+"_finite"] = time.perf_counter()-before
    for arm in NATIVE_ARMS:
        if arm in failures:
            continue
        before = time.perf_counter()
        try:
            capture["identity_calls"] += 1
            before_hash = canonical_hash(_export_diagnostics(dict(bundle=bundles[arm])))
            results[arm] = identity.select_stroke_identity(bundles[arm], views, observations, binding["anchors"])
            require(canonical_hash(_export_diagnostics(dict(bundle=bundles[arm]))) == before_hash, "Selector changed finite bundle")
            result = results[arm]
            if result["state"] == "accepted":
                selected = next(p for p in bundles[arm]["proposals"] if p["ordinal"] == result["selected_ordinal"])
                require(selected["finite"]["state"] == "accepted" and np.array_equal(
                    previous.segments(result["segments"]), previous.segments(selected["finite"]["segments"])),
                    "Selector must return unchanged accepted finite geometry")
            else:
                require(result["state"] in ("rejected", "unresolved") and len(previous.segments(result["segments"])) == 0,
                    "Unknown or nonempty nonaccepted selection")
            write(folder / (arm+"-identity.json"), _export_diagnostics(dict(result=results[arm],
                anchors_sha256=binding["anchors_sha256"], proposal_count=len(bundles[arm]["proposals"]),
                candidate_source_scope=previous.all_assignments.POLICY["scope"],
                selector_policy_scope_is_historical=False, downstream_identity_rule_unchanged=False, gt_read=False)))
        except Exception as exc:
            failures[arm] = repr(exc)
        capture["stage_elapsed_seconds"][arm+"_identity"] = time.perf_counter()-before
    before = time.perf_counter()
    try:
        require("baseline" in results and "baseline" not in failures, "Baseline finite/identity stage failed")
        capture["boundary_refinement_calls"] += 1
        results["baseline_boundary"] = g2.method.refine_boundary(previous.segments(results["baseline"]["segments"]), context)
        write(folder / "refinement.json", dict(refinement=results["baseline_boundary"], gt_read=False))
    except Exception as exc:
        failures["baseline_boundary"] = repr(exc)
    capture["stage_elapsed_seconds"]["boundary"] = time.perf_counter()-before
    rows, adapter, adapter_error = [], None, None
    before = time.perf_counter()
    try:
        require(context is not None, "Context unavailable")
        base = g2.point.compose(ROOT / binding["base_path"])
        require(base["base_snapshot_id"] == binding["base_snapshot_id"]
            and g2.upstream.array_hash(base["points"]) == binding["points_sha256"]
            and g2.upstream.array_hash(base["point_ids"]) == binding["point_ids_sha256"], "Original base points differ")
        adapter = g2.BracketedOccupancyReadout(base["points"], context)
    except Exception as exc:
        adapter_error = repr(exc)
    capture["stage_elapsed_seconds"]["base_and_reader_initialization"] = time.perf_counter()-before
    for old in cached:
        arm, started_row = old["variant"], time.perf_counter()
        row = copy.deepcopy(old)
        historical = {k:row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
        row.update(track=TRACK, cached_readout=False, historical_stage_elapsed_seconds=historical,
            parent_source_run_id=SOURCE_ID, parent_graph_sha256=canonical_hash(old["graph"]),
            parent_native_sha256=canonical_hash(old["native_segments"]), parent_error=old.get("error"),
            context_sha256=binding["context_sha256"], base_snapshot_id=binding["base_snapshot_id"],
            native_input_reused=arm not in AFFECTED, pre_admission_graph=None,
            reader_elapsed_seconds=0., admission_elapsed_seconds=0., error=None, admission_error=None)
        try:
            if arm in AFFECTED:
                require(arm not in failures, "Native stage failed: "+str(failures.get(arm)))
                result = results[arm]
                row.update(native_state="complete", native_source_state=result["state"],
                    native_segments=previous.segments(result["segments"]),
                    native_rejection_reasons=result.get("rejection_reasons",
                        [result["reason"]] if result["state"] != "accepted" and result.get("reason") else []),
                    native_identity_scope=identity.POLICY["scope"],
                    native_candidate_source_scope=previous.all_assignments.POLICY["scope"])
            require(adapter_error is None, "Reader initialization failed: "+str(adapter_error))
            require(row["native_state"] == "complete", "Upstream native unavailable")
            before = time.perf_counter()
            capture["full_reader_calls"] += 1
            graph = previous.compact(adapter(previous.segments(row["native_segments"]),
                dict(voxel_size=binding["camera_span_m"]*row["fraction"], origin=[0., 0., 0.])))
            row["reader_elapsed_seconds"] = time.perf_counter()-before
            row["pre_admission_graph"] = copy.deepcopy(graph)
            before = time.perf_counter()
            capture["admission_calls"] += 1
            row["graph"] = admission.admit_graph(graph, context)
            row["admission_elapsed_seconds"] = time.perf_counter()-before
        except Exception as exc:
            row.update(graph=dict(state="error", reason=repr(exc), segments=[]), error=repr(exc), admission_error=repr(exc))
            if arm in failures:
                row.update(native_state="error", native_source_state="stage_failed", native_segments=[])
        row["new_row_elapsed_seconds"] = time.perf_counter()-started_row
        rows.append(row)
        write(folder / f"row-{arm}-{row['fraction']}.json", row)
    capture.update(failures=failures, reader_initialization_error=adapter_error,
        elapsed_seconds=time.perf_counter()-started, cached_graph_rows=0,
        admission_status_counts=dict(Counter(r["graph"].get("axis_admission", {}).get("status", "unavailable") for r in rows)),
        failed_rows=sum(r["graph"]["state"] != "complete" or r["native_state"] == "error" for r in rows), gt_read=False)
    write(folder / "capture.json", capture)
    return rows, capture


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run/"normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run/"cached-normal.json")["rows"]
    rows, captures = [], []
    for binding in plan["bindings"]:
        selected = [r for r in cached if (r["case_id"], r["process_res"]) == (binding["case_id"], binding["process_res"])]
        output, capture = run_snapshot(run, binding, selected, plan)
        rows.extend(output)
        captures.append(capture)
        print("LEGACY_SNAPSHOT", binding["case_id"], binding["process_res"], "finite", capture["finite_proposal_builds"],
            "readers", capture["full_reader_calls"], "failures", capture["failed_rows"], flush=True)
    validate_rows(rows)
    counts = {k:sum(c[k] for c in captures) for k in ("context_build_calls", "association_search_calls", "cylinder_selection_calls",
        "bundle_build_calls", "finite_proposal_builds", "identity_calls", "boundary_refinement_calls", "full_reader_calls", "admission_calls", "failed_rows")}
    data = dict(run_id=RUN_ID, rows=rows, captures=captures, **counts, elapsed_seconds=time.perf_counter()-started,
        plan_sha256=frozen["plan_sha256"], physical_policy=g2.PHYSICAL_POLICY, gt_read=False, **FLAGS)
    write(run/"normal.json", data)
    write(run/"manifest.json", dict(state="normal_complete", expected_new_rows=48,
        normal_sha256=digest(run/"normal.json"), plan_sha256=frozen["plan_sha256"], gt_read=False))
    print("LEGACY_NORMAL_COMPLETE", counts, flush=True)
    return int(bool(counts["failed_rows"]))


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run/"normal.json"), read(run/"manifest.json")
    validate_rows(data["rows"])
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run/"normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Full normal inventory required before GT")
    write(run/"evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    control_path = source_dir(SOURCE_ID)/"evaluation.json"
    controls = read(control_path)
    validate_rows(controls["rows"])
    require(controls["normal_sha256"] == plan["source_normal_sha256"]
        and controls["physical_policy"] == g2.PHYSICAL_POLICY, "Historical score controls differ")
    old_normal = {key(r):r for r in read(run/"cached-normal.json")["rows"]}
    for row in controls["rows"]:
        require(row["graph"] == old_normal[key(row)]["graph"] and row["native_segments"] == old_normal[key(row)]["native_segments"],
            "Historical scores must refer to the exact cached normal geometry")
    from run_g1_object_stroke_chain_readout import score_geometry

    truth_path = ROOT/"data/eval_gt/g1-object-scenes-v1-20261006/manifest.json"
    require(digest(truth_path) == plan["declared_truth_sha256"], "Declared truth changed")
    truths = {c["case_id"]:c["declared"] for c in read(truth_path)["cases"]}
    require(set(truths) == set(CASES), "Both complete old object truths required")
    calls = 0
    for row in data["rows"]:
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        for native in (False, True):
            metric, error_key, false_key = (("native_physical", "native_scoring_error", "native_false_predicted_length_m")
                if native else ("physical", "scoring_error", "false_predicted_length_m"))
            state = row["native_state"] if native else row["graph"]["state"]
            geometry = row["native_segments"] if native else row["graph"]["segments"]
            calls += 1
            row[metric], row[error_key] = score_geometry(state, geometry, truth, gaps)
            row[false_key] = g2.false_predicted_length(state, row[metric])
            if row[metric] is not None:
                row[metric]["false_predicted_length_m"] = row[false_key]
    controls_by_key = {key(row):row for row in controls["rows"]}
    comparisons = []
    for row in data["rows"]:
        old = controls_by_key[key(row)]
        a, b = old["physical"], row["physical"]
        available = a is not None and b is not None and row["graph"]["state"] == "complete"
        clean = a is not None and a["precision_fraction"] == 1. and a["recovery_fraction"] > 0
        delta_recall = b["recovery_fraction"]-a["recovery_fraction"] if available else None
        delta_false = row["false_predicted_length_m"]-old["false_predicted_length_m"] if available else None
        delta_gap = b["guarded_gap_false_length_m"]-a["guarded_gap_false_length_m"] if available else None
        comparisons.append(dict(case_id=row["case_id"], process_res=row["process_res"], variant=row["variant"], fraction=row["fraction"],
            old_clean_common=clean, recall_delta=delta_recall, false_predicted_length_delta_m=delta_false,
            guarded_gap_false_length_delta_m=delta_gap,
            clean_recall_regression=clean and (not available or delta_recall < -1e-12),
            false_length_increase=delta_false is not None and delta_false > 1e-12,
            guarded_gap_increase=delta_gap is not None and delta_gap > 1e-12))
    summary = dict(new_rows=48, cached_control_rows=48, failed_rows=data["failed_rows"],
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"]),
        fresh_geometry_scoring_calls=calls, historical_geometry_scores_recomputed=0,
        native_source_state_counts=dict(Counter(str(r.get("native_source_state")) for r in data["rows"])),
        admission_status_counts=dict(Counter(r["graph"].get("axis_admission", {}).get("status", "unavailable") for r in data["rows"])),
        clean_recall_regression_count=sum(c["clean_recall_regression"] for c in comparisons),
        false_length_increase_count=sum(c["false_length_increase"] for c in comparisons),
        guarded_gap_increase_count=sum(c["guarded_gap_increase"] for c in comparisons))
    summary["stable_promotion_blocked"] = any(summary[k] > 0 for k in ("failed_rows", "scoring_errors",
        "clean_recall_regression_count", "false_length_increase_count", "guarded_gap_increase_count"))
    write(run/"evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], cached_controls=controls["rows"], summary=summary,
        comparisons=comparisons,
        normal_counts={k:v for k,v in data.items() if k not in ("rows", "captures")},
        physical_policy=g2.PHYSICAL_POLICY, truth_sha256=plan["declared_truth_sha256"],
        normal_sha256=manifest["normal_sha256"], control_evaluation_sha256=digest(control_path),
        plan_sha256=frozen["plan_sha256"], elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("LEGACY_EVALUATED", summary, flush=True)
    return int(bool(summary["scoring_errors"]))


def normal_guard(event, arguments):
    g2.upstream.rgb.block_truth(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        if Path(os.fsdecode(arguments[0])).name == "evaluation.json":
            raise PermissionError("Normal cannot read historical evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(normal_guard)
    result = globals()[args.stage](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
