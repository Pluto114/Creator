"""Audit saved candidate sources and upgrade whole cases, then score all 60 rows."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import g2_source_aware_stage as inputs
from creator_eval import unified_seed_axis as unified
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from run_g1_object_stroke_chain_readout import score_geometry

ROOT, read, write = inputs.ROOT, inputs.read, inputs.write
digest, require, canonical_hash = inputs.digest, inputs.require, inputs.canonical_hash
key = inputs.row_key
RUN_ID = "g2-source-aware-admission-dev-20261107-001"
CONFIG = ROOT / "configs/g2_source_aware_admission_dev_v1.json"
CASES = ("r01", "r02", "r03", "chair01", "aframe01")
ARMS = ("base", "baseline", "cylinder_support", "depth_tls_single_span",
    "depth_ransac_single_span", "baseline_boundary")
SCALES = (.0025, .005)
FLAGS = dict(development_run=True, blind_evaluation=False, independent_confirmation=False,
    repeatability_verified=False, stable_promotion_blocked=True, profiler_enabled=False,
    new_model_calls=0, new_rgb_calibration_calls=0, new_da3_calls=0,
    new_image_tls_calls=0, new_multiview_fit_calls=0, new_finite_proposal_builds=0,
    new_cylinder_screen_calls=0, new_three_view_seed_search_calls=0)


def now():
    return datetime.now(timezone.utc).isoformat()


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def inventory(rows, cases=CASES):
    expected = {(cid, arm, scale) for cid in cases for arm in ARMS for scale in SCALES}
    require(len(rows) == len(expected) and {key(row) for row in rows} == expected
        and all(row["process_res"] == 504 for row in rows),
        "Complete unique five-case/arm/scale inventory at resolution 504 required")


def source_paths():
    result = set(inputs.source_paths()) | {Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                result.add(path)
    return result


def verify(hashes):
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Frozen input/source changed: " + name)


def load_reference(config):
    source = source_dir(config["reference_run_id"])
    require(digest(source / "plan.json") == config["reference_plan_sha256"]
        and digest(source / "normal.json") == config["reference_normal_sha256"],
        "Declared reference normal/plan changed")
    plan, normal, manifest = (read(source / name) for name in ("plan.json", "normal.json", "manifest.json"))
    require(normal["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == config["reference_normal_sha256"]
        and manifest["plan_sha256"] == normal["plan_sha256"] == config["reference_plan_sha256"]
        and plan["physical_policy"] == PHYSICAL_POLICY, "Reference normal is not complete and bound")
    metric = "experiments/src/creator_eval/fixture_physical_metrics.py"
    require(plan["source_hashes"][metric] == digest(ROOT / metric), "Reference physical metric implementation differs")
    inventory(normal["rows"])
    return plan, {key(row): row for row in normal["rows"]}


def freeze(run):
    started = time.perf_counter()
    require(not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["case_ids"] == list(CASES)
        and config["arms"] == list(ARMS) and config["scales"] == list(SCALES)
        and config["expected_rows"] == 60 and config["process_res"] == 504
        and config["stage_version"] == inputs.VERSION
        and config["unified_method_version"] == unified.VERSION, "Fixed stage protocol differs")
    reference_plan, references = load_reference(config)
    plan = inputs.prepare_inputs()
    require(plan["identity_version"] == config["identity_version"]
        and plan["identity_policy"] == config["identity_policy"]
        and plan["upgrade_policy"] == config["upgrade_policy"],
        "Declared source-aware identity and atomic upgrade policy differs")
    candidate = source_dir(config["candidate_run_id"])
    declared = {candidate / "plan.json": config["candidate_plan_sha256"],
        candidate / "normal.json": config["candidate_normal_sha256"]}
    require(set(config["candidate_refinement_hashes"]) == set(CASES),
        "All five newly declared refinement artifacts required")
    declared.update({candidate / "cases" / cid / "joint-raw-refinement.json": sha
        for cid, sha in config["candidate_refinement_hashes"].items()})
    require(all(plan["direct_input_hashes"].get(path.relative_to(ROOT).as_posix()) == sha
        for path, sha in declared.items()), "Candidate normal/refinement declarations are not bound")
    require(tuple(case["case_id"] for case in plan["cases"]) == CASES,
        "All five ordered source cases required")
    inventory(plan["reference_rows"])
    require(all(canonical_hash(row) == canonical_hash(references[key(row)]) for row in plan["reference_rows"]),
        "Prepared reference records differ from declared normal")
    require(plan["truths"] == reference_plan["truths"]
        and canonical_hash(plan["method"]) == config["method_sha256"] == reference_plan["method_sha256"],
        "Original method and post-normal truth declarations must remain identical")
    verify(plan["direct_input_hashes"])
    sources = source_paths()
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    plan.update(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=hashes,
        physical_policy=PHYSICAL_POLICY, created_at=now(), gt_read=False, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter()-started, reference_scores_read=False, gt_read=False))
    print("SOURCE_AWARE_ADMISSION_FROZEN", 5, "cases", 60, "rows", flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run / "plan.json")
        and plan["config_sha256"] == digest(run / "frozen-config.json")
        and plan["physical_policy"] == PHYSICAL_POLICY, "Frozen stage identity differs")
    verify(plan["source_hashes"])
    verify(plan["direct_input_hashes"])
    return plan, frozen


def failed_snapshot(plan, case, error):
    rows = []
    for reference in plan["reference_rows"]:
        if reference["case_id"] == case["case_id"]:
            row = {name: reference[name] for name in ("cohort", "kind", "case_id", "process_res", "variant", "fraction")}
            row.update(error=error, native_state="error", native_source_state="unavailable",
                native_segments=[], graph=dict(state="error", reason=error, segments=[]), gt_read=False)
            rows.append(row)
    inventory(rows, (case["case_id"],))
    return dict(rows=rows, inputs={}, cached_keys=[], cache_receipts=[],
        errors=dict(snapshot=error), stage_elapsed_seconds={}, case_route="error", route_reason=error)


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal cannot be retried")
    write(run / "normal-started.json", dict(pid=os.getpid(), started_at=now(), gt_read=False))
    _, references = load_reference(plan["config"])
    rows, captures, counts = [], [], Counter()
    for case in plan["cases"]:
        before, local = time.perf_counter(), Counter()
        cid = case["case_id"]
        print("SOURCE_AWARE_ADMISSION_CASE_START", cid, flush=True)
        try:
            prepared = inputs.prepare_snapshot(run, plan, case, counts=local)
            inventory(prepared["rows"], (cid,))
            actual = {key(row) for row in prepared["rows"]}
            cached = {tuple(item) for item in prepared["cached_keys"]}
            fresh_inputs = set(prepared["inputs"])
            failed = {key(row) for row in prepared["rows"] if row.get("error") is not None}
            expected = {item for item in references if item[0] == cid}
            require(not cached & fresh_inputs and not cached & failed and not fresh_inputs & failed
                and actual == expected == cached | fresh_inputs | failed,
                "Cached, fresh and failed rows must partition all 12 slots")
            route = prepared["case_route"]
            require(route in ("upgrade", "parent_retained", "error"), "Explicit atomic case route required")
            if route == "parent_retained":
                require(len(cached) == 12 and not fresh_inputs and not failed and not prepared["errors"],
                    "Parent retention must preserve all 12 records without hiding errors")
            elif route == "error":
                require(len(failed) == 12 and not cached and not fresh_inputs,
                    "Case-level errors must fail all slots without parent fallback")
            for row in prepared["rows"]:
                if key(row) in cached:
                    require(canonical_hash(row) == canonical_hash(references[key(row)]),
                        "A cached complete reference record was modified")
        except Exception as exc:
            local["case_errors"] += 1
            prepared = failed_snapshot(plan, case, repr(exc))
        cached = {tuple(item) for item in prepared["cached_keys"]}
        local["runner_case_route_" + prepared["case_route"]] += 1
        for row in prepared["rows"]:
            local["runner_cached_rows" if key(row) in cached else "runner_fresh_rows"] += 1
            if key(row) in prepared["inputs"] and row.get("error") is None:
                call_started = time.perf_counter()
                quantized = row["graph"]
                row["pre_unified_graph"] = copy.deepcopy(quantized)
                try:
                    require(canonical_hash(quantized) == row["quantized_graph_sha256"], "Prepared quantized graph changed")
                    local["unified_calls"] += 1
                    local["unified_route_" + row["unified_route"]] += 1
                    row["graph"] = unified.refine_graph(quantized, **prepared["inputs"][key(row)])
                except Exception as exc:
                    row.update(error=repr(exc), graph=dict(state="error", reason=repr(exc), segments=[]))
                    local["unified_errors"] += 1
                row["unified_elapsed_seconds"] = time.perf_counter()-call_started
            if key(row) not in cached and row.get("error") is not None:
                local["runner_failed_fresh_rows"] += 1
            rows.append(row)
        capture = {name: case[name] for name in ("cohort", "kind", "case_id")}
        capture.update(process_res=504, counts=dict(local), errors=prepared["errors"],
            case_route=prepared["case_route"], route_reason=prepared.get("route_reason"),
            stage_elapsed_seconds=prepared["stage_elapsed_seconds"], cached_keys=prepared["cached_keys"],
            cache_receipts=prepared["cache_receipts"], elapsed_seconds=time.perf_counter()-before)
        counts.update(local)
        captures.append(capture)
        write(run / f"{cid}-final-rows.json", dict(rows=prepared["rows"], capture=capture, gt_read=False))
        print("SOURCE_AWARE_ADMISSION_CASE_COMPLETE", cid, "rows", len(rows),
            "errors", sum(row.get("error") is not None for row in prepared["rows"]), flush=True)
        del prepared
    inventory(rows)
    require(counts["runner_cached_rows"] + counts["runner_fresh_rows"] == 60,
        "60 must equal cached plus fresh slots")
    counts["failed_rows"] = sum(row.get("error") is not None or row["graph"]["state"] != "complete" for row in rows)
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, counts=dict(counts),
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=60, gt_read=False))
    write(run / "normal-timing.json", dict(elapsed_seconds=time.perf_counter()-started, **FLAGS))
    print("SOURCE_AWARE_ADMISSION_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"]))


def false_length(state, physical):
    if state != "complete" or physical is None:
        return None
    length, precision = physical["total_length_m"], physical["precision_fraction"]
    return 0. if length == 0 else None if precision is None else length*(1.-precision)


def native_hash(row):
    metrics = {"native_physical", "native_scoring_error", "native_false_predicted_length_m"}
    return canonical_hash({name: value for name, value in row.items() if name.startswith("native_") and name not in metrics})


def compare(control, current):
    a, b = control["physical"], current["physical"]
    available = a is not None and b is not None and current["graph"]["state"] == "complete"
    clean = a is not None and a["precision_fraction"] == 1. and a["recovery_fraction"] is not None and a["recovery_fraction"] > 0
    dr = b["recovery_fraction"]-a["recovery_fraction"] if available and all(
        p["recovery_fraction"] is not None for p in (a, b)) else None
    df = false_length(current["graph"]["state"], b)-false_length(control["graph"]["state"], a) if available else None
    dg = b["guarded_gap_false_length_m"]-a["guarded_gap_false_length_m"] if available else None
    return dict(case_id=current["case_id"], variant=current["variant"], fraction=current["fraction"],
        control_variant=control["variant"], control_clean=clean, recovery_delta=dr,
        false_length_delta_m=df, guarded_gap_delta_m=dg,
        clean_recovery_loss=clean and (dr is None or dr < -1e-12),
        false_length_increase=df is not None and df > 1e-12,
        guarded_gap_increase=dg is not None and dg > 1e-12,
        recovery_gain=dr is not None and dr > 1e-12)


def comparison_counts(rows):
    return {name: sum(bool(row[name]) for row in rows) for name in
        ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase", "recovery_gain")}


def same_batch_comparisons(rows):
    lookup = {key(row): row for row in rows}
    controls, boundary, base_gains = [], [], []
    for cid in CASES:
        for scale in SCALES:
            for arm in ("baseline", "cylinder_support", "baseline_boundary"):
                current = lookup[(cid, arm, scale)]
                for control in ("base", "depth_tls_single_span", "depth_ransac_single_span"):
                    controls.append(compare(lookup[(cid, control, scale)], current))
                if arm != "cylinder_support":
                    base_gains.append(compare(lookup[(cid, "base", scale)], current))
            boundary.append(compare(lookup[(cid, "baseline", scale)], lookup[(cid, "baseline_boundary", scale)]))
    return controls, boundary, base_gains


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(not (run / "evaluation-started.json").exists(), "Evaluation cannot be retried")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"],
        "Complete bound normal required before scores/GT")
    inventory(data["rows"])
    write(run / "evaluation-started.json", dict(started_at=now(), normal_sha256=manifest["normal_sha256"]))
    config = plan["config"]
    path = source_dir(config["reference_run_id"]) / "evaluation.json"
    require(digest(path) == config["reference_evaluation_sha256"], "Declared reference scores changed")
    cached = read(path)
    require(cached["normal_sha256"] == config["reference_normal_sha256"]
        and cached["plan_sha256"] == config["reference_plan_sha256"]
        and cached["physical_policy"] == PHYSICAL_POLICY, "Reference score/normal/policy binding differs")
    inventory(cached["rows"])
    _, references = load_reference(config)
    controls = {key(row): row for row in cached["rows"]}
    for item, row in controls.items():
        require(canonical_hash(row["graph"]) == canonical_hash(references[item]["graph"])
            and native_hash(row) == native_hash(references[item]), "Reference score detached from normal")
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = declaration["sha256"]
        truths.update({case["case_id"]: case["declared"] for case in read(path)["cases"]})
    require(set(truths) == set(CASES) and cached["truth_hashes"] == truth_hashes,
        "Complete identical source truths required")
    counts, score_cache, comparisons, native_comparisons = Counter(), {}, [], []

    def fresh(row, state, segments, kind):
        identity = canonical_hash(dict(case_id=row["case_id"], state=state, segments=segments, policy=PHYSICAL_POLICY))
        if identity in score_cache:
            counts["intra_evaluation_" + kind + "_score_reuses"] += 1
            return copy.deepcopy(score_cache[identity])
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        counts["fresh_" + kind + "_scoring_calls"] += 1
        physical, error = score_geometry(state, segments, truth, gaps)
        score_cache[identity] = physical, error, false_length(state, physical)
        return copy.deepcopy(score_cache[identity])

    for row in data["rows"]:
        control = controls[key(row)]
        for native in (False, True):
            prefix, kind = ("native_", "native") if native else ("", "common")
            state, segments = (row["native_state"], row["native_segments"]) if native else (row["graph"]["state"], row["graph"]["segments"])
            same = native_hash(row) == native_hash(control) if native else (
                state == control["graph"]["state"] and canonical_hash(segments) == canonical_hash(control["graph"]["segments"]))
            if same:
                for field in ("physical", "scoring_error", "false_predicted_length_m"):
                    row[prefix+field] = copy.deepcopy(control[prefix+field])
                counts["cached_reference_" + kind + "_scores"] += 1
            else:
                row[prefix+"physical"], row[prefix+"scoring_error"], row[prefix+"false_predicted_length_m"] = fresh(row, state, segments, kind)
        comparisons.append(compare(control, row))

        def native_row(value):
            return dict(value, graph=dict(state=value["native_state"]), physical=value["native_physical"])

        native_comparisons.append(compare(native_row(control), native_row(row)))
    protection, native_protection = comparison_counts(comparisons), comparison_counts(native_comparisons)
    batch, boundary, base_gains = same_batch_comparisons(data["rows"])
    batch_protection = comparison_counts([row for row in batch if row["control_clean"]])
    batch_all = comparison_counts(batch)
    errors = sum(bool(row["scoring_error"] or row["native_scoring_error"]) for row in data["rows"])
    no_failures = not data["counts"]["failed_rows"] and not errors
    reference_safe = not any(protection[name] or native_protection[name] for name in
        ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase"))
    reference_passed = no_failures and reference_safe and protection["recovery_gain"] > 0
    batch_passed = no_failures and not batch_protection["clean_recovery_loss"] and not any(
        batch_all[name] for name in ("false_length_increase", "guarded_gap_increase")) and any(row["recovery_gain"] for row in base_gains)
    summary = dict(rows=60, failed_rows=data["counts"]["failed_rows"], scoring_errors=errors,
        scoring_counts=dict(counts), current_common_protection=protection, current_native_protection=native_protection,
        same_batch_clean_control_protection=batch_protection, same_batch_all_control_diagnostics=batch_all,
        baseline_or_boundary_vs_base=comparison_counts(base_gains), boundary_vs_baseline=comparison_counts(boundary),
        reference_regression_gate_passed=bool(reference_passed), same_batch_strong_control_gate_passed=bool(batch_passed),
        development_gate_passed=bool(reference_passed and batch_passed), identical_input_regression=True,
        scope="Saved candidate admission with whole-case routing; five previously seen cases, no independent confirmation", **FLAGS)
    write(run / "evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], summary=summary,
        comparisons=comparisons, native_comparisons=native_comparisons, same_batch_comparisons=batch,
        boundary_comparisons=boundary, normal_counts=data["counts"], normal_sha256=manifest["normal_sha256"],
        plan_sha256=frozen["plan_sha256"], reference_evaluation_sha256=config["reference_evaluation_sha256"],
        truth_hashes=truth_hashes, physical_policy=PHYSICAL_POLICY,
        elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("SOURCE_AWARE_ADMISSION_EVALUATED", summary, flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(inputs.normal_guard)
    return globals()[args.stage](source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
