"""Frozen analytic candidate-interface stress; preparation and truth stay separate."""

import argparse
import copy
import importlib
import os
import shutil
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import run_g2_resolution_batch as g2
from creator_eval import rod_evidence_dominance_identity as dominance
from creator_eval import rod_foreground_identity as foreground
from creator_eval import rod_stroke_identity as strict
from creator_eval.rod_cylinder_support import select_supported_cylinders
from creator_eval.rod_fixture_finite import (
    _export_diagnostics,
    canonical_hash,
    narrow_method_policy,
)

ROOT, read, write, digest = g2.ROOT, g2.read, g2.write, g2.digest
RUN_ID = "g2-evidence-dominance-stress-20261029-003"
CONFIG = ROOT / "configs/g2_evidence_dominance_stress_v1.json"
GENERATOR = ROOT / "scripts/g2_evidence_dominance_stress_fixture.py"
GENERATOR_VERSION = "raw-evidence-interface-stress-1"
METHOD_PATH = ".runtime/experiments/g1-object-rgb-v1-20261006/method_config.json"
SCOPE = "analytic_candidate_interface_challenge_not_rgb_pipeline_or_independent_confirmation"
CASES = tuple(f"stress{i:02d}" for i in range(1, 9))
FAMILIES = ("baseline", "cylinder_support")
SELECTORS = ("strict_identity", "evidence_dominance")
PAYLOAD_FIELDS = {"views", "observations", "association", "anchors", "input_scope"}
ZERO_COST = dict(new_rgb_renders=0, new_da3_calls=0, new_rgb_calibrations=0,
    new_annotations=0, new_association_searches=0, full_readout_calls=0,
    physical_deepseek_calls=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    return [dict(case_id=case, family=family, selector=selector)
        for case in CASES for family in FAMILIES for selector in SELECTORS]


def row_key(row):
    return row["case_id"], row["family"], row["selector"]


def validate_rows(rows):
    keys = [row_key(row) for row in rows]
    require(len(keys) == 32 and set(keys) == {row_key(row) for row in inventory()},
        "Complete unique 32-row native inventory required, including all errors")


def validate_protocol(config):
    expected = dict(schema_version=1, run_id=RUN_ID, scope=SCOPE,
        generator_version=GENERATOR_VERSION, method_source=METHOD_PATH,
        strict_selector_version=strict.VERSION, dominance_selector_version=dominance.VERSION,
        families=list(FAMILIES), selectors=list(SELECTORS), expected_cases=8, expected_rows=32,
        independent_confirmation=False, real_capture=False, development_stress=True)
    require(all(config.get(k) == v for k, v in expected.items()), "Fixed stress protocol differs")
    require([c["case_id"] for c in config["cases"]] == list(CASES), "Eight ordered opaque cases required")
    require(config["cost_policy"] == dict(ZERO_COST, automatic_retry=False), "No additional pipeline calls allowed")
    policy = config["evaluation_policy"]
    require(all(policy.get(k) == g2.PHYSICAL_POLICY[k] for k in
        ("curve_tolerance_m", "curve_spacing_m", "gap_endpoint_guard_m", "coordinate_policy"))
        and policy["preserve_all_cases_and_errors"] is True
        and policy["score_each_finite_proposal_for_diagnostic_only"] is True,
        "Unchanged physical scoring and complete diagnostic inventory required")


def validate_payload(payload):
    require(set(payload) == PAYLOAD_FIELDS, "Prepared payload must contain only the five normal inputs")
    require(len(payload["views"]) == len(payload["observations"]) == 5
        and [v["view_id"] for v in payload["views"]] == [str(i) for i in range(5)]
        and payload["association"]["search_complete"] is True
        and len(payload["anchors"]) == 6, "Original five-view injected inventory and six marks required")
    require(payload["input_scope"]["actual_rgb_present"] is False,
        "Analytic frame bindings must never claim actual RGB evidence")


def source_hashes():
    paths = g2.source_paths() | {Path(__file__).resolve(), GENERATOR,
        Path(strict.__file__).resolve(), Path(dominance.__file__).resolve(),
        Path(foreground.__file__).resolve()}
    return {g2.relative(path): digest(path) for path in sorted(paths)}


def prepare(run):
    truth_dir = ROOT / "data/eval_gt" / run.name
    require(run.name == RUN_ID and not run.exists() and not truth_dir.exists(),
        "Preparation cannot overwrite any run or truth artifact")
    started = time.perf_counter()
    config = read(CONFIG)
    validate_protocol(config)
    method = narrow_method_policy(read(ROOT / METHOD_PATH)["method"])
    method = {key: method[key] for key in ("extent", "cylinder_screen")}
    hashes, config_sha = source_hashes(), digest(CONFIG)
    run.mkdir(parents=True)
    (run / "inputs").mkdir()
    shutil.copy2(CONFIG, run / "frozen-generation-config.json")
    for name in hashes:
        target = run / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        require(digest(target) == hashes[name], "Source copy changed during preparation")
    write(run / "prepare-started.json", dict(run_id=run.name, started_at=g2.now(),
        config_sha256=config_sha, source_hashes=hashes, scope=SCOPE,
        generator_called=False, **ZERO_COST))
    print("config and sources frozen; generating isolated normal inputs and truth", flush=True)
    # Import only after the source/config receipt and snapshots are durable.
    generator = importlib.import_module("g2_evidence_dominance_stress_fixture")
    require(generator.VERSION == GENERATOR_VERSION, "Generator version differs")
    truth_dir.mkdir(parents=True)
    bindings = []
    for spec in config["cases"]:
        begin = time.perf_counter()
        payload, truth = generator.build_case(copy.deepcopy(spec))
        validate_payload(payload)
        require(truth["case_id"] == spec["case_id"], "Generated truth binding differs")
        input_path, truth_path = run / "inputs" / (spec["case_id"] + ".json"), truth_dir / (spec["case_id"] + ".json")
        write(input_path, payload)
        write(truth_path, truth)
        bindings.append(dict(case_id=spec["case_id"], input_path=g2.relative(input_path),
            input_sha256=digest(input_path), truth_path=g2.relative(truth_path), truth_sha256=digest(truth_path),
            generation_elapsed_seconds=time.perf_counter() - begin))
    require(digest(CONFIG) == config_sha and all(digest(ROOT / n) == sha for n, sha in hashes.items()),
        "Sources/config changed during preparation")
    plan = dict(run_id=run.name, scope=SCOPE, prepared_at=g2.now(), config_sha256=config_sha,
        source_hashes=hashes, method_source=METHOD_PATH, method_source_sha256=digest(ROOT / METHOD_PATH),
        method=method, method_sha256=canonical_hash(method), bindings=bindings,
        physical_policy=g2.PHYSICAL_POLICY, strict_policy=strict.POLICY, dominance_policy=dominance.POLICY,
        inventory=inventory(), planned_calls=dict(baseline_bundle_calls=8, cylinder_screen_calls=8,
            cylinder_bundle_calls=8, selector_calls=32), **ZERO_COST)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(run_id=run.name, state="prepared", scope=SCOPE,
        plan_sha256=digest(run / "plan.json"), config_sha256=config_sha, source_hashes=hashes,
        input_hashes={b["input_path"]: b["input_sha256"] for b in bindings},
        truth_hashes={b["truth_path"]: b["truth_sha256"] for b in bindings},
        generator_calls=len(bindings), elapsed_seconds=time.perf_counter() - started,
        algorithms_executed=False, **ZERO_COST))
    print("prepared 8 opaque inputs; frozen plan " + digest(run / "plan.json"), flush=True)


def normal_guard(event, arguments):
    g2.upstream.rgb.block_truth(event, arguments)
    if event == "import" and arguments and str(arguments[0]).split(".")[-1] == GENERATOR.stem:
        raise PermissionError("Normal cannot import the analytic generator")
    if event == "exec" and arguments and Path(getattr(arguments[0], "co_filename", "")).name == GENERATOR.name:
        raise PermissionError("Normal cannot execute the analytic generator")
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(arguments[0])).resolve()
        if path.name in {CONFIG.name, "frozen-generation-config.json"}:
            raise PermissionError("Normal cannot read generation configuration, including its frozen copy")


def frozen_plan(run):
    require(run.name == RUN_ID, "Fixed run identity required")
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == frozen["run_id"] == run.name and frozen["state"] == "prepared"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and plan["config_sha256"] == frozen["config_sha256"]
        and plan["source_hashes"] == frozen["source_hashes"]
        and plan["physical_policy"] == g2.PHYSICAL_POLICY
        and plan["strict_policy"] == strict.POLICY and plan["dominance_policy"] == dominance.POLICY,
        "Frozen plan, policies, or source receipts differ")
    require(plan["inventory"] == inventory() and [b["case_id"] for b in plan["bindings"]] == list(CASES),
        "Frozen 8-case/32-row inventory differs")
    require(canonical_hash(plan["method"]) == plan["method_sha256"]
        and digest(ROOT / plan["method_source"]) == plan["method_source_sha256"], "Original finite method changed")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha and digest(run / "source_snapshot" / name) == sha,
            "Frozen source changed: " + name)
    for binding in plan["bindings"]:
        require(digest(ROOT / binding["input_path"]) == binding["input_sha256"]
            == frozen["input_hashes"][binding["input_path"]]
            and binding["truth_sha256"] == frozen["truth_hashes"][binding["truth_path"]],
            "Prepared input or isolated truth receipt differs")
    return plan, frozen


def failure(stage, exc):
    return dict(stage=stage, type=type(exc).__name__, reason=str(exc))


def failed_rows(case_id, family, reason, binding):
    return [dict(case_id=case_id, family=family, selector=selector, native_state="error",
        native_source_state=None, native_segments=[], failure=reason,
        input_sha256=binding["input_sha256"], gt_read=False) for selector in SELECTORS]


def bundle_diagnostics(bundle, views):
    """Describe actual finite outputs and exact raw selections without truth."""
    proposals, token_sets = [], {}
    by_ordinal = {p["ordinal"]: p for p in bundle["proposals"]}
    for proposal in bundle["proposals"]:
        finite = proposal["finite"]
        tokens = sorted({(vi, int(pair[0]), int(pair[1]))
            for vi, selected in enumerate(finite.get("candidate_selection", []))
            for pair in selected.get("row_matches", [])})
        token_sets[proposal["ordinal"]] = set(tokens)
        geometry = np.asarray(finite.get("segments", []), float).reshape(-1, 2, 3)
        proposals.append(dict(ordinal=proposal["ordinal"], state=finite["state"],
            rejection_reasons=finite.get("rejection_reasons", []), raw_tokens=tokens,
            raw_tokens_sha256=canonical_hash(tokens), raw_token_count=len(tokens),
            segments=geometry, total_length_m=float(np.linalg.norm(geometry[:, 1] - geometry[:, 0], axis=1).sum()),
            hypothesis=proposal["hypothesis"], finite_model=finite.get("line")))
    pairs = []
    for left, right in combinations(sorted(by_ordinal), 2):
        a, b = by_ordinal[left]["hypothesis"], by_ordinal[right]["hypothesis"]
        shared = sorted(set(a["supporting_views"]) & set(b["supporting_views"]))
        differences = []
        for vi in shared:
            indices = [h["matches"][vi]["candidate_index"] for h in (a, b)]
            lines = [np.asarray(views[vi]["candidates"][index]["line"], float) for index in indices]
            ys = np.linspace(*views[vi]["y_range"], 9)
            dx = None
            if all(abs(line[0]) > 1e-12 for line in lines):
                xs = [(-line[1] * ys - line[2]) / line[0] for line in lines]
                dx = xs[1] - xs[0]
            differences.append(dict(view_id=views[vi]["view_id"], image_candidate_indices=indices,
                image_lines=lines, sample_original_y=ys, right_minus_left_x_px=dx,
                max_absolute_x_difference_px=None if dx is None else float(np.abs(dx).max())))
        at, bt = token_sets[left], token_sets[right]
        pairs.append(dict(left_ordinal=left, right_ordinal=right, equal_raw_tokens=at == bt,
            left_strict_subset_of_right=at < bt, right_strict_subset_of_left=bt < at,
            shared_raw_token_count=len(at & bt), shared_view_line_differences=differences))
    return dict(proposals=proposals, pairs=pairs, gt_read=False,
        scope="actual_finite_geometry_raw_token_and_injected_image_line_diagnostics_only")


def normal_case(run, binding, plan):
    started = time.perf_counter()
    case_id = binding["case_id"]
    folder = run / case_id
    folder.mkdir()
    rows, outputs, failures, stages = [], {}, [], {}
    counts = dict(baseline_bundle_calls=0, cylinder_screen_calls=0, cylinder_bundle_calls=0, selector_calls=0)
    finite_counts = {family: None for family in FAMILIES}
    capture = dict(case_id=case_id, input_path=binding["input_path"], input_sha256=binding["input_sha256"],
        gt_read=False, calls=counts, finite_proposal_counts=finite_counts, outputs=outputs, failures=failures,
        stage_elapsed_seconds=stages, **ZERO_COST)

    def save(name, data):
        path = folder / name
        write(path, _export_diagnostics(data))
        outputs[g2.relative(path)] = digest(path)
        return path

    try:
        payload = read(ROOT / binding["input_path"])
        validate_payload(payload)
    except Exception as exc:
        err = failure("input", exc)
        failures.append(err)
        for family in FAMILIES:
            rows.extend(failed_rows(case_id, family, err, binding))
    else:
        views, observations, anchors = [payload[key] for key in ("views", "observations", "anchors")]
        capture["raw_bindings"] = {key + "_sha256": canonical_hash(payload[key]) for key in PAYLOAD_FIELDS}
        for family in FAMILIES:
            family_started = time.perf_counter()
            stage = family + ":finite_bundle"
            try:
                proposal = payload["association"]
                if family == "cylinder_support":
                    stage = family + ":cylinder_screen"
                    begin = time.perf_counter()
                    counts["cylinder_screen_calls"] += 1
                    try:
                        proposal = select_supported_cylinders(proposal, views, observations,
                            plan["method"]["extent"], plan["method"]["cylinder_screen"])
                    finally:
                        stages[stage] = time.perf_counter() - begin
                    save("cylinder-screen.json", dict(proposal=proposal, input_sha256=binding["input_sha256"], gt_read=False))
                stage = family + ":finite_bundle"
                begin = time.perf_counter()
                counts["baseline_bundle_calls" if family == "baseline" else "cylinder_bundle_calls"] += 1
                try:
                    bundle = foreground.build_anchor_proposals(proposal, views, observations,
                        plan["method"]["extent"], plan["method"]["cylinder_screen"] if family == "cylinder_support" else None)
                finally:
                    stages[stage] = time.perf_counter() - begin
                finite_counts[family] = len(bundle["proposals"])
                saved_bundle = dict(bundle=bundle, input_sha256=binding["input_sha256"],
                    source_proposal_sha256=canonical_hash(_export_diagnostics(dict(proposal=proposal))),
                    method_sha256=plan["method_sha256"], gt_read=False)
                bundle_path = save(family + "-proposals.json", saved_bundle)
                bundle_sha = digest(bundle_path)
            except Exception as exc:
                err = failure(stage, exc)
                failures.append(dict(family=family, **err))
                rows.extend(failed_rows(case_id, family, err, binding))
                stages[family + ":total"] = time.perf_counter() - family_started
                continue
            for selector, module in zip(SELECTORS, (strict, dominance)):
                begin = time.perf_counter()
                counts["selector_calls"] += 1
                entry = dict(case_id=case_id, family=family, selector=selector, gt_read=False,
                    input_sha256=binding["input_sha256"], bundle_path=g2.relative(bundle_path), bundle_sha256=bundle_sha)
                try:
                    before = canonical_hash(_export_diagnostics(dict(bundle=bundle)))
                    result = module.select_stroke_identity(bundle, views, observations, anchors)
                    require(before == canonical_hash(_export_diagnostics(dict(bundle=bundle))), "Selector mutated shared finite bundle")
                    require(result["state"] in ("accepted", "rejected", "unresolved"), "Unknown selector state")
                    path = save(family + "-" + selector + ".json", dict(result=result,
                        input_sha256=binding["input_sha256"], bundle_sha256=bundle_sha, gt_read=False))
                    entry.update(native_state="complete", native_source_state=result["state"],
                        native_segments=result["segments"], selected_ordinal=result["selected_ordinal"],
                        reason=result["reason"], identity_path=g2.relative(path), identity_sha256=digest(path))
                except Exception as exc:
                    err = failure(selector, exc)
                    failures.append(dict(family=family, **err))
                    entry.update(native_state="error", native_source_state=None, native_segments=[], failure=err)
                entry["selector_elapsed_seconds"] = time.perf_counter() - begin
                rows.append(entry)
            try:
                save(family + "-diagnostics.json", bundle_diagnostics(bundle, views))
            except Exception as exc:
                failures.append(dict(family=family, **failure("diagnostics", exc)))
            stages[family + ":total"] = time.perf_counter() - family_started
    capture["elapsed_seconds"] = time.perf_counter() - started
    write(folder / "capture.json", capture)
    return rows, capture


def normal(run):
    plan, frozen = frozen_plan(run)
    started = time.perf_counter()
    write(run / "normal-started.json", dict(run_id=run.name, plan_sha256=frozen["plan_sha256"],
        started_at=g2.now(), pid=os.getpid(), gt_read=False))
    rows, captures = [], []
    for binding in plan["bindings"]:
        print("normal " + binding["case_id"], flush=True)
        try:
            case_rows, capture = normal_case(run, binding, plan)
        except Exception as exc:
            err = failure("case_or_artifact_write", exc)
            case_rows = [r for family in FAMILIES for r in failed_rows(binding["case_id"], family, err, binding)]
            capture = dict(case_id=binding["case_id"], gt_read=False, failures=[err],
                calls={}, finite_proposal_counts={family: None for family in FAMILIES}, outputs={})
        rows.extend(case_rows)
        captures.append(capture)
    validate_rows(rows)
    calls = dict(Counter({key: sum(c["calls"].get(key, 0) for c in captures) for key in plan["planned_calls"]}))
    finite_counts = {family: sum(c["finite_proposal_counts"][family] or 0 for c in captures) for family in FAMILIES}
    data = dict(run_id=run.name, scope=SCOPE, plan_sha256=frozen["plan_sha256"], rows=rows,
        captures=captures, calls=calls, completed_finite_proposal_counts=finite_counts,
        failed_rows=sum(r["native_state"] != "complete" for r in rows),
        case_failure_count=sum(bool(c["failures"]) for c in captures),
        elapsed_seconds=time.perf_counter() - started, gt_read=False, physical_policy=g2.PHYSICAL_POLICY,
        synthetic_frame_bindings_only=True, injected_association_not_search=True, **ZERO_COST)
    write(run / "normal.json", _export_diagnostics(data))
    write(run / "manifest.json", dict(run_id=run.name, state="normal_complete", scope=SCOPE,
        inventory_complete=True, row_count=len(rows), plan_sha256=frozen["plan_sha256"],
        normal_sha256=digest(run / "normal.json"), calls=calls, failed_rows=data["failed_rows"],
        case_failure_count=data["case_failure_count"], gt_read=False, **ZERO_COST))
    return 1 if data["case_failure_count"] or data["failed_rows"] else 0


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    validate_rows(data["rows"])
    require(manifest["state"] == "normal_complete" and manifest["inventory_complete"] is True
        and data["run_id"] == manifest["run_id"] == run.name and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and data["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"]
        and data["physical_policy"] == plan["physical_policy"] == g2.PHYSICAL_POLICY,
        "Complete frozen normal inventory required before truth access")
    require(digest(CONFIG) == digest(run / "frozen-generation-config.json") == plan["config_sha256"],
        "Generation configuration changed after prepare")
    for capture in data["captures"]:
        for name, sha in capture["outputs"].items():
            require(digest(ROOT / name) == sha, "Normal artifact changed: " + name)
    write(run / "evaluation-started.json", dict(run_id=run.name, started_at=g2.now(),
        normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"]))
    from run_g1_object_stroke_chain_readout import score_geometry

    truths = {}
    for binding in plan["bindings"]:
        path = ROOT / binding["truth_path"]
        require(digest(path) == binding["truth_sha256"], "Prepared isolated truth changed")
        truth = read(path)
        require(truth["case_id"] == binding["case_id"], "Truth case binding differs")
        truths[binding["case_id"]] = truth

    def score(case_id, state, segments):
        truth = truths[case_id]
        try:
            physical, error = score_geometry(state, segments, truth["target_segments"], truth["gap_segments"])
        except Exception as exc:
            physical, error = None, type(exc).__name__ + ": " + str(exc)
        return physical, error, g2.false_predicted_length(state, physical)

    rows = []
    for row in data["rows"]:
        physical, error, false_length = score(row["case_id"], row["native_state"], row["native_segments"])
        accepted = row["native_state"] == "complete" and row["native_source_state"] == "accepted"
        rows.append(dict(row, native_physical=physical, native_scoring_error=error,
            native_false_predicted_length_m=false_length, false_predicted_length_m=false_length,
            any_false_acceptance=None if false_length is None else accepted and false_length > 0))
    proposal_rows = []
    for case_id in CASES:
        for family in FAMILIES:
            candidates = [r for r in rows if r["case_id"] == case_id and r["family"] == family]
            bundle_path = next((r.get("bundle_path") for r in candidates if r.get("bundle_path")), None)
            if bundle_path is None:
                proposal_rows.append(dict(case_id=case_id, family=family, state="unavailable",
                    reason="normal_bundle_unavailable", proposal_count=None, proposals=[]))
                continue
            bundle = read(ROOT / bundle_path)["bundle"]
            scores = []
            for proposal in bundle["proposals"]:
                finite = proposal["finite"]
                physical, error, false_length = score(case_id, "complete", finite["segments"])
                scores.append(dict(ordinal=proposal["ordinal"], finite_state=finite["state"],
                    rejection_reasons=finite.get("rejection_reasons", []), physical=physical,
                    scoring_error=error, false_predicted_length_m=false_length))
            proposal_rows.append(dict(case_id=case_id, family=family, state="scored", proposal_count=len(scores),
                bundle_path=bundle_path, bundle_sha256=digest(ROOT / bundle_path), proposals=scores,
                scope="evaluation_diagnostic_only_never_used_by_method_selection"))
    comparisons = []
    for case_id in CASES:
        for family in FAMILIES:
            old, new = [next(r for r in rows if row_key(r) == (case_id, family, selector)) for selector in SELECTORS]
            both_complete = old["native_state"] == new["native_state"] == "complete"
            old_gap = None if old["native_physical"] is None else old["native_physical"]["guarded_gap_false_length_m"]
            new_gap = None if new["native_physical"] is None else new["native_physical"]["guarded_gap_false_length_m"]
            introduced = (None if not both_complete or new["any_false_acceptance"] is None else
                new["any_false_acceptance"] and old["native_source_state"] != "accepted")
            comparisons.append(dict(case_id=case_id, family=family,
                strict_source_state=old["native_source_state"], dominance_source_state=new["native_source_state"],
                strict_any_false_acceptance=old["any_false_acceptance"],
                dominance_any_false_acceptance=new["any_false_acceptance"], introduced_false_acceptance=introduced,
                strict_guarded_gap_false_length_m=old_gap, dominance_guarded_gap_false_length_m=new_gap,
                guarded_gap_false_length_m_increment=None if old_gap is None or new_gap is None else new_gap - old_gap))
    scoring_errors = sum(r["native_scoring_error"] is not None for r in rows)
    proposal_errors = sum(p["scoring_error"] is not None for family in proposal_rows for p in family["proposals"])
    summary = dict(native_rows=len(rows), failed_rows=data["failed_rows"], scoring_errors=scoring_errors,
        finite_proposal_scoring_errors=proposal_errors,
        native_source_state_counts=dict(Counter(str(r["native_source_state"]) for r in rows)),
        any_false_acceptance_count=sum(r["any_false_acceptance"] is True for r in rows),
        introduced_false_acceptance_count=sum(c["introduced_false_acceptance"] is True for c in comparisons),
        positive_guarded_gap_increment_count=sum(c["guarded_gap_false_length_m_increment"] is not None
            and c["guarded_gap_false_length_m_increment"] > 0 for c in comparisons))
    result = dict(run_id=run.name, scope=SCOPE, plan_sha256=frozen["plan_sha256"],
        normal_sha256=manifest["normal_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        rows=rows, finite_proposal_diagnostics=proposal_rows, comparisons=comparisons, summary=summary,
        normal_calls=data["calls"], normal_completed_finite_proposal_counts=data["completed_finite_proposal_counts"],
        normal_elapsed_seconds=data["elapsed_seconds"], evaluation_elapsed_seconds=time.perf_counter() - started,
        gt_read=True, evaluation_diagnostics_used_for_selection=False, common_track_present=False,
        independent_confirmation=False, **ZERO_COST)
    write(run / "evaluation.json", result)
    print(summary, flush=True)
    return 1 if scoring_errors or proposal_errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "normal", "evaluate"))
    parser.add_argument("--run-id", default=RUN_ID, choices=(RUN_ID,))
    args = parser.parse_args()
    run = ROOT / ".runtime/experiments" / args.run_id
    if args.stage == "normal":
        sys.addaudithook(normal_guard)
    result = globals()[args.stage](run)
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
