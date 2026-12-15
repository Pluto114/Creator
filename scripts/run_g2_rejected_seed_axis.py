"""Reconstruct original seed axes only for bound empty quantized rejections."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_selected_seed_replay as replay
import run_g2_quantized_band_admission as prior
import run_g2_seed_anchored_axis as base
from creator_eval import rejected_seed_axis as method
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
g2, CASES = prior.g2, prior.CASES
row_key, native_hash, validate_rows, compare = prior.row_key, prior.native_hash, prior.validate_rows, prior.compare
RUN_ID = "g2-rejected-seed-axis-dev-20261105-001"
CONFIG = ROOT / "configs/g2_rejected_seed_axis_dev_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-05-g2-rejected-seed-axis-protocol.md"
FLAGS = dict(new_model_calls=0, new_da3_calls=0, new_annotations=0, new_rgb_calibrations=0,
    context_search_calls=0, native_refit_calls=0, physical_deepseek_calls=0,
    independent_test=False, full_photo_pipeline=False)
CORE_COUNTS = ("parent_admission_checks", "seed_axis_fit_calls", "rgb_clip_calls",
    "candidate_admission_calls", "bridge_calls")


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def inventory(rows):
    for cohort in CASES:
        validate_rows([r for r in rows if r["cohort"] == cohort], cohort)


def eligible(row):
    return method.eligible(row["graph"], row["pre_admission_graph"])


def checked_source(config, label):
    path = source_dir(config[label + "_run_id"])
    plan, normal, manifest = [read(path / name) for name in ("plan.json", "normal.json", "manifest.json")]
    require(digest(path / "plan.json") == config[label + "_plan_sha256"]
        and digest(path / "normal.json") == config[label + "_normal_sha256"]
        and manifest["normal_sha256"] == config[label + "_normal_sha256"]
        and manifest["plan_sha256"] == normal["plan_sha256"] == config[label + "_plan_sha256"]
        and manifest["state"] == "normal_complete" and normal["gt_read"] is False
        and plan["gt_read"] is False, "Completed source identity differs: " + label)
    inventory(normal["rows"])
    require(all(r["graph"]["state"] == "complete" for r in normal["rows"]), "Complete source graphs required")
    return path, plan, normal


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION,
        "Declared run/method differs")
    current_path, current_plan, current = checked_source(config, "current")
    quantized_path, quantized_plan, quantized = checked_source(config, "quantized")
    current_rows = {row_key(r): r for r in current["rows"]}
    require(set(current_rows) == {row_key(r) for r in quantized["rows"]}, "Source inventories differ")
    active = [r for r in quantized["rows"] if eligible(r)]
    require(len(active) == config["expected_eligible_rows"], "Declared eligible inventory differs")
    for row in quantized["rows"]:
        require(canonical_hash(row["pre_admission_graph"]) == row["pre_admission_sha256"]
            and native_hash(row) == native_hash(current_rows[row_key(row)]), "Pregraph or native identity differs")
    paths = {CONFIG, PROTOCOL, *(p / n for p in (current_path, quantized_path)
        for n in ("plan.json", "normal.json", "manifest.json"))}
    historical_path = source_dir(config["historical_run_id"]) / "normal.json"
    require(digest(historical_path) == config["historical_normal_sha256"], "Historical normal differs")
    historical = read(historical_path)
    require(historical["gt_read"] is False, "Normal-only historical control required")
    validate_rows(historical["rows"], "legacy")
    paths.add(historical_path)
    cohorts = copy.deepcopy(quantized_plan["cohorts"])
    for cohort, metadata in cohorts.items():
        for binding in metadata["bindings"]:
            live_binding = next(b for b in current_plan["cohorts"][cohort]["bindings"]
                if replay.same_snapshot(binding, b))
            require(all(binding[k] == live_binding[k] for k in
                ("raw_path", "rods_path", "context_path", "context_sha256", "input_hashes")),
                "Current and quantized direct context bindings differ")
            matched = [r for r in active if r["cohort"] == cohort and replay.same_snapshot(r, binding)]
            if not matched:
                continue
            original_path = source_dir(replay.BASE_PLAN_RUN[cohort]) / "plan.json"
            original = read(original_path)
            paths.add(original_path)
            original_binding = next(b for b in original["bindings"] if replay.same_snapshot(b, binding))
            require(all(original_binding[k] == binding[k] for k in ("raw_path", "rods_path")),
                "Original base inputs differ")
            for key in ("base_path", "base_snapshot_id"):
                binding[key] = original_binding[key]
            require(all(r["base_snapshot_id"] == binding["base_snapshot_id"] for r in matched), "Base identity differs")
            base_path = ROOT / binding["base_path"]
            base_manifest = read(base_path / "manifest.json")
            require(base_manifest["content_id"] == binding["base_snapshot_id"], "Base manifest differs")
            paths.add(base_path / "manifest.json")
            paths.update(base_path / item["file"] for item in base_manifest["arrays"].values())
            for name, sha in binding["input_hashes"].items():
                require(digest(ROOT / name) == sha, "Direct input differs: " + name)
                paths.add(ROOT / name)
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(method.__file__).resolve(),
        Path(prior.__file__).resolve(), Path(base.__file__).resolve(), Path(replay.__file__).resolve(),
        ROOT / "tests/test_g2_rejected_seed_axis.py"}
    hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-protocol.json")
    shutil.copy2(PROTOCOL, run / "protocol.md")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for name, rows in (("current", current["rows"]), ("quantized", quantized["rows"]),
            ("historical", historical["rows"])):
        write(run / ("cached-" + name + "-normal.json"), dict(rows=rows, gt_read=False))
    plan = dict(run_id=RUN_ID, created_at=g2.now(), config_sha256=digest(CONFIG), protocol_sha256=digest(PROTOCOL),
        config=config, method_policy=method.POLICY, physical_policy=g2.PHYSICAL_POLICY,
        cohorts=cohorts, source_hashes=hashes, direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)},
        eligible_keys=[list(row_key(r)) for r in active], expected_rows=96, gt_read=False, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        cached_hashes={name: digest(run / ("cached-" + name + "-normal.json"))
            for name in ("current", "quantized", "historical")}, elapsed_seconds=time.perf_counter() - started))
    print("REJECTED_SEED_FROZEN", RUN_ID, len(active), flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run / "plan.json")
        and plan["config_sha256"] == digest(run / "frozen-protocol.json")
        and plan["protocol_sha256"] == digest(run / "protocol.md")
        and plan["method_policy"] == method.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY,
        "Frozen protocol differs")
    for name, sha in frozen["cached_hashes"].items():
        require(digest(run / ("cached-" + name + "-normal.json")) == sha, "Cached normal changed")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Frozen source changed: " + name)
        require(digest(run / "source_snapshot" / name) == sha, "Source snapshot changed: " + name)
    return plan, frozen


class FreshRejectedContext(base.OriginalLocalContext):
    """Separate the inherited replay tuple cache from the local tuple cache."""

    def __init__(self, run, binding, counts):
        super().__init__(run, binding, counts)
        self.replay_cache = {}

    def recover_new(self, parent):
        local_cache = self.cache
        self.cache = self.replay_cache
        try:
            _, reference = self.recover(parent)
        finally:
            self.replay_cache, self.cache = self.cache, local_cache
        seeds, actual, local, receipt = self.recover_saved(parent, reference)
        return seeds, actual, local, receipt, reference


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal stage cannot be retried")
    write(run / "normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    for name, sha in plan["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Direct frozen input changed: " + name)
    current = {row_key(r): r for r in read(run / "cached-current-normal.json")["rows"]}
    quantized = read(run / "cached-quantized-normal.json")["rows"]
    rows, captures, counts = [], [], Counter()
    for cohort, metadata in plan["cohorts"].items():
        for binding in metadata["bindings"]:
            before = time.perf_counter()
            parents = [r for r in quantized if r["cohort"] == cohort and replay.same_snapshot(r, binding)]
            capture, snapshot, restore_error = Counter(), None, None
            if any(eligible(r) for r in parents):
                try:
                    snapshot = FreshRejectedContext(run, binding, capture)
                except Exception as exc:
                    restore_error = repr(exc)
            for parent in parents:
                row = copy.deepcopy(current[row_key(parent)])
                if not eligible(parent):
                    capture["exact_current_row_bypasses"] += 1
                    require(row == current[row_key(parent)], "Outside-scope current row changed")
                    rows.append(row)
                    continue
                capture["eligible_rows"] += 1
                begin = time.perf_counter()
                try:
                    require(snapshot is not None, "Original context restore failed: " + str(restore_error))
                    preparent = dict(parent, graph=parent["pre_admission_graph"])
                    seeds, actual, local, receipt, reference = snapshot.recover_new(preparent)
                    bound = method.input_binding(preparent["graph"], parent["graph"], seeds, actual, local)
                    capture["recover_graph_calls"] += 1
                    row["graph"] = method.recover_graph(preparent["graph"], parent["graph"],
                        binding=bound, seed_points=seeds, actual_points=actual, local_context=local)
                    evidence = row["graph"]["rejected_seed_axis"]
                    require(evidence["input_binding"] == bound
                        and evidence["support_set_sha256"] == receipt["support_set_sha256"]
                        and evidence["selected_assignments_sha256"] == receipt["selected_assignments_sha256"],
                        "Output is detached from recovered inputs")
                    for name in CORE_COUNTS:
                        capture[name] += evidence[name]
                    row["seed_recovery"] = reference
                    row["rejected_seed_error"] = None
                except Exception as exc:
                    row["rejected_seed_error"] = repr(exc)
                    row["graph"] = dict(state="error", reason=repr(exc), segments=[],
                        rejected_seed_axis=dict(status="error"))
                require(native_hash(row) == native_hash(parent), "Native fields changed")
                row.update(rejected_seed_source_run_id=plan["config"]["quantized_run_id"],
                    previous_current_graph_sha256=canonical_hash(current[row_key(parent)]["graph"]),
                    rejected_seed_elapsed_seconds=time.perf_counter() - begin)
                rows.append(row)
            counts.update(capture)
            report = dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"],
                counts=dict(capture), restore_error=restore_error, elapsed_seconds=time.perf_counter() - before)
            captures.append(report)
            write(run / f"{cohort}-{binding['case_id']}-{binding['process_res']}-capture.json", report)
            print("REJECTED_SEED_SNAPSHOT", cohort, binding["case_id"], binding["process_res"], dict(capture), flush=True)
    inventory(rows)
    require(counts["eligible_rows"] == len(plan["eligible_keys"]), "Eligible inventory changed")
    counts["failed_rows"] = sum(r["graph"]["state"] != "complete" for r in rows)
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, counts=dict(counts),
        elapsed_seconds=time.perf_counter() - started, plan_sha256=frozen["plan_sha256"], gt_read=False,
        core_counts_source="executed core receipt counters", historical_tls_counts_source="replay Python call profiler", **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=96, gt_read=False))
    print("REJECTED_SEED_NORMAL_COMPLETE", dict(counts), flush=True)
    return int(bool(counts["failed_rows"]))


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run / "normal.json"), read(run / "manifest.json")
    require(not (run / "evaluation-started.json").exists(), "Evaluation cannot be retried")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "All normal rows required before GT")
    inventory(data["rows"])
    write(run / "evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    config = plan["config"]
    current_path = source_dir(config["current_run_id"]) / "evaluation.json"
    historical_path = source_dir(config["historical_evaluation_container"]) / "evaluation.json"
    require(digest(current_path) == config["current_evaluation_sha256"]
        and digest(historical_path) == config["historical_evaluation_sha256"], "Predeclared score cache changed")
    source, historical_source = read(current_path), read(historical_path)
    require(source["normal_sha256"] == config["current_normal_sha256"]
        and source["physical_policy"] == historical_source["physical_policy"] == g2.PHYSICAL_POLICY,
        "Physical policy or current evaluation binding differs")
    controls = dict(current=source["rows"], quantized=source["cached_quantized_controls"],
        historical=historical_source["cached_controls"])
    for name, cached_rows in controls.items():
        normals = {row_key(r): r for r in read(run / ("cached-" + name + "-normal.json"))["rows"]}
        require(len(cached_rows) == len(normals) and set(normals) == {row_key(r) for r in cached_rows},
            "Cached control inventory differs: " + name)
        for row in cached_rows:
            normal_row = normals[row_key(row)]
            require(row["graph"] == normal_row["graph"] and native_hash(row) == native_hash(normal_row),
                "Cached score detached from normal: " + name)
        controls[name] = {row_key(r): r for r in cached_rows}
    from run_g1_object_stroke_chain_readout import score_geometry

    truths = {}
    for cohort, metadata in plan["cohorts"].items():
        path = ROOT / "data/eval_gt" / metadata["scene_run_id"] / "manifest.json"
        require(digest(path) == metadata["declared_truth_sha256"], "Predeclared truth changed")
        truths[cohort] = {c["case_id"]: c["declared"] for c in read(path)["cases"]}
    fresh, cached_common = 0, 0
    comparisons = {name: [] for name in controls}
    for row in data["rows"]:
        control = controls["current"][row_key(row)]
        require(native_hash(row) == native_hash(control), "Native score cache no longer bound")
        for field in ("native_physical", "native_scoring_error", "native_false_predicted_length_m"):
            row[field] = copy.deepcopy(control[field])
        if row["graph"]["state"] == control["graph"]["state"] and row["graph"]["segments"] == control["graph"]["segments"]:
            for field in ("physical", "scoring_error", "false_predicted_length_m"):
                row[field] = copy.deepcopy(control[field])
            cached_common += 1
        else:
            declared = truths[row["cohort"]][row["case_id"]]
            target = declared["target"]
            truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
            gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
            fresh += 1
            row["physical"], row["scoring_error"] = score_geometry(row["graph"]["state"], row["graph"]["segments"], truth, gaps)
            row["false_predicted_length_m"] = g2.false_predicted_length(row["graph"]["state"], row["physical"])
            if row["physical"] is not None:
                row["physical"]["false_predicted_length_m"] = row["false_predicted_length_m"]
        for name, reference in controls.items():
            if row_key(row) in reference:
                comparisons[name].append(dict(compare(reference[row_key(row)], row), cohort=row["cohort"]))
    protection = {name: base.comparison_counts(items) for name, items in comparisons.items()}
    errors = sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in data["rows"])
    def unsafe(names):
        return any(protection[n][k] for n in names for k in
            ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase"))

    passed = not (data["counts"]["failed_rows"] or errors or unsafe(("current", "quantized")))
    passed = passed and protection["current"]["recovery_gain"] > 0
    summary = dict(new_rows=96, cached_current_rows=96, cached_quantized_rows=96, cached_historical_rows=48,
        failed_rows=data["counts"]["failed_rows"], scoring_errors=errors, fresh_common_scoring_calls=fresh,
        cached_common_scores=cached_common, cached_native_scores=96, fresh_native_scoring_calls=0,
        protection_counts=protection, rejected_seed_status_counts=dict(Counter(
            r["graph"].get("rejected_seed_axis", {}).get("status", "current_row_bypassed") for r in data["rows"])),
        development_route_passed=bool(passed), route_stopped=not passed,
        stable_promotion_blocked=not passed or unsafe(("historical",)), **FLAGS)
    write(run / "evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], comparisons=comparisons,
        cached_current_controls=list(controls["current"].values()),
        cached_quantized_controls=list(controls["quantized"].values()),
        cached_historical_controls=list(controls["historical"].values()), summary=summary,
        normal_counts=data["counts"], normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
        source_evaluation_sha256=dict(current=digest(current_path), historical=digest(historical_path)),
        physical_policy=g2.PHYSICAL_POLICY, elapsed_seconds=time.perf_counter() - started, gt_read=True))
    print("REJECTED_SEED_EVALUATED", summary, flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(prior.normal_guard)
    return globals()[args.stage](source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
