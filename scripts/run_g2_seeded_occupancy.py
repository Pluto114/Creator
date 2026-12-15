"""Filter selected seed-expansion occupancy components on frozen quantized graphs."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_selected_seed_replay as replay
import numpy as np
import run_g2_quantized_band_admission as prior
from creator_eval import seeded_occupancy_components as method
from creator_eval.rod_fixture_finite import canonical_hash

g2 = prior.g2
ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
row_key, native_hash, validate_rows, compare = prior.row_key, prior.native_hash, prior.validate_rows, prior.compare
CASES = prior.CASES
RUN_ID = "g2-seeded-occupancy-dev-20261103-002"
SOURCE_ID = "g2-quantized-band-admission-dev-20261101-001"
CONFIG = ROOT/"configs/g2_seeded_occupancy_dev_v1.json"
TRACK = "seeded_occupancy_components"
FLAGS = dict(prior.FLAGS, admission_calls=0, output_admission_only=False, output_whole_segment_filter_only=True)


def source_dir(name):
    return ROOT/".runtime/experiments"/name


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["source_run_id"] == SOURCE_ID
        and config["method_version"] == method.VERSION, "Fixed protocol differs")
    source = source_dir(SOURCE_ID)
    old_plan, normal, manifest = [read(source/n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(normal["gt_read"] is False and old_plan["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(source/"normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == digest(source/"plan.json")
        and old_plan["physical_policy"] == g2.PHYSICAL_POLICY, "Source complete normal identity differs")
    for cohort in CASES:
        validate_rows([r for r in normal["rows"] if r["cohort"] == cohort], cohort)
    require(all(r["graph"]["state"] == "complete" and "axis_admission" in r["graph"] for r in normal["rows"]),
        "Complete quantized graphs required")
    paths = {CONFIG, *(source/n for n in ("plan.json", "normal.json", "manifest.json"))}
    cohorts = copy.deepcopy(old_plan["cohorts"])
    for cohort, metadata in cohorts.items():
        active = [row for row in normal["rows"] if row["cohort"] == cohort and replay.needs_seed(row["graph"])]
        if not active:
            continue
        source_plan_path = source_dir(replay.BASE_PLAN_RUN[cohort]) / "plan.json"
        original = read(source_plan_path)
        paths.add(source_plan_path)
        for binding in metadata["bindings"]:
            matched = [row for row in active if replay.same_snapshot(row, binding)]
            if not matched:
                continue
            original_binding = next(b for b in original["bindings"] if replay.same_snapshot(b, binding))
            require(original_binding["raw_path"] == binding["raw_path"] and original_binding["rods_path"] == binding["rods_path"],
                "Base manifest and parent context must bind identical camera and raw inputs")
            binding["base_path"] = original_binding["base_path"]
            binding["base_snapshot_id"] = original_binding["base_snapshot_id"]
            require(all(row["base_snapshot_id"] == binding["base_snapshot_id"] for row in matched), "Parent base snapshot changed")
            base_path = ROOT / binding["base_path"]
            base = read(base_path / "manifest.json")
            require(base["content_id"] == binding["base_snapshot_id"], "Base metadata changed")
            paths.add(base_path / "manifest.json")
            for item in base["arrays"].values():
                paths.add(base_path / item["file"])
            for name, sha in binding["input_hashes"].items():
                require(digest(ROOT / name) == sha, "Direct context binding changed")
                paths.add(ROOT / name)
    sources = g2.source_paths() | {Path(__file__).resolve(), Path(method.__file__).resolve(), Path(prior.__file__).resolve(), Path(replay.__file__).resolve()}
    hashes = {g2.relative(p):digest(p) for p in sorted(sources)}
    for name, sha in hashes.items():
        if name in old_plan["source_hashes"]:
            require(sha == old_plan["source_hashes"][name], "Shared frozen source changed: "+name)
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run/"frozen-protocol.json")
    for path in sources:
        target = run/"source_snapshot"/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(run/"cached-normal.json", dict(rows=normal["rows"], gt_read=False))
    plan = dict(run_id=RUN_ID, source_run_id=SOURCE_ID, source_normal_sha256=manifest["normal_sha256"],
        created_at=g2.now(), config_sha256=digest(CONFIG), method_policy=method.POLICY,
        physical_policy=g2.PHYSICAL_POLICY, cohorts=cohorts, source_hashes=hashes,
        direct_input_hashes={g2.relative(p):digest(p) for p in sorted(paths)},
        expected_new_rows=96, expected_cached_quantized_rows=96, expected_cached_strict_rows=96, gt_read=False, **FLAGS)
    write(run/"plan.json", plan)
    write(run/"frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run/"plan.json"),
        cached_normal_sha256=digest(run/"cached-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("SEEDED_OCCUPANCY_FROZEN", RUN_ID, flush=True)


def frozen_plan(run):
    plan, frozen = read(run/"plan.json"), read(run/"frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run/"plan.json")
        and plan["config_sha256"] == digest(run/"frozen-protocol.json")
        and frozen["cached_normal_sha256"] == digest(run/"cached-normal.json")
        and plan["method_policy"] == method.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen protocol differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT/name) == sha, "Frozen source changed: "+name)
    return plan, frozen


def check_whole_segments(output, parent):
    """Require a subsequence of the original segments with exact endpoint coordinates."""
    originals = iter(np.asarray(parent, float).reshape(-1, 2, 3))
    for segment in np.asarray(output, float).reshape(-1, 2, 3):
        require(any(segment.tobytes() == candidate.tobytes() for candidate in originals),
            "Every emitted segment must be an original whole segment in its original order")


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run/"normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run/"cached-normal.json")["rows"]
    rows, captures = [], []
    counts = Counter()
    for cohort, metadata in plan["cohorts"].items():
        for binding in metadata["bindings"]:
            begin = time.perf_counter()
            parents = [row for row in cached if row["cohort"] == cohort and replay.same_snapshot(row, binding)]
            capture = Counter()
            snapshot, restore_error = None, None
            if any(replay.needs_seed(row["graph"]) for row in parents):
                try:
                    snapshot = replay.SelectedSeedReplay(run, binding, capture)
                except Exception as exc:
                    restore_error = repr(exc)
            for parent in parents:
                row = copy.deepcopy(parent)
                historical = {k:row.pop(k) for k in list(row) if k.endswith("_elapsed_seconds")}
                row.update(track=TRACK, historical_stage_elapsed_seconds=historical, filter_source_run_id=SOURCE_ID,
                    quantized_graph_sha256=canonical_hash(parent["graph"]), cached_readout=True)
                before = time.perf_counter()
                try:
                    seed_points = None
                    if replay.needs_seed(parent["graph"]):
                        require(snapshot is not None, "Seed context/base restore failed: " + str(restore_error))
                        seed_points, receipt = snapshot.recover(parent)
                        row["seed_recovery"] = receipt
                    capture["filter_calls"] += 1
                    row["graph"] = method.filter_graph(parent["graph"], seed_points)
                    if seed_points is not None:
                        evidence = row["graph"]["seeded_occupancy"]
                        require(evidence["seed_points_sha256"] == receipt["seed_points_sha256"]
                            and evidence["support_set_sha256"] == receipt["support_set_sha256"], "Component filter used different seed evidence")
                    require(canonical_hash(parent["graph"]) == row["quantized_graph_sha256"], "Filter mutated cached graph")
                    require(row["graph"]["axis_admission"] == parent["graph"]["axis_admission"], "Filter changed old admission receipt")
                    check_whole_segments(row["graph"]["segments"], parent["graph"]["segments"])
                    if not replay.needs_seed(parent["graph"]):
                        require(np.array_equal(np.asarray(row["graph"]["segments"]).reshape(-1,2,3),
                            np.asarray(parent["graph"]["segments"]).reshape(-1,2,3)), "Outside-scope geometry changed")
                    row["filter_error"] = None
                except Exception as exc:
                    row["filter_error"] = repr(exc)
                    row["graph"] = dict(state="error", reason=repr(exc), segments=[],
                        axis_admission=copy.deepcopy(parent["graph"]["axis_admission"]), seeded_occupancy=dict(status="error"))
                require(native_hash(row) == native_hash(parent), "Filter changed native fields")
                row["filter_elapsed_seconds"] = time.perf_counter()-before
                rows.append(row)
            counts.update(capture)
            receipt = dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"], counts=dict(capture),
                restore_error=restore_error, elapsed_seconds=time.perf_counter()-begin)
            captures.append(receipt)
            write(run/f"{cohort}-{binding['case_id']}-{binding['process_res']}-capture.json", receipt)
            print("SEEDED_OCCUPANCY_SNAPSHOT", cohort, binding["case_id"], binding["process_res"], dict(capture), flush=True)
            del snapshot
    for cohort in CASES:
        validate_rows([r for r in rows if r["cohort"] == cohort], cohort)
    counts["failed_rows"] = sum(r["graph"]["state"] != "complete" for r in rows)
    write(run/"normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, **counts,
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], gt_read=False, **FLAGS))
    write(run/"manifest.json", dict(state="normal_complete", normal_sha256=digest(run/"normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=96, gt_read=False))
    print("SEEDED_OCCUPANCY_NORMAL_COMPLETE", counts, flush=True)
    return int(bool(counts["failed_rows"]))


def comparison_counts(comparisons):
    return dict(clean_recovery_loss=sum(c["clean_recovery_regression"] for c in comparisons),
        false_length_increase=sum(c["false_length_increase"] for c in comparisons),
        guarded_gap_increase=sum(c["guarded_gap_increase"] for c in comparisons),
        recovery_gain=sum(c["recovery_delta"] is not None and c["recovery_delta"] > 1e-12 for c in comparisons))


def geometry_diagnostics(control, current):
    before, after = control["physical"], current["physical"]
    if before is None or after is None:
        return dict(scored=False)
    old_endpoint, new_endpoint = before["boundary_max_error_m"], after["boundary_max_error_m"]
    return dict(scored=True, components_before=before["segment_count"], components_after=after["segment_count"],
        components_delta=after["segment_count"]-before["segment_count"], endpoint_before_m=old_endpoint,
        endpoint_after_m=new_endpoint, endpoint_delta_m=None if old_endpoint is None or new_endpoint is None else new_endpoint-old_endpoint,
        boundary_relation_before=before["boundary_bijection_state"], boundary_relation_after=after["boundary_bijection_state"])


def summarize(data, quantized, strict, fresh, cached_common, strict_comparisons, quantized_comparisons):
    rows = data["rows"]
    details, groups = [], {}
    for row, versus_strict, versus_quantized in zip(rows, strict_comparisons, quantized_comparisons, strict=True):
        key = row_key(row)
        diag = {name: geometry_diagnostics(source[key], row) for name, source in (("strict", strict), ("quantized", quantized))}
        details.append(dict(case_id=key[0], process_res=key[1], variant=key[2], fraction=key[3], **diag))
        for label in (f"cohort/{row['cohort']}", f"case/{key[0]}", f"snapshot/{key[0]}/{key[1]}", f"arm/{key[2]}"):
            counts = groups.setdefault(label, Counter())
            counts["rows"] += 1
            counts["execution_errors"] += int(row["graph"]["state"] != "complete")
            for name, comparison in (("strict", versus_strict), ("quantized", versus_quantized)):
                counts[f"{name}_clean_loss"] += int(comparison["clean_recovery_regression"])
                counts[f"{name}_false_increase"] += int(comparison["false_length_increase"])
                counts[f"{name}_gap_increase"] += int(comparison["guarded_gap_increase"])
                geo = diag[name]
                if geo["scored"]:
                    counts[f"{name}_rows_with_component_change"] += int(geo["components_delta"] != 0)
                    counts[f"{name}_component_delta_sum"] += geo["components_delta"]
                    counts[f"{name}_endpoint_newly_comparable"] += int(geo["endpoint_before_m"] is None and geo["endpoint_after_m"] is not None)
                    counts[f"{name}_endpoint_now_unavailable"] += int(geo["endpoint_before_m"] is not None and geo["endpoint_after_m"] is None)
                    counts[f"{name}_comparable_endpoint_worse"] += int(geo["endpoint_delta_m"] is not None and geo["endpoint_delta_m"] > 1e-12)
    chair = [r for r in rows if r["case_id"] == "chair01" and r["process_res"] == 756 and r["fraction"] == .005
        and r["variant"] in ("base", "baseline", "baseline_boundary", "depth_ransac_single_span")]
    aframe = [r for r in rows if r["case_id"] == "aframe01" and r["process_res"] == 756 and r["fraction"] == .005]
    require(len(chair) == 4 and len(aframe) == 6, "All coarse challenge rows required")
    def passes_object_gate(row):
        physical = row["physical"]
        if physical is None or row["graph"]["state"] != "complete":
            return False
        if row["case_id"] == "chair01":
            return (physical["recovery_fraction"] >= 1.-1e-12 and physical["precision_fraction"] is not None
                and physical["precision_fraction"] >= 1.-1e-12)
        return (row["false_predicted_length_m"] is not None and row["false_predicted_length_m"] <= 1e-12
            and physical["recovery_fraction"] >= quantized[row_key(row)]["physical"]["recovery_fraction"]-1e-12)

    reps = [r for r in chair+aframe if r["variant"] == "base"]
    require(len(reps) == 2, "Both fixed representatives required")
    rep_conditions = {r["case_id"]: passes_object_gate(r) for r in reps}
    counts = {name:comparison_counts(c) for name, c in (("strict", strict_comparisons), ("quantized", quantized_comparisons))}
    rep_keys = {row_key(r) for r in reps}
    rep_counts = {name:comparison_counts([item for item in cs if row_key(item) in rep_keys]) for name, cs in
        (("strict", strict_comparisons), ("quantized", quantized_comparisons))}
    def has_protection_failure(metrics):
        return any(m[field] for m in metrics.values() for field in ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase"))

    representative_pass = (all(rep_conditions.values()) and not has_protection_failure(rep_counts)
        and rep_counts["strict"]["recovery_gain"] > 0 and all(not(r["scoring_error"] or r["native_scoring_error"]) for r in reps))
    chair_success = sum(passes_object_gate(r) for r in chair)
    aframe_success = sum(passes_object_gate(r) for r in aframe)
    scoring_errors = sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in rows)
    full_pass = (representative_pass and chair_success == 4 and aframe_success == 6 and not data["failed_rows"]
        and not scoring_errors and counts["strict"]["recovery_gain"] > 0 and not has_protection_failure(counts))
    summary = dict(new_rows=96, cached_quantized_rows=96, cached_strict_rows=96, failed_rows=data["failed_rows"],
        scoring_errors=scoring_errors, fresh_common_scoring_calls=fresh, cached_common_scores=cached_common,
        cached_native_scores=96, fresh_native_scoring_calls=0, protection_counts=counts,
        occupancy_status_counts=dict(Counter(r["graph"]["seeded_occupancy"]["status"] for r in rows)),
        representative_object_gates=rep_conditions, representative_protection_counts=rep_counts,
        representative_gate_passed=representative_pass, chair_group_success_count=chair_success,
        aframe_group_success_count=aframe_success, fixed_batch_gate_passed=bool(full_pass),
        route_stopped=not full_pass, development_candidate=bool(full_pass))
    return summary, dict(group_counts=groups, per_row_geometry=details)


def evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = read(run/"normal.json"), read(run/"manifest.json")
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run/"normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "All normal rows required before GT")
    for cohort in CASES:
        validate_rows([r for r in data["rows"] if r["cohort"] == cohort], cohort)
    write(run/"evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    source_eval_path = source_dir(SOURCE_ID)/"evaluation.json"
    source_eval = read(source_eval_path)
    require(source_eval["normal_sha256"] == plan["source_normal_sha256"]
        and source_eval["physical_policy"] == g2.PHYSICAL_POLICY, "Frozen control evaluation differs")
    quantized = {row_key(r):r for r in source_eval["rows"]}
    strict = {row_key(r):r for r in source_eval["cached_strict_controls"]}
    cached = {row_key(r):r for r in read(run/"cached-normal.json")["rows"]}
    require(set(quantized) == set(strict) == set(cached) and len(cached) == 96, "Complete two control inventories required")
    for key, row in quantized.items():
        require(row["graph"] == cached[key]["graph"] and native_hash(row) == native_hash(cached[key]), "Scored control differs from normal")
    from run_g1_object_stroke_chain_readout import score_geometry

    truths = {}
    for cohort, metadata in plan["cohorts"].items():
        path = ROOT/"data/eval_gt"/metadata["scene_run_id"]/"manifest.json"
        require(digest(path) == metadata["declared_truth_sha256"], "Predeclared truth changed")
        truths[cohort] = {c["case_id"]:c["declared"] for c in read(path)["cases"]}
    fresh, cached_common, strict_comparisons, quantized_comparisons = 0, 0, [], []
    for row in data["rows"]:
        control = quantized[row_key(row)]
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
        strict_comparisons.append(dict(compare(strict[row_key(row)], row), cohort=row["cohort"]))
        quantized_comparisons.append(dict(compare(control, row), cohort=row["cohort"]))
    summary, diagnostics = summarize(data, quantized, strict, fresh, cached_common, strict_comparisons, quantized_comparisons)
    write(run/"evaluation.json", dict(run_id=RUN_ID, rows=data["rows"], cached_quantized_controls=source_eval["rows"],
        cached_strict_controls=source_eval["cached_strict_controls"], strict_comparisons=strict_comparisons,
        quantized_comparisons=quantized_comparisons, summary=summary, diagnostics=diagnostics,
        normal_counts={k:v for k,v in data.items() if k not in ("rows", "captures")},
        source_evaluation_sha256=digest(source_eval_path), normal_sha256=manifest["normal_sha256"],
        plan_sha256=frozen["plan_sha256"], physical_policy=g2.PHYSICAL_POLICY,
        elapsed_seconds=time.perf_counter()-started, gt_read=True, **FLAGS))
    print("SEEDED_OCCUPANCY_EVALUATED", summary, flush=True)
    return int(bool(summary["scoring_errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal", "evaluate"))
    args = parser.parse_args()
    if args.stage != "evaluate":
        sys.addaudithook(prior.normal_guard)
    result = globals()[args.stage](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
