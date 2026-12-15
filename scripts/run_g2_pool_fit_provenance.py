"""Replay 20 unique image pools, compare 40 saved frame slots, and record fit lineage."""

import argparse
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_quantized_band_admission as prior
from creator_eval import rod_candidate_pool_provenance as method
from creator_eval.rod_fixture_finite import canonical_hash, json_ready

ROOT, read, write, digest, require = prior.ROOT, prior.read, prior.write, prior.digest, prior.require
g2 = prior.g2
RUN_ID = "g2-pool-fit-provenance-dev-20261105-001"
CONFIG = ROOT / "configs/g2_pool_fit_provenance_dev_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-05-g2-pool-fit-provenance-protocol.md"
FLAGS = dict(new_model_calls=0, new_da3_calls=0, new_scores=0, original_pool_recomputation_calls=0,
    image_extraction_calls=0, association_search_calls=0, finite_reconstruction_calls=0,
    downstream_96_calls=0, profiler_enabled=False, gt_read=False)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def input_identity(frame, settings):
    return canonical_hash(dict(observations=frame["observations"], config=settings, require_refit_support=True))


def freeze(run):
    started = time.perf_counter()
    require(not run.exists() and run.name == RUN_ID, "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION
        and config["require_refit_support"] is True, "Fixed provenance protocol differs")
    paths, records, method_sources = {CONFIG, PROTOCOL}, [], {}
    for cohort in config["method_run_ids"]:
        method_path = source_dir(config["method_run_ids"][cohort]) / "plan.json"
        require(digest(method_path) == config["method_plan_sha256"][cohort], "Original method plan differs")
        original = read(method_path)
        paths.add(method_path)
        full_method = original["method"]
        require(original["gt_read"] is False and canonical_hash(full_method) == config["original_method_sha256"]
            and full_method["image_hypotheses"] == config["image_hypotheses"], "Original method configuration differs")
        method_sources[cohort] = dict(path=g2.relative(method_path), sha256=digest(method_path),
            full_method_sha256=canonical_hash(full_method), image_hypotheses=full_method["image_hypotheses"])
        for binding in original["bindings"]:
            raw_path = ROOT / binding["raw_path"]
            require(digest(raw_path) == original["direct_input_hashes"][binding["raw_path"]], "Raw input differs")
            raw = read(raw_path)
            require(raw["gt_read_during_inference"] is False and raw["method_sha256"] == config["original_method_sha256"]
                and len(raw["frames"]) == 5, "Original five-frame normal raw required")
            paths.add(raw_path)
            for index, frame in enumerate(raw["frames"]):
                require(canonical_hash(frame["observations"]) == frame["observation_sha256"]
                    and canonical_hash(frame["pool"]) == frame["pool_sha256"]
                    and frame["pool"].get("refit_support_validated") is True
                    and frame["pool"]["sampling"]["requested_trials"] == config["image_hypotheses"]["trials"],
                    "Complete original pool/observation/flag identity differs")
                records.append(dict(cohort=cohort, case_id=binding["case_id"], process_res=binding["process_res"],
                    view_id=frame["view_id"], frame_index=index, raw_path=binding["raw_path"],
                    observation_sha256=frame["observation_sha256"], original_pool_sha256=frame["pool_sha256"],
                    original_candidate_count=len(frame["pool"]["candidates"]),
                    input_sha256=input_identity(frame, config["image_hypotheses"])))
    unique = {r["input_sha256"]: r for r in records}
    require(len(records) == config["expected_frame_slots"] and len(unique) == config["expected_unique_inputs"]
        and sum(r["original_candidate_count"] for r in records) == config["expected_slot_retained_candidates"]
        and sum(r["original_candidate_count"] for r in unique.values()) == config["expected_unique_retained_candidates"],
        "Fixed complete input inventory differs")
    sources = {Path(__file__).resolve(), Path(method.__file__).resolve(), Path(prior.__file__).resolve(),
        ROOT / "tests/test_g2_pool_fit_provenance.py", ROOT / "scripts/run_g1_object_rgb.py",
        ROOT / "experiments/src/creator_eval/rod_candidate_pool.py",
        ROOT / "experiments/src/creator_eval/rod_multiview_candidates.py",
        ROOT / "experiments/src/creator_eval/rod_fixture_finite.py"}
    hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    shutil.copy2(PROTOCOL, run / "protocol.md")
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    plan = dict(run_id=RUN_ID, created_at=g2.now(), config=config, config_sha256=digest(CONFIG),
        protocol_sha256=digest(PROTOCOL), records=records,
        method_sources=method_sources, source_hashes=hashes,
        direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)}, **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter() - started))
    print("POOL_PROVENANCE_FROZEN", len(records), len(unique), flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(run.name == plan["run_id"] == RUN_ID and frozen["state"] == "frozen"
        and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-config.json") == plan["config_sha256"]
        and digest(run / "protocol.md") == plan["protocol_sha256"]
        and plan["config"]["method_version"] == method.VERSION, "Frozen protocol differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha and digest(run / "source_snapshot" / name) == sha, "Frozen source differs: " + name)
    return plan, frozen


def normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(not (run / "normal-started.json").exists(), "Normal cannot be retried")
    write(run / "normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    for name, sha in plan["direct_input_hashes"].items():
        require(digest(ROOT / name) == sha, "Direct input differs: " + name)
    cache, rows, counts = {}, [], Counter()
    raw, last_path = None, None
    for record in plan["records"]:
        before = time.perf_counter()
        if last_path != record["raw_path"]:
            raw, last_path = read(ROOT / record["raw_path"]), record["raw_path"]
        frame = raw["frames"][record["frame_index"]]
        require(frame["view_id"] == record["view_id"]
            and input_identity(frame, plan["config"]["image_hypotheses"]) == record["input_sha256"], "Frame input identity differs")
        key = record["input_sha256"]
        reused = key in cache
        if not reused:
            entry = dict(error=None)
            try:
                counts["enumeration_calls"] += 1
                result = method.enumerate_image_line_pool_with_provenance(frame["observations"],
                    plan["config"]["image_hypotheses"], require_refit_support=True)
                sampling = result["pool"]["sampling"]
                counts["unique_pool_ols_calls"] += sum(sampling.get(k, 0) for k in
                    ("hypotheses_before_deduplication", "insufficient_refit_support", "insufficient_refit_y_span"))
                target = run / "unique-inputs" / key / "pool-provenance.json"
                target.parent.mkdir(parents=True, exist_ok=False)
                write(target, result)
                entry.update(pool=json_ready(result["pool"]), pool_sha256=canonical_hash(result["pool"]),
                    result_path=str(target.relative_to(run)), result_sha256=digest(target))
                counts["validation_calls"] += 1
                validation = method.validate_pool_provenance(result, frame["observations"],
                    plan["config"]["image_hypotheses"], require_refit_support=True)
                entry["validation"] = validation
                counts["retained_line_validation_ols_calls"] += validation["candidate_count"]
                counts["unique_retained_candidates"] += validation["candidate_count"]
                counts["unique_changed_support_candidates"] += validation["changed_support_candidate_count"]
                counts["enumeration_attempted_trials"] += result["pool"]["sampling"]["attempted_trials"]
            except Exception as exc:
                entry["error"] = repr(exc)
            cache[key] = entry
        else:
            counts["exact_input_reuses"] += 1
        entry = cache[key]
        counts["full_pool_comparison_slots"] += 1
        exact = (entry.get("pool") == frame["pool"]
            and entry.get("pool_sha256") == record["original_pool_sha256"])
        row = dict(record, reused_input=reused, full_pool_exact=exact, error=entry["error"],
            validation=entry.get("validation"), result_path=entry.get("result_path"), result_sha256=entry.get("result_sha256"),
            elapsed_seconds=time.perf_counter() - before)
        rows.append(row)
        print("POOL_PROVENANCE_FRAME", record["case_id"], record["process_res"], record["view_id"],
            "reused" if reused else "fresh", "exact", exact, "error", row["error"], flush=True)
    counts["failed_rows"] = sum(not r["full_pool_exact"] or r["error"] is not None for r in rows)
    counts["exact_frame_slots"] = sum(r["full_pool_exact"] for r in rows)
    passed = len(rows) == 40 and not counts["failed_rows"] and counts["enumeration_calls"] == counts["validation_calls"] == 20
    passed = passed and counts["exact_input_reuses"] == 20 and counts["unique_retained_candidates"] == 3028
    write(run / "normal.json", dict(run_id=RUN_ID, rows=rows, counts=dict(counts),
        complete_pool_equality_passed=bool(passed), unchanged_consumer_pool_inputs=bool(passed),
        provenance_scope=method.SCOPE,
        count_basis="entrypoint counters; OLS counts derived from sampling and successful retained-line validation receipts; no profiler",
        elapsed_seconds=time.perf_counter() - started,
        plan_sha256=frozen["plan_sha256"], **FLAGS))
    write(run / "manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "normal.json"),
        plan_sha256=frozen["plan_sha256"], expected_rows=40, gt_read=False))
    write(run / "run-timing.json", dict(elapsed_seconds=time.perf_counter() - started, **FLAGS))
    print("POOL_PROVENANCE_NORMAL_COMPLETE", dict(counts), "passed", passed, flush=True)
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal"))
    args = parser.parse_args()
    sys.addaudithook(prior.normal_guard)
    return globals()[args.stage](source_dir(RUN_ID)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
