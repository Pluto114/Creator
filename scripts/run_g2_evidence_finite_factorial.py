"""Frozen three-factor replay using saved candidates and original image evidence."""

import argparse
import copy
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import g2_acceptance_saved_inputs as saved
import numpy as np
import run_g2_balanced_seed_axis as previous
from creator_eval import finite_interval_witness as finite
from creator_eval import live_seed_axis
from creator_eval import quantized_margin_selection as selection
from creator_eval.rgb_quantized_band_admission import quantized_foreground_bands
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, CASES, ARMS, SCALES = saved.ROOT, saved.CASES, saved.ARMS, saved.SCALES
read, write, digest, require, relative = saved.read, saved.write, saved.digest, saved.require, saved.relative
now, normal_guard, environment, verify = previous.now, previous.normal_guard, previous.environment, previous.verify
bind_output_files, verify_output_binding = previous.bind_output_files, previous.verify_output_binding
PHYSICAL_POLICY, FLAGS = previous.PHYSICAL_POLICY, previous.FLAGS
RUN_ID = "g2-evidence-finite-factorial-dev-20261109-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
CONFIG = ROOT / "configs/g2_evidence_finite_factorial_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-09-g2-evidence-finite-factorial-protocol.md"
INVENTORY = previous.INVENTORY
FACTORS = ("selection_only", "finite_only", "combined")
CANDIDATES = previous.RUN


def validate_config(config):
    fixed = dict(run_id=RUN_ID, cases=list(CASES), arms=list(ARMS), scales=list(SCALES),
        factorial_variants=list(FACTORS), seed=0, pythonhashseed="0", expected_rows=360,
        expected_parent_rows=360, expected_total_rows=720, normal_gt_or_score_reads=False,
        evaluate_only_after_complete_normal_inventory=True, automatic_retry=False,
        fresh_rgb_calls=0, fresh_da3_calls=0, fresh_fit_calls=0, protocol_path=relative(PROTOCOL),
        independent_test=False, blind_evaluation=False, full_photo_pipeline=False,
        formal_G2_GO=False, stable_promotion_allowed=False)
    require(all(config.get(k) == v for k, v in fixed.items()), "Fixed factorial protocol differs")
    require([(s["process_res"], s["run_id"], s["repeat"]) for s in config["source_runs"]]
        == [(res, name, 0) for res, name in saved.SOURCE_RUNS.items()], "Fixed original reference differs")
    require(config["sealed_candidates"]["run_id"] == previous.RUN_ID, "Fixed saved candidates required")


def source_paths(config):
    paths = {Path(__file__).resolve(), CONFIG, PROTOCOL, INVENTORY}
    paths.update((ROOT / name).resolve() for name in config["additional_frozen_sources"])
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                paths.add(path)
    require(all(path.is_file() and path.is_relative_to(ROOT) for path in paths), "Frozen source missing")
    return paths


def prepare():
    tick = time.perf_counter()
    require(not RUN.exists(), "New immutable run required")
    config = read(CONFIG)
    validate_config(config)
    inventory = read(INVENTORY)
    require(inventory["slots"] == 240 and inventory["all_original_input_bindings_verified"] is True
        and len(inventory["cases"]) == 10 and inventory["new_fit_calls"] == 0, "Complete restoration inventory required")
    hashes = {name: sha for case in inventory["cases"] for name, sha in case["direct_hashes"].items()}
    truths = None
    for source in [*config["source_runs"], config["sealed_candidates"]]:
        folder = ROOT / ".runtime/experiments" / source["run_id"]
        metadata = read(folder / "plan.json")["truths"]
        require(truths is None or metadata == truths, "Original truth declaration differs")
        truths = metadata
        manifest = read(folder / "manifest.json")
        require(manifest["state"] == "normal_complete" and manifest["evaluation_allowed"] is True
            and manifest["normal_sha256"] == source["normal_sha256"]
            and manifest["plan_sha256"] == source["plan_sha256"], "Source normal seal differs")
        for name in ("plan.json", "normal.json", "manifest.json"):
            path = folder / name
            sha = digest(path)
            if name != "manifest.json":
                require(sha == source[name.removesuffix(".json") + "_sha256"], "Source changed")
            hashes[relative(path)] = sha
    guards = config["source_guards"]
    hashes[guards["previous_main_path"]] = guards["previous_main_sha256"]
    verify(hashes)
    env = environment()
    require(env["environment"]["PYTHONHASHSEED"] == "0", "Fixed PYTHONHASHSEED required")
    paths = source_paths(config)
    source_hashes = {relative(path): digest(path) for path in sorted(paths)}
    RUN.mkdir(parents=True, exist_ok=False)
    shutil.copy2(CONFIG, RUN / "frozen-config.json")
    for path in paths:
        target = RUN / "source_snapshot" / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(RUN / "environment.json", env)
    plan = dict(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), source_hashes=source_hashes,
        direct_hashes=hashes, source_runs=config["source_runs"], inventory=inventory,
        environment=env, environment_sha256=digest(RUN / "environment.json"),
        physical_policy=PHYSICAL_POLICY, truths=truths, selection_policy=selection.POLICY,
        finite_policy=finite.POLICY, created_at=now(), **FLAGS)
    write(RUN / "plan.json", plan)
    write(RUN / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(RUN / "plan.json"),
        source_count=len(paths), direct_input_count=len(hashes), expected_total_rows=720,
        elapsed_seconds=time.perf_counter()-tick, **FLAGS))
    print("FACTORIAL_PREPARED", len(paths), "sources", len(hashes), "inputs", flush=True)
    return 0


def frozen_plan():
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    validate_config(plan["config"])
    require(frozen["state"] == "frozen" and frozen["plan_sha256"] == digest(RUN / "plan.json")
        and plan["run_id"] == RUN_ID and plan["config_sha256"] == digest(CONFIG)
        == digest(RUN / "frozen-config.json") and plan["environment_sha256"] == digest(RUN / "environment.json")
        and plan["physical_policy"] == PHYSICAL_POLICY and plan["selection_policy"] == selection.POLICY
        and plan["finite_policy"] == finite.POLICY, "Frozen factorial plan changed")
    verify(plan["source_hashes"])
    verify(plan["direct_hashes"])
    for name, sha in plan["source_hashes"].items():
        require(digest(RUN / "source_snapshot" / name) == sha, "Source snapshot changed: " + name)
    return plan, frozen


def case_folder(resolution, case_id):
    require(resolution in saved.SOURCE_RUNS and case_id in CASES, "Unknown case")
    return RUN / "cases" / str(resolution) / case_id


def slot(row):
    return row["process_res"], row["case_id"], row["variant"], row["fraction"]


def candidate_pair(original, stored):
    """Bind every stored candidate summary to both sealed source rows."""
    require(stored["balanced_replay"]["source_row_sha256"] == canonical_hash(original), "Saved candidate source row changed")
    old = {k: v for k, v in original.items() if k != "graph"}
    saved_row = {k: v for k, v in stored.items() if k not in ("graph", "balanced_replay")}
    require(canonical_hash(old) == canonical_hash(saved_row), "Saved candidate row identity differs")
    if original["unified_route"] != "admitted_seed":
        return None
    pair = stored["graph"]["seed_axis_selection"]["candidates"]
    require(set(pair) == {"original", "seed"}, "Complete two-candidate inventory required")
    return pair


def execute_factors(original, stored, restored, cache, counts, candidate_sha):
    kwargs = restored.restore(original)
    pair = candidate_pair(original, stored)
    context = kwargs["local_context"] if kwargs["local_context"] is not None else restored.context
    source_binding = dict(original_unified_input=original["unified_input_binding"],
        old_graph_sha256=canonical_hash(original["graph"]),
        candidate_pair_sha256=canonical_hash(pair), sealed_candidate_normal_sha256=candidate_sha,
        context_sha256=context["sha256"], context_content_sha256=live_seed_axis.context_digest(context),
        native_segments_sha256=canonical_hash(original["native_segments"]))
    key = canonical_hash(source_binding)
    if key in cache:
        counts["exact_same_input_reuses"] += 1
        result, error = cache[key]
        if error:
            raise ValueError("Previously failed exact input: " + error)
        return result, True
    counts["fresh_factorial_input_calls"] += 1
    tick = time.perf_counter()
    try:
        old = original["graph"]
        if pair is None:
            selected = old
            selection_receipt = dict(status="saved_legacy_route_reused", route=original["unified_route"], fresh_fit_calls=0)
            counts["inapplicable_selection_calls"] += 1
        else:
            counts["saved_candidate_selection_calls"] += 1
            bands = quantized_foreground_bands(context)
            selected = selection.select_saved(original["pre_unified_graph"], pair, bands, old)
            selection_receipt = selected["quantized_margin_selection"]
        finite_cache, result = {}, {}
        for factor in FACTORS:
            chosen = selected if factor != "finite_only" else old
            finite_receipt = dict(status="not_requested")
            if factor != "selection_only":
                geometry_key = canonical_hash(chosen)
                if geometry_key in finite_cache:
                    chosen, finite_receipt = finite_cache[geometry_key]
                    counts["same_graph_finite_reuses"] += 1
                else:
                    counts["finite_refiner_calls"] += 1
                    binding = finite.input_binding(chosen, context, original["native_segments"])
                    chosen = finite.refine_graph(chosen, binding=binding, context=context,
                                                native_segments=original["native_segments"])
                    finite_receipt = chosen["finite_interval_witness"]
                    finite_cache[geometry_key] = (chosen, finite_receipt)
            binding = dict(**source_binding, factorial_variant=factor, selection_policy=selection.POLICY,
                           finite_policy=finite.POLICY)
            graph = dict(state=chosen["state"], segments=chosen["segments"], components=len(chosen["segments"]),
                voxel_size=original["graph"].get("voxel_size"), evidence_finite_factorial=dict(
                    input_binding=binding, factorial_variant=factor,
                    selection=selection_receipt if factor != "finite_only" else dict(status="not_requested"),
                    finite=finite_receipt, output_segments_sha256=canonical_hash(chosen["segments"]),
                    source_route=original["unified_route"], fresh_fit_calls=0))
            result[factor] = (graph, binding)
        require(live_seed_axis.context_digest(context) == source_binding["context_content_sha256"],
                "Transform mutated original context")
        cache[key] = (result, None)
        return result, False
    except Exception as exc:
        cache[key] = (None, repr(exc))
        raise
    finally:
        counts["transform_elapsed_seconds"] += time.perf_counter()-tick


def replay_row(original, stored, track, source_sha, restored, cache, counts, candidate_sha):
    tick = time.perf_counter()
    receipt = dict(track=track, source_row_sha256=canonical_hash(original), source_normal_sha256=source_sha,
        old_graph_sha256=canonical_hash(original["graph"]), refiner_input_key=canonical_hash(original["unified_input_binding"]),
        source_slot=dict(process_res=original["process_res"], case_id=original["case_id"],
                         variant=original["variant"], fraction=original["fraction"], repeat=0))
    result, error, reused = None, None, False
    try:
        result, reused = execute_factors(original, stored, restored, cache, counts, candidate_sha)
    except Exception as exc:
        error = repr(exc)
    elapsed = time.perf_counter()-tick
    rows = []
    for factor in FACTORS:
        row = copy.deepcopy(original)
        row["factorial_variant"] = factor
        metadata = dict(**receipt, factorial_variant=factor, reused=reused,
            refiner_elapsed_seconds=0. if reused else elapsed,
            timing_scope="one shared three-factor execution; do not sum per-row times", success=error is None)
        if error is None:
            row["graph"], metadata["input_binding"] = copy.deepcopy(result[factor])
        else:
            row.update(graph=None, error=error)
            metadata["error"] = error
        row["factorial_replay"] = metadata
        rows.append(row)
    return rows


def failed_rows(resolution, case_id, track, error, originals=None):
    rows = previous.failed_rows(resolution, case_id, track, error, originals)
    result = []
    for row in rows:
        row.pop("balanced_replay")
        for factor in FACTORS:
            result.append(dict(copy.deepcopy(row), factorial_variant=factor,
                factorial_replay=dict(track=track, factorial_variant=factor, success=False, error=error)))
    return result


def normal():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    require(not (RUN / "normal.json").exists() and not (RUN / "cases").exists(), "No partial-run overwrite or retry")
    require(environment() == plan["environment"], "Actual runtime changed")
    random.seed(0)
    np.random.seed(0)
    candidate_sha = digest(CANDIDATES / "normal.json")
    candidate_data = read(CANDIDATES / "normal.json")
    candidates = {field: {slot(row): row for row in candidate_data[field]} for field in ("rows", "parent_rows")}
    require(all(len(index) == 120 for index in candidates.values()), "Complete unique saved candidate inventory required")
    all_rows, all_parents, workers, evidences = [], [], [], []
    counts = Counter(fresh_rgb_calls=0, fresh_da3_calls=0, fresh_native_calls=0,
        fresh_reader_calls=0, fresh_association_searches=0, fresh_fit_calls=0)
    for resolution in saved.SOURCE_RUNS:
        for case_id in CASES:
            tick = time.perf_counter()
            folder = case_folder(resolution, case_id)
            folder.mkdir(parents=True, exist_ok=False)
            local_counts, data, restored, error = Counter(), {}, None, None
            try:
                restored = saved.SavedCase(resolution, case_id)
                data, source_sha, cache = restored.normal, digest(restored.folder / "normal.json"), {}
                output = {}
                for track, field in (("parent", "parent_rows"), ("strategy", "rows")):
                    output[field] = [new for row in data[field] for new in replay_row(row,
                        candidates[field][slot(row)], track, source_sha, restored, cache, local_counts, candidate_sha)]
                parents, rows = output["parent_rows"], output["rows"]
                require(all(plan["direct_hashes"].get(name) == sha for name, sha in restored.hashes.items()),
                        "Restored input absent from frozen inventory")
            except Exception as exc:
                error = repr(exc)
                parents = failed_rows(resolution, case_id, "parent", error, data.get("parent_rows"))
                rows = failed_rows(resolution, case_id, "strategy", error, data.get("rows"))
            failures = sum(row.get("error") is not None for row in parents + rows)
            evidence = dict(process_res=resolution, case_id=case_id,
                source_folder=relative(saved.source_folder(resolution, case_id)),
                source_normal_sha256=plan["direct_hashes"][relative(saved.source_folder(resolution, case_id) / "normal.json")],
                sealed_candidate_normal_sha256=candidate_sha, direct_hashes={} if restored is None else restored.hashes,
                all_original_input_bindings_verified=failures == 0,
                unique_seed_receipts=0 if restored is None else len(restored.cache), counts=dict(local_counts),
                failed_rows=failures, error=error, elapsed_seconds=time.perf_counter()-tick, **FLAGS)
            write(folder / "normal.json", dict(rows=rows, parent_rows=parents, process_res=resolution,
                case_id=case_id, plan_sha256=frozen["plan_sha256"], **FLAGS))
            write(folder / "case-evidence.json", evidence)
            binding = bind_output_files(folder)
            write(folder / "output-binding.json", binding)
            verified = verify_output_binding(folder, binding)
            complete = dict(process_res=resolution, case_id=case_id, complete_execution=failures == 0,
                normal_sha256=digest(folder / "normal.json"), case_evidence_sha256=digest(folder / "case-evidence.json"),
                output_binding_sha256=digest(folder / "output-binding.json"), failed_rows=failures, **FLAGS)
            write(folder / "completed.json", complete)
            workers.append(dict(process_res=resolution, case_id=case_id, case_path=relative(folder),
                success=failures == 0, exit_code=0 if failures == 0 else 1, timed_out=False,
                process_tree_drained=True, execution_mode="sequential_in_process_cpu_no_child_process",
                output_binding_sha256=complete["output_binding_sha256"], completed_sha256=digest(folder / "completed.json"),
                artifact_bindings_verified=verified, elapsed_seconds=evidence["elapsed_seconds"], error=error))
            all_rows.extend(rows)
            all_parents.extend(parents)
            evidences.append(evidence)
            counts.update(local_counts)
            print("FACTORIAL_CASE", resolution, case_id, failures, "failures", evidence["elapsed_seconds"], flush=True)
    counts["failed_rows"] = sum(r.get("error") is not None for r in all_rows)
    counts["failed_parent_rows"] = sum(r.get("error") is not None for r in all_parents)
    counts["worker_failures"] = sum(not w["success"] for w in workers)
    complete = len(all_rows) == len(all_parents) == 360 and len(workers) == 10 and counts["worker_failures"] == 0
    data = dict(rows=all_rows, parent_rows=all_parents, workers=workers, case_evidence=evidences,
        counts=dict(counts), plan_sha256=frozen["plan_sha256"], expected_rows=360, expected_parent_rows=360,
        expected_total_rows=720, execution_complete=complete, all_workers_complete=complete,
        evaluation_allowed=complete, elapsed_seconds=time.perf_counter()-started, **FLAGS)
    write(RUN / "normal.json", data)
    write(RUN / "manifest.json", dict(state="normal_complete" if complete else "normal_failed",
        normal_sha256=digest(RUN / "normal.json"), plan_sha256=frozen["plan_sha256"], expected_rows=360,
        expected_parent_rows=360, expected_total_rows=720, execution_complete=complete,
        all_workers_complete=complete, evaluation_allowed=complete, **FLAGS))
    print("FACTORIAL_NORMAL", complete, "720 slots", flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "normal"))
    args = parser.parse_args()
    sys.addaudithook(normal_guard)
    return prepare() if args.stage == "prepare" else normal()


if __name__ == "__main__":
    raise SystemExit(main())
