"""Complete saved-input development replay of one new refiner selector."""

import argparse
import copy
import importlib.metadata
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import g2_acceptance_saved_inputs as saved
import numpy as np
from creator_eval import balanced_seed_axis as method
from creator_eval import (
    bracketed_occupancy_readout,
    line_controls,
    rgb_quantized_band_admission,
    rgb_segment_cells,
    seed_axis_candidate_selection,
)
from creator_eval.fixture_physical_metrics import POLICY as PHYSICAL_POLICY
from creator_eval.rod_fixture_finite import canonical_hash
from environment_paths import require_project_environment

ROOT, CASES, ARMS, SCALES = saved.ROOT, saved.CASES, saved.ARMS, saved.SCALES
read, write, digest, require, relative = saved.read, saved.write, saved.digest, saved.require, saved.relative
RUN_ID = "g2-balanced-seed-axis-dev-20261109-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
CONFIG = ROOT / "configs/g2_balanced_seed_axis_v1.json"
PROTOCOL = ROOT / "docs/experiments/2026-11-09-g2-balanced-seed-axis-protocol.md"
INVENTORY = ROOT / ".runtime/diagnostics/g2-reader-v2-dev-20261109-001/input-inventory.json"
FLAGS = dict(gt_read=False, development_run=True, independent_test=False,
    blind_evaluation=False, full_photo_pipeline=False, formal_G2_GO=False,
    stable_promotion_allowed=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def normal_guard(event, arguments):
    if event != "open" or not arguments or not isinstance(arguments[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(arguments[0])).resolve()
    forbidden = (ROOT / "data/eval_gt", ROOT / "data/evaluation", ROOT / "docs/experiments/results")
    if any(path == folder or path.is_relative_to(folder) for folder in forbidden):
        raise PermissionError("Saved-input normal cannot read truth or evaluation")
    if ("evaluation" in path.name or path.name in {"protocol.json", "generation-checks.json"}
            or "generation" in path.name and path.suffix == ".json"
            or "rendered-rgb" in path.parts or path.name.startswith("native-flow.")):
        raise PermissionError("Saved-input normal cannot read evaluation, generator or native-flow payload")


def validate_config(config):
    fixed = dict(run_id=RUN_ID, cases=list(CASES), arms=list(ARMS), scales=list(SCALES),
        seed=0, pythonhashseed="0", expected_rows=120, expected_parent_rows=120,
        expected_total_rows=240, normal_gt_or_score_reads=False,
        evaluate_only_after_complete_normal_inventory=True, automatic_retry=False,
        fresh_rgb_calls=0, fresh_da3_calls=0, protocol_path=relative(PROTOCOL),
        independent_test=False, blind_evaluation=False, full_photo_pipeline=False,
        formal_G2_GO=False, stable_promotion_allowed=False)
    require(all(config.get(k) == v for k, v in fixed.items()), "Fixed saved-input protocol differs")
    require([(s["process_res"], s["run_id"], s["repeat"]) for s in config["source_runs"]]
            == [(res, name, 0) for res, name in saved.SOURCE_RUNS.items()], "Fixed source runs differ")
    require(isinstance(config["additional_frozen_sources"], list), "Explicit source inventory required")


def verify(hashes):
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Frozen input/source changed: " + name)


def environment():
    require_project_environment(ROOT)
    return dict(python_version=platform.python_version(), executable=str(Path(sys.executable).resolve()),
        platform=platform.platform(), logical_cpu_count=os.cpu_count(),
        packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
        environment={key: os.environ.get(key) for key in ("PYTHONHASHSEED", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        seeds=dict(python=0, numpy=0), new_model_loads=0, gpu_used=False)


def source_paths(config):
    paths = {Path(__file__).resolve(), CONFIG, PROTOCOL, INVENTORY}
    paths.update((ROOT / name).resolve() for name in config["additional_frozen_sources"])
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                paths.add(path)
    require(all(path.is_file() and path.is_relative_to(ROOT) for path in paths), "Every frozen source must exist inside project")
    return paths


def prepare():
    started = time.perf_counter()
    require(not RUN.exists(), "New immutable run required")
    config = read(CONFIG)
    validate_config(config)
    inventory = read(INVENTORY)
    require(inventory["slots"] == 240 and inventory["all_original_input_bindings_verified"] is True
            and len(inventory["cases"]) == 10 and inventory["new_fit_calls"] == 0, "Verified complete restoration inventory required")
    hashes = {name: sha for case in inventory["cases"] for name, sha in case["direct_hashes"].items()}
    truths = None
    for source in config["source_runs"]:
        folder = ROOT / ".runtime/experiments" / source["run_id"]
        metadata = read(folder / "plan.json")["truths"]
        require(truths is None or metadata == truths, "Original truth identity metadata differs")
        truths = metadata
        manifest = read(folder / "manifest.json")
        require(manifest["state"] == "normal_complete" and manifest["evaluation_allowed"] is True
                and manifest["normal_sha256"] == source["normal_sha256"]
                and manifest["plan_sha256"] == source["plan_sha256"], "Original normal seal differs")
        for name in ("plan.json", "normal.json", "manifest.json"):
            path = folder / name
            sha = digest(path)
            if name != "manifest.json":
                require(sha == source[name.removesuffix(".json") + "_sha256"], "Original run file changed")
            hashes[relative(path)] = sha
    guards = config["source_guards"]
    hashes[guards["previous_main_path"]] = guards["previous_main_sha256"]
    verify(hashes)
    env = environment()
    require(env["environment"]["PYTHONHASHSEED"] == "0", "Start Python with PYTHONHASHSEED=0")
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
        physical_policy=PHYSICAL_POLICY, truths=truths, method_policy=method.POLICY, method_version=method.VERSION,
        created_at=now(), **FLAGS)
    write(RUN / "plan.json", plan)
    write(RUN / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(RUN / "plan.json"),
        source_count=len(paths), direct_input_count=len(hashes), expected_total_rows=240,
        elapsed_seconds=time.perf_counter()-started, **FLAGS))
    print("BALANCED_PREPARED", len(paths), "sources", len(hashes), "inputs", flush=True)
    return 0


def frozen_plan():
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    validate_config(plan["config"])
    require(frozen["state"] == "frozen" and frozen["plan_sha256"] == digest(RUN / "plan.json")
            and plan["run_id"] == RUN_ID and plan["config_sha256"] == digest(CONFIG)
            == digest(RUN / "frozen-config.json") and plan["environment_sha256"] == digest(RUN / "environment.json")
            and plan["physical_policy"] == PHYSICAL_POLICY and plan["method_policy"] == method.POLICY,
            "Frozen saved-input plan changed")
    verify(plan["source_hashes"])
    verify(plan["direct_hashes"])
    for name, sha in plan["source_hashes"].items():
        require(digest(RUN / "source_snapshot" / name) == sha, "Source snapshot changed: " + name)
    return plan, frozen


def case_folder(resolution, case_id):
    require(resolution in saved.SOURCE_RUNS and case_id in CASES, "Unknown planned case")
    return RUN / "cases" / str(resolution) / case_id


def bind_output_files(folder):
    return dict(files={relative(path): dict(sha256=digest(path), bytes=path.stat().st_size)
        for path in sorted(Path(folder).rglob("*")) if path.is_file()
        and path.name not in ("completed.json", "output-binding.json")}, gt_read=False)


def verify_output_binding(folder, binding=None):
    folder = Path(folder).resolve()
    binding = read(folder / "output-binding.json") if binding is None else binding
    require(binding == bind_output_files(folder)
            and {relative(folder / name) for name in ("normal.json", "case-evidence.json")}.issubset(binding["files"]),
            "Saved-refiner output inventory changed")
    return True


def replay_row(original, track, source_normal_sha, restored, cache, counts):
    """Only graph and explicit balanced_replay metadata differ from source row."""
    row = copy.deepcopy(original)
    tick = time.perf_counter()
    key = canonical_hash(original["unified_input_binding"])
    receipt = dict(track=track, source_row_sha256=canonical_hash(original),
        source_normal_sha256=source_normal_sha, old_graph_sha256=canonical_hash(original["graph"]),
        refiner_input_key=key, source_slot=dict(process_res=original["process_res"],
            case_id=original["case_id"], variant=original["variant"], fraction=original["fraction"], repeat=0))
    try:
        kwargs = restored.restore(original)
        if key in cache:
            graph, binding, error = cache[key]
            counts["exact_same_input_reuses"] += 1
            receipt.update(reused=True, refiner_elapsed_seconds=0.)
            if error:
                raise ValueError("Previously failed exact input: " + error)
        else:
            binding = method.input_binding(original["pre_unified_graph"], kwargs["pre_admission_graph"],
                kwargs["seed_points"], kwargs["actual_points"], kwargs["local_context"])
            counts["fresh_refiner_calls"] += 1
            counts["fresh_" + original["unified_route"] + "_calls"] += 1
            call_started = time.perf_counter()
            observed = Counter()
            try:
                call_kwargs = dict(kwargs, pre_admission_graph=copy.deepcopy(kwargs["pre_admission_graph"]))
                graph = profiled_refine(copy.deepcopy(original["pre_unified_graph"]), binding, call_kwargs, observed)
                after = method.input_binding(original["pre_unified_graph"], kwargs["pre_admission_graph"],
                    kwargs["seed_points"], kwargs["actual_points"], kwargs["local_context"])
                require(after == binding, "Refiner mutated frozen seeds, actual points or local context")
            except Exception as exc:
                cache[key] = (None, binding, repr(exc))
                raise
            finally:
                elapsed = time.perf_counter()-call_started
                receipt.update(reused=False, refiner_elapsed_seconds=elapsed,
                    observed_function_calls=dict(observed), profiler_enabled=True)
                counts["refiner_elapsed_seconds"] += elapsed
                counts.update(observed)
            cache[key] = (copy.deepcopy(graph), binding, None)
        row["graph"] = copy.deepcopy(graph)
        receipt.update(input_binding=binding, success=True)
    except Exception as exc:
        row.update(graph=None, error=repr(exc))
        receipt.update(success=False, error=repr(exc))
        counts["failed_rows"] += 1
    receipt["elapsed_seconds"] = time.perf_counter()-tick
    row["balanced_replay"] = receipt
    return row


def profiled_refine(graph, binding, kwargs, counts):
    """Count real entries, including failed calls, without changing functions."""
    functions = dict(tls_fit_calls=line_controls.fit_line_tls,
        admission_calls=rgb_quantized_band_admission.admit_graph,
        rgb_clip_calls=rgb_segment_cells.clip_segments,
        bridge_calls=bracketed_occupancy_readout.bridge_internal_holes,
        balanced_selection_calls=method.select_graph,
        legacy_selection_calls=seed_axis_candidate_selection.select_graph)
    codes = {function.__code__: name for name, function in functions.items()}
    counts.update({name: 0 for name in functions})
    previous = sys.getprofile()

    def observe(frame, event, argument):
        if event == "call" and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1
        if previous is not None:
            previous(frame, event, argument)

    sys.setprofile(observe)
    try:
        return method.refine_graph(graph, binding=binding, **kwargs)
    finally:
        sys.setprofile(previous)


def failed_rows(resolution, case_id, track, error, originals=None):
    originals = [] if originals is None else originals
    lookup = {(r["variant"], r["fraction"]): r for r in originals}
    rows = []
    for arm in ARMS:
        for scale in SCALES:
            row = copy.deepcopy(lookup.get((arm, scale), dict(process_res=resolution,
                case_id=case_id, variant=arm, fraction=scale, repeat=0, gt_read=False)))
            row.update(graph=None, error=error, balanced_replay=dict(track=track, success=False, error=error))
            rows.append(row)
    return rows


def normal():
    started = time.perf_counter()
    plan, frozen = frozen_plan()
    require(not (RUN / "normal.json").exists() and not (RUN / "cases").exists(), "No retry or partial-run overwrite")
    require(environment() == plan["environment"], "Actual runtime environment changed")
    random.seed(0)
    np.random.seed(0)
    all_rows, all_parents, workers, evidences = [], [], [], []
    counts = Counter(fresh_rgb_calls=0, fresh_da3_calls=0, fresh_native_calls=0,
                     fresh_reader_calls=0, fresh_association_searches=0)
    for resolution in saved.SOURCE_RUNS:
        for case_id in CASES:
            tick = time.perf_counter()
            folder = case_folder(resolution, case_id)
            folder.mkdir(parents=True, exist_ok=False)
            local_counts, data, restored, error = Counter(), {}, None, None
            try:
                data = read(saved.source_folder(resolution, case_id) / "normal.json")
                restored = saved.SavedCase(resolution, case_id)
                source_sha = digest(restored.folder / "normal.json")
                cache = {}
                parents = [replay_row(row, "parent", source_sha, restored, cache, local_counts)
                           for row in data["parent_rows"]]
                rows = [replay_row(row, "strategy", source_sha, restored, cache, local_counts)
                        for row in data["rows"]]
                require(all(plan["direct_hashes"].get(name) == sha for name, sha in restored.hashes.items()),
                        "Restored input absent from frozen direct inventory")
            except Exception as exc:
                error = repr(exc)
                parents = failed_rows(resolution, case_id, "parent", error, data.get("parent_rows"))
                rows = failed_rows(resolution, case_id, "strategy", error, data.get("rows"))
            failures = sum(row.get("error") is not None for row in parents + rows)
            evidence = dict(process_res=resolution, case_id=case_id,
                source_folder=relative(saved.source_folder(resolution, case_id)),
                source_normal_sha256=plan["direct_hashes"][relative(saved.source_folder(resolution, case_id) / "normal.json")],
                direct_hashes={} if restored is None else restored.hashes,
                all_original_input_bindings_verified=failures == 0,
                unique_seed_receipts=0 if restored is None else len(restored.cache),
                counts=dict(local_counts), failed_rows=failures, error=error,
                elapsed_seconds=time.perf_counter()-tick, **FLAGS)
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
            print("BALANCED_CASE", resolution, case_id, failures, "failures", evidence["elapsed_seconds"], flush=True)
    counts["failed_rows"] = sum(r.get("error") is not None for r in all_rows)
    counts["failed_parent_rows"] = sum(r.get("error") is not None for r in all_parents)
    counts["worker_failures"] = sum(not w["success"] for w in workers)
    complete = len(all_rows) == len(all_parents) == 120 and len(workers) == 10 and counts["worker_failures"] == 0
    data = dict(rows=all_rows, parent_rows=all_parents, workers=workers, case_evidence=evidences,
        counts=dict(counts), plan_sha256=frozen["plan_sha256"], expected_rows=120, expected_parent_rows=120,
        expected_total_rows=240, execution_complete=complete, all_workers_complete=complete,
        evaluation_allowed=complete, elapsed_seconds=time.perf_counter()-started, **FLAGS)
    write(RUN / "normal.json", data)
    write(RUN / "manifest.json", dict(state="normal_complete" if complete else "normal_failed",
        normal_sha256=digest(RUN / "normal.json"), plan_sha256=frozen["plan_sha256"], expected_rows=120,
        expected_parent_rows=120, expected_total_rows=240, execution_complete=complete,
        all_workers_complete=complete, evaluation_allowed=complete, **FLAGS))
    print("BALANCED_NORMAL", complete, "240 slots", flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "normal"))
    args = parser.parse_args()
    sys.addaudithook(normal_guard)
    return prepare() if args.stage == "prepare" else normal()


if __name__ == "__main__":
    raise SystemExit(main())
