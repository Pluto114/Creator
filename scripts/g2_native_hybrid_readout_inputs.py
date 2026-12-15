"""Hybrid native proposals with the independently frozen original readout family.

Unchanged common inputs reuse complete historical rows without relabelling their
receipts. Fresh rows recover their own seed coordinates; proposal and readout
evidence identities remain separate in the new sidecar.
"""

import ast
import copy
import time
from collections import Counter
from pathlib import Path

import g2_hybrid_common_inputs as previous
import numpy as np
import run_g2_native_stroke_identity as original

ROOT, g2 = previous.ROOT, previous.g2
read, write, digest, require = previous.read, previous.write, previous.digest, previous.require
canonical_hash, row_key = previous.canonical_hash, previous.row_key
normal_guard, source_paths, inventory = previous.normal_guard, previous.source_paths, previous.inventory
same_snapshot = previous.same_snapshot
VERSION = "native-hybrid-original-readout-1"
NATIVE_ARMS = ("baseline", "cylinder_support")


def _pipeline_sources(reference):
    """Close relative core imports, then require the historical source bytes."""
    pending = ["rgb_bracketed_occupancy_readout", "rgb_quantized_band_admission",
        "unified_seed_axis", "rod_boundary_patch"]
    paths, seen = set(), set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = ROOT / "experiments/src/creator_eval" / (name + ".py")
        require(path.is_file(), "Missing core dependency: " + name)
        paths.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                pending.extend([node.module.split(".")[0]] if node.module else [n.name for n in node.names])
    paths.update(ROOT / name for name in ("scripts/run_readout_sprint.py",
        "scripts/run_g2_native_stroke_identity.py", "reconstruction/src/creator_recon/domain/point_patch.py"))
    result = {}
    for path in sorted(paths):
        name = g2.relative(path)
        require(name in reference["source_hashes"] and digest(path) == reference["source_hashes"][name],
            "Reference pipeline source changed: " + name)
        result[name] = reference["source_hashes"][name]
    return result


def load_sources(native_run, reference_run):
    plan = previous.load_sources(native_run, reference_run)
    reference_path = previous._run(reference_run)
    reference, normal, _ = previous._complete(reference_path)
    native_path = previous._run(native_run)
    _, native_normal, _ = previous._complete(native_path)
    plan.update(version=VERSION, reference_rows=normal["rows"],
        reference_row_hashes={str(row_key(r)): canonical_hash(r) for r in normal["rows"]},
        pipeline_source_hashes=_pipeline_sources(reference),
        strategy="hybrid_native_proposals_original_fullpool_readout_support",
        cached_rows_keep_historical_receipts=True)
    for snapshot in plan["snapshots"]:
        metadata = reference["input_plan"]["cohorts"][snapshot["cohort"]]
        binding = next(b for b in metadata["bindings"] if all(b[k] == snapshot[k] for k in ("case_id", "process_res")))
        require(all(binding[k] == snapshot[k] for k in ("raw_path", "rods_path")), "Original readout raw/camera source differs")
        for name, sha in binding["input_hashes"].items():
            require(digest(ROOT / name) == sha, "Original readout input changed: " + name)
            if name in plan["direct_input_hashes"]:
                require(plan["direct_input_hashes"][name] == sha, "Readout/raw source binding conflict")
            plan["direct_input_hashes"][name] = sha
        saved = read(ROOT / binding["context_path"])
        association = saved["association"]
        require(saved["sha256"] == binding["context_sha256"] == canonical_hash(association)
            and association["policy"] == snapshot["chain_policy"]
            and association.get("execution_policy") == snapshot["execution_policy"], "Original context policy or identity differs")
        def ordered(anchors):
            return sorted(anchors, key=lambda a: (a["view_id"], a["xy"][1], a["xy"][0]))
        require(ordered(association["anchors"]) == ordered(snapshot["anchors"]), "Original readout marks differ")
        summary = next(s for s in native_normal["snapshots"] if previous.same_snapshot(s, snapshot))
        require(summary["state"] == "complete" and summary["error"] is None
            and summary["result_sha256"] == snapshot["native_result_sha256"], "Completed bound hybrid native required")
        snapshot.update(native_summary=copy.deepcopy(summary), readout_context_path=binding["context_path"],
            readout_context_sha256=binding["context_sha256"], readout_evidence_sha256=association["evidence_sha256"],
            readout_cameras_sha256=association["cameras_sha256"], readout_anchors_sha256=association["anchors_sha256"])
    # Preserve cohort evaluation metadata, but expose the new explicit bindings.
    for cohort, metadata in plan["cohorts"].items():
        metadata["bindings"] = [copy.deepcopy(s) for s in plan["snapshots"] if s["cohort"] == cohort]
    return plan


def _value(row):
    return dict(native_state=row["native_state"], state=row["native_source_state"], segments=row["native_segments"])


def _same_native(row, value):
    return row["native_state"] == value["native_state"] and row["native_source_state"] == value["state"] \
        and canonical_hash(row["native_segments"]) == canonical_hash(value["segments"])


def _reference_dependency(row, snapshot, plan):
    """Reject detached cache inputs before deciding whether native changed."""
    require(canonical_hash(row) == plan["reference_row_hashes"][str(row_key(row))], "Historical row changed")
    pre = row["pre_admission_graph"]
    require(row.get("error") is None and row["graph"]["state"] == pre["state"] == "complete"
        and row["base_snapshot_id"] == snapshot["base_snapshot_id"]
        and row["context_sha256"] == pre["chain_context_sha256"] == snapshot["readout_context_sha256"]
        and pre["voxel_size"] == snapshot["camera_span_m"] * row["fraction"]
        and pre.get("origin", [0., 0., 0.]) == [0., 0., 0.]
        and row["fraction"] in g2.SCALES and row["variant"] in g2.ARMS
        and previous.same_snapshot(row, snapshot), "Historical common dependency differs")
    require(canonical_hash(pre) == row["pre_admission_sha256"]
        and row["unified_input_binding"]["pre_admission_graph_sha256"] == canonical_hash(pre),
        "Historical pregraph binding differs")
    return dict(row_key=list(row_key(row)), base_snapshot_id=snapshot["base_snapshot_id"],
        base_array_hashes=snapshot["base_array_hashes"], context_sha256=snapshot["readout_context_sha256"],
        readout_evidence_sha256=snapshot["readout_evidence_sha256"],
        cameras_sha256=snapshot["readout_cameras_sha256"], anchors_sha256=snapshot["readout_anchors_sha256"],
        chain_policy=snapshot["chain_policy"], execution_policy=snapshot["execution_policy"],
        context_builder=snapshot["context_builder"], voxel_size=pre["voxel_size"], origin=[0., 0., 0.],
        native_input=_value(row), pipeline_source_hashes=plan["pipeline_source_hashes"])


def prepare_snapshot(run, plan, snapshot, *, counts=None):
    counts = Counter() if counts is None else counts
    started, stages, errors, inputs, rows, cached_keys, receipts = time.perf_counter(), {}, {}, {}, [], [], []
    folder = Path(run) / f"{snapshot['case_id']}-{snapshot['process_res']}"
    folder.mkdir(parents=True, exist_ok=False)
    reference = [r for r in plan["reference_rows"] if previous.same_snapshot(r, snapshot)]
    require(len(reference) == 12 and len({row_key(r) for r in reference}) == 12, "Twelve unique reference rows required")
    binding = dict(cohort=snapshot["cohort"], case_id=snapshot["case_id"], process_res=snapshot["process_res"],
        base_path=snapshot["base_path"], base_snapshot_id=snapshot["base_snapshot_id"],
        context_path=snapshot["readout_context_path"], context_sha256=snapshot["readout_context_sha256"],
        evidence_sha256=snapshot["readout_evidence_sha256"], raw_path=snapshot["raw_path"], rods_path=snapshot["rods_path"],
        readout_family=dict(kind="original_saved_full_pool", evidence_sha256=snapshot["readout_evidence_sha256"],
            raw_path=snapshot["raw_path"], raw_file_sha256=plan["direct_input_hashes"][snapshot["raw_path"]],
            context_path=snapshot["readout_context_path"], context_file_sha256=plan["direct_input_hashes"][snapshot["readout_context_path"]],
            context_sha256=snapshot["readout_context_sha256"], cameras_sha256=snapshot["readout_cameras_sha256"]),
        native_proposal_family=dict(kind="retained_hybrid_family", native_path=snapshot["native_path"],
            native_file_sha256=snapshot["native_result_sha256"],
            family_artifacts=[dict(path=f["path"], sha256=f["result_sha256"]) for f in snapshot["families"]]),
        reference_normal=plan["source_identities"]["reference"])
    native, dependencies, affected, context, adapter, recovery = {}, {}, False, None, None, None
    stage, before = "bound_metadata", time.perf_counter()
    try:
        for path, sha in plan["pipeline_source_hashes"].items():
            require(digest(ROOT / path) == sha, "Frozen common pipeline changed: " + path)
        # Authenticate the saved native receipt, without rerunning its producer.
        bound = previous.BoundInputs(plan["direct_input_hashes"], counts)
        result = bound.load(snapshot["native_path"])
        require(result["state"] == "complete" and result["error"] is None
            and result["camera_sha256"] == snapshot["readout_cameras_sha256"], "Hybrid native camera/normal binding differs")
        binding["native_proposal_family"]["evidence_sha256"] = result["evidence_sha256"]
        for arm in g2.ARMS:
            old = [r for r in reference if r["variant"] == arm]
            require(len(old) == 2 and _value(old[0]) == _value(old[1]), "Native inputs differ between readout scales")
            if arm in NATIVE_ARMS:
                summary, value = snapshot["native_summary"]["arms"][arm], result["arms"][arm]
                require(value["state"] == summary["state"] and value["segments"] == summary["segments"],
                    "Hybrid native summary differs from completed artifact")
                native[arm] = dict(native_state="complete", state=value["state"], segments=value["segments"])
            else:
                native[arm] = _value(old[0])
            for row in old:
                dependencies[row_key(row)] = _reference_dependency(row, snapshot, plan)
            if arm in NATIVE_ARMS and not _same_native(old[0], native[arm]):
                affected = True
        base_path = ROOT / snapshot["base_path"]
        manifest = bound.load(g2.relative(base_path / "manifest.json"))
        require(manifest["content_id"] == snapshot["base_snapshot_id"] and
            {g2.relative(base_path / a["file"]): a["sha256"] for a in manifest["arrays"].values()} == snapshot["base_array_hashes"],
            "Original base manifest/array identities differ")
        # compose performs the two manifest-bound file SHA checks itself.
        # Fully cached snapshots still check both files, without loading arrays.
        before_base = time.perf_counter()
        if affected:
            counts["base_snapshot_loads"] += 1
            base = g2.point.compose(base_path)
            require(base["base_snapshot_id"] == snapshot["base_snapshot_id"], "Composed original base differs")
        else:
            for path, sha in snapshot["base_array_hashes"].items():
                require(digest(ROOT / path) == sha, "Cached original base array changed: " + path)
            for key in ("raw_path", "rods_path", "readout_context_path"):
                path = snapshot[key]
                require(digest(ROOT / path) == plan["direct_input_hashes"][path], "Cached readout input changed: " + path)
            base = None
        counts["base_array_hash_checks"] += len(snapshot["base_array_hashes"])
        stages["base_verification_and_optional_load"] = time.perf_counter() - before_base
        stages[stage] = time.perf_counter() - before
        if affected:
            stage, before = "original_context_restore", time.perf_counter()
            raw, rods, saved = [bound.load(snapshot[k]) for k in ("raw_path", "rods_path", "readout_context_path")]
            require(raw["gt_read_during_inference"] is False and rods["gt_read"] is False
                and canonical_hash(raw["frames"]) == snapshot["readout_evidence_sha256"], "Original readout evidence differs")
            context = original.restore_context(raw, rods, saved)
            require(context["sha256"] == snapshot["readout_context_sha256"], "Restored original context differs")
            context["raw_frames"] = raw["frames"]
            counts["original_context_restores"] += 1
            write(folder / "context-reference.json", dict(source_binding=binding, original_context_reused=True,
                views_and_row_members_restored=True, new_context_searches=0, gt_read=False))
            stages[stage] = time.perf_counter() - before
            old_baseline = next(r for r in reference if r["variant"] == "baseline")
            if not _same_native(old_baseline, native["baseline"]):
                stage, before = "boundary", time.perf_counter()
                counts["boundary_refinement_calls"] += 1
                refined = g2.method.refine_boundary(np.asarray(native["baseline"]["segments"], float).reshape(-1, 2, 3), context)
                native["baseline_boundary"] = dict(native_state="complete", state=refined["state"], segments=refined["segments"])
                write(folder / "refinement.json", dict(refinement=refined, source_binding=binding, gt_read=False))
                stages[stage] = time.perf_counter() - before
            stage, before = "reader_initialization", time.perf_counter()
            adapter = g2.BracketedOccupancyReadout(base["points"], context)
            counts["reader_initialization_calls"] += 1
            recovery = previous.FreshSeeds(folder, binding, context, adapter, counts)
            stages[stage] = time.perf_counter() - before
        write(folder / "native-inputs.json", dict(arms=native, source_binding=binding, gt_read=False))
    except Exception as exc:
        errors.update(snapshot=repr(exc), stage=stage)
        stages[stage] = time.perf_counter() - before
    for old in reference:
        key, arm = row_key(old), old["variant"]
        if "snapshot" not in errors and _same_native(old, native[arm]):
            rows.append(copy.deepcopy(old))
            cached_keys.append(key)
            dependency = dependencies[key]
            receipts.append(dict(row_key=list(key), reference_row_sha256=canonical_hash(old),
                common_dependency_sha256=canonical_hash(dependency), common_dependency=dependency,
                source_binding=binding, current_native_input=native[arm],
                record_kept_verbatim=True, historical_receipts_relabelled=False))
            counts["cached_complete_rows"] += 1
            continue
        row = {k: copy.deepcopy(old[k]) for k in ("cohort", "case_id", "process_res", "variant", "fraction", "kind") if k in old}
        row.update(track="native_hybrid_original_readout", cached_readout=False, error=None, admission_error=None,
            base_snapshot_id=snapshot["base_snapshot_id"], context_sha256=snapshot["readout_context_sha256"],
            native_input_reused=False, pre_admission_graph=None, seed_recovery=None)
        try:
            require("snapshot" not in errors, "Snapshot preparation failed: " + str(errors.get("snapshot")))
            value = native[arm]
            row.update(native_state=value["native_state"], native_source_state=value["state"], native_segments=value["segments"])
            require(adapter is not None and recovery is not None, "Fresh native requires original-context reader")
            before = time.perf_counter()
            counts["common_readout_calls"] += 1
            pre = previous.compact(adapter(np.asarray(value["segments"], float).reshape(-1, 2, 3),
                dict(voxel_size=snapshot["camera_span_m"] * row["fraction"], origin=[0., 0., 0.])))
            row.update(reader_elapsed_seconds=time.perf_counter() - before,
                pre_admission_graph=copy.deepcopy(pre), pre_admission_sha256=canonical_hash(pre))
            before = time.perf_counter()
            counts["quantized_admission_calls"] += 1
            graph = previous.admission.admit_graph(pre, context)
            row.update(graph=graph, quantized_graph_sha256=canonical_hash(graph), admission_elapsed_seconds=time.perf_counter() - before)
            before = time.perf_counter()
            branch = previous.unified.route(graph, pre)
            seeds, actual, local = None, None, None
            if branch != "passthrough":
                seeds, actual, local, row["seed_recovery"] = recovery.recover(row, pre if branch == "rejected_seed" else graph)
            row.update(unified_route=branch, unified_input_binding=previous.unified.input_binding(graph, pre, seeds, actual, local),
                fresh_input_elapsed_seconds=time.perf_counter() - before)
            inputs[key] = dict(binding=row["unified_input_binding"], pre_admission_graph=pre,
                seed_points=seeds, actual_points=actual, local_context=local)
        except Exception as exc:
            row.update(error=repr(exc), graph=dict(state="error", reason=repr(exc), segments=[]))
            row.setdefault("native_segments", [])
            row.setdefault("native_state", "error")
            row.setdefault("native_source_state", "unavailable")
            counts["failed_prepared_rows"] += 1
        rows.append(row)
    write(folder / "input-preparation.json", dict(source_binding=binding, stage_elapsed_seconds=stages, errors=errors,
        counts=dict(counts), rows=len(rows), cached_rows=len(cached_keys), fresh_inputs=len(inputs),
        cache_receipts=receipts, elapsed_seconds=time.perf_counter() - started, gt_read=False, profiler_enabled=False))
    return dict(rows=rows, inputs=inputs, cached_keys=cached_keys, cache_receipts=receipts, source_binding=binding,
        stage_elapsed_seconds=stages, errors=errors, elapsed_seconds=time.perf_counter() - started)
