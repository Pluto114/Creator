"""Bound assignment-refit experiment over the completed five-case normal batch.

Only the native candidate generator changes. Original images, depth, point base,
readout context and controls remain content-bound. Identical common dependencies
reuse whole prior rows; changed geometry gets fresh readout and seed coordinates.
"""

import copy
import time
from collections import Counter
from pathlib import Path

import g2_dual_family_pipeline as pipeline
import g2_hybrid_common_inputs as common
import g2_native_hybrid_readout_inputs as cached
import numpy as np
import run_g2_native_stroke_identity as original
from creator_eval import rod_fixed_point_association as fixed

ROOT, g2, point, native = common.ROOT, common.g2, pipeline.point, pipeline.native
read, write, digest, require = common.read, common.write, common.digest, common.require
canonical_hash, normal_guard, source_paths = common.canonical_hash, common.normal_guard, common.source_paths
VERSION = "fixed-point-association-stage-1"
SOURCE = ROOT / ".runtime/experiments/g2-dual-family-end-to-end-dev-20261106-001"
SOURCE_PLAN_SHA256 = "876087dda01ea5fe0f9b00b048c3ea87b85fb6bd4d6302be8eb6d3a738f8c8a9"
SOURCE_NORMAL_SHA256 = "f2fbdc696908b0f55a02712b96f7bb470a0cdf8593f670946f84540423d78993"
ARMS, SCALES = pipeline.ARMS, pipeline.SCALES


def row_key(row):
    return row["case_id"], row["variant"], float(row["fraction"])


def prepare_inputs():
    hashes = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT), "Direct input outside project")
        name, sha = path.relative_to(ROOT).as_posix(), digest(path)
        require(expected is None or sha == expected, "Direct input changed: " + name)
        hashes[name] = sha
        return name

    bind(SOURCE / "plan.json", SOURCE_PLAN_SHA256)
    bind(SOURCE / "normal.json", SOURCE_NORMAL_SHA256)
    bind(SOURCE / "manifest.json")
    old_plan, old, manifest = [read(SOURCE / name) for name in ("plan.json", "normal.json", "manifest.json")]
    require(manifest["state"] == "normal_complete" and manifest["all_workers_complete"]
        and manifest["normal_sha256"] == SOURCE_NORMAL_SHA256
        and manifest["plan_sha256"] == old["plan_sha256"] == SOURCE_PLAN_SHA256
        and old["gt_read"] is False and len(old["rows"]) == 60
        and all(r["error"] is None and r["graph"]["state"] == "complete" for r in old["rows"]),
        "Complete successful original normal inventory required")
    expected = {(c["case_id"], a, float(f)) for c in old_plan["cases"] for a in ARMS for f in SCALES}
    require(len(expected) == 60 and {row_key(r) for r in old["rows"]} == expected,
        "Original five-case / six-arm / two-scale inventory differs")
    pipeline_hashes = cached._pipeline_sources(old_plan)
    cases = []
    for item in old_plan["cases"]:
        case = copy.deepcopy(item)
        case["process_res"] = old_plan["process_res"]
        folder = SOURCE / "cases" / case["case_id"]
        worker = next(w for w in old["workers"] if w["case_id"] == case["case_id"])
        require(worker["exit_code"] == 0, "Successful original worker required")
        bind(folder / "normal.json", worker["normal_sha256"])
        worker_normal = read(folder / "normal.json")
        require(worker_normal["gt_read"] is False and worker_normal["plan_sha256"] == SOURCE_PLAN_SHA256
            and canonical_hash(worker_normal["rows"]) == canonical_hash([
                r for r in old["rows"] if r["case_id"] == case["case_id"]]), "Original worker rows detached")
        for key, filename in (("raw_path", "rgb.json"), ("native_path", "native.json"),
                              ("integration_path", "integration.json"), ("context_path", "context.json")):
            case[key] = bind(folder / filename)
        saved, integration, context = [read(ROOT / case[k]) for k in ("native_path", "integration_path", "context_path")]
        require(hashes[case["integration_path"]] == worker_normal["integration_sha256"],
            "Original integration is detached from the completed worker")
        binding = integration["source_binding"]
        require(saved["gt_read"] is False and integration["gt_read"] is False and context["gt_read"] is False,
            "Only no-GT normal artifacts may supply this stage")
        case.update(base_path=binding["base_path"], base_snapshot_id=binding["base_snapshot_id"],
            camera_span_m=integration["camera_span_m"], context_sha256=binding["context_sha256"],
            readout_evidence_sha256=binding["evidence_sha256"], cameras_sha256=binding["cameras_sha256"],
            native_evidence_sha256=saved["native_evidence_sha256"], families=copy.deepcopy(saved["family_receipts"]),
            anchors=copy.deepcopy(old_plan["anchors"][case["case_id"]]))
        require(context["sha256"] == case["context_sha256"] == canonical_hash(context["association"])
            and context["association"]["evidence_sha256"] == case["readout_evidence_sha256"]
            and context["association"]["cameras_sha256"] == case["cameras_sha256"] == canonical_hash(saved["cameras"])
            and saved["readout_evidence_sha256"] == case["readout_evidence_sha256"],
            "Original readout/camera/native binding differs")
        require(saved["family_receipts"] == binding["native_proposal_family"]["receipts"]
            and saved["native_evidence_sha256"] == binding["native_proposal_family"]["evidence_sha256"],
            "Native hybrid family is detached from original integration")
        for arm, value in saved["result"]["arms"].items():
            prior_rows = [r for r in old["rows"] if r["case_id"] == case["case_id"] and r["variant"] == arm]
            require(len(prior_rows) == 2 and all(r["native_source_state"] == value["state"]
                and canonical_hash(r["native_segments"]) == canonical_hash(value["segments"]) for r in prior_rows),
                "Original native output differs from completed rows")
        require(len(case["families"]) == 5, "Five retained image families required")
        for receipt in case["families"]:
            bind(ROOT / receipt["path"], receipt["sha256"])
        base_manifest = ROOT / case["base_path"] / "manifest.json"
        bind(base_manifest)
        base = read(base_manifest)
        require(base["content_id"] == case["base_snapshot_id"]
            and base["metadata"]["source_prediction_sha256"] == saved["prediction_sha256"],
            "Original point base or prediction provenance differs")
        case["base_array_hashes"] = {str((base_manifest.parent / a["file"]).relative_to(ROOT).as_posix()): a["sha256"]
            for a in base["arrays"].values()}
        cases.append(case)
    return dict(version=VERSION, method=copy.deepcopy(old_plan["method"]), method_sha256=old_plan["method_sha256"],
        maximum_iterations=32, cases=cases, process_res=old_plan["process_res"], truths=copy.deepcopy(old_plan["truths"]),
        reference_rows=copy.deepcopy(old["rows"]), reference_row_hashes={str(row_key(r)): canonical_hash(r) for r in old["rows"]},
        direct_input_hashes=hashes, pipeline_source_hashes=pipeline_hashes,
        source_identities=dict(run_id=SOURCE.name, plan_sha256=SOURCE_PLAN_SHA256, normal_sha256=SOURCE_NORMAL_SHA256),
        association_version=fixed.VERSION, association_policy=fixed.POLICY, physical_identity_equivalence_claimed=False,
        strategy="new_fixed_point_candidate_generator_with_original_fullpool_readout_context",
        changed_input_policy="fresh_common_admission_and_selected_seed_coordinates",
        incomplete_normalization_policy="retain_sources_and_block_identity_publication_separately_from_search_complete",
        gt_read=False)


def _value(row):
    return dict(native_state=row["native_state"], state=row["native_source_state"], segments=row["native_segments"])


def _same(row, value):
    return row["native_state"] == value["native_state"] and row["native_source_state"] == value["state"] \
        and canonical_hash(row["native_segments"]) == canonical_hash(value["segments"])


def _dependency(row, case, plan):
    pre, graph = row["pre_admission_graph"], row["pre_unified_graph"]
    require(canonical_hash(row) == plan["reference_row_hashes"][str(row_key(row))]
        and row["base_snapshot_id"] == case["base_snapshot_id"]
        and row["context_sha256"] == pre["chain_context_sha256"] == case["context_sha256"]
        and pre["voxel_size"] == case["camera_span_m"] * row["fraction"]
        and pre.get("origin", [0., 0., 0.]) == [0., 0., 0.]
        and row["pre_admission_sha256"] == canonical_hash(pre)
        and row["unified_input_binding"]["pre_admission_graph_sha256"] == canonical_hash(pre)
        and row["unified_input_binding"]["parent_graph_sha256"] == canonical_hash(graph),
        "Historical common dependency changed")
    return dict(row_key=list(row_key(row)), base_snapshot_id=case["base_snapshot_id"],
        base_array_hashes=case["base_array_hashes"], context_sha256=case["context_sha256"],
        context_file_sha256=plan["direct_input_hashes"][case["context_path"]],
        raw_file_sha256=plan["direct_input_hashes"][case["raw_path"]],
        cameras_sha256=case["cameras_sha256"], readout_evidence_sha256=case["readout_evidence_sha256"],
        voxel_size=pre["voxel_size"], origin=[0., 0., 0.], native_input=_value(row),
        pipeline_source_hashes=plan["pipeline_source_hashes"])


def gated_identity(bundle, views, observations, anchors, normalization_complete):
    """Unknown fixed-point sources cannot disappear through downstream dedup."""
    value = native.identity.select_stroke_identity(bundle, views, observations, anchors)
    value["assignment_normalization_complete"] = bool(normalization_complete)
    if not normalization_complete:
        value["pre_normalization_gate_decision"] = {k: copy.deepcopy(value[k]) for k in
            ("state", "reason", "selected_ordinal", "segments")}
        value.update(state="unresolved", reason="assignment_normalization_incomplete", selected_ordinal=None,
            segments=np.empty((0, 2, 3)))
    return value


def prepare_snapshot(run, plan, case, *, counts=None):
    counts = Counter() if counts is None else counts
    started, stages, errors, rows, inputs, cached_keys, receipts = time.perf_counter(), {}, {}, [], {}, [], []
    folder = Path(run) / "cases" / case["case_id"]
    folder.mkdir(parents=True, exist_ok=False)
    reference = [r for r in plan["reference_rows"] if r["case_id"] == case["case_id"]]
    require(len(reference) == 12, "Twelve reference rows per case required")
    values, dependencies, adapter, recovery = {}, {}, None, None
    binding = dict(base_path=case["base_path"], base_snapshot_id=case["base_snapshot_id"],
        context_path=case["context_path"], context_sha256=case["context_sha256"],
        evidence_sha256=case["readout_evidence_sha256"], cameras_sha256=case["cameras_sha256"],
        readout_family=dict(kind="original_full_pool", raw_path=case["raw_path"], context_path=case["context_path"]),
        native_proposal_family=dict(kind="retained_assignment_fixed_point", source_path=case["native_path"],
            source_file_sha256=plan["direct_input_hashes"][case["native_path"]], family_receipts=case["families"]))
    stage, before = "normal_input_verification", time.perf_counter()
    try:
        bound = common.BoundInputs(plan["direct_input_hashes"], counts)
        for path, sha in plan["pipeline_source_hashes"].items():
            require(digest(ROOT / path) == sha, "Original common source changed: " + path)
        raw, old_native, saved = [bound.load(case[k]) for k in ("raw_path", "native_path", "context_path")]
        require(raw["state"] == "complete" and raw["gt_read_during_inference"] is False
            and canonical_hash(raw["frames"]) == case["readout_evidence_sha256"], "Bound normal raw input differs")
        frames = copy.deepcopy(raw["frames"])
        for frame, receipt in zip(frames, case["families"]):
            family = bound.load(receipt["path"])["family"]
            require(frame["view_id"] == receipt["view_id"] and family["family_source_accounting_complete"],
                "Original image family accounting or order differs")
            frame.update(pool=family["pool"], pool_sha256=canonical_hash(family["pool"]),
                full_pool_count=len(family["pool"]["candidates"]),
                retained_pool_count=min(plan["method"]["candidate_cap"], len(family["pool"]["candidates"])))
        require(canonical_hash(frames) == case["native_evidence_sha256"], "Original hybrid evidence differs")
        views = pipeline.native_views(frames, old_native["cameras"], plan["method"])
        observations = [f["observations"] for f in frames]
        for row in reference:
            dependencies[row_key(row)] = _dependency(row, case, plan)
        stages[stage] = time.perf_counter() - before
        stage, before = "assignment_fixed_point", time.perf_counter()
        method = plan["method"]
        refinement = fixed.refine_association(old_native["result"]["association"], views,
            method["association_common"], method["extent"], maximum_iterations=plan["maximum_iterations"])
        counts["association_fixed_point_calls"] += 1
        for key, value in refinement["counts"].items():
            if isinstance(value, int):
                counts["assignment_" + key] += value
        write(folder / "assignment-refinement.json", native.finite._export_diagnostics(dict(
            refinement=refinement, source_binding=binding, gt_read=False)))
        stages[stage] = time.perf_counter() - before
        stage, before = "cylinder_finite_identity", time.perf_counter()
        base = refinement["association"]
        cylinder = native.select_supported_cylinders(base, views, observations, method["extent"], method["cylinder_screen"])
        counts["native_cylinder_calls"] += 1
        arms, bundles = {}, {}
        for arm, proposals in (("baseline", base), ("cylinder_support", cylinder)):
            bundle = native.foreground.build_anchor_proposals(proposals, views, observations, method["extent"],
                method["cylinder_screen"] if arm == "cylinder_support" else None)
            counts["finite_proposals"] += len(bundle["proposals"])
            arms[arm] = gated_identity(bundle, views, observations, case["anchors"], refinement["normalization_complete"])
            bundles[arm] = bundle
            counts["native_identity_calls"] += 1
        write(folder / "native.json", native.finite._export_diagnostics(dict(arms=arms, association=base,
            cylinder=cylinder, bundles=bundles, source_binding=binding, gt_read=False,
            physical_uniqueness_claimed=False, downstream_cylinder_trim_fixed_point_claimed=False)))
        binding["native_proposal_family"].update(result_path=g2.relative(folder / "native.json"),
            result_sha256=digest(folder / "native.json"), normalization_complete=refinement["normalization_complete"])
        for arm in ARMS:
            old = [r for r in reference if r["variant"] == arm]
            require(len(old) == 2 and _value(old[0]) == _value(old[1]), "Original native inputs differ across scales")
            values[arm] = dict(native_state="complete", state=arms[arm]["state"], segments=arms[arm]["segments"]) \
                if arm in arms else _value(old[0])
        stages[stage] = time.perf_counter() - before
        stage, before = "original_readout_context", time.perf_counter()
        affected = any(not _same(r, values[r["variant"]]) for r in reference)
        if affected:
            context = original.restore_context(raw, dict(cameras=old_native["cameras"]), saved)
            context["raw_frames"] = raw["frames"]
            counts["original_context_restores"] += 1
            old_baseline = next(r for r in reference if r["variant"] == "baseline")
            if not _same(old_baseline, values["baseline"]):
                boundary = g2.method.refine_boundary(np.asarray(values["baseline"]["segments"], float).reshape(-1, 2, 3), context)
                counts["boundary_refinement_calls"] += 1
                values["baseline_boundary"] = dict(native_state="complete", state=boundary["state"], segments=boundary["segments"])
                write(folder / "boundary.json", dict(result=boundary, source_binding=binding, gt_read=False))
            base_points = point.compose(ROOT / case["base_path"])
            require(base_points["base_snapshot_id"] == case["base_snapshot_id"], "Composed point base differs")
            counts["base_snapshot_loads"] += 1
            adapter = g2.BracketedOccupancyReadout(base_points["points"], context)
            recovery = common.FreshSeeds(folder, binding, context, adapter, counts)
            counts["reader_initialization_calls"] += 1
        else:
            for path, sha in case["base_array_hashes"].items():
                require(digest(ROOT / path) == sha, "Original cached base array changed: " + path)
        counts["base_array_hash_checks"] += len(case["base_array_hashes"])
        stages[stage] = time.perf_counter() - before
        write(folder / "native-inputs.json", dict(arms=values, source_binding=binding, gt_read=False))
    except Exception as error:
        errors.update(snapshot=repr(error), stage=stage)
        stages[stage] = time.perf_counter() - before
    for old in reference:
        key = row_key(old)
        if not errors and _same(old, values[old["variant"]]):
            rows.append(copy.deepcopy(old))
            cached_keys.append(key)
            dependency = dependencies[key]
            receipts.append(dict(row_key=list(key), reference_row_sha256=canonical_hash(old),
                common_dependency_sha256=canonical_hash(dependency), common_dependency=dependency,
                source_binding=binding, current_native_input=values[old["variant"]],
                record_kept_verbatim=True, historical_receipts_relabelled=False))
            counts["cached_complete_rows"] += 1
            continue
        row = {k: copy.deepcopy(old[k]) for k in ("cohort", "case_id", "process_res", "variant", "fraction", "kind")}
        row.update(error=None, admission_error=None, base_snapshot_id=case["base_snapshot_id"],
            context_sha256=case["context_sha256"], gt_read=False, seed_recovery=None, cached_readout=False,
            native_state="error", native_source_state="unavailable", native_segments=[])
        try:
            require(not errors, "Snapshot preparation failed: " + str(errors))
            value = values[row["variant"]]
            row.update(native_state=value["native_state"], native_source_state=value["state"], native_segments=value["segments"])
            require(adapter is not None and recovery is not None, "Changed native requires original-context reader")
            before = time.perf_counter()
            counts["common_readout_calls"] += 1
            pre = common.compact(adapter(np.asarray(value["segments"], float).reshape(-1, 2, 3),
                dict(voxel_size=case["camera_span_m"] * row["fraction"], origin=[0., 0., 0.])))
            graph = common.admission.admit_graph(pre, context)
            counts["quantized_admission_calls"] += 1
            branch = common.unified.route(graph, pre)
            seeds, actual, local = None, None, None
            if branch != "passthrough":
                seeds, actual, local, row["seed_recovery"] = recovery.recover(row, pre if branch == "rejected_seed" else graph)
            frozen = common.unified.input_binding(graph, pre, seeds, actual, local)
            row.update(pre_admission_graph=pre, pre_admission_sha256=canonical_hash(pre), pre_unified_graph=graph,
                graph=graph, quantized_graph_sha256=canonical_hash(graph), unified_route=branch,
                unified_input_binding=frozen, reader_elapsed_seconds=time.perf_counter() - before)
            inputs[key] = dict(binding=frozen, pre_admission_graph=pre, seed_points=seeds, actual_points=actual, local_context=local)
        except Exception as error:
            row.update(error=repr(error), graph=dict(state="error", reason=repr(error), segments=[]))
            counts["preparation_failed_rows"] += 1
        rows.append(row)
    write(folder / "stage-receipt.json", dict(case_id=case["case_id"], source_binding=binding,
        cache_receipts=receipts, errors=errors, stage_elapsed_seconds=stages, gt_read=False,
        host_patch_materialized=False, unchanged_complete_rows=len(cached_keys), new_common_rows=len(inputs)))
    return dict(rows=rows, inputs=inputs, cached_keys=cached_keys, cache_receipts=receipts, errors=errors,
        stage_elapsed_seconds=stages, elapsed_seconds=time.perf_counter() - started)
