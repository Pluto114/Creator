"""Fresh same-input fixed parent and source-aware strategy for a new RGB case."""

import copy
import time
from collections import Counter

import g2_dual_family_pipeline as original
import g2_hybrid_common_inputs as common
import numpy as np
from creator_eval import rod_source_aware_pipeline as native_flow
from creator_eval.rgb_stroke_chain_support import build_context
from g2_joint_raw_stage_v2 import export_diagnostics

ROOT, point, rgb = original.ROOT, original.point, original.rgb
write, digest, canonical_hash = original.write, original.digest, original.canonical_hash
ARMS, SCALES = original.ARMS, original.SCALES
VERSION = "source-aware-rgb-gap-pipeline-1"
fresh_rgb = original.fresh_rgb


def value(record):
    return dict(state=record["state"], segments=copy.deepcopy(record["segments"]))


def same(first, second):
    return canonical_hash(value(first)) == canonical_hash(value(second))


def persist(bundle, base, frames, track, arm, selected, source_path, policy_hash):
    segments = np.asarray(selected["segments"], float).reshape(-1, 2, 3)
    name = track + "-" + arm
    evidence = [dict(decision="accept", line_ids=[f"line-{i:04d}" for i in range(len(segments))],
        suppression_range=None, view_ids=[f["frame_id"] for f in frames], source_sha256=digest(source_path),
        note="Fresh same-case source-aware experiment; producer track=" + track)] if len(segments) else []
    patch_dir = bundle / ("patch-" + name)
    patch_id = point.write_patch(patch_dir, bundle / "base", segments, np.empty((0, 3), np.uint32),
        selection_sha256=canonical_hash(frames), method=dict(id=name, version=VERSION, config_sha256=policy_hash, seed=0),
        evidence=evidence, unresolved=selected.get("rejection_reasons", [selected["reason"]] if selected.get("reason") else []))
    paths = {}
    for enabled, label in ((True, "enabled"), (False, "withdrawn")):
        path = bundle / f"{name}-{label}.json"
        point.write_candidate_view(path, bundle / "base", patch_dir, enabled=enabled)
        point.validate_candidate(base, point.open_candidate_view(path), segments, enabled=enabled)
        paths[label + "_path"] = path.relative_to(ROOT).as_posix()
    return dict(track=track, method=arm, patch_id=patch_id, source_state=selected["state"],
        native_segments=segments, base_bytes_preserved=True, withdrawn_bytes_equal=True,
        saved_views_reopened=True, **paths)


def fresh_row(case, plan, arm, fraction, selected, base, context, span, adapter, recovery, counts, track):
    row = dict(case_id=case["case_id"], kind=case["kind"], cohort=case["cohort"],
        process_res=plan["process_res"], variant=arm, fraction=fraction, native_state="complete",
        native_source_state=selected["state"], native_segments=copy.deepcopy(selected["segments"]),
        base_snapshot_id=base["base_snapshot_id"], context_sha256=context["sha256"],
        error=None, gt_read=False, seed_recovery=None)
    started = time.perf_counter()
    try:
        counts[track + "_common_readout_calls"] += 1
        pre = common.compact(adapter(np.asarray(selected["segments"], float).reshape(-1, 2, 3),
            dict(voxel_size=span * fraction, origin=[0., 0., 0.])))
        graph = common.admission.admit_graph(pre, context)
        counts[track + "_quantized_admission_calls"] += 1
        branch = common.unified.route(graph, pre)
        seeds, actual, local = None, None, None
        if branch != "passthrough":
            seeds, actual, local, row["seed_recovery"] = recovery.recover(row, pre if branch == "rejected_seed" else graph)
        frozen = common.unified.input_binding(graph, pre, seeds, actual, local)
        row.update(pre_admission_graph=pre, pre_admission_sha256=canonical_hash(pre),
            pre_unified_graph=graph, quantized_graph_sha256=canonical_hash(graph),
            unified_route=branch, unified_input_binding=frozen)
        counts[track + "_unified_calls"] += 1
        counts[track + "_unified_" + branch] += 1
        row["graph"] = common.unified.refine_graph(graph, binding=frozen, pre_admission_graph=pre,
            seed_points=seeds, actual_points=actual, local_context=local)
        receipt = row["graph"].get("live_seed_axis", row["graph"].get("rejected_seed_axis", {}))
        counts[track + "_common_seed_axis_fit_calls"] += receipt.get("seed_axis_fit_calls", 0)
    except Exception as error:
        row.update(error=repr(error), graph=dict(state="error", reason=repr(error), segments=[]))
    row["reader_elapsed_seconds"] = time.perf_counter() - started
    return row


def assemble_rows(case, plan, parent, chosen, base, context, span, adapter, recovery, counts, binding):
    """Read the fresh parent once and keep failures separate from qualification."""
    parent_rows = [fresh_row(case, plan, arm, fraction, parent[arm], base, context, span,
        adapter, recovery, counts, "parent") for arm in ARMS for fraction in SCALES]
    parent_failed = any(r["error"] is not None or r["graph"]["state"] != "complete" for r in parent_rows)
    rows, reuses = [], []
    for prior in parent_rows:
        arm = prior["variant"]
        if parent_failed:
            row = {key: copy.deepcopy(prior[key]) for key in ("case_id", "kind", "cohort", "process_res", "variant", "fraction")}
            row.update(error="Same-case parent computation failed; no strategy substitution", native_state="error",
                native_source_state="unavailable", native_segments=[], gt_read=False,
                graph=dict(state="error", reason="parent_computation_failed", segments=[]))
            rows.append(row)
            continue
        if same(parent[arm], chosen[arm]):
            rows.append(copy.deepcopy(prior))
            counts["strategy_same_batch_full_row_reuses"] += 1
            reuses.append(dict(row_key=[case["case_id"], arm, prior["fraction"]],
                parent_row_sha256=canonical_hash(prior), native_input_sha256=canonical_hash(value(chosen[arm])),
                base_snapshot_id=base["base_snapshot_id"], context_sha256=context["sha256"],
                common_dependency_sha256=canonical_hash(dict(native=value(chosen[arm]), binding=binding,
                    voxel_size=span * prior["fraction"], origin=[0., 0., 0.])),
                source_binding=binding, whole_record_unchanged=True, historical_cache=False))
        else:
            rows.append(fresh_row(case, plan, arm, prior["fraction"], chosen[arm], base, context, span,
                adapter, recovery, counts, "strategy"))
    counts["parent_failed_rows"] = sum(r["error"] is not None or r["graph"]["state"] != "complete" for r in parent_rows)
    counts["strategy_failed_rows"] = sum(r["error"] is not None or r["graph"]["state"] != "complete" for r in rows)
    counts["failed_rows"] = counts["parent_failed_rows"] + counts["strategy_failed_rows"]
    return dict(parent_rows=parent_rows, rows=rows, reuses=reuses, parent_failed=parent_failed)


def integrate(folder, case, source, plan, report):
    """Produce both complete 12-row tracks from this case, never historical rows."""
    started, counts, stages = time.perf_counter(), Counter(), {}
    method, anchors = plan["method"], plan["anchors"][case["case_id"]]
    with np.load(folder / "depth/prediction.npz", allow_pickle=False) as prediction:
        depth = prediction["depth"].copy()
        arrays = {name: original.upstream.array_hash(prediction[name]) for name in prediction.files}
        k, extrinsics, cameras = point.exported_cameras(prediction, source["cameras"], case["frames"][0]["size_wh"])
    before = time.perf_counter()
    frames, family_receipts = original.hybrid_frames(folder, source["frames"], method, counts)
    stages["hybrid_image_families"] = time.perf_counter() - before
    before = time.perf_counter()
    views = original.native_views(frames, cameras, method)
    flow = native_flow.build_native_flow(views, [f["observations"] for f in frames], anchors,
        method, maximum_iterations=32)
    counts.update(flow["counts"])
    native_path = folder / "native-flow.json"
    write(native_path, export_diagnostics(dict(result=flow, cameras=cameras, family_receipts=family_receipts,
        native_evidence_sha256=canonical_hash(frames), readout_evidence_sha256=canonical_hash(source["frames"]),
        prediction_sha256=report["prediction_sha256"], gt_read=False)))
    stages["native_flow"] = time.perf_counter() - before
    points, ids = point.materialize(depth, k, extrinsics)
    roundtrip = point.source_roundtrip(points, ids, depth, k, extrinsics)
    frame_ids = [dict(frame_id=f["view_id"], image_sha256=f["rgb_sha256"],
        prediction_size_wh=[depth.shape[2], depth.shape[1]]) for f in case["frames"]]
    bundle = folder / "bundle"
    point.write_snapshot(bundle / "base", points, ids, frames=frame_ids,
        world_frame_id="fixture-conditioned-prediction:" + report["prediction_sha256"], length_unit="meter",
        source_prediction_sha256=report["prediction_sha256"], point_policy="All finite positive fresh depth pixels; no suppression")
    base, span = point.compose(bundle / "base"), point.camera_span(extrinsics)
    counts["fresh_base_snapshots"] += 1
    parent = {arm: value(arm_value) for arm, arm_value in flow["parent"]["arms"].items()}
    chosen = {arm: value(arm_value) for arm, arm_value in flow["chosen"]["arms"].items()}
    before = time.perf_counter()
    votes = point.support_votes(points, point.support_views(source["frames"], cameras), point.POLICY)
    mask = votes >= point.POLICY["minimum_views"]
    control_paths = {}
    for fit in point.controls.fit_controls(points, ids, span, mask):
        common.require(fit["state"] == "complete" and fit["gt_read"] is False
            and fit["input_support_count"] == int(mask.sum()), "Fresh depth control failed")
        path = folder / (fit["method"] + "-fit.json")
        write(path, fit)
        control_paths[fit["method"]] = path
        parent[fit["method"]] = dict(state=fit["outcome"], segments=fit["segments"], reason=fit["reason"])
        chosen[fit["method"]] = copy.deepcopy(parent[fit["method"]])
        counts["depth_control_fits"] += 1
    stages["depth_controls"] = time.perf_counter() - before
    before = time.perf_counter()
    context = build_context(source["frames"], cameras, anchors)
    context["raw_frames"] = source["frames"]
    counts["readout_context_builds"] += 1
    common.require(context["association"]["search_complete"] and not context["association"]["fallback_to_raw_union"],
        "Complete original full-pool readout search required")
    binding = dict(base_path=(bundle / "base").relative_to(ROOT).as_posix(), base_snapshot_id=base["base_snapshot_id"],
        context_path=(folder / "context.json").relative_to(ROOT).as_posix(), context_sha256=context["sha256"],
        evidence_sha256=canonical_hash(source["frames"]), cameras_sha256=canonical_hash(cameras),
        readout_family=dict(kind="fresh_original_full_pool", evidence_sha256=canonical_hash(source["frames"])),
        native_flow=dict(path=native_path.relative_to(ROOT).as_posix(), sha256=digest(native_path),
            input_sha256=flow["input_binding"]["input_sha256"]),
        case_route=flow["route"], chosen_native_producer=flow["chosen"]["producer"],
        parent_producer="fresh_same_case_fixed_point", historical_parent_rows_used=False)
    write(folder / "context.json", dict(sha256=context["sha256"], association=context["association"],
        source_binding=binding, gt_read=False))
    parent["baseline_boundary"] = common.g2.method.refine_boundary(
        np.asarray(parent["baseline"]["segments"], float).reshape(-1, 2, 3), context)
    counts["parent_boundary_calls"] += 1
    if same(parent["baseline"], chosen["baseline"]):
        chosen["baseline_boundary"] = copy.deepcopy(parent["baseline_boundary"])
        counts["strategy_boundary_exact_reuses"] += 1
    else:
        chosen["baseline_boundary"] = common.g2.method.refine_boundary(
            np.asarray(chosen["baseline"]["segments"], float).reshape(-1, 2, 3), context)
        counts["strategy_boundary_calls"] += 1
    write(folder / "boundary.json", dict(parent=parent["baseline_boundary"], strategy=chosen["baseline_boundary"],
        source_binding=binding, gt_read=False))
    parent["base"] = dict(state="base", segments=np.empty((0, 2, 3)))
    chosen["base"] = copy.deepcopy(parent["base"])
    stages["context_and_boundary"] = time.perf_counter() - before
    write(folder / "native-inputs.json", dict(parent=parent, strategy=chosen, source_binding=binding, gt_read=False))
    patches = []
    for track, values in (("parent", parent), ("strategy", chosen)):
        for arm in ARMS[1:]:
            path = control_paths.get(arm, folder / "boundary.json" if arm == "baseline_boundary" else native_path)
            patches.append(persist(bundle, base, frame_ids, track, arm, values[arm], path,
                canonical_hash(dict(method=method, native_version=native_flow.VERSION, track=track,
                    boundary_policy=common.g2.method.POLICY, controls=point.controls.DEFAULTS))))
            counts["saved_patch_records"] += 1
    adapter = common.g2.BracketedOccupancyReadout(base["points"], context)
    recovery = common.FreshSeeds(folder, binding, context, adapter, counts)
    counts["common_reader_initializations"] += 1
    assembled = assemble_rows(case, plan, parent, chosen, base, context, span, adapter, recovery, counts, binding)
    parent_rows, rows, reuses = (assembled[name] for name in ("parent_rows", "rows", "reuses"))
    write(folder / "parent-rows.json", dict(rows=parent_rows, source_binding=binding, gt_read=False))
    write(folder / "integration.json", dict(patches=patches, counts=dict(counts), source_binding=binding,
        case_route="error" if assembled["parent_failed"] else flow["route"], qualified_case_route=flow["route"],
        same_batch_reuse_receipts=reuses, full_point_count=len(points), roundtrip=roundtrip,
        points_sha256=original.upstream.array_hash(points), point_ids_sha256=original.upstream.array_hash(ids),
        prediction_array_sha256=arrays, camera_span_m=span, stage_elapsed_seconds=stages,
        elapsed_seconds=time.perf_counter() - started, gt_read=False, base_bytes_preserved=True,
        withdrawn_bytes_equal=True, saved_views_reopened=True, historical_parent_rows_used=False))
    return dict(parent_rows=parent_rows, rows=rows)
