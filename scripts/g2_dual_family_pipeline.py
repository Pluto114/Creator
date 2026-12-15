"""Fresh calibrated images/depth to separately bound native and readout families."""

import copy
import time
from collections import Counter

import g2_hybrid_common_inputs as common
import numpy as np
import run_g1_end_to_end as upstream
import run_g2_self_consistent_pool as native
from creator_eval import rod_hybrid_pool as hybrid
from creator_eval import rod_self_consistent_pool as fixed
from creator_eval.rgb_stroke_chain_support import build_context

ROOT, rgb, point = upstream.ROOT, upstream.rgb, upstream.point
write, digest, canonical_hash = rgb.write, rgb.digest, rgb.canonical_hash
ARMS = ("base", "baseline", "cylinder_support", *point.controls.METHODS, "baseline_boundary")
SCALES = (.0025, .005)
VERSION = "dual-family-fresh-pipeline-1"


def fresh_rgb(case, cad, method):
    """Only calibration/extraction here; native runs once with exported cameras."""
    started = time.perf_counter()
    images = rgb.load_images(case)
    detections = [dict(view_id=f["view_id"], size_wh=f["size_wh"], rgb_sha256=f["rgb_sha256"],
        state="complete", detection=rgb.detect_markers(image, cad)) for f, image in zip(case["frames"], images)]
    calibration = rgb.calibrate_case(detections, cad)
    point.camera_inputs(calibration["cameras"])
    frames = rgb.extract_fixture_narrow_evidence(case["frames"], images, method)
    return dict(case_id=case["case_id"], state="complete", errors=[], frames=frames,
        cameras=calibration["cameras"], calibration=calibration, input_case_sha256=canonical_hash(case),
        method_sha256=canonical_hash(method), gt_read_during_inference=False,
        elapsed_seconds=time.perf_counter()-started, native_reconstruction_calls=0)


def hybrid_frames(folder, frames, method, counts):
    output = copy.deepcopy(frames)
    receipts = []
    for index, (frame, target) in enumerate(zip(frames, output)):
        result = fixed.refine_pool(frame["pool"], frame["observations"], method["image_hypotheses"], maximum_iterations=32)
        counts["image_fixed_point_calls"] += 1
        counts["image_tls_calls"] += result["counts"]["tls_calls"]
        family = hybrid.build_hybrid_pool(result, frame["pool"], frame["observations"], method["image_hypotheses"])
        counts["hybrid_family_calls"] += 1
        for key, value in family["counts"].items():
            counts["family_"+key] += value
        path = folder / f"hybrid-family-{index}.json"
        write(path, dict(refinement=result, family=family, gt_read=False))
        target.update(pool=family["pool"], pool_sha256=canonical_hash(family["pool"]),
            full_pool_count=len(family["pool"]["candidates"]),
            retained_pool_count=min(method["candidate_cap"], len(family["pool"]["candidates"])))
        receipts.append(dict(view_id=frame["view_id"], path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
            family_source_accounting_complete=family["family_source_accounting_complete"],
            normalization_complete=family["normalization_complete"]))
    return output, receipts


def native_views(frames, cameras, method):
    point.camera_inputs(cameras)
    common.require(len(frames) == len(cameras) == 5 and
        [f["view_id"] for f in frames] == [c["view_id"] for c in cameras], "Ordered calibrated views required")
    common.require(all(canonical_hash(f["observations"]) == f["observation_sha256"] and
        canonical_hash(f["pool"]) == f["pool_sha256"] for f in frames), "Bound native image evidence required")
    return [dict(view_id=f["view_id"], rgb_sha256=f["rgb_sha256"], size_wh=f["size_wh"],
        K_index=c["K_index"], world_to_camera_cv=c["world_to_camera_cv"],
        y_range=[f["guide_xyxy"][0][1], f["guide_xyxy"][1][1]],
        candidates=f["pool"]["candidates"][:method["candidate_cap"]]) for f, c in zip(frames, cameras)]


def native_proposals(frames, cameras, anchors, method, counts):
    views = native_views(frames, cameras, method)
    observations = [f["observations"] for f in frames]
    counts["native_association_calls"] += 1
    base = native.association.associate_all_assignments(views, method["association_common"])
    common.require(base["search_complete"], "Actual retained cap search must complete")
    cylinder = native.select_supported_cylinders(base, views, observations, method["extent"], method["cylinder_screen"])
    counts["native_cylinder_calls"] += 1
    common.require(cylinder["search_complete"], "Actual cylinder search must complete")
    arms, bundles = {}, {}
    for arm, proposals in (("baseline", base), ("cylinder_support", cylinder)):
        bundle = native.foreground.build_anchor_proposals(proposals, views, observations,
            method["extent"], method["cylinder_screen"] if arm == "cylinder_support" else None)
        counts["finite_proposals"] += len(bundle["proposals"])
        arms[arm] = native.identity.select_stroke_identity(bundle, views, observations, anchors)
        bundles[arm] = bundle
        counts["native_identity_calls"] += 1
        common.require(arms[arm]["state"] == "accepted" or len(arms[arm]["segments"]) == 0,
            "Nonaccepted identity cannot emit geometry")
    return dict(arms=arms, association=base, cylinder=cylinder, bundles=bundles,
        scope=hybrid.POLICY["native_scope"], gt_read=False)


def persist(bundle, base, frames, name, value, source_path, method_hash):
    segments = np.asarray(value["segments"], float).reshape(-1, 2, 3)
    reasons = value.get("rejection_reasons", [value["reason"]] if value.get("reason") else [])
    evidence = [dict(decision="accept", line_ids=[f"line-{i:04d}" for i in range(len(segments))],
        suppression_range=None, view_ids=[f["frame_id"] for f in frames], source_sha256=digest(source_path),
        note="Fresh dual-family native geometry in exact exported prediction camera coordinates")] if len(segments) else []
    patch_dir = bundle / ("patch-" + name)
    patch_id = point.write_patch(patch_dir, bundle / "base", segments, np.empty((0, 3), np.uint32),
        selection_sha256=canonical_hash(frames), method=dict(id=name, version=VERSION, config_sha256=method_hash, seed=0),
        evidence=evidence, unresolved=reasons)
    paths = {}
    for enabled, state in ((True, "enabled"), (False, "withdrawn")):
        path = bundle / f"{name}-{state}.json"
        point.write_candidate_view(path, bundle / "base", patch_dir, enabled=enabled)
        point.validate_candidate(base, point.open_candidate_view(path), segments, enabled=enabled)
        paths[state+"_path"] = path.relative_to(ROOT).as_posix()
    return dict(method=name, patch_id=patch_id, source_state=value["state"], native_segments=segments,
        base_bytes_preserved=True, withdrawn_bytes_equal=True, saved_views_reopened=True, **paths)


def integrate(folder, case, source, plan, report):
    started, counts, stages = time.perf_counter(), Counter(), {}
    method, anchors = plan["method"], plan["anchors"][case["case_id"]]
    with np.load(folder / "depth/prediction.npz", allow_pickle=False) as prediction:
        depth = prediction["depth"].copy()
        array_hashes = {name: upstream.array_hash(prediction[name]) for name in prediction.files}
        k, extrinsics, cameras = point.exported_cameras(prediction, source["cameras"], case["frames"][0]["size_wh"])
    before = time.perf_counter()
    frames, receipts = hybrid_frames(folder, source["frames"], method, counts)
    stages["hybrid_image_families"] = time.perf_counter()-before
    before = time.perf_counter()
    reconstructed = native_proposals(frames, cameras, anchors, method, counts)
    write(folder / "native.json", native.finite._export_diagnostics(dict(result=reconstructed, cameras=cameras, family_receipts=receipts,
        native_evidence_sha256=canonical_hash(frames), readout_evidence_sha256=canonical_hash(source["frames"]),
        prediction_sha256=report["prediction_sha256"], gt_read=False)))
    stages["native"] = time.perf_counter()-before
    points, ids = point.materialize(depth, k, extrinsics)
    roundtrip = point.source_roundtrip(points, ids, depth, k, extrinsics)
    frame_ids = [dict(frame_id=f["view_id"], image_sha256=f["rgb_sha256"],
        prediction_size_wh=[depth.shape[2], depth.shape[1]]) for f in case["frames"]]
    bundle = folder / "bundle"
    point.write_snapshot(bundle / "base", points, ids, frames=frame_ids,
        world_frame_id="fixture-conditioned-prediction:"+report["prediction_sha256"], length_unit="meter",
        source_prediction_sha256=report["prediction_sha256"], point_policy="All finite positive fresh depth pixels; no suppression")
    base, span = point.compose(bundle / "base"), point.camera_span(extrinsics)
    values = dict(reconstructed["arms"])
    paths = {arm: folder / "native.json" for arm in values}
    before = time.perf_counter()
    votes = point.support_votes(points, point.support_views(source["frames"], cameras), point.POLICY)
    mask = votes >= point.POLICY["minimum_views"]
    for fit in point.controls.fit_controls(points, ids, span, mask):
        common.require(fit["state"] == "complete" and fit["gt_read"] is False
            and fit["input_support_count"] == int(mask.sum()), "Fresh depth control failed")
        path = folder / (fit["method"]+"-fit.json")
        write(path, fit)
        values[fit["method"]] = dict(state=fit["outcome"], segments=fit["segments"], reason=fit["reason"])
        paths[fit["method"]] = path
        counts["depth_control_fits"] += 1
    stages["depth_controls"] = time.perf_counter()-before
    before = time.perf_counter()
    context = build_context(source["frames"], cameras, anchors)
    context["raw_frames"] = source["frames"]
    counts["readout_context_builds"] += 1
    common.require(context["association"]["search_complete"] and not context["association"]["fallback_to_raw_union"],
        "Complete original readout-family search required")
    binding = dict(base_path=(bundle / "base").relative_to(ROOT).as_posix(), base_snapshot_id=base["base_snapshot_id"],
        context_path=(folder / "context.json").relative_to(ROOT).as_posix(), context_sha256=context["sha256"],
        evidence_sha256=canonical_hash(source["frames"]), cameras_sha256=canonical_hash(cameras),
        readout_family=dict(kind="fresh_original_pool", evidence_sha256=canonical_hash(source["frames"])),
        native_proposal_family=dict(kind="fresh_hybrid_pool", evidence_sha256=canonical_hash(frames), receipts=receipts))
    write(folder / "context.json", dict(sha256=context["sha256"], association=context["association"], source_binding=binding, gt_read=False))
    boundary = common.g2.method.refine_boundary(np.asarray(values["baseline"]["segments"], float).reshape(-1, 2, 3), context)
    counts["boundary_calls"] += 1
    values["baseline_boundary"], paths["baseline_boundary"] = boundary, folder / "boundary.json"
    write(folder / "boundary.json", dict(result=boundary, source_binding=binding, gt_read=False))
    stages["context_and_boundary"] = time.perf_counter()-before
    patches = {}
    for arm in ARMS[1:]:
        settings = point.controls.DEFAULTS if arm in point.controls.METHODS else dict(
            method=method, family_policy=hybrid.POLICY, identity_policy=native.identity.POLICY,
            boundary_policy=common.g2.method.POLICY)
        patches[arm] = persist(bundle, base, frame_ids, arm, values[arm], paths[arm], canonical_hash(settings))
    adapter = common.g2.BracketedOccupancyReadout(base["points"], context)
    recovery = common.FreshSeeds(folder, binding, context, adapter, counts)
    rows = []
    for arm in ARMS:
        segments = np.empty((0, 2, 3)) if arm == "base" else point.open_candidate_view(ROOT / patches[arm]["enabled_path"])["segments"]
        for fraction in SCALES:
            before = time.perf_counter()
            row = dict(case_id=case["case_id"], kind=case["kind"], cohort=case["kind"], process_res=plan["process_res"],
                variant=arm, fraction=fraction, native_state="complete", native_segments=segments,
                native_source_state="base" if arm == "base" else values[arm]["state"], base_snapshot_id=base["base_snapshot_id"],
                context_sha256=context["sha256"], error=None, gt_read=False, seed_recovery=None)
            try:
                counts["common_readout_calls"] += 1
                pre = common.compact(adapter(segments, dict(voxel_size=span*fraction, origin=[0., 0., 0.])))
                graph = common.admission.admit_graph(pre, context)
                counts["quantized_admission_calls"] += 1
                branch = common.unified.route(graph, pre)
                seeds, actual, local = None, None, None
                if branch != "passthrough":
                    seeds, actual, local, row["seed_recovery"] = recovery.recover(row, pre if branch == "rejected_seed" else graph)
                frozen = common.unified.input_binding(graph, pre, seeds, actual, local)
                row.update(pre_admission_graph=pre, pre_admission_sha256=canonical_hash(pre), pre_unified_graph=graph,
                    unified_route=branch, unified_input_binding=frozen)
                counts["unified_calls"] += 1
                counts["unified_"+branch] += 1
                row["graph"] = common.unified.refine_graph(graph, binding=frozen, pre_admission_graph=pre,
                    seed_points=seeds, actual_points=actual, local_context=local)
            except Exception as exc:
                row.update(error=repr(exc), graph=dict(state="error", reason=repr(exc), segments=[]))
            row["reader_elapsed_seconds"] = time.perf_counter()-before
            rows.append(row)
    counts["failed_rows"] = sum(r["error"] is not None for r in rows)
    write(folder / "integration.json", dict(patches=list(patches.values()), counts=dict(counts), source_binding=binding,
        full_point_count=len(points), roundtrip=roundtrip, points_sha256=upstream.array_hash(points),
        point_ids_sha256=upstream.array_hash(ids), prediction_array_sha256=array_hashes, camera_span_m=span,
        stage_elapsed_seconds=stages, elapsed_seconds=time.perf_counter()-started, gt_read=False,
        base_bytes_preserved=True, withdrawn_bytes_equal=True, saved_views_reopened=True))
    return rows
