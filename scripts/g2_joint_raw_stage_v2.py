"""Joint raw correspondence experiment over the completed 3D fixed-point batch.

Original cap8 candidate prefixes and original readout evidence remain intact.
Only the new dual-fixed-point native generator and affected downstream rows run.
"""

import copy
import time
from collections import Counter
from pathlib import Path

import g2_fixed_point_stage as previous
import numpy as np
from creator_eval import rod_joint_raw_association as fixed
from creator_recon.domain.point_patch import content_hash

ROOT, g2, point, native = previous.ROOT, previous.g2, previous.point, previous.native
common, pipeline, original = previous.common, previous.pipeline, previous.original
read, write, digest, require = previous.read, previous.write, previous.digest, previous.require
canonical_hash, normal_guard, source_paths = previous.canonical_hash, previous.normal_guard, previous.source_paths
row_key, ARMS, SCALES = previous.row_key, previous.ARMS, previous.SCALES
_value, _same, _dependency = previous._value, previous._same, previous._dependency

gated_identity = previous.gated_identity
VERSION = "joint-raw-association-stage-2"
SOURCE = ROOT / ".runtime/experiments/g2-fixed-point-association-dev-20261107-001"
SOURCE_PLAN_SHA256 = "b5baf85d6c1f5a92d48685a85b23766a6e3ec27513cc9026ab37d5dfbcb2918b"
SOURCE_NORMAL_SHA256 = "cdb78f1faf80934c2b78f04c661e8f453db65ee326e7961b3c06c5510298355b"


def export_diagnostics(value):
    """Use JSON string keys before the immutable diagnostic path exporter.

    Core trace maps use integer view ordinals. JSON already represents these as
    strings; convert explicitly so the legacy path walk can preserve null paths.
    Reject key collisions rather than silently discard a diagnostic record.
    """
    def keys(item):
        if isinstance(item, dict):
            output = {}
            for key, child in item.items():
                require(type(key) in (str, int), "Only string/integer diagnostic keys supported")
                name = str(key)
                require(name not in output, "Diagnostic JSON key collision: " + name)
                output[name] = keys(child)
            return output
        if isinstance(item, (list, tuple)):
            return [keys(child) for child in item]
        if isinstance(item, np.ndarray):
            return keys(item.tolist())
        if isinstance(item, np.generic):
            return keys(item.item())
        return item
    return native.finite._export_diagnostics(keys(value))


def prepare_inputs():
    require(digest(SOURCE / "plan.json") == SOURCE_PLAN_SHA256
        and digest(SOURCE / "normal.json") == SOURCE_NORMAL_SHA256, "Declared previous stage changed")
    old_plan, old, manifest = [read(SOURCE / n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(old_plan["gt_read"] is False and old["gt_read"] is False
        and manifest["state"] == "normal_complete" and manifest["normal_sha256"] == SOURCE_NORMAL_SHA256
        and old["plan_sha256"] == manifest["plan_sha256"] == SOURCE_PLAN_SHA256
        and len(old["rows"]) == 60 and old["counts"]["failed_rows"] == 0
        and all(r["error"] is None and r["graph"]["state"] == "complete" for r in old["rows"]),
        "Complete successful previous normal required")
    expected = {(c["case_id"], a, float(f)) for c in old_plan["cases"] for a in ARMS for f in SCALES}
    require(len(expected) == 60 and {row_key(r) for r in old["rows"]} == expected, "Previous inventory differs")
    for name, sha in old_plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Previous frozen source changed: " + name)
    hashes = copy.deepcopy(old_plan["direct_input_hashes"])
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Original normal dependency changed: " + name)
    for name, sha in (("plan.json", SOURCE_PLAN_SHA256), ("normal.json", SOURCE_NORMAL_SHA256),
                      ("manifest.json", digest(SOURCE / "manifest.json"))):
        hashes[g2.relative(SOURCE / name)] = sha
    cases = copy.deepcopy(old_plan["cases"])
    for case in cases:
        capture = next(c for c in old["captures"] if c["case_id"] == case["case_id"])
        require(not capture["errors"] and capture["cache_receipts"], "Complete bound native producer required")
        families = [r["source_binding"]["native_proposal_family"] for r in capture["cache_receipts"]]
        require(all(f == families[0] for f in families), "Native producer identities differ across rows")
        family = families[0]
        path = SOURCE / "cases" / case["case_id"] / "native.json"
        name = g2.relative(path)
        require(name == family["result_path"] and digest(path) == family["result_sha256"]
            and family["normalization_complete"] is True, "Previous native source detached or unnormalized")
        hashes[name] = family["result_sha256"]
        case["fixed_native_path"] = name
        source = read(path)
        require(source["gt_read"] is False and source["association"]["search_complete"]
            and source["association"]["normalization_complete"], "Complete original fixed-point source required")
        require(source["source_binding"]["base_snapshot_id"] == case["base_snapshot_id"]
            and source["source_binding"]["context_sha256"] == case["context_sha256"]
            and source["source_binding"]["cameras_sha256"] == case["cameras_sha256"],
            "Native/readout/base provenance differs")
        for arm, value in source["arms"].items():
            rows = [r for r in old["rows"] if r["case_id"] == case["case_id"] and r["variant"] == arm]
            require(len(rows) == 2 and all(r["native_source_state"] == value["state"]
                and canonical_hash(r["native_segments"]) == canonical_hash(value["segments"]) for r in rows),
                "Previous native result differs from complete output rows")
        base_path = ROOT / case["base_path"] / "manifest.json"
        base = read(base_path)
        require(content_hash({k: v for k, v in base.items() if k != "content_id"})
            == base["content_id"] == case["base_snapshot_id"], "Original base manifest body changed")
        require(set(base["arrays"]) == {"points", "point_ids"}
            and all(ref["file"] == key + ".npy" for key, ref in base["arrays"].items())
            and {g2.relative(base_path.parent / ref["file"]): ref["sha256"]
                 for ref in base["arrays"].values()} == case["base_array_hashes"],
            "Original base array inventory changed")
    return dict(version=VERSION, method=copy.deepcopy(old_plan["method"]), method_sha256=old_plan["method_sha256"],
        maximum_iterations=32, cases=cases, process_res=old_plan["process_res"], truths=copy.deepcopy(old_plan["truths"]),
        reference_rows=copy.deepcopy(old["rows"]), reference_row_hashes={str(row_key(r)): canonical_hash(r) for r in old["rows"]},
        direct_input_hashes=hashes, pipeline_source_hashes=copy.deepcopy(old_plan["pipeline_source_hashes"]),
        source_identities=dict(run_id=SOURCE.name, plan_sha256=SOURCE_PLAN_SHA256, normal_sha256=SOURCE_NORMAL_SHA256,
            original=copy.deepcopy(old_plan["source_identities"])), association_version=fixed.VERSION,
        association_policy=copy.deepcopy(fixed.POLICY), physical_identity_equivalence_claimed=False,
        strategy="joint_raw_3D_projection_and_2D_TLS_fixed_points_with_original_readout_context",
        changed_input_policy="fresh_common_admission_and_selected_seed_coordinates",
        incomplete_normalization_policy="retain_original_sources_and_block_identity_publication",
        source_support_views="fixed_per_source_no_addition_or_removal", gt_read=False)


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
        native_proposal_family=dict(kind="joint_raw_dual_fixed_point", source_path=case["fixed_native_path"],
            source_file_sha256=plan["direct_input_hashes"][case["fixed_native_path"]], family_receipts=case["families"]))
    stage, before = "normal_input_verification", time.perf_counter()
    try:
        bound = common.BoundInputs(plan["direct_input_hashes"], counts)
        for path, sha in plan["pipeline_source_hashes"].items():
            require(digest(ROOT / path) == sha, "Original common source changed: " + path)
        raw, old_native, saved = [bound.load(case[k]) for k in ("raw_path", "native_path", "context_path")]
        source_native = bound.load(case["fixed_native_path"])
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
        stage, before = "joint_raw_fixed_point", time.perf_counter()
        method = plan["method"]
        refinement = fixed.refine_association(source_native["association"], views, observations,
            method["association_common"], method["extent"], method["image_hypotheses"],
            maximum_iterations=plan["maximum_iterations"])
        views = refinement["views"]
        counts["joint_raw_fixed_point_calls"] += 1
        for key, value in refinement["counts"].items():
            if isinstance(value, int):
                counts["joint_raw_" + key] += value
        write(folder / "joint-raw-refinement.json", export_diagnostics(dict(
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
        write(folder / "native.json", export_diagnostics(dict(arms=arms, association=base,
            cylinder=cylinder, bundles=bundles, views=views, derived_views_sha256=canonical_hash(views),
            source_binding=binding, gt_read=False,
            physical_uniqueness_claimed=False, downstream_cylinder_trim_fixed_point_claimed=False)))
        binding["native_proposal_family"].update(result_path=g2.relative(folder / "native.json"),
            result_sha256=digest(folder / "native.json"), normalization_complete=refinement["normalization_complete"], derived_views_sha256=canonical_hash(views))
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
