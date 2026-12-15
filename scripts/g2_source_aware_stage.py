"""Admit a source-accounted candidate family, otherwise retain the whole parent.

Only saved normal models are inspected. This stage performs no image/3D fitting,
finite reconstruction or cylinder screening. Fresh common inputs are generated
only after a complete case has qualified for the two-arm upgrade.
"""

import copy
import time
from collections import Counter
from pathlib import Path

import g2_joint_raw_stage_v2 as prior
import numpy as np
from creator_eval import rod_joint_raw_association as joint
from creator_eval import rod_source_aware_identity as identity

ROOT, g2, point, native = prior.ROOT, prior.g2, prior.point, prior.native
common, pipeline, original = prior.common, prior.pipeline, prior.original
read, write, digest, require = prior.read, prior.write, prior.digest, prior.require
canonical_hash, normal_guard, source_paths = prior.canonical_hash, prior.normal_guard, prior.source_paths
row_key, ARMS, SCALES = prior.row_key, prior.ARMS, prior.SCALES
_value, _same, _dependency = prior._value, prior._same, prior._dependency
export_diagnostics = prior.export_diagnostics
VERSION = "source-aware-admission-stage-1"
CANDIDATE = ROOT / ".runtime/experiments/g2-joint-raw-association-dev-20261107-002"
CANDIDATE_PLAN_SHA256 = "ce853c31e691916bee8e20f871ef7d61d7bfc82000f9f0c2d9a4a50fda4bc6f2"
CANDIDATE_NORMAL_SHA256 = "ceebc68f0abd025b642c44eee4cb5ffbeeb2d01bf78a7b0607d261e5dab96389"
NATIVE_ARMS = ("baseline", "cylinder_support")
ROUTE_POLICY = dict(version="source-aware-atomic-case-1",
    upgrade="both_source_aware_baseline_and_cylinder_decisions_accepted",
    parent_retained="normal_candidate_qualification_failure_only_whole_case",
    error_fallback=False, scale_specific_selection=False, metric_or_case_id_selection=False,
    conditional_cylinder_required_for_case_upgrade=True,
    boundary="recompute_with_original_context_only_when_chosen_baseline_input_changes",
    cache="complete_parent_rows_only_when_native_state_geometry_and_all_common_dependencies_equal",
    normalization_complete_relabelled=False, physical_identity_equivalence_claimed=False)


def choose_route(arms):
    require(set(arms) == set(NATIVE_ARMS), "Exactly the two native qualification decisions required")
    for arm, value in arms.items():
        gate = value.get("source_aware_gate")
        require(isinstance(gate, dict) and type(gate.get("passed")) is bool
            and value.get("state") in ("accepted", "unresolved", "rejected")
            and gate["passed"] == (value["state"] == "accepted"),
            "Malformed source-aware qualification: " + arm)
    return "upgrade" if all(v["source_aware_gate"]["passed"] for v in arms.values()) else "parent_retained"


def prepare_inputs():
    # This immutable loader verifies the complete successful parent, original
    # image/camera/point sources and base manifest bodies, but performs no fit.
    plan = prior.prepare_inputs()
    require(digest(CANDIDATE / "plan.json") == CANDIDATE_PLAN_SHA256
        and digest(CANDIDATE / "normal.json") == CANDIDATE_NORMAL_SHA256, "Candidate normal/plan changed")
    candidate_plan, candidate_normal, manifest = [read(CANDIDATE / n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(candidate_normal["gt_read"] is False and candidate_normal["counts"]["failed_rows"] == 0
        and manifest["state"] == "normal_complete" and manifest["normal_sha256"] == CANDIDATE_NORMAL_SHA256
        and candidate_normal["plan_sha256"] == manifest["plan_sha256"] == CANDIDATE_PLAN_SHA256
        and len(candidate_normal["rows"]) == 60, "Complete bound candidate normal required")
    require(candidate_plan["method"] == plan["method"] and candidate_plan["truths"] == plan["truths"]
        and candidate_plan["cases"] == plan["cases"], "Candidate and successful parent source inputs differ")
    for name, sha in candidate_plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Candidate producer source changed: " + name)
    hashes = plan["direct_input_hashes"]
    for name, sha in candidate_plan["direct_input_hashes"].items():
        require(name in hashes and hashes[name] == sha, "Candidate direct source identity differs: " + name)
    for name, sha in (("plan.json", CANDIDATE_PLAN_SHA256), ("normal.json", CANDIDATE_NORMAL_SHA256),
                      ("manifest.json", digest(CANDIDATE / "manifest.json"))):
        hashes[g2.relative(CANDIDATE / name)] = sha
    refinements = {}
    for case in plan["cases"]:
        capture = next(c for c in candidate_normal["captures"] if c["case_id"] == case["case_id"])
        require(not capture["errors"] and capture["cache_receipts"], "Complete candidate producer receipt required")
        families = [r["source_binding"]["native_proposal_family"] for r in capture["cache_receipts"]]
        require(all(f == families[0] for f in families), "Candidate producer receipt disagreement")
        native_path = g2.relative(CANDIDATE / "cases" / case["case_id"] / "native.json")
        require(families[0]["result_path"] == native_path
            and digest(ROOT / native_path) == families[0]["result_sha256"], "Native artifact detached from candidate normal")
        hashes[native_path] = families[0]["result_sha256"]
        refinement_path = g2.relative(CANDIDATE / "cases" / case["case_id"] / "joint-raw-refinement.json")
        hashes[refinement_path] = digest(ROOT / refinement_path)
        refinements[refinement_path] = hashes[refinement_path]
        case.update(joint_native_path=native_path, joint_refinement_path=refinement_path)
        saved, trace = read(ROOT / native_path), read(ROOT / refinement_path)
        ref = trace["refinement"]
        require(saved["gt_read"] is False and trace["gt_read"] is False
            and canonical_hash(saved["association"]) == canonical_hash(ref["association"])
            and canonical_hash(saved["views"]) == canonical_hash(ref["views"])
            and saved["derived_views_sha256"] == families[0]["derived_views_sha256"] == canonical_hash(saved["views"])
            and ref["output_views_sha256"] == joint._sha256(saved["views"]), "Candidate trace/native/view binding differs")
        for field in ("base_snapshot_id", "context_sha256", "cameras_sha256"):
            require(saved["source_binding"][field] == case[field], "Candidate native source binding differs: " + field)
    plan.update(version=VERSION, identity_version=identity.VERSION, identity_policy=copy.deepcopy(identity.POLICY),
        upgrade_policy=copy.deepcopy(ROUTE_POLICY), candidate_run_id=CANDIDATE.name,
        candidate_plan_sha256=CANDIDATE_PLAN_SHA256, candidate_normal_sha256=CANDIDATE_NORMAL_SHA256,
        newly_declared_refinement_hashes=refinements,
        refinement_binding_scope="file_SHA_newly_frozen_now_payload_cross_checked_with_previous_bound_native_not_a_historical_file_SHA",
        strategy="source_aware_two_arm_atomic_upgrade_else_complete_successful_parent",
        incomplete_normalization_policy="never_relabel_only_explicit_original_fallback_reprojection_or_mark_contradictions_exclude",
        parent_retention_is_joint_success=False, gt_read=False)
    return plan


def _hypotheses(association):
    return ([association["selected"]] if association["selected"] is not None else []) + association["alternatives"]


def arm_origin_map(saved, refinement, arm):
    hypotheses = _hypotheses(refinement["association"])
    bundle = saved["bundles"][arm]
    if arm == "baseline":
        positions = list(range(len(hypotheses)))
    else:
        positions = saved["cylinder"]["cylinder_support"]["surviving_original_ordinals"]
        require(len(positions) == len(_hypotheses(saved["cylinder"])), "Cylinder origin inventory differs")
    result = {}
    for proposal in bundle["proposals"]:
        ordinal = proposal["ordinal"]
        require(type(ordinal) is int and 0 <= ordinal < len(positions), "Invalid arm proposal origin")
        output = positions[ordinal]
        require(type(output) is int and 0 <= output < len(hypotheses), "Arm source outside family")
        actual, origin = proposal["hypothesis"], hypotheses[output]
        if arm == "baseline":
            require(canonical_hash(actual) == canonical_hash(origin), "Baseline proposal detached from family")
        else:
            require(set(actual["supporting_views"]).issubset(origin["supporting_views"])
                and all(actual["matches"][v]["candidate_index"] == origin["matches"][v]["candidate_index"]
                        for v in actual["supporting_views"]), "Cylinder changed its source candidate assignment")
        sources = [r["source_ordinal"] for r in refinement["lineage"] if r["output_ordinal"] == output]
        require(sources, "Arm origin has no source lineage")
        result[ordinal] = sources
    return result


def prepare_snapshot(run, plan, case, *, counts=None):
    counts = Counter() if counts is None else counts
    started, stages, errors, rows, inputs, cached_keys, receipts = time.perf_counter(), {}, {}, [], {}, [], []
    folder = Path(run) / "cases" / case["case_id"]
    folder.mkdir(parents=True, exist_ok=False)
    reference = [r for r in plan["reference_rows"] if r["case_id"] == case["case_id"]]
    require(len(reference) == 12, "Twelve complete successful parent rows required")
    values, dependencies, adapter, recovery, case_route = {}, {}, None, None, "error"
    binding = dict(base_path=case["base_path"], base_snapshot_id=case["base_snapshot_id"],
        context_path=case["context_path"], context_sha256=case["context_sha256"],
        evidence_sha256=case["readout_evidence_sha256"], cameras_sha256=case["cameras_sha256"],
        readout_family=dict(kind="original_full_pool", raw_path=case["raw_path"], context_path=case["context_path"]),
        candidate_family=dict(native_path=case["joint_native_path"],
            native_file_sha256=plan["direct_input_hashes"][case["joint_native_path"]],
            refinement_path=case["joint_refinement_path"],
            refinement_file_sha256=plan["direct_input_hashes"][case["joint_refinement_path"]]),
        parent_native_family=dict(path=case["fixed_native_path"],
            file_sha256=plan["direct_input_hashes"][case["fixed_native_path"]],
            normal_identity=copy.deepcopy(plan["source_identities"])))
    stage, before = "normal_input_verification", time.perf_counter()
    try:
        bound = common.BoundInputs(plan["direct_input_hashes"], counts)
        for path, sha in plan["pipeline_source_hashes"].items():
            require(digest(ROOT / path) == sha, "Original common source changed: " + path)
        raw, old_native, saved = [bound.load(case[k]) for k in ("raw_path", "native_path", "context_path")]
        parent_native = bound.load(case["fixed_native_path"])
        candidate = bound.load(case["joint_native_path"])
        refinement = bound.load(case["joint_refinement_path"])["refinement"]
        require(raw["state"] == "complete" and raw["gt_read_during_inference"] is False
            and canonical_hash(raw["frames"]) == case["readout_evidence_sha256"], "Bound raw input differs")
        frames = copy.deepcopy(raw["frames"])
        for frame, receipt in zip(frames, case["families"]):
            family = bound.load(receipt["path"])["family"]
            require(frame["view_id"] == receipt["view_id"] and family["family_source_accounting_complete"],
                "Original image family accounting or order differs")
            frame.update(pool=family["pool"], pool_sha256=canonical_hash(family["pool"]),
                full_pool_count=len(family["pool"]["candidates"]),
                retained_pool_count=min(plan["method"]["candidate_cap"], len(family["pool"]["candidates"])))
        require(canonical_hash(frames) == case["native_evidence_sha256"], "Original hybrid evidence differs")
        original_views = pipeline.native_views(frames, old_native["cameras"], plan["method"])
        observations = [f["observations"] for f in frames]
        method = plan["method"]
        expected_input = joint._sha256(dict(source=parent_native["association"], views=original_views,
            observations=observations, association_config=method["association_common"], extent_config=method["extent"],
            image_config=method["image_hypotheses"], maximum_iterations=32, policy=joint.POLICY))
        require(refinement["input_sha256"] == expected_input
            == candidate["association"]["normalization_input_sha256"], "Joint trace detached from original source inputs")
        for row in reference:
            dependencies[row_key(row)] = _dependency(row, case, plan)
        stages[stage] = time.perf_counter() - before
        stage, before = "source_aware_qualification", time.perf_counter()
        views = candidate["views"]
        audit = identity.audit_family(refinement, candidate["bundles"]["baseline"], views, observations,
            case["anchors"], extent_config=method["extent"], expected_source=parent_native["association"],
            original_views=original_views)
        counts["source_family_audits"] += 1
        decisions, origin_maps = {}, {}
        for arm in NATIVE_ARMS:
            current = native.identity.select_stroke_identity(candidate["bundles"][arm], views, observations, case["anchors"])
            counts["native_identity_calls"] += 1
            origin_maps[arm] = arm_origin_map(candidate, refinement, arm)
            decisions[arm] = identity.select_with_family_gate(current, audit, arm_source_ordinals=origin_maps[arm])
        case_route = choose_route(decisions)
        counts["qualified_case_route_" + case_route] += 1
        binding.update(case_route=case_route, route_policy=copy.deepcopy(ROUTE_POLICY),
            chosen_native_producer=copy.deepcopy(binding["candidate_family"] if case_route == "upgrade" else binding["parent_native_family"]))
        write(folder / "qualification.json", export_diagnostics(dict(arms=decisions, family_audit=audit,
            arm_origin_maps=origin_maps, case_route=case_route, source_binding=binding,
            geometry_refitted=False, normalization_complete=refinement["normalization_complete"], gt_read=False)))
        for arm in ARMS:
            old = [r for r in reference if r["variant"] == arm]
            require(len(old) == 2 and _value(old[0]) == _value(old[1]), "Parent native inputs differ across scales")
            values[arm] = dict(native_state="complete", state=decisions[arm]["state"], segments=decisions[arm]["segments"]) \
                if case_route == "upgrade" and arm in decisions else _value(old[0])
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
        case_route = "error"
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
                case_route=case_route, chosen_native_producer=binding["chosen_native_producer"],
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
        cache_receipts=receipts, case_route=case_route, errors=errors, stage_elapsed_seconds=stages, gt_read=False,
        host_patch_materialized=False, unchanged_complete_rows=len(cached_keys), new_common_rows=len(inputs)))
    return dict(rows=rows, inputs=inputs, cached_keys=cached_keys, cache_receipts=receipts, errors=errors,
        case_route=case_route, route_reason="both_native_arms_admitted" if case_route == "upgrade" else
            "normal_candidate_qualification_failed" if case_route == "parent_retained" else "execution_or_binding_error",
        stage_elapsed_seconds=stages, elapsed_seconds=time.perf_counter() - started)
