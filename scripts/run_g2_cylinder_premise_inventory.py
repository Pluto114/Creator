"""Inventory evidence gaps behind saved conditional cylinder-radius results."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import run_g2_radius_interval_inventory as previous

ROOT = previous.ROOT
from creator_eval import rod_cylinder_premises as premise  # noqa: E402

VERSION = "cylinder-premise-full-inventory-1"
RUN = ROOT / ".runtime/experiments/g2-cylinder-premise-inventory-dev-20261108-001"
PREVIOUS_RUN = previous.RUN
PROTOCOL = ROOT / "docs/experiments/2026-11-08-g2-cylinder-premise-protocol.md"
CAMERA_ADDENDUM = ROOT / "docs/experiments/2026-11-08-g2-cylinder-premise-camera-binding-addendum.md"
CAMERA_DIAGNOSTIC = ROOT / ".runtime/diagnostics/g2-cylinder-premise-camera-binding-20261108-001/camera-comparison.json"
PREVIOUS_PLAN_SHA = "f07f3945f0321543e537026daf4fc9c39f8ee51cd7436bc84fa21bfbd018f387"
PREVIOUS_NORMAL_SHA = "92cbea0327080524dfcf465b705ddfc2f730c9d66312527e39d5bbaf1fca9018"
CASE_IDS = previous.CASE_IDS
SEMANTIC_SOURCES = tuple(ROOT / "experiments/src/creator_eval" / name for name in
    ("rod_observations.py", "fixture_calibration.py", "rod_source_aware_identity.py", "rod_cylinder_gate.py"))
read, sha, write, require, relative, semantic_sha = (
    previous.read, previous.sha, previous.write, previous.require, previous.relative, previous.semantic_sha)


def source_paths():
    base = ROOT / "experiments/src/creator_eval"
    found = set(previous.source_paths()) | set(SEMANTIC_SOURCES) | {Path(__file__).resolve(), PROTOCOL, CAMERA_ADDENDUM,
        ROOT / "tests/test_g2_cylinder_premises.py"}
    pending = [base / "rod_cylinder_premises.py"]
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for name in ([node.module] if node.module else [alias.name for alias in node.names]):
                    candidate = base / (name.replace(".", "/") + ".py")
                    if candidate.is_file():
                        pending.append(candidate)
    return sorted(found)


def input_paths():
    return [*previous.input_paths(), PREVIOUS_RUN / "plan.json", PREVIOUS_RUN / "normal.json", CAMERA_DIAGNOSTIC,
            *[PREVIOUS_RUN / (case_id + "-inventory.json") for case_id in CASE_IDS]]


def camera_context(case, rgb):
    top, calibration = rgb["cameras"], rgb["calibration"]
    fitted = calibration["cameras"]
    require(len(top) == len(fitted) == len(case["views"]), "Complete original camera inventory required")
    equal = semantic_sha(top) == semantic_sha(fitted)
    require(equal, "Top-level and calibration camera inventories differ")
    cameras = []
    for vi, (view, original, calibrated) in enumerate(zip(case["views"], top, fitted)):
        require(view["view_id"] == original["view_id"] == calibrated["view_id"], "Original camera order differs")
        fixed = {key: copy.deepcopy(view[key]) for key in ("K_index", "world_to_camera_cv")}
        calibration_matrices = {key: copy.deepcopy(calibrated[key]) for key in fixed}
        differences = {}
        for key in fixed:
            require(len(fixed[key]) == len(calibration_matrices[key])
                    and all(len(a) == len(b) for a, b in zip(fixed[key], calibration_matrices[key])),
                    "Camera matrix shape differs; explicit revised structural handling required")
            differences[key] = [dict(row=i, column=j, calibration_value=b, fixed_native_value=a)
                for i, (ra, rb) in enumerate(zip(fixed[key], calibration_matrices[key]))
                for j, (a, b) in enumerate(zip(ra, rb)) if a != b]
        matrix_bindings = dict(original_calibration=dict(**calibration_matrices, sha256=semantic_sha(calibration_matrices)),
            fixed_native=dict(**fixed, sha256=semantic_sha(fixed)),
            K_index_exact_equal=not differences["K_index"],
            world_to_camera_cv_exact_equal=not differences["world_to_camera_cv"],
            exact_equal=not any(differences.values()), exact_numeric_equal=not any(differences.values()),
            matrix_sha256_equal=semantic_sha(calibration_matrices) == semantic_sha(fixed), differences=differences,
            export_conversion_relation="not_verified")
        cameras.append(dict(view_index=vi, view_id=view["view_id"], rgb_sha256=view["rgb_sha256"],
            camera_matrices_sha256=semantic_sha(fixed), original_camera_sha256=semantic_sha(original),
            calibration_camera_sha256=semantic_sha(calibrated), original_camera_record=copy.deepcopy(original),
            calibration_camera_record_equal=True, matrix_bindings=matrix_bindings,
            calibration_score_scope="original_rgb_calibration_camera", fixed_camera_scope="radius_bound_native_view_camera",
            numerical_validation_is_error_bound_certificate=False))
    return dict(calibration=calibration, calibration_sha256=semantic_sha(calibration),
        top_cameras_sha256=semantic_sha(top), calibration_cameras_sha256=semantic_sha(fitted),
        top_cameras_equal_calibration_cameras=equal, cameras=cameras,
        context_sha256=semantic_sha(dict(calibration=calibration, top_cameras=top)))


def load_inputs():
    require(sha(PREVIOUS_RUN / "plan.json") == PREVIOUS_PLAN_SHA, "Radius plan changed")
    require(sha(PREVIOUS_RUN / "normal.json") == PREVIOUS_NORMAL_SHA, "Radius normal changed")
    plan, normal = read(PREVIOUS_RUN / "plan.json"), read(PREVIOUS_RUN / "normal.json")
    require(normal["plan_sha256"] == PREVIOUS_PLAN_SHA, "Radius run detached from its plan")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Radius dependency changed: " + name)
    cases, raw_receipts, projected_receipts = previous.load_inputs()
    radius_receipts, camera_contexts = {}, {}
    for case_id in CASE_IDS:
        case = cases[case_id]
        require(case["input_sha256"] == plan["case_input_hashes"][case_id], "Original input context differs")
        summary = [item for item in normal["cases"] if item["case_id"] == case_id]
        require(len(summary) == 1 and summary[0]["state"] == "complete", "Complete radius case required")
        path = PREVIOUS_RUN / (case_id + "-inventory.json")
        require(relative(path) == summary[0]["artifact_path"] and sha(path) == summary[0]["artifact_sha256"],
                "Radius full receipt changed")
        result = read(path)
        require(result["input_sha256"] == case["input_sha256"] and not result["counts"]["radius_audit_errors"],
                "Radius receipt has errors or different inputs")
        outputs = {p["output_ordinal"]: p for p in result["outputs"]}
        require(len(outputs) == len(result["outputs"]) == len(case["proposals"])
                and set(outputs) == set(range(len(outputs))), "Radius output inventory incomplete")
        require(semantic_sha(result["sources"]) == semantic_sha(projected_receipts[case_id]["sources"]),
                "Radius source lineage differs")
        require(result["original_possible"] == result["possible_after_diagnostic"]
                == projected_receipts[case_id]["result"]["original_possible"], "Prior possible inventory changed")
        original_hashes = previous.full_proposal_hashes(case)
        for proposal in case["proposals"]:
            ordinal = proposal["ordinal"]
            row = outputs[ordinal]
            require(row["error"] is None and row["hypothesis_sha256"] == semantic_sha(proposal["hypothesis"])
                    and row["proposal_summary_sha256"] == semantic_sha(proposal)
                    and row["original_full_proposal_sha256"] == original_hashes[ordinal]
                    and row["original_finite_state"] == proposal["finite"]["state"], "Radius proposal binding differs")
            if proposal["finite"]["state"] == "accepted":
                require(row["radius_audit"] is not None
                        and semantic_sha(row["axis_binding"]) == semantic_sha(previous.axis_binding(proposal)),
                        "Radius original finite-axis binding differs")
            else:
                require(row["radius_audit"] is None and row["radius_state"] == "unknown", "Rejected radius changed")
        radius_receipts[case_id] = dict(path=relative(path), sha256=summary[0]["artifact_sha256"],
            result=result, outputs=outputs)
        rgb_path = previous.previous.raw.PRIOR / f"cases/{case_id}/rgb.json"
        rgb = read(rgb_path)
        require(semantic_sha(rgb["frames"]) == semantic_sha(case["frames"]), "RGB camera context has different frames")
        camera_contexts[case_id] = dict(**camera_context(case, rgb), rgb_artifact_path=relative(rgb_path),
                                        rgb_artifact_sha256=sha(rgb_path))
    return cases, raw_receipts, projected_receipts, radius_receipts, camera_contexts


def inventory(case, projected_receipt, cameras):
    expected = previous.inventory(case, projected_receipt)
    return dict(**expected, cameras=len(cameras["cameras"]),
        top_cameras_equal_calibration_cameras=cameras["top_cameras_equal_calibration_cameras"])


def write_inventory(path, result):
    """Keep complete original evidence, without whitespace or interval duplication."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def diagnose_case(case, raw_receipt, projected_receipt, radius_receipt, cameras):
    started = time.perf_counter()
    expected = inventory(case, projected_receipt, cameras)
    counts = Counter(baseline_output_inventory=expected["outputs"], original_source_inventory=expected["sources"],
        original_fallback_inventory=expected["fallbacks"], camera_inventory=expected["cameras"],
        premise_audit_calls=0, rejected_finite_unknown=0, premise_audit_errors=0,
        reused_raw_output_receipts=expected["outputs"], reused_projected_output_receipts=expected["outputs"],
        reused_radius_output_receipts=expected["outputs"], reused_raw_fallback_receipts=expected["fallbacks"],
        new_raw_audit_calls=0, new_projected_audit_calls=0, new_radius_audit_calls=0)
    outputs, audit_seconds = [], 0.0
    for proposal in sorted(case["proposals"], key=lambda p: p["ordinal"]):
        ordinal = proposal["ordinal"]
        prior = radius_receipt["outputs"][ordinal]
        row = {key: copy.deepcopy(prior[key]) for key in
            ("output_ordinal", "hypothesis_sha256", "proposal_summary_sha256", "original_full_proposal_sha256",
             "original_full_proposal_sha_scope", "original_finite_state", "original_mark_state",
             "reused_raw_witness", "raw_receipt", "projected_receipt")}
        row.update(original_radius_state=prior["radius_state"], radius_receipt=dict(
            artifact_path=radius_receipt["path"], artifact_sha256=radius_receipt["sha256"],
            output_ordinal=ordinal, full_radius_audit_sha256=semantic_sha(prior["radius_audit"])), error=None)
        if proposal["finite"]["state"] != "accepted":
            counts["rejected_finite_unknown"] += 1
            row.update(premise_audit=None, premise_state="unknown_original_finite_not_accepted",
                reason="original_finite_not_accepted_algorithm_not_called", premise_audit_seconds=0.0,
                publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False)
        else:
            audit, call_started = None, time.perf_counter()
            row["axis_binding"] = copy.deepcopy(prior["axis_binding"])
            try:
                counts["premise_audit_calls"] += 1
                audit = premise.audit_cylinder_premises(proposal, case["views"], case["frames"],
                                                       cameras["calibration"], prior["radius_audit"])
                row["premise_audit"] = audit
                require(all(audit[key] is False for key in
                    ("publication_allowed", "source_exclusion_allowed", "identity_decision_allowed")),
                    "Premise inventory attempted a formal decision")
                expected_binding = {key: prior["radius_audit"]["input_binding"][key] for key in
                    ("proposal_summary_sha256", "views_sha256", "frames_sha256", "policy_sha256")}
                expected_binding.update(calibration_sha256=cameras["calibration_sha256"],
                    radius_audit_sha256=row["radius_receipt"]["full_radius_audit_sha256"],
                    premise_policy_sha256=semantic_sha(premise.POLICY))
                require(all(audit["input_binding"][key] == value for key, value in expected_binding.items())
                        and audit["input_binding"]["input_sha256"] == semantic_sha(expected_binding)
                        and audit["radius_state"] == prior["radius_state"], "Premise receipt input binding differs")
                camera_evidence = audit["observed_evidence"]["calibration"]["cameras"]
                require(len(camera_evidence) == len(cameras["cameras"]), "Premise camera inventory differs")
                for evidence, original in zip(camera_evidence, cameras["cameras"]):
                    require(evidence["view_id"] == original["view_id"]
                            and evidence["camera_sha256"] == original["calibration_camera_sha256"]
                            and evidence["calibration_score_scope"] == original["calibration_score_scope"]
                            and evidence["fixed_camera_scope"] == original["fixed_camera_scope"]
                            and semantic_sha(evidence["matrix_bindings"]) == semantic_sha(original["matrix_bindings"]),
                            "Distinct calibration/native camera scopes or exact matrix binding differs")
                expected_edges = previous.selected_inventory(proposal, case["views"])
                actual_edges = []
                for pair in audit["pair_evidence"]:
                    actual_edges.extend((pair["view_index"], pair["candidate_index"], pair["row_index"],
                                         pair["pair_index"], edge["side"]) for edge in pair["radius_edge_refs"])
                require(actual_edges == expected_edges, "Complete selected pair/edge inventory differs")
                require(audit["counts"]["selected_pair_count"] * 2 == len(expected_edges)
                        and audit["counts"]["referenced_radius_edge_count"] == len(expected_edges),
                        "Premise coverage count differs")
                for name, value in audit["counts"].items():
                    counts["returned_" + name] += value
                row.update(premise_state=audit["state"], reason="new_scope_only_original_decisions_preserved")
                counts["premise_state_" + audit["state"]] += 1
            except Exception as error:
                counts["premise_audit_errors"] += 1
                row.update(error=repr(error), premise_audit=audit, premise_state="error", reason="audit_failed")
            row["premise_audit_seconds"] = time.perf_counter() - call_started
            audit_seconds += row["premise_audit_seconds"]
        outputs.append(row)
    require(semantic_sha({key: value for key, value in case.items() if key != "input_sha256"}) == case["input_sha256"],
            "Original inputs mutated")
    require(semantic_sha(cameras["calibration"]) == cameras["calibration_sha256"], "Calibration context mutated")
    possible = radius_receipt["result"]["original_possible"]
    return dict(case_id=case["case_id"], input_sha256=case["input_sha256"], expected_inventory=expected,
        counts=dict(counts), outputs=outputs, sources=copy.deepcopy(radius_receipt["result"]["sources"]),
        calibration_context=cameras, original_identity=copy.deepcopy(case["identity"]),
        original_cylinder_identity=copy.deepcopy(case["cylinder_identity"]), original_qualification=case["qualification"],
        original_arm_origin_maps=case["origin_maps"], original_possible=possible, possible_after_diagnostic=possible,
        original_blocking_fallback_sources=case["family"]["blocking_fallback_source_ordinals"],
        new_counterfactual_performed=False, original_identity_changed=False, marks_used_by_premise_algorithm=False,
        publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False,
        premise_audit_and_validation_seconds=audit_seconds, elapsed_seconds=time.perf_counter()-started)


def freeze():
    started = time.perf_counter()
    cases, _, projected_receipts, _, cameras = load_inputs()
    expected = {key: inventory(cases[key], projected_receipts[key], cameras[key]) for key in CASE_IDS}
    sources = {relative(path): sha(path) for path in source_paths()}
    inputs = {relative(path): sha(path) for path in input_paths()}
    RUN.mkdir(exist_ok=False)
    for name in sources:
        target = RUN / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write(RUN / "plan.json", dict(run_id=RUN.name, version=VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_hashes=sources, input_hashes=inputs,
        case_input_hashes={key: value["input_sha256"] for key, value in cases.items()},
        camera_context_hashes={key: value["context_sha256"] for key, value in cameras.items()}, expected_inventory=expected,
        cases=list(CASE_IDS), previous_plan_sha256=PREVIOUS_PLAN_SHA, previous_normal_sha256=PREVIOUS_NORMAL_SHA,
        semantic_checked_sources=[relative(path) for path in SEMANTIC_SOURCES],
        publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False,
        marks_used_by_premise_algorithm=False, gt_read=False, freeze_seconds=time.perf_counter()-started))
    print(json.dumps(dict(state="frozen", plan_sha256=sha(RUN / "plan.json"))))


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Frozen dependency changed: " + name)
    write(RUN / "normal-started.json", dict(created_at_utc=datetime.now(timezone.utc).isoformat()))
    cases, raw_receipts, projected_receipts, radius_receipts, cameras = load_inputs()
    rows, counts = [], Counter()
    for case_id in CASE_IDS:
        require(cases[case_id]["input_sha256"] == plan["case_input_hashes"][case_id]
                and cameras[case_id]["context_sha256"] == plan["camera_context_hashes"][case_id], "Input binding changed")
        try:
            result = diagnose_case(cases[case_id], raw_receipts[case_id], projected_receipts[case_id],
                                   radius_receipts[case_id], cameras[case_id])
            counts.update(result["counts"])
            path = RUN / (case_id + "-inventory.json")
            write_inventory(path, result)
            rows.append(dict(case_id=case_id, state="complete", error=None, counts=result["counts"],
                original_possible=result["original_possible"], possible_after_diagnostic=result["possible_after_diagnostic"],
                key_outputs=[dict(output_ordinal=p["output_ordinal"], error=p["error"], premise_state=p["premise_state"],
                    original_radius_state=p["original_radius_state"],
                    missing_verified_evidence=p["premise_audit"]["missing_verified_evidence"]
                    if not p["error"] and p["premise_audit"] else None,
                    counts=p["premise_audit"]["counts"] if not p["error"] and p["premise_audit"] else None)
                    for p in result["outputs"] if p["output_ordinal"] in result["original_possible"]],
                premise_audit_and_validation_seconds=result["premise_audit_and_validation_seconds"],
                elapsed_seconds=result["elapsed_seconds"], artifact_path=relative(path), artifact_sha256=sha(path)))
        except Exception as error:
            counts["case_errors"] += 1
            rows.append(dict(case_id=case_id, state="error", error=repr(error)))
            write(RUN / (case_id + "-error.json"), rows[-1])
    counts.setdefault("case_errors", 0)
    result = dict(run_id=RUN.name, plan_sha256=sha(RUN / "plan.json"), cases=rows, counts=dict(counts),
        elapsed_seconds=time.perf_counter()-started, model_calls=0, geometry_fit_calls=0,
        raw_rematching_calls=0, scoring_calls=0, gt_read=False, publication_allowed=False,
        source_exclusion_allowed=False, identity_decision_allowed=False, new_counterfactual_performed=False,
        marks_used_by_premise_algorithm=False, scope="evidence_missing_for_physical_cylinder_premises_not_source_exclusion")
    write(RUN / "normal.json", result)
    print(json.dumps(dict(run_id=RUN.name, counts=dict(counts), elapsed_seconds=result["elapsed_seconds"],
                         normal_sha256=sha(RUN / "normal.json"))))
    if counts["case_errors"] or counts["premise_audit_errors"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "freeze", "normal"))
    stage = parser.parse_args().stage
    sys.addaudithook(previous.previous.raw.guard)
    if stage == "preflight":
        cases, _, projected_receipts, _, cameras = load_inputs()
        print(json.dumps({key: inventory(cases[key], projected_receipts[key], cameras[key]) for key in CASE_IDS}))
    elif stage == "freeze":
        freeze()
    else:
        normal()


if __name__ == "__main__":
    main()
