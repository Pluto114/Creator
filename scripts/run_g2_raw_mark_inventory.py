"""Full retained raw-band inventory; all exclusions and covers are diagnostic."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import rod_raw_mark_witness as witness  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402

VERSION = "raw-mark-full-inventory-1"
RUN = ROOT / ".runtime/experiments/g2-raw-mark-inventory-dev-20261108-001"
PRIOR = ROOT / ".runtime/experiments/g2-source-aware-rgb-gap-dev-20261107-001"
EXTRACT = ROOT / ".runtime/diagnostics/g2-full-identity-audit-20261108-001"
PROTOCOL = ROOT / "docs/experiments/2026-11-08-g2-raw-mark-inventory-protocol.md"
CASE_IDS = ("gap02", "gap01")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        name = str(args[0]).replace("\\", "/").lower()
        if ("/data/eval_gt/" in name or "/evaluation" in name or "generation_v1.json" in name
                or name.endswith("gap02/native-flow.json") or name.endswith("gap02-native-flow.json.gz")):
            raise PermissionError("Normal-only inventory forbids input: " + name)


def source_paths():
    base = ROOT / "experiments/src/creator_eval"
    pending = [base / "rod_raw_mark_witness.py", base / "rod_fixed_point_association.py"]
    found = {base / "__init__.py", Path(__file__).resolve(), PROTOCOL,
             ROOT / "tests/test_g2_raw_mark_witness.py"}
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


def extracted_paths():
    names = ["extraction-receipt.json", "baseline-proposals.json", "cylinder_support-proposals.json",
             "parent-hypotheses.json", "joint-lineage.json", "family-audit.json", "identity-baseline.json",
             "identity-cylinder_support.json", "qualification.json", "arm-origin-maps.json"]
    names += [f"{kind}-view-{i}.json" for kind in ("candidate", "original") for i in range(5)]
    return [EXTRACT / name for name in names]


def input_paths():
    return [PRIOR / "plan.json", PRIOR / "independent-review.json", PRIOR / "cases/gap01/native-flow.json",
            PRIOR / "cases/gap01/rgb.json", PRIOR / "cases/gap02/rgb.json", *extracted_paths()]


def hypotheses(association):
    return ([association["selected"]] if association["selected"] is not None else []) + association["alternatives"]


def load_cases():
    require(sha(PRIOR / "plan.json") == "eebfab9c93751d33f3381bf8a5b33f4108d80be60b1f91a4f2be8bd5d9c1f5f9",
            "Prior plan changed")
    prior_plan = read(PRIOR / "plan.json")
    receipt = read(EXTRACT / "extraction-receipt.json")
    require(receipt["status"] == "passed" and receipt["passes"] == 1
            and receipt["uncompressed_sha256"] == "186888d4841c9df1ae7f95ab7282a8f0a121defad50212d16df329cc672e855c"
            and receipt["uncompressed_bytes"] == 1544294026 and receipt["gzip_eof_crc_verified"],
            "Full inventory extraction is not bound to the verified original")
    for path in extracted_paths():
        if path.name != "extraction-receipt.json":
            expected = receipt["output_artifacts"][path.name]
            require(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
                    "Extracted inventory fragment changed: " + path.name)
    review = read(PRIOR / "independent-review.json")
    clear = next(item for item in review["case_results"] if item["case_id"] == "gap01")
    require(sha(PRIOR / "cases/gap01/native-flow.json") == clear["native_flow_stream"]["sha256"],
            "Clear control native flow changed")
    gap01 = read(PRIOR / "cases/gap01/native-flow.json")["result"]
    cases = {"gap01": dict(views=gap01["candidate"]["views"], original_views=gap01["original_views"],
        proposals=gap01["candidate"]["bundles"]["baseline"]["proposals"],
        cylinder_proposals=gap01["candidate"]["bundles"]["cylinder_support"]["proposals"],
        identity=gap01["candidate"]["identity_before_normalization"]["baseline"],
        cylinder_identity=gap01["candidate"]["identity_before_normalization"]["cylinder_support"],
        parents=hypotheses(gap01["parent"]["association"]), lineage=gap01["joint_refinement"]["lineage"],
        family=gap01["family_audit"], qualification=gap01["qualification"], origin_maps=gap01["arm_origin_maps"])}
    cases["gap02"] = dict(views=[read(EXTRACT / f"candidate-view-{i}.json") for i in range(5)],
        original_views=[read(EXTRACT / f"original-view-{i}.json") for i in range(5)],
        proposals=read(EXTRACT / "baseline-proposals.json"),
        cylinder_proposals=read(EXTRACT / "cylinder_support-proposals.json"),
        identity=read(EXTRACT / "identity-baseline.json"),
        cylinder_identity=read(EXTRACT / "identity-cylinder_support.json"),
        parents=read(EXTRACT / "parent-hypotheses.json"), lineage=read(EXTRACT / "joint-lineage.json"),
        family=read(EXTRACT / "family-audit.json"), qualification=read(EXTRACT / "qualification.json"),
        origin_maps=read(EXTRACT / "arm-origin-maps.json"))
    for case_id, case in cases.items():
        case.update(case_id=case_id, frames=read(PRIOR / f"cases/{case_id}/rgb.json")["frames"],
                    marks=prior_plan["anchors"][case_id])
        require(len(case["views"]) == len(case["original_views"]) == len(case["frames"]), "View inventory differs")
        for original, derived, frame in zip(case["original_views"], case["views"], case["frames"]):
            require(original["view_id"] == derived["view_id"] == frame["view_id"], "View order differs")
            require(original["rgb_sha256"] == derived["rgb_sha256"] == frame["rgb_sha256"], "RGB binding differs")
            require(_sha256(original["candidates"]) == _sha256(derived["candidates"][:len(original["candidates"])]),
                    "Original candidate prefix changed")
        case["input_sha256"] = _sha256(case)
    return cases


def diagnose_case(case):
    started = time.perf_counter()
    identity = case["identity"]
    proposals = {p["ordinal"]: p for p in case["proposals"]}
    require(len(proposals) == len(case["proposals"]) and set(proposals) == set(range(len(proposals))),
            "Baseline proposal inventory is not complete and unique")
    old_audits = {row["ordinal"]: row for row in identity["proposal_audit"]}
    require(len(old_audits) == len(identity["proposal_audit"]) and set(old_audits) == set(proposals),
            "Original proposal audit inventory differs")
    counts = Counter(baseline_output_inventory=len(proposals), raw_audit_calls=0, raw_audit_errors=0,
                     fallback_source_inventory=0, fallback_full_receipt_reuses=0)
    outputs = []
    for ordinal in sorted(proposals):
        proposal = proposals[ordinal]
        row = dict(output_ordinal=ordinal, hypothesis_sha256=_sha256(proposal["hypothesis"]),
            original_finite_state=proposal["finite"]["state"], original_mark_state=old_audits[ordinal]["state"],
            error=None)
        try:
            counts["raw_audit_calls"] += 1
            audit = witness.audit_raw_marks(proposal["hypothesis"], case["views"], case["frames"], case["marks"])
            require(audit["publication_allowed"] is False and audit["source_exclusion_allowed"] is False,
                    "Diagnostic API published an exclusion")
            row.update(raw_audit=audit, raw_witness=bool(audit["witness_mark_indices"]))
        except Exception as error:
            counts["raw_audit_errors"] += 1
            row.update(error=repr(error), raw_audit=None, raw_witness=None)
        outputs.append(row)
    by_output = {row["output_ordinal"]: row for row in outputs}
    lineage = {row["source_ordinal"]: row for row in case["lineage"]}
    sources = {row["source_ordinal"]: row for row in case["family"]["source_audit"]}
    require(len(lineage) == len(case["lineage"]) == len(sources) == len(case["family"]["source_audit"])
            and set(lineage) == set(sources) == set(range(len(case["parents"]))), "Source inventory incomplete")
    expected_output_sources = {row["output_ordinal"]: row["source_ordinals"] for row in case["family"]["output_sources"]}
    require(set(expected_output_sources) == set(proposals), "Output/source inventory incomplete")
    require(all(sorted(expected_output_sources[o]) == sorted(s for s, row in lineage.items()
            if row["output_ordinal"] == o) for o in proposals), "Lineage and output/source lists differ")
    fallbacks = []
    for ordinal in sorted(sources):
        source, link = sources[ordinal], lineage[ordinal]
        parent = case["parents"][ordinal]
        require(source["source_sha256"] == link["source_sha256"] == _sha256(parent), "Parent source hash differs")
        require(source["output_ordinal"] == link["output_ordinal"]
                and source["normalization_complete"] == link["normalization_complete"], "Source lineage differs")
        if source["normalization_complete"]:
            continue
        counts["fallback_source_inventory"] += 1
        output = source["output_ordinal"]
        require(_sha256(source["source_hypothesis"]) == _sha256(parent) == by_output[output]["hypothesis_sha256"],
                "Full original fallback hypothesis was not preserved")
        for vi in parent["supporting_views"]:
            require(parent["matches"][vi]["candidate_index"] < len(case["original_views"][vi]["candidates"]),
                    "Fallback switched to appended candidate")
        counts["fallback_full_receipt_reuses"] += 1
        fallbacks.append(dict(source_ordinal=ordinal, source_sha256=source["source_sha256"],
            output_ordinal=output, original_family_state=source["state"],
            original_terminal_state=source["terminal_state"], raw_witness=by_output[output]["raw_witness"],
            raw_audit_error=by_output[output]["error"],
            reused_complete_output_audit_sha256=_sha256(by_output[output]["raw_audit"]),
            reuse_reason="exact_same_hypothesis_candidate_views_frames_and_marks", source_exclusion_allowed=False))
    possible = sorted(o for o, row in old_audits.items() if row["state"] in ("supported", "unresolved"))
    supported = sorted(o for o in possible if old_audits[o]["state"] == "supported")
    matrix = {(row["partial_ordinal"], row["covering_ordinal"]): row["compatible"]
              for row in identity["compatibility_audit"]}
    require(len(matrix) == len(identity["compatibility_audit"])
            and set(matrix) == {(a, b) for a in possible for b in possible if a != b},
            "Complete original direct-compatibility matrix required")
    counterfactual = dict(state="unavailable_due_to_audit_errors", publication_allowed=False)
    if not counts["raw_audit_errors"]:
        witnessed = sorted(row["output_ordinal"] for row in outputs if row["raw_witness"])
        remaining = [o for o in possible if o not in witnessed]
        winners = [o for o in supported if o in remaining and all(q == o or matrix[q, o] for q in remaining)]
        counterfactual.update(state="diagnostic_only", original_possible=possible, original_supported=supported,
            witnessed_output_ordinals=witnessed, removed_possible=[o for o in possible if o in witnessed],
            remaining_possible=remaining, remaining_old_supported=[o for o in supported if o in remaining],
            directly_covering_old_supported=winners, original_search_complete=identity["search_complete"],
            new_geometry_constructed=False, original_identity_changed=False, source_exclusion_allowed=False)
    clear_control_valid = not any(by_output[o]["raw_witness"] for o in supported)
    require(clear_control_valid, "Previously supported identity gained contradictory raw evidence")
    before = case["input_sha256"]
    require(_sha256({k: v for k, v in case.items() if k != "input_sha256"}) == before, "Inventory mutated inputs")
    return dict(case_id=case["case_id"], input_sha256=before, counts=dict(counts), outputs=outputs,
        fallbacks=fallbacks, original_mark_states=dict(Counter(row["state"] for row in old_audits.values())),
        original_identity={k: copy.deepcopy(identity.get(k)) for k in
            ("state", "reason", "selected_ordinal", "supported_count", "possible_count", "direct_covering_ordinals")},
        original_qualification=case["qualification"],
        original_cylinder_identity={k: copy.deepcopy(case["cylinder_identity"].get(k)) for k in
            ("state", "reason", "selected_ordinal", "supported_count", "possible_count", "direct_covering_ordinals")},
        cylinder_proposal_count=len(case["cylinder_proposals"]),
        original_arm_origin_maps=case["origin_maps"], counterfactual=counterfactual,
        original_blocking_fallback_sources=case["family"]["blocking_fallback_source_ordinals"],
        old_blockers_with_new_raw_witness=[f["source_ordinal"] for f in fallbacks
            if f["original_family_state"] == "blocked" and f["raw_witness"]],
        old_blockers_without_new_raw_witness=[f["source_ordinal"] for f in fallbacks
            if f["original_family_state"] == "blocked" and not f["raw_witness"]],
        supported_control_preserved=clear_control_valid, elapsed_seconds=time.perf_counter()-started,
        publication_allowed=False, source_exclusion_allowed=False, gt_read=False)


def freeze():
    started = time.perf_counter()
    cases = load_cases()
    inputs = {relative(path): sha(path) for path in input_paths()}
    sources = {relative(path): sha(path) for path in source_paths()}
    RUN.mkdir(exist_ok=False)
    for name in sources:
        target = RUN / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write(RUN / "plan.json", dict(run_id=RUN.name, version=VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(), input_hashes=inputs, source_hashes=sources,
        case_input_hashes={k: v["input_sha256"] for k, v in cases.items()}, cases=list(CASE_IDS),
        expected_inventory={k: dict(outputs=len(v["proposals"]), sources=len(v["parents"]),
            fallbacks=sum(not s["normalization_complete"] for s in v["family"]["source_audit"]))
            for k, v in cases.items()},
        publication_allowed=False, source_exclusion_allowed=False, gt_read=False,
        freeze_seconds=time.perf_counter()-started))
    print(json.dumps(dict(state="frozen", run_id=RUN.name, plan_sha256=sha(RUN / "plan.json"))))


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        require(sha(ROOT / name) == digest, "Frozen dependency changed: " + name)
    write(RUN / "normal-started.json", dict(created_at_utc=datetime.now(timezone.utc).isoformat()))
    cases = load_cases()
    rows, counts = [], Counter()
    for case_id in CASE_IDS:
        require(cases[case_id]["input_sha256"] == plan["case_input_hashes"][case_id], "Case input binding changed")
        try:
            result = diagnose_case(cases[case_id])
            counts.update(result["counts"])
            path = RUN / (case_id + "-inventory.json")
            write(path, result)
            rows.append(dict(case_id=case_id, state="complete", error=None, counts=result["counts"],
                original_mark_states=result["original_mark_states"], counterfactual=result["counterfactual"],
                original_identity=result["original_identity"], original_cylinder_identity=result["original_cylinder_identity"],
                old_blockers_with_new_raw_witness=result["old_blockers_with_new_raw_witness"],
                old_blockers_without_new_raw_witness=result["old_blockers_without_new_raw_witness"],
                supported_control_preserved=result["supported_control_preserved"],
                elapsed_seconds=result["elapsed_seconds"], artifact_path=relative(path), artifact_sha256=sha(path)))
        except Exception as error:
            counts["case_errors"] += 1
            rows.append(dict(case_id=case_id, state="error", error=repr(error)))
            write(RUN / (case_id + "-error.json"), rows[-1])
    counts.setdefault("case_errors", 0)
    normal = dict(run_id=RUN.name, plan_sha256=sha(RUN / "plan.json"), cases=rows, counts=dict(counts),
        elapsed_seconds=time.perf_counter()-started, model_calls=0, geometry_fit_calls=0,
        raw_rematching_calls=0, scoring_calls=0, gt_read=False, publication_allowed=False,
        source_exclusion_allowed=False, scope="full_saved_candidate_inventory_seen_data_nonpublishing_diagnosis")
    write(RUN / "normal.json", normal)
    print(json.dumps(normal, ensure_ascii=False, indent=2))
    if counts["case_errors"] or counts["raw_audit_errors"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "freeze", "normal"))
    stage = parser.parse_args().stage
    sys.addaudithook(guard)
    if stage == "preflight":
        cases = load_cases()
        print(json.dumps({key: dict(outputs=len(c["proposals"]), sources=len(c["parents"]))
                          for key, c in cases.items()}))
    elif stage == "freeze":
        freeze()
    else:
        normal()


if __name__ == "__main__":
    main()
