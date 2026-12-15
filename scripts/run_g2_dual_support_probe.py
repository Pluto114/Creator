"""Frozen, nonpublishing three-source developer probe; no GT or model calls."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import rod_dual_support_search as search  # noqa: E402
from creator_eval.rod_compatible_evidence_identity import select_stroke_identity  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from creator_eval.rod_fixture_finite import _export_diagnostics  # noqa: E402
from creator_eval.rod_foreground_identity import build_anchor_proposals  # noqa: E402

VERSION = "dual-support-source-probe-1"
RUN_ID = "g2-dual-support-probe-20261108-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
PRIOR = ROOT / ".runtime/experiments/g2-source-aware-rgb-gap-dev-20261107-001"
DIAG = ROOT / ".runtime/diagnostics/g2-rgb-gap-source-diagnosis-20261107-001"
EXTRACT = DIAG / "extraction-attempt-001"
PROTOCOL = ROOT / "docs/experiments/2026-11-08-g2-dual-support-probe-protocol.md"
INVENTORY = (("gap02", 190), ("gap02", 230), ("gap01", 0))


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
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def guard(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes)):
        return
    value = str(args[0]).replace("\\", "/").lower()
    if ("/data/eval_gt/" in value or "/evaluation" in value
            or "generation_v1.json" in value or value.endswith("gap02/native-flow.json")
            or value.endswith("gap02-native-flow.json.gz")):
        raise PermissionError("Normal-only probe forbids this input: " + value)


def input_paths():
    return [PRIOR / "plan.json", PRIOR / "independent-review.json", DIAG / "diagnosis.json",
            PRIOR / "cases/gap01/native-flow.json", PRIOR / "cases/gap01/rgb.json",
            PRIOR / "cases/gap02/rgb.json",
            *[EXTRACT / f"original-view-{i}.json" for i in range(5)],
            *[EXTRACT / f"source-{i}-parent-hypothesis.json" for i in (190, 230)]]


def source_paths():
    # Static import closure only: no runtime data, model weights or entire repo.
    import ast
    base = ROOT / "experiments/src/creator_eval"
    pending = [base / name for name in ("rod_dual_support_search.py",
        "rod_compatible_evidence_identity.py", "rod_fixed_point_association.py",
        "rod_fixture_finite.py", "rod_foreground_identity.py")]
    found = set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module] if node.module else [alias.name for alias in node.names]
                for name in names:
                    candidate = base / (name.replace(".", "/") + ".py")
                    if candidate.is_file():
                        pending.append(candidate)
    return sorted(found | {Path(__file__).resolve(), PROTOCOL,
        ROOT / "tests/test_g2_dual_support_search.py"})


def load_inputs():
    if sha(PRIOR / "plan.json") != "eebfab9c93751d33f3381bf8a5b33f4108d80be60b1f91a4f2be8bd5d9c1f5f9":
        raise ValueError("Prior plan changed")
    diagnosis = read(DIAG / "diagnosis.json")
    if sha(DIAG / "diagnosis.json") != "d953c5063ca2f37350b69212e236dc035b93abcedd6b7873d0f86dded9cb8494":
        raise ValueError("Prior diagnosis changed")
    for path in input_paths():
        expected = diagnosis["normal_input_files"].get(relative(path))
        if expected and sha(path) != expected["sha256"]:
            raise ValueError("Verified normal fragment changed: " + relative(path))
    previous_review = read(PRIOR / "independent-review.json")
    clear = next(c for c in previous_review["case_results"] if c["case_id"] == "gap01")
    if sha(PRIOR / "cases/gap01/native-flow.json") != clear["native_flow_stream"]["sha256"]:
        raise ValueError("Clear control normal flow changed")
    plan = read(PRIOR / "plan.json")
    clear_flow = read(PRIOR / "cases/gap01/native-flow.json")["result"]
    views = {"gap01": clear_flow["original_views"],
             "gap02": [read(EXTRACT / f"original-view-{i}.json") for i in range(5)]}
    rgb = {case: read(PRIOR / f"cases/{case}/rgb.json") for case in views}
    probes = []
    for case, ordinal in INVENTORY:
        source = (clear_flow["parent"]["association"]["selected"] if case == "gap01" else
                  read(EXTRACT / f"source-{ordinal}-parent-hypothesis.json"))
        if [v["view_id"] for v in views[case]] != [f["view_id"] for f in rgb[case]["frames"]]:
            raise ValueError("View/measurement order differs")
        for view, frame in zip(views[case], rgb[case]["frames"]):
            if view["rgb_sha256"] != frame["rgb_sha256"]:
                raise ValueError("View and original measurement RGB differ")
        probes.append(dict(probe_id=f"{case}-source-{ordinal}", case_id=case,
            source_ordinal=ordinal, source=source, views=views[case],
            observations=[frame["observations"] for frame in rgb[case]["frames"]],
            anchors=plan["anchors"][case]))
    return probes, plan["method"]


def export(value):
    def keys(item):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                if type(key) not in (str, int) or str(key) in result:
                    raise ValueError("Unsupported or colliding diagnostic key")
                result[str(key)] = keys(child)
            return result
        if isinstance(item, (list, tuple)):
            return [keys(x) for x in item]
        if isinstance(item, np.ndarray):
            return keys(item.tolist())
        if isinstance(item, np.generic):
            return keys(item.item())
        return item
    return _export_diagnostics(keys(value))


def finite_probe(probe, result, method):
    views = copy.deepcopy(probe["views"])
    terminals = []
    for solution in result["solutions"]:
        source = copy.deepcopy(probe["source"])
        supporting = source["supporting_views"]
        matches = [dict(candidate_index=None, residual_px=None, projected_line=None,
                        state="outside_frozen_support") for _ in views]
        for vi in supporting:
            index = len(views[vi]["candidates"])
            views[vi]["candidates"].append(copy.deepcopy(solution["candidates"][vi]))
            matches[vi] = dict(candidate_index=index, residual_px=solution["residuals"][vi],
                               projected_line=solution["projected_lines"][vi])
        source.update(model=copy.deepcopy(solution["model"]), matches=matches,
            residual_median_px=float(np.median(list(solution["residuals"].values()))),
            final_fit_views=list(supporting),
            final_fit_candidate_indices=[matches[v]["candidate_index"] for v in supporting],
            final_fit_raw_assignment=copy.deepcopy(solution["raw_assignment"]))
        terminals.append(source)
    association = dict(state="ambiguous" if len(terminals) > 1 else "accepted" if terminals else "rejected",
        reason="nonpublishing_single_source_reachable_solutions", search_complete=result["search_complete"],
        selected=terminals[0] if terminals else None, alternatives=terminals[1:])
    bundle = build_anchor_proposals(association, views, probe["observations"], method["extent"])
    identity = select_stroke_identity(bundle, views, probe["observations"], probe["anchors"])
    counts = dict(finite_bound_calls=len(bundle["proposals"]), compatible_identity_calls=1,
        finite_axis_fit_attempts=sum("line" in p["finite"] or any(
            reason.startswith("candidate_fit_degenerate:") for reason in p["finite"]["rejection_reasons"])
            for p in bundle["proposals"]),
        finite_leave_one_out_fit_attempts=sum(len(p["finite"].get("geometry", {}).get("leave_one_out", []))
            for p in bundle["proposals"]))
    return dict(association=association, views=views, bundle=bundle, identity=identity, counts=counts,
        scope="same_source_reachable_solutions_only_not_complete_family_or_case", publication_allowed=False)


def freeze():
    started = time.perf_counter()
    probes, method = load_inputs()
    inputs = {relative(p): sha(p) for p in input_paths()}
    sources = {relative(p): sha(p) for p in source_paths()}
    RUN.mkdir(exist_ok=False)
    for name in sources:
        target = RUN / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    plan = dict(run_id=RUN_ID, version=VERSION, created_at_utc=datetime.now(timezone.utc).isoformat(),
        inventory=[{k: p[k] for k in ("probe_id", "case_id", "source_ordinal")} for p in probes],
        maximum_expanded_states=32, method=method, input_hashes=inputs, source_hashes=sources,
        probe_input_hashes={p["probe_id"]: _sha256(p) for p in probes},
        publication_allowed=False, gt_read=False, development_seen_inputs=True,
        quality_evaluation_planned=False, freeze_seconds=time.perf_counter()-started)
    write(RUN / "plan.json", plan)
    print(json.dumps(dict(state="frozen", run_id=RUN_ID, source_count=len(sources),
        input_count=len(inputs), plan_sha256=sha(RUN / "plan.json")), ensure_ascii=False))


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    for name, digest in (plan["source_hashes"] | plan["input_hashes"]).items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen dependency changed: " + name)
    write(RUN / "normal-started.json", dict(created_at_utc=datetime.now(timezone.utc).isoformat()))
    probes, method = load_inputs()
    summaries, counts = [], Counter()
    for probe in probes:
        identifier = probe["probe_id"]
        if _sha256(probe) != plan["probe_input_hashes"][identifier]:
            raise ValueError("Probe semantic inputs changed")
        before = time.perf_counter()
        result, finite = None, None
        try:
            counts["search_source_calls"] += 1
            result = search.search_source(probe["source"], probe["views"], probe["observations"],
                method["association_common"], method["extent"], method["image_hypotheses"],
                maximum_expanded_states=32)
            search_seconds = time.perf_counter()-before
            counts.update(result["counts"])
            before_finite = time.perf_counter()
            counts["finite_probe_calls"] += 1
            finite = finite_probe(probe, result, method)
            finite_seconds = time.perf_counter()-before_finite
            counts.update(finite["counts"])
            if _sha256(probe) != plan["probe_input_hashes"][identifier]:
                raise ValueError("Probe mutated its original inputs")
            record = dict(probe_id=identifier, original_input=probe, result=result, finite_check=finite,
                search_seconds=search_seconds, finite_identity_seconds=finite_seconds,
                publication_allowed=False, gt_read=False)
            before_write = time.perf_counter()
            path = RUN / (identifier + ".json.gz")
            with path.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0,
                                                        compresslevel=1) as packed:
                for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(export(record)):
                    packed.write(chunk.encode("utf-8"))
            export_seconds = time.perf_counter()-before_write
            summaries.append(dict(probe_id=identifier, state="complete", error=None,
                search_complete=result["search_complete"], budget_exhausted=result["budget_exhausted"],
                solution_count=len(result["solutions"]), frontier_states=len(result["frontier"]),
                counts={**result["counts"], **finite["counts"]},
                conditional_identity_state=finite["identity"]["state"],
                conditional_identity_reason=finite["identity"]["reason"],
                finite_states=[dict(ordinal=p["ordinal"], state=p["finite"]["state"],
                    reason=p["finite"].get("rejection_reasons", []),
                    segment_count=len(p["finite"]["segments"])) for p in finite["bundle"]["proposals"]],
                search_seconds=search_seconds, finite_identity_seconds=finite_seconds,
                export_write_seconds=export_seconds, artifact_path=relative(path),
                artifact_sha256=sha(path), artifact_bytes=path.stat().st_size,
                publication_allowed=False))
        except Exception as error:
            counts["execution_errors"] += 1
            summaries.append(dict(probe_id=identifier, state="error", error=repr(error),
                elapsed_seconds=time.perf_counter()-before, publication_allowed=False))
            write(RUN / (identifier + "-error.json"), export(dict(**summaries[-1],
                returned_search=result, returned_finite_check=finite,
                unreturned_internal_attempt_counts="unknown_if_execution_failed_inside_stage")))
    counts["completed_probes"] = sum(s["state"] == "complete" for s in summaries)
    counts.setdefault("execution_errors", 0)
    report = dict(run_id=RUN_ID, plan_sha256=sha(RUN / "plan.json"), probes=summaries, counts=dict(counts),
        elapsed_seconds=time.perf_counter()-started, gt_read=False, model_calls=0, quality_scoring_calls=0,
        publication_allowed=False, scope="three_declared_seen_source_probes_not_full_family_or_case",
        counter_scope="actual_call_entries_plus_returned_stage_receipts; failed_unreturned_internal_attempts_unknown")
    write(RUN / "normal.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if counts["execution_errors"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "freeze", "normal"))
    args = parser.parse_args()
    sys.addaudithook(guard)
    if args.stage == "preflight":
        probes, _ = load_inputs()
        print(json.dumps(dict(state="preflight_passed", probes=[p["probe_id"] for p in probes],
            sources_available=all(p.exists() for p in source_paths()), input_count=len(input_paths()))))
    elif args.stage == "freeze":
        freeze()
    else:
        normal()


if __name__ == "__main__":
    main()
