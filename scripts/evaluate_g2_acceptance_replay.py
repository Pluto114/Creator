"""Score the complete two-repeat acceptance rehearsal only after normal sealing."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter

import run_g2_acceptance_replay as runner
from creator_eval.fixture_physical_metrics import POLICY
from run_g1_object_stroke_chain_readout import score_geometry

ROOT, RUN = runner.ROOT, runner.RUN
CASES = ("r01", "r02", "r03", "chair01", "aframe01")
ARMS = ("base", "baseline", "cylinder_support", "depth_tls_single_span",
        "depth_ransac_single_span", "baseline_boundary")
SCALES = (0.0025, 0.005)
METHODS = ("baseline", "cylinder_support", "baseline_boundary")
CONTROLS = ("base", "depth_tls_single_span", "depth_ransac_single_span")
EPSILON = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def key(row):
    return tuple(row[name] for name in ("repeat", "case_id", "variant", "fraction"))


def verify_normal():
    plan, frozen = runner.frozen_plan()
    normal, manifest = read(RUN / "normal.json"), read(RUN / "manifest.json")
    require(manifest["state"] == "normal_complete" and normal["gt_read"] is False,
            "Normal has not completed without truth reads")
    require(manifest["normal_sha256"] == digest(RUN / "normal.json") and
            manifest["plan_sha256"] == normal["plan_sha256"] == frozen["plan_sha256"],
            "Normal/plan binding failed")
    require(all(manifest[name] is True for name in (
        "all_workers_complete", "execution_complete", "evaluation_allowed")),
        "Execution failure blocks opening ground truth")
    require(not any(normal["counts"][name] for name in (
        "failed_rows", "failed_parent_rows", "worker_failures")), "Execution failed")
    expected = {(rep, cid, arm, scale) for rep in (0, 1) for cid in CASES
                for arm in ARMS for scale in SCALES}
    for field in ("rows", "parent_rows"):
        rows = normal[field]
        require(len(rows) == 120 and {key(row) for row in rows} == expected,
                "Complete unique inventory required: " + field)
        require(all(row.get("error") is None and row["graph"]["state"] == "complete"
                    and row["gt_read"] is False for row in rows), "Incomplete normal row")
    require(len(normal["workers"]) == 10, "Ten fresh worker receipts required")
    for worker in normal["workers"]:
        folder = runner.case_folder(worker["repeat"], worker["case_id"])
        require(worker["success"] is True and worker["artifact_bindings_verified"] is True,
                "Worker output has not been verified")
        require(digest(folder / "completed.json") == worker["completion_sha256"], "Completion changed")
        completion = read(folder / "completed.json")
        require(digest(folder / "output-binding.json") == worker["output_binding_sha256"] ==
                completion["output_binding_sha256"], "Output binding changed")
        require(digest(folder / "normal.json") == worker["normal_sha256"] ==
                completion["normal_sha256"], "Case normal changed")
        require(digest(folder / "repeatability-case.json") == worker["repeatability_case_sha256"] ==
                completion["repeatability_case_sha256"], "Case comparison receipt changed")
        runner.verify_output_binding(folder, read(folder / "output-binding.json"))
    require(plan["config"]["quality_delta_epsilon"] == EPSILON, "Metric epsilon changed")
    require(plan["physical_policy"] == POLICY, "Physical metric policy changed")
    return plan, normal, manifest


def false_length(physical):
    if physical is None:
        return None
    length, precision = physical["total_length_m"], physical["precision_fraction"]
    if length == 0:
        return 0.0
    return None if precision is None else length * (1.0 - precision)


def score_all(rows, truths, cache, counts):
    for row in rows:
        declaration = truths[row["case_id"]]
        target = declaration["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declaration["gap_segment"]] if "gap_segment" in declaration else []
        for output in ("common", "native"):
            state, segments = ((row["graph"]["state"], row["graph"]["segments"])
                if output == "common" else (row["native_state"], row["native_segments"]))
            applicable = output == "common" or row["variant"] != "base"
            if not applicable:
                require(state == "complete" and row["native_source_state"] == "base"
                        and len(segments) == 0, "Original base centerline convention changed")
                physical, error = None, None
            else:
                require(state == "complete", "Applicable geometry must be complete")
                identity = canonical(dict(case_id=row["case_id"], state=state,
                                          segments=segments, policy=POLICY))
                if identity not in cache:
                    counts["fresh_geometry_score_calls"] += 1
                    cache[identity] = score_geometry(state, segments, truth, gaps)
                else:
                    counts["same_evaluation_exact_geometry_reuses"] += 1
                physical, error = copy.deepcopy(cache[identity])
            row[output + "_evaluation"] = dict(applicable=applicable, physical=physical,
                scoring_error=error, state=state, empty=len(segments) == 0,
                false_predicted_length_m=false_length(physical),
                unavailable_reason=None if applicable else "base_has_no_native_centerline")


def comparison(control, current, output):
    a, b = (row[output + "_evaluation"] for row in (control, current))
    applicable = a["applicable"] and b["applicable"]
    available = applicable and a["physical"] is not None and b["physical"] is not None
    ap, bp = a["physical"], b["physical"]
    clean = ap is not None and ap["precision_fraction"] == 1.0 and (
        ap["recovery_fraction"] is not None and ap["recovery_fraction"] > 0)
    dr = (bp["recovery_fraction"] - ap["recovery_fraction"] if available and
        ap["recovery_fraction"] is not None and bp["recovery_fraction"] is not None else None)
    df = (b["false_predicted_length_m"] - a["false_predicted_length_m"] if available and
        a["false_predicted_length_m"] is not None and b["false_predicted_length_m"] is not None else None)
    dg = bp["guarded_gap_false_length_m"] - ap["guarded_gap_false_length_m"] if available else None
    return dict(repeat=current["repeat"], case_id=current["case_id"], variant=current["variant"],
        fraction=current["fraction"], control_variant=control["variant"], output=output,
        applicable=applicable, available=available, control_clean=clean,
        recovery_delta=dr, false_length_delta_m=df, guarded_gap_delta_m=dg,
        clean_recovery_loss=clean and (dr is None or dr < -EPSILON),
        false_length_increase=df is not None and df > EPSILON,
        guarded_gap_increase=dg is not None and dg > EPSILON,
        recovery_gain=dr is not None and dr > EPSILON)


def count_comparisons(rows):
    names = ("clean_recovery_loss", "false_length_increase", "guarded_gap_increase", "recovery_gain")
    return dict(comparisons=len(rows), unavailable=sum(not r["available"] for r in rows),
                **{name: sum(bool(r[name]) for r in rows) for name in names})


def protected(rows):
    return all(row["available"] and not any(row[name] for name in (
        "clean_recovery_loss", "false_length_increase", "guarded_gap_increase")) for row in rows)


def evaluate():
    started = time.perf_counter()
    plan, normal, manifest = verify_normal()
    write(RUN / "evaluation-started.json", dict(normal_sha256=manifest["normal_sha256"],
        scope="all normal records sealed before first ground truth read"))
    truths, truth_hashes = {}, {}
    for cohort, declaration in plan["truths"].items():
        path = ROOT / declaration["path"]
        require(digest(path) == declaration["sha256"], "Predeclared truth changed")
        truth_hashes[cohort] = declaration["sha256"]
        truths.update({c["case_id"]: c["declared"] for c in read(path)["cases"]})
    require(set(truths) == set(CASES), "Complete five-case truth inventory required")
    cache, counts = {}, Counter()
    score_all(normal["parent_rows"], truths, cache, counts)
    score_all(normal["rows"], truths, cache, counts)
    current, parent = ({key(row): row for row in normal[field]}
                       for field in ("rows", "parent_rows"))
    relative, controls, boundary, base_gains = [], [], [], []
    for identity, row in current.items():
        for output in ("common", "native"):
            if output == "native" and row["variant"] == "base":
                continue
            relative.append(comparison(parent[identity], row, output))
        if row["variant"] in METHODS:
            rep, cid, arm, scale = identity
            for output in ("common", "native"):
                for control in CONTROLS:
                    if output == "native" and control == "base":
                        continue
                    controls.append(comparison(current[(rep, cid, control, scale)], row, output))
            if arm != "cylinder_support":
                base_gains.append(comparison(current[(rep, cid, "base", scale)], row, "common"))
            if arm == "baseline_boundary":
                for output in ("common", "native"):
                    boundary.append(comparison(current[(rep, cid, "baseline", scale)], row, output))
    summaries = []
    for rep in (0, 1):
        rel = [r for r in relative if r["repeat"] == rep]
        ctl = [r for r in controls if r["repeat"] == rep and r["output"] == "common"]
        gain = [r for r in base_gains if r["repeat"] == rep]
        values = [r for r in normal["rows"] + normal["parent_rows"] if r["repeat"] == rep]
        errors = sum(bool(r[o + "_evaluation"]["scoring_error"]) for r in values for o in ("common", "native"))
        passed = not errors and protected(rel) and protected(ctl) and any(r["recovery_gain"] for r in gain)
        summaries.append(dict(repeat=rep, total_rows=len(values), scoring_errors=errors,
            development_gate_passed=passed, relative_parent=count_comparisons(rel),
            same_batch_common_controls=count_comparisons(ctl),
            native_control_diagnostics=count_comparisons([r for r in controls
                if r["repeat"] == rep and r["output"] == "native"]),
            baseline_or_boundary_vs_base=count_comparisons(gain),
            boundary_vs_baseline={o: count_comparisons([r for r in boundary
                if r["repeat"] == rep and r["output"] == o]) for o in ("common", "native")},
            empty_outputs={o: sum(r[o + "_evaluation"]["empty"] for r in values
                if r[o + "_evaluation"]["applicable"]) for o in ("common", "native")}))
    result = dict(run_id=RUN.name, normal_sha256=manifest["normal_sha256"],
        plan_sha256=normal["plan_sha256"], physical_policy=POLICY, truth_hashes=truth_hashes,
        rows=normal["rows"], parent_rows=normal["parent_rows"], repeat_summaries=summaries,
        relative_parent_comparisons=relative, same_batch_comparisons=controls,
        boundary_comparisons=boundary, base_gain_comparisons=base_gains,
        scoring_counts=dict(counts), gt_read=True, elapsed_seconds=time.perf_counter()-started,
        both_development_gates_passed=all(r["development_gate_passed"] for r in summaries),
        independent_confirmation=False, stable_promotion_allowed=False, formal_G2_GO=False,
        scope="Seen five-case current-version paired quality rehearsal; repeatability assessed separately")
    write(RUN / "evaluation.json", result)
    print(json.dumps(dict(repeat_summaries=summaries, scoring_counts=dict(counts)), ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
