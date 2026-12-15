"""One new selector on frozen counterexamples, then cached RGB-object bundles."""

import argparse
import copy
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_evidence_dominance_identity as previous
import run_g2_evidence_dominance_stress as stress
from creator_eval import rod_compatible_evidence_identity as identity
from creator_eval.rod_fixture_finite import _export_diagnostics, canonical_hash

g2 = previous.g2
ROOT, read, write, digest, require = g2.ROOT, g2.read, g2.write, g2.digest, previous.require
RUN_ID = "g2-compatible-evidence-identity-dev-20261030-001"
CONFIG = ROOT / "configs/g2_compatible_evidence_identity_dev_v1.json"
STRESS_SOURCE = "g2-evidence-dominance-stress-20261029-003"
REAL_SOURCE = "g2-evidence-dominance-identity-dev-20261029-002"
TRACK = "compatible_evidence_identity"
REAL_OLD_TRACK = "evidence_dominance_identity"
ZERO_COST = dict(new_da3_calls=0, new_rgb_calibrations=0, new_annotations=0,
    association_search_calls=0, cylinder_selection_calls=0, bundle_build_calls=0,
    finite_proposal_builds=0, physical_deepseek_calls=0)


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def real_key(row):
    return row["case_id"], row["process_res"], row["variant"], row["fraction"]


def native_key(row):
    return row["case_id"], row["family"]


def check_source(run):
    plan, normal, manifest = [read(run / n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(normal["gt_read"] is False and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(run / "normal.json")
        and manifest["plan_sha256"] == normal["plan_sha256"] == digest(run / "plan.json"),
        "Source normal/plan identity differs")
    return plan, normal


def freeze(run):
    started = time.perf_counter()
    require(run.name == RUN_ID and not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["identity_version"] == identity.VERSION
        and config["stress_source_run_id"] == STRESS_SOURCE and config["real_source_run_id"] == REAL_SOURCE,
        "Fixed protocol differs")
    old_stress, old_real = source_dir(STRESS_SOURCE), source_dir(REAL_SOURCE)
    sp, sn = check_source(old_stress)
    rp, rn = check_source(old_real)
    stress.validate_rows(sn["rows"])
    controls = [r for r in rn["rows"] if r["track"] == REAL_OLD_TRACK]
    previous.validate_rows(controls, (REAL_OLD_TRACK,))
    paths = {CONFIG}
    for source in (old_stress, old_real):
        paths.update(source / n for n in ("plan.json", "normal.json", "manifest.json"))
    stress_bindings = []
    for binding in sp["bindings"]:
        path = ROOT / binding["input_path"]
        require(digest(path) == binding["input_sha256"], "Cached analytic input changed")
        paths.add(path)
        bundles = {}
        for family in stress.FAMILIES:
            rows = [r for r in sn["rows"] if native_key(r) == (binding["case_id"], family)]
            require(len(rows) == 2 and all(r["native_state"] == "complete" for r in rows), "Missing old stress rows")
            bundle_path = ROOT / rows[0]["bundle_path"]
            require(all(r["bundle_sha256"] == digest(bundle_path) for r in rows), "Cached stress bundle changed")
            bundles[family] = dict(path=g2.relative(bundle_path), sha256=digest(bundle_path))
            paths.add(bundle_path)
        stress_bindings.append(dict(binding, bundles=bundles))
    for binding in rp["bindings"]:
        for key in ("raw_path", "rods_path", "context_path"):
            path = ROOT / binding[key]
            require(digest(path) == rp["direct_input_hashes"][g2.relative(path)], "Real direct input changed")
            paths.add(path)
        base_path = ROOT / binding["base_path"]
        base = read(base_path / "manifest.json")
        paths.add(base_path / "manifest.json")
        require(base["content_id"] == binding["base_snapshot_id"], "Base identity differs")
        for array in base["arrays"].values():
            path = base_path / array["file"]
            require(path.parent == base_path and digest(path) == array["sha256"], "Base array changed")
            paths.add(path)
        for bundle in binding["bundles"].values():
            path = ROOT / bundle["path"]
            require(digest(path) == bundle["sha256"], "Real finite cache changed")
            previous.validate_bundle(read(path), bundle["proposal_count"])
            paths.add(path)
    sources = g2.source_paths() | {Path(m.__file__).resolve() for m in
        (identity, previous, previous.previous, previous.parent, stress, stress.strict, stress.dominance, stress.foreground)}
    sources.add(Path(__file__).resolve())
    hashes = {g2.relative(p): digest(p) for p in sorted(sources)}
    for old in (sp, rp):
        for name, sha in old["source_hashes"].items():
            if name in hashes:
                require(hashes[name] == sha, "Reused algorithm source changed: " + name)
    run.mkdir(parents=True)
    for path in sources:
        target = run / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(CONFIG, run / "frozen-protocol.json")
    cached = [dict(copy.deepcopy(row), parent_source_run_id=REAL_SOURCE,
        parent_track=REAL_OLD_TRACK) for row in controls]
    write(run / "cached-real-normal.json", dict(rows=cached, gt_read=False))
    plan = dict(run_id=RUN_ID, created_at=g2.now(), identity_policy=identity.POLICY,
        config_sha256=digest(CONFIG), source_hashes=hashes,
        direct_input_hashes={g2.relative(p): digest(p) for p in sorted(paths)},
        stress_bindings=stress_bindings, real_plan=rp,
        stress_source_run_id=STRESS_SOURCE, real_source_run_id=REAL_SOURCE,
        stress_expected_new_rows=16, real_expected_new_rows=48,
        stress_expected_cached_rows=32, real_expected_cached_rows=48,
        physical_policy=g2.PHYSICAL_POLICY, independent_confirmation=False,
        evaluation_controls_read_only_after_normal=True, gt_read=False, **ZERO_COST)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        cached_normal_sha256=digest(run / "cached-real-normal.json"), elapsed_seconds=time.perf_counter()-started))
    print("COMPATIBLE_FROZEN", run.name, flush=True)


def frozen_plan(run):
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == run.name == RUN_ID and frozen["state"] == "frozen"
        and frozen["plan_sha256"] == digest(run / "plan.json")
        and plan["config_sha256"] == digest(run / "frozen-protocol.json")
        and frozen["cached_normal_sha256"] == digest(run / "cached-real-normal.json")
        and plan["identity_policy"] == identity.POLICY and plan["physical_policy"] == g2.PHYSICAL_POLICY,
        "Frozen protocol differs")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Frozen source changed: " + name)
    return plan, frozen


def stress_normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    write(run / "stress-normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    rows, calls = [], 0
    for binding in plan["stress_bindings"]:
        payload = read(ROOT / binding["input_path"])
        require(digest(ROOT / binding["input_path"]) == binding["input_sha256"], "Analytic input changed")
        stress.validate_payload(payload)
        folder = run / binding["case_id"]
        folder.mkdir()
        for family in stress.FAMILIES:
            receipt = binding["bundles"][family]
            path = ROOT / receipt["path"]
            require(digest(path) == receipt["sha256"], "Stress finite bundle changed")
            bundle = read(path)["bundle"]
            row = dict(case_id=binding["case_id"], family=family, selector=TRACK,
                input_sha256=binding["input_sha256"], bundle_path=receipt["path"],
                bundle_sha256=receipt["sha256"], gt_read=False)
            begin = time.perf_counter()
            try:
                before = canonical_hash(bundle)
                calls += 1
                result = identity.select_stroke_identity(bundle, payload["views"], payload["observations"], payload["anchors"])
                require(canonical_hash(bundle) == before, "Selector mutated bundle")
                require(result["state"] in ("accepted", "rejected", "unresolved"), "Unknown selector state")
                if result["state"] == "accepted":
                    selected = next(p for p in bundle["proposals"] if p["ordinal"] == result["selected_ordinal"])
                    require(selected["finite"]["state"] == "accepted" and np.array_equal(
                        previous.segments(result["segments"]), previous.segments(selected["finite"]["segments"])),
                        "Only unchanged accepted finite proposal may be returned")
                else:
                    require(len(previous.segments(result["segments"])) == 0, "Nonaccepted output must be empty")
                target = folder / (family + "-identity.json")
                write(target, _export_diagnostics(dict(result=result, gt_read=False, bundle_sha256=receipt["sha256"])))
                row.update(native_state="complete", native_source_state=result["state"], native_segments=result["segments"],
                    selected_ordinal=result["selected_ordinal"], reason=result["reason"],
                    identity_path=g2.relative(target), identity_sha256=digest(target))
            except Exception as exc:
                row.update(native_state="error", native_source_state=None, native_segments=[], error=repr(exc))
            row["selector_elapsed_seconds"] = time.perf_counter()-begin
            rows.append(row)
        print("COMPATIBLE_STRESS", binding["case_id"], flush=True)
    require(len(rows) == len({native_key(r) for r in rows}) == 16, "Complete unique stress inventory required")
    data = dict(run_id=RUN_ID, rows=rows, gt_read=False, selector_calls=calls,
        failed_rows=sum(r["native_state"] != "complete" for r in rows), cached_bundle_count=16,
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], **ZERO_COST)
    write(run / "stress-normal.json", _export_diagnostics(data))
    write(run / "stress-manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "stress-normal.json"),
        plan_sha256=frozen["plan_sha256"], gt_read=False))
    return int(bool(data["failed_rows"]))


def complete_normal(run, prefix, frozen):
    data, manifest = read(run / (prefix+"-normal.json")), read(run / (prefix+"-manifest.json"))
    require(manifest["state"] == "normal_complete" and data["gt_read"] is False
        and manifest["normal_sha256"] == digest(run / (prefix+"-normal.json"))
        and manifest["plan_sha256"] == data["plan_sha256"] == frozen["plan_sha256"], "Complete normal required")
    return data, manifest


def stress_evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = complete_normal(run, "stress", frozen)
    write(run / "stress-evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    controls_path = source_dir(STRESS_SOURCE) / "evaluation.json"
    controls = read(controls_path)
    require(controls["normal_sha256"] == digest(source_dir(STRESS_SOURCE) / "normal.json")
        and controls["physical_policy"] == plan["physical_policy"], "Stress scoring controls differ")
    from run_g1_object_stroke_chain_readout import score_geometry

    truths = {}
    for binding in plan["stress_bindings"]:
        path = ROOT / binding["truth_path"]
        require(digest(path) == binding["truth_sha256"], "Frozen truth changed")
        truths[binding["case_id"]] = read(path)
    comparisons, rows = [], []
    for row in data["rows"]:
        truth = truths[row["case_id"]]
        physical, error = score_geometry(row["native_state"], row["native_segments"], truth["target_segments"], truth["gap_segments"])
        false = g2.false_predicted_length(row["native_state"], physical)
        accepted = row["native_state"] == "complete" and row["native_source_state"] == "accepted"
        new = dict(row, native_physical=physical, native_scoring_error=error,
            native_false_predicted_length_m=false, any_false_acceptance=None if false is None else accepted and false > 0)
        old = next(r for r in controls["rows"] if native_key(r) == native_key(row) and r["selector"] == "strict_identity")
        old_gap = None if old["native_physical"] is None else old["native_physical"]["guarded_gap_false_length_m"]
        gap = None if physical is None else physical["guarded_gap_false_length_m"]
        comparisons.append(dict(case_id=row["case_id"], family=row["family"],
            strict_source_state=old["native_source_state"], new_source_state=row["native_source_state"],
            introduced_false_acceptance=new["any_false_acceptance"] is True and old["any_false_acceptance"] is not True,
            guarded_gap_increment_m=None if gap is None or old_gap is None else gap-old_gap))
        rows.append(new)
    summary = dict(new_rows=len(rows), cached_control_rows=len(controls["rows"]), selector_calls=data["selector_calls"],
        failed_rows=data["failed_rows"], scoring_errors=sum(r["native_scoring_error"] is not None for r in rows),
        new_source_state_counts=dict(Counter(r["native_source_state"] for r in rows)),
        any_false_acceptance_count=sum(r["any_false_acceptance"] is True for r in rows),
        introduced_false_acceptance_count=sum(c["introduced_false_acceptance"] for c in comparisons),
        positive_guarded_gap_increment_count=sum(c["guarded_gap_increment_m"] is not None and c["guarded_gap_increment_m"] > 0 for c in comparisons),
        positive_control_acceptances=sum(r["case_id"] == "stress01" and r["native_source_state"] == "accepted" for r in rows))
    passed = all(summary[k] == 0 for k in ("failed_rows", "scoring_errors", "introduced_false_acceptance_count",
        "positive_guarded_gap_increment_count")) and summary["positive_control_acceptances"] == 2
    write(run / "stress-evaluation.json", dict(run_id=RUN_ID, rows=rows, cached_controls=controls["rows"],
        comparisons=comparisons, summary=summary, physical_policy=g2.PHYSICAL_POLICY,
        normal_sha256=manifest["normal_sha256"], control_evaluation_sha256=digest(controls_path),
        normal_elapsed_seconds=data["elapsed_seconds"], elapsed_seconds=time.perf_counter()-started,
        known_counterexamples=True, independent_confirmation=False, gt_read=True))
    write(run / "stress-gate.json", dict(passed=passed, policy=read(run / "frozen-protocol.json")["stress_gate"],
        stress_evaluation_sha256=digest(run / "stress-evaluation.json")))
    print("COMPATIBLE_STRESS_EVALUATED", summary, "gate", passed, flush=True)
    return int(not passed)


def real_normal(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    require(read(run / "stress-gate.json")["passed"] is True, "Core counterexample gate failed; stop route")
    write(run / "real-normal-started.json", dict(started_at=g2.now(), pid=os.getpid(), gt_read=False))
    cached = read(run / "cached-real-normal.json")["rows"]
    rows, captures = [], []
    # Reuse the exact prior native/readout adapter. Only the injected selector and
    # new row track differ; frozen historical source files are never edited.
    previous.identity = identity

    def output(path, value):
        if isinstance(value, dict) and value.get("track") == REAL_OLD_TRACK:
            value["track"] = TRACK
        write(path, value)

    previous.write = output
    for binding in plan["real_plan"]["bindings"]:
        selected = [r for r in cached if (r["case_id"], r["process_res"]) == (binding["case_id"], binding["process_res"])]
        result, capture = previous.run_snapshot(run, binding, selected, plan["real_plan"])
        rows.extend(result)
        captures.append(capture)
        print("COMPATIBLE_REAL", binding["case_id"], binding["process_res"], "reader", capture["full_reader_calls"], flush=True)
    previous.validate_rows(rows, (TRACK,))
    counts = {k: sum(c[k] for c in captures) for k in ("context_restore_calls", "cached_bundle_count",
        "cached_finite_proposals", "identity_calls", "boundary_refinement_calls", "full_reader_calls", "admission_calls", "cached_graph_rows", "failed_rows")}
    write(run / "real-normal.json", dict(run_id=RUN_ID, rows=rows, captures=captures, **counts,
        elapsed_seconds=time.perf_counter()-started, plan_sha256=frozen["plan_sha256"], gt_read=False, **ZERO_COST))
    write(run / "real-manifest.json", dict(state="normal_complete", normal_sha256=digest(run / "real-normal.json"),
        plan_sha256=frozen["plan_sha256"], gt_read=False))
    return int(bool(counts["failed_rows"]))


def real_evaluate(run):
    started = time.perf_counter()
    plan, frozen = frozen_plan(run)
    data, manifest = complete_normal(run, "real", frozen)
    write(run / "real-evaluation-started.json", dict(started_at=g2.now(), normal_sha256=manifest["normal_sha256"]))
    controls_path = source_dir(REAL_SOURCE) / "evaluation.json"
    controls = read(controls_path)
    require(controls["normal_sha256"] == digest(source_dir(REAL_SOURCE) / "normal.json")
        and controls["physical_policy"] == g2.PHYSICAL_POLICY, "Real evaluation controls differ")
    old = {real_key(r): r for r in controls["rows"] if r["track"] == REAL_OLD_TRACK}
    normal_controls = {real_key(r): r for r in read(run / "cached-real-normal.json")["rows"]}
    require(len(old) == len(normal_controls) == 48, "Complete scoring controls required")
    from run_g1_object_stroke_chain_readout import score_geometry

    truth_path = ROOT / "data/eval_gt" / plan["real_plan"]["scene_run_id"] / "manifest.json"
    require(digest(truth_path) == plan["real_plan"]["declared_truth_sha256"], "Predeclared real truth changed")
    truths = {c["case_id"]: c["declared"] for c in read(truth_path)["cases"]}
    rows, scoring_calls, cached_scores = [], 0, 0
    for original in data["rows"]:
        row = copy.deepcopy(original)
        control, normal_control = old[real_key(row)], normal_controls[real_key(row)]
        require(control["graph"] == normal_control["graph"] and control["native_segments"] == normal_control["native_segments"],
            "Evaluation control geometry differs from normal control")
        declared = truths[row["case_id"]]
        target = declared["target"]
        truth = target.get("segments", [target.get("endpoints")]) if target["present"] else []
        gaps = [declared["gap_segment"]] if "gap_segment" in declared else []
        for native in (False, True):
            metric, error_key, false_key = (("native_physical", "native_scoring_error", "native_false_predicted_length_m")
                if native else ("physical", "scoring_error", "false_predicted_length_m"))
            state = row["native_state"] if native else row["graph"]["state"]
            segments = row["native_segments"] if native else row["graph"]["segments"]
            old_state = control["native_state"] if native else control["graph"]["state"]
            old_segments = control["native_segments"] if native else control["graph"]["segments"]
            if state == old_state and segments == old_segments:
                for key in (metric, error_key, false_key):
                    row[key] = copy.deepcopy(control[key])
                cached_scores += 1
            elif state == "not_applicable":
                row[metric], row[error_key], row[false_key] = None, None, None
            else:
                row[metric], row[error_key] = score_geometry(state, segments, truth, gaps)
                row[false_key] = g2.false_predicted_length(state, row[metric])
                if row[metric] is not None:
                    row[metric]["false_predicted_length_m"] = row[false_key]
                scoring_calls += 1
        rows.append(row)
    summary = dict(new_rows=len(rows), cached_control_rows=len(old), failed_rows=data["failed_rows"],
        scoring_errors=sum(bool(r["scoring_error"] or r["native_scoring_error"]) for r in rows),
        fresh_geometry_scoring_calls=scoring_calls, cached_geometry_scores=cached_scores,
        native_source_state_counts=dict(Counter(str(r.get("native_source_state")) for r in rows)))
    write(run / "real-evaluation.json", dict(run_id=RUN_ID, rows=rows, cached_controls=list(old.values()),
        summary=summary, normal_counts={k: v for k, v in data.items() if k not in ("rows", "captures")},
        control_evaluation_sha256=digest(controls_path), normal_sha256=manifest["normal_sha256"],
        physical_policy=g2.PHYSICAL_POLICY, elapsed_seconds=time.perf_counter()-started,
        independent_confirmation=False, previously_seen_objects=True, gt_read=True))
    print("COMPATIBLE_REAL_EVALUATED", summary, flush=True)
    return int(bool(summary["failed_rows"] or summary["scoring_errors"]))


def normal_guard(event, arguments):
    stress.normal_guard(event, arguments)
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(arguments[0])).name
        if name in {"evaluation.json", "stress-evaluation.json", "real-evaluation.json"}:
            raise PermissionError("Normal may read only the stress gate, never evaluation rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "stress-normal", "stress-evaluate", "real-normal", "real-evaluate"))
    args = parser.parse_args()
    if args.stage in ("freeze", "stress-normal", "real-normal"):
        sys.addaudithook(normal_guard)
    result = globals()[args.stage.replace("-", "_")](source_dir(RUN_ID))
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
