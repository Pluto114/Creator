"""Non-publishing mark audit of already stored, geometrically rejected shadows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval.rod_compatible_evidence_identity import _fit_inputs  # noqa: E402
from creator_eval.rod_fixed_point_association import _sha256  # noqa: E402
from creator_eval.rod_foreground_identity import _anchor_support  # noqa: E402
from creator_eval.rod_stroke_identity import _validated_strokes  # noqa: E402

VERSION = "rejected-shadow-mark-diagnostic-1"
POLICY = dict(version=VERSION, geometry="stored_shadow_only_no_refit_or_new_geometry",
              unfit_view="unknown_without_projection_or_measurement_check",
              publication_allowed=False, source_exclusion_allowed=False,
              finite_gate_changed=False, marks_used_as_correspondences=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _shadow_binding(proposal, views):
    finite = proposal["finite"]
    require(finite["state"] == "rejected" and not len(finite["segments"]), "Rejected empty publication required")
    require(finite["ablations"]["geometric_gate"] is True, "Original geometric gate required")
    require(finite["geometry"]["passed"] is False, "Original geometry must remain failed")
    require(finite["rejection_reasons"], "Original rejection reasons required")
    _fit_inputs(proposal, views)
    evidence, config = finite["evidence"], finite["config"]
    require(evidence["view_ids"] == [v["view_id"] for v in views], "Evidence view order differs")
    parameters = np.asarray(evidence["parameters"], float)
    kept = np.asarray(evidence["kept_samples"])
    states = np.asarray(evidence["view_states"])
    require(parameters.ndim == 1 and np.isfinite(parameters).all() and np.all(np.diff(parameters) > 0),
            "Finite increasing original parameters required")
    require(kept.dtype == np.bool_ and kept.shape == parameters.shape, "Boolean original kept mask required")
    require(states.shape == (len(views), len(parameters)), "Evidence state shape differs")
    positive = np.sum(states == evidence["state_codes"]["positive"], axis=0)
    absent = np.sum(states == evidence["state_codes"]["absent"], axis=0)
    require(np.array_equal(positive, evidence["positive_view_counts"])
            and np.array_equal(absent, evidence["absent_view_counts"]), "Stored support counts differ")
    enough = positive >= config["minimum_positive_views"]
    veto = absent >= config["minimum_absent_views"]
    expected = enough & (~veto if finite["ablations"]["negative_veto"] else True)
    require(np.array_equal(expected, kept) and np.array_equal(enough, evidence["enough_positive"])
            and np.array_equal(veto, evidence["negative_veto_condition"]), "Shadow support policy differs")
    require(evidence["step"] == finite["camera_span"] * config["step_camera_span_fraction"],
            "Original sampling step differs")
    indices = np.flatnonzero(kept)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    intervals = np.asarray([[parameters[r[0]], parameters[r[-1]]] for r in runs
                            if len(r) >= config["minimum_run_samples"]], float).reshape(-1, 2)
    shadow = np.asarray(finite["shadow_segments"], float).reshape(-1, 2, 3)
    require(np.isfinite(shadow).all() and np.array_equal(intervals, finite["shadow_parameter_intervals"]),
            "Shadow intervals differ from original supported runs")
    reconstructed = np.asarray(finite["line"]["anchor"]) + intervals[..., None] * np.asarray(finite["line"]["direction"])
    require(np.array_equal(reconstructed, shadow), "Shadow endpoints detached from original line and intervals")
    return dict(shadow_segment_count=len(shadow), supported_samples=int(kept.sum()),
                shadow_sha256=_sha256(shadow), interval_sha256=_sha256(intervals),
                evidence_sha256=_sha256(evidence), original_grid_step=evidence["step"])


def audit_shadow_marks(proposal, views, observations, anchors):
    """Return conditional diagnostics only; never provide a publishing decision."""
    before = _sha256(dict(proposal=proposal, views=views, observations=observations, anchors=anchors))
    require(len(views) == len(observations), "Views and observations must align")
    marks, _ = _validated_strokes(anchors, views)
    binding = _shadow_binding(proposal, views)
    shadow_proposal = copy.deepcopy(proposal)
    shadow_proposal["finite"]["segments"] = copy.deepcopy(proposal["finite"]["shadow_segments"])
    # The original rejection is never changed, even in the diagnostic copy.
    support = set(proposal["hypothesis"]["supporting_views"])
    checks, calls = [], 0
    for index, mark in enumerate(marks):
        vi = next(i for i, view in enumerate(views) if view["view_id"] == mark["view_id"])
        if vi not in support:
            check = dict(view_id=mark["view_id"], state="unresolved", reason="view_not_in_original_fit_support")
        else:
            check = _anchor_support(mark, shadow_proposal, views, observations)
            calls += 1
        checks.append(dict(mark_index=index, xy=np.asarray(mark["xy"]).tolist(),
                           uncertainty_xy_px=np.asarray(mark["uncertainty_xy_px"]).tolist(),
                           conditional_shadow_check=check))
    states = [r["conditional_shadow_check"]["state"] for r in checks]
    relation = "contradicted" if "contradicted" in states else "supported" if all(s == "supported" for s in states) else "unresolved"
    require(_sha256(dict(proposal=proposal, views=views, observations=observations, anchors=anchors)) == before,
            "Shadow audit mutated original inputs")
    return dict(version=VERSION, policy=copy.deepcopy(POLICY), state="diagnostic_only",
                original_ordinal=proposal["ordinal"], original_finite_state=proposal["finite"]["state"],
                original_rejection_reasons=copy.deepcopy(proposal["finite"]["rejection_reasons"]),
                original_input_sha256=before, binding=binding, shadow_mark_relation=relation, marks=checks,
                published_segment_count=0, publication_allowed=False, source_exclusion_allowed=False,
                original_input_unchanged=True, original_anchor_support_calls=calls,
                mark_count=len(marks), new_fit_model_match_calls=0,
                interpretation="Conditional checks on failed shadow geometry are not accepted identity or source-exclusion evidence")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = ROOT / ".runtime/experiments/g2-source-aware-rgb-gap-dev-20261107-001"
    fragments = ROOT / ".runtime/diagnostics/g2-rgb-gap-source-diagnosis-20261107-001/extraction-attempt-001"
    plan_path, rgb_path = run / "plan.json", run / "cases/gap02/rgb.json"
    paths = [plan_path, rgb_path] + [fragments / f"original-view-{i}.json" for i in range(5)]
    paths += [fragments / f"source-{s}-parent-proposal.json" for s in (190, 230)]
    sources = [Path(__file__), ROOT / "tests/test_g2_rejected_shadow_marks.py",
               ROOT / "docs/experiments/2026-11-08-g2-dual-support-probe-protocol.md"]
    sources += [ROOT / "experiments/src/creator_eval" / name for name in
                ("rod_foreground_identity.py", "rod_stroke_identity.py", "rod_compatible_evidence_identity.py",
                 "rod_fixed_point_association.py", "rod_evidence.py")]
    frozen = dict(input_hashes={str(p.relative_to(ROOT)): _digest(p) for p in paths},
                  source_hashes={str(p.relative_to(ROOT)): _digest(p) for p in sources},
                  policy=POLICY, source_ordinals=[190, 230], gt_read=False)
    def write(name, value):
        with (args.output / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    write("freeze.json", frozen)
    started = time.perf_counter()
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        plan, rgb = read(plan_path), read(rgb_path)
        views = [read(fragments / f"original-view-{i}.json") for i in range(5)]
        observations = [f["observations"] for f in rgb["frames"]]
        outputs = [audit_shadow_marks(read(fragments / f"source-{s}-parent-proposal.json"),
                   views, observations, plan["anchors"]["gap02"]) for s in (190, 230)]
        require(all(_digest(ROOT / name) == digest for section in ("input_hashes", "source_hashes")
                    for name, digest in frozen[section].items()), "Frozen source or inputs changed")
        report = dict(run_id="g2-shadow-mark-probe-20261108-001", state="complete", outputs=outputs,
                      elapsed_seconds=time.perf_counter() - started, source_freeze_sha256=_digest(args.output / "freeze.json"),
                      counts=dict(proposals=2, marks=sum(r["mark_count"] for r in outputs),
                                  original_anchor_support_calls=sum(r["original_anchor_support_calls"] for r in outputs),
                                  new_fit_model_match_calls=0),
                      gt_read=False, evaluation_read=False, native_publishable_geometry_produced=False,
                      baseline_full_compatibility_audit_available=False,
                      limitation="Two geometric-rejection shadows only; this cannot diagnose all baseline possible rivals")
        write("normal.json", report)
        print(json.dumps(report, ensure_ascii=False))
    except Exception as error:
        write("failure.json", dict(error_type=type(error).__name__, error=str(error),
                                   elapsed_seconds=time.perf_counter() - started))
        raise


if __name__ == "__main__":
    main()
