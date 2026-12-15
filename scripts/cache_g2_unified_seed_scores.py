"""Continue score-cache export after the frozen unified comparison guard error.

This reads only explicitly declared normal/comparison/reference score artifacts.
It never reruns the comparison command, an algorithm, GT or a scoring function.
"""

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import run_g2_quantized_band_admission as prior
from creator_eval.rod_fixture_finite import canonical_hash

ROOT = prior.ROOT
RUN_ID = "g2-unified-seed-axis-dev-20261105-001"
RUN = ROOT / ".runtime/experiments" / RUN_ID
REFERENCE = ROOT / ".runtime/experiments/g2-rejected-seed-axis-dev-20261105-001/evaluation.json"
OUTPUT = RUN / "post-score-cache-001"
EXPECTED = {
    "plan.json": "49c5bfaa94fa72cc26d0dde99cc24d71057141670ce56262db8f3f044905a1eb",
    "normal.json": "c954f04f4fe6386978b7f04db08091710fc16bb085ed02ecd9cf1480a5879efb",
    "manifest.json": "2f6efcb27cad3c1c1db1b5a4b1d294dbad62c693446ca0a6931488758ce57460",
    "comparison.json": "a8493e6e3f1777905348f45163817c8069961a0764b3e0a15888604108634283",
}
REFERENCE_SHA = "b09156352b05d80aa4dbeef39ed3b560c0422675a4af29ee75197084be3b7b3f"
FAILURE = "PermissionError: Normal RGB inference cannot read target/camera truth, staging or scores"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    started = time.perf_counter()
    script = Path(__file__).resolve()
    allowed = {*(RUN / name for name in EXPECTED), REFERENCE, script}
    allowed.update(OUTPUT / name for name in ("evaluation-cache-continuation.json", "receipt.json"))
    opened = []
    def guard(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            if not path.is_relative_to(OUTPUT):
                raise PermissionError("Continuation writes only its new output directory")
        elif path not in allowed:
            raise PermissionError("Continuation read outside explicit allowlist: " + str(path))
        else:
            opened.append(str(path.relative_to(ROOT)))

    sys.addaudithook(guard)
    prior.require(not OUTPUT.exists(), "New one-shot continuation directory required")
    for name, expected in EXPECTED.items():
        prior.require(sha(RUN / name) == expected, "Completed artifact differs: " + name)
    plan, normal, manifest, comparison = [read(RUN / name) for name in EXPECTED]
    prior.require(manifest["state"] == "normal_complete" and normal["gt_read"] is False
        and manifest["normal_sha256"] == comparison["normal_sha256"] == EXPECTED["normal.json"]
        and manifest["plan_sha256"] == normal["plan_sha256"] == EXPECTED["plan.json"]
        and comparison["passed"] is True and comparison["exact_graph_and_native_matches"] == 96
        and comparison["normal_counts"]["dispatcher_calls"] == 96 and not comparison["mismatches"],
        "Complete passed graphical/native comparison required")
    prior.require(plan["config"]["reference_evaluation_sha256"] == REFERENCE_SHA
        and comparison["reference_normal_sha256"] == plan["config"]["reference_normal_sha256"]
        and sha(REFERENCE) == REFERENCE_SHA, "Predeclared reference identity differs")
    source = read(REFERENCE)
    prior.require(source["normal_sha256"] == comparison["reference_normal_sha256"]
        and source["physical_policy"] == plan["physical_policy"], "Reference score binding differs")
    scored = {prior.row_key(row): row for row in source["rows"]}
    rows = copy.deepcopy(normal["rows"])
    prior.require(len(rows) == len(scored) == 96 and set(scored) == {prior.row_key(row) for row in rows},
        "Exactly 96 normal and scored rows required")
    for row in rows:
        control = scored[prior.row_key(row)]
        prior.require(canonical_hash(row["graph"]) == canonical_hash(control["graph"])
            and prior.native_hash(row) == prior.native_hash(control), "Cached score graph/native binding differs")
        for field in ("physical", "scoring_error", "false_predicted_length_m", "native_physical",
                "native_scoring_error", "native_false_predicted_length_m"):
            row[field] = copy.deepcopy(control[field])
        row["score_cache_source_run_id"] = comparison["reference_run_id"]
    OUTPUT.mkdir(exist_ok=False)
    product = OUTPUT / "evaluation-cache-continuation.json"
    summary = dict(exact_graph_and_native_matches=96, cached_common_scores=96, cached_native_scores=96,
        fresh_common_scoring_calls=0, fresh_native_scoring_calls=0,
        reference_quality_summary=source["summary"])
    write(product, dict(run_id=RUN_ID, continuation_only=True, original_compare_command_exit_code=1,
        original_compare_failure=FAILURE, rows=rows, summary=summary,
        normal_sha256=EXPECTED["normal.json"], comparison_sha256=EXPECTED["comparison.json"],
        source_evaluation_sha256=REFERENCE_SHA, physical_policy=plan["physical_policy"],
        algorithm_calls=0, new_scoring_calls=0, gt_read=False, historical_evaluation_read=True))
    receipt = dict(state="score_cache_continuation_complete", run_id=RUN_ID, original_compare_command_exit_code=1,
        original_compare_failure=FAILURE, normal_or_compare_retried=False, algorithm_calls=0,
        new_scoring_calls=0, gt_read=False, script=str(script.relative_to(ROOT)), script_sha256=sha(script),
        expected_artifacts=EXPECTED, reference_evaluation_sha256=REFERENCE_SHA,
        allowed_read_paths=[str(p.relative_to(ROOT)) for p in sorted(allowed)],
        observed_read_paths=sorted(set(opened)), output=str(product.relative_to(ROOT)), output_sha256=sha(product),
        cached_common_scores=96, cached_native_scores=96, elapsed_seconds=time.perf_counter() - started)
    write(OUTPUT / "receipt.json", receipt)
    print("UNIFIED_SCORE_CACHE_CONTINUED", receipt, flush=True)


if __name__ == "__main__":
    main()
