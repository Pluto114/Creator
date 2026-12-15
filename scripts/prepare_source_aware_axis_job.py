"""Prepare a new saved-input tail computation from sealed source-aware inputs.

The unchanged offline-axis worker rechecks the encoded method binding. The
preparation provenance is hashed into its row key; the legacy worker does not
read the original source run or this preparation sidecar.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "scripts")]

from creator_eval import offline_axis_job as job  # noqa: E402


def normal_guard(event, arguments):
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(arguments[0]).replace("\\", "/").lower()
        if "/eval_gt/" in "/" + path or path.rsplit("/", 1)[-1] in (
                "evaluation.json", "final-decision.json", "native-flow.json"):
            raise PermissionError("Saved-input preparation cannot read GT, evaluation, decisions or native-flow")


def canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prepare(destination, *, document_id, case, track="strategy", variant="baseline", fraction=.0025):
    import g3_source_aware_axis_inputs as source

    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Use a new task directory; prior preparations are immutable")
    started = time.perf_counter()
    restored = source.SavedInputs(resolution=504, repeat=0).restore(
        case, track=track, variant=variant, fraction=fraction)
    values = {name: restored[name] for name in ("graph", "pre_admission_graph", "seeds", "actual", "context")}
    if job._binding(values) != restored["binding"] or job._checked_route(values) != restored["route"]:
        raise ValueError("Recovered source-aware input binding or route differs")
    receipt = restored["source_receipt"]
    identity = [504, 0, case, variant, fraction]
    if receipt["row_identity"] != identity or receipt["track"] != track:
        raise ValueError("Recovered source identity differs from the requested row")
    paths = (Path(__file__).resolve(), Path(source.__file__).resolve())
    provenance = dict(source_receipt=receipt,
        preparation_sources={path.relative_to(ROOT).as_posix(): job.sha(path) for path in paths})
    provenance_sha = canonical_digest(provenance)
    row_key = (f"source-aware / {case} / 504 / rep-00 / {track} / {variant} / {fraction} / "
               f"normal={receipt['source_normal_sha256']} / provenance={provenance_sha}")
    request = job.prepare(destination, document_id=document_id, row_key=row_key, **values)
    preparation = dict(schema="creator-source-aware-axis-preparation-1", job_id=request["job_id"],
        document_id=document_id, request_sha256=job.sha(destination / "request.json"),
        source_run_id=receipt["source_run_id"], source_normal_sha256=receipt["source_normal_sha256"],
        source_plan_sha256=receipt["source_plan_sha256"], track=track,
        normal_field="rows" if track == "strategy" else "parent_rows", row_identity=identity,
        provenance=provenance, provenance_sha256=provenance_sha,
        route=restored["route"], input_binding=restored["binding"],
        input_stage="sealed_source_aware_pre_unified_and_pre_admission",
        final_graph_used_as_input=False, normal_container_contains_final_graph=True,
        gt_read=False, evaluation_read=False, new_model_calls=0, new_search_calls=0,
        new_fit_calls_during_preparation=0,
        worker_checks="Unchanged worker checks request/source inventory and encoded method inputs; it does not read preparation.json",
        elapsed_seconds=time.perf_counter() - started)
    job.write_json(destination / "preparation.json", preparation)
    return dict(path=str(destination), job_id=request["job_id"], document_id=document_id,
        route=request["route"], row_identity=identity, track=track,
        request_sha256=preparation["request_sha256"], provenance_sha256=provenance_sha,
        new_model_calls=0, new_fit_calls=0, gt_read=False,
        elapsed_seconds=preparation["elapsed_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--case", required=True, choices=("coatstand01", "plantstand01"))
    parser.add_argument("--track", choices=("strategy", "parent"), default="strategy")
    parser.add_argument("--variant", choices=("base", "baseline", "cylinder_support",
        "depth_tls_single_span", "depth_ransac_single_span", "baseline_boundary"), default="baseline")
    parser.add_argument("--fraction", type=float, choices=(.0025, .005), default=.0025)
    args = parser.parse_args()
    sys.addaudithook(normal_guard)
    print(json.dumps(prepare(args.destination, document_id=args.document_id, case=args.case,
        track=args.track, variant=args.variant, fraction=args.fraction), ensure_ascii=False))
