"""Prepare a fresh photo task from a bound original RGB/fixture/marks manifest."""

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path

import g3_photo_inputs as inputs
from environment_paths import require_project_environment


def prepare(destination, *, manifest, document_id, fraction=.005):
    require_project_environment(inputs.ROOT)
    destination = Path(destination).resolve()
    inputs.require(destination.is_relative_to((inputs.ROOT / ".runtime/jobs").resolve()),
        "Prepare photo jobs under the project .runtime/jobs directory")
    inputs.require(not destination.exists(), "Use a new task directory; prior preparations are immutable")
    inputs.require(isinstance(document_id, str) and 0 < len(document_id) <= 128, "Document identity required")
    inputs.require(fraction in (.0025, .005), "Use the frozen .0025 or .005 fraction")
    started = time.perf_counter()
    manifest = Path(manifest).resolve()
    case, plan, _ = inputs.validate_manifest(manifest)
    request = dict(schema=inputs.SCHEMA, job_id=uuid.uuid4().hex, document_id=document_id,
        row_key=f"photo / {plan['input_id']} / {case['case_id']} / 504 / strategy / baseline / {fraction}",
        method_version=inputs.METHOD_VERSION, model=plan["local_model"], sources=plan["source_hashes"],
        manifest=dict(path=manifest.relative_to(inputs.ROOT).as_posix(), sha256=inputs.sha(manifest)),
        selection=dict(track="strategy", variant="baseline", fraction=fraction),
        input_binding=inputs.input_binding(case, plan), input_stage=inputs.INPUT_STAGE, gt_read=False)
    destination.mkdir(parents=True, exist_ok=False)
    snapshots = destination / "source_snapshot"
    for name, expected in request["sources"].items():
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs.project_path(name), target)
        inputs.require(inputs.sha(target) == expected, "Source changed while snapshotting: " + name)
    inputs.write_json(destination / "request.json", request)
    request_sha = inputs.sha(destination / "request.json")
    inputs.write_json(destination / "host-request.json", dict(schema=inputs.HOST_SCHEMA,
        job_id=request["job_id"], document_id=document_id, request_sha256=request_sha))
    inputs.write_json(destination / "preparation.json", dict(schema="creator-photo-preparation-1",
        job_id=request["job_id"], request_sha256=request_sha, input_binding=request["input_binding"],
        source_count=len(request["sources"]), source_hashes_sha256=inputs.canonical(request["sources"]),
        source_snapshot="source_snapshot", snapshot_file_count=len(request["sources"]),
        input_files=plan["direct_hashes"], provenance=plan["provenance"],
        input_scope="five ordered original 640x480 RGB, same public metric fixture, six explicit RGB marks, large/504",
        weight_check="Declared SHA and size checked here; smoke_da3 verifies full weight SHA before loading",
        gt_read=False, model_calls=0, fit_calls=0, elapsed_seconds=time.perf_counter() - started))
    return request


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--fraction", type=float, choices=(.0025, .005), default=.005)
    args = parser.parse_args()
    result = prepare(args.destination, manifest=args.manifest, document_id=args.document_id, fraction=args.fraction)
    print(json.dumps(dict(path=str(args.destination.resolve()), job_id=result["job_id"],
        request_sha256=inputs.sha(args.destination / "request.json"), input_binding=result["input_binding"]),
        ensure_ascii=False))
