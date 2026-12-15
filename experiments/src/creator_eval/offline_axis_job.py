"""Bound saved-input jobs for the unified admitted/rejected seed-axis entry.

The old live job remains unchanged. Only normal parents, original points and
camera/RGB context cross this boundary; results never select algorithms.
"""

import hashlib
import json
import uuid
from pathlib import Path

from . import unified_seed_axis as method
from .offline_seed_job import Codec, read_json, sha, write_json
from .rod_fixture_finite import json_ready

SCHEMA = "creator-offline-axis-request-1"
HOST_SCHEMA = "creator-offline-axis-host-1"
INPUT_STAGE = "saved_quantized_and_pre_admission_parent"
ROOT = Path(__file__).resolve().parents[3]
INPUT_KEYS = {"graph", "pre_admission_graph", "seeds", "actual", "context"}


def source_hashes():
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / "scripts/run_offline_axis_job.py", ROOT / "scripts/prepare_offline_axis_job.py",
              ROOT / "scripts/g2_unified_seed_inputs.py",
              ROOT / "reconstruction/src/creator_recon/infrastructure/process_supervisor.py",
              ROOT / "blender_addon/creator_recon/bridge/review_payload.py"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def _checked_route(values):
    if not isinstance(values, dict) or set(values) != INPUT_KEYS:
        raise ValueError("Only unified normal method inputs are accepted")
    if not isinstance(values["graph"], dict) or not isinstance(values["pre_admission_graph"], dict):
        raise ValueError("Quantized and pre-admission graphs are both required")
    route = method.route(values["graph"], values["pre_admission_graph"])
    optional = (values["seeds"], values["actual"], values["context"])
    if route in ("admitted_seed", "rejected_seed"):
        if any(value is None for value in optional):
            raise ValueError("Original seeds, actual points and local context required")
    elif route == "passthrough":
        if any(value is not None for value in optional):
            raise ValueError("Passthrough rows cannot carry unused reconstruction inputs")
    else:
        raise ValueError("Unknown unified route")
    return route


def _binding(values):
    return method.input_binding(values["graph"], values["pre_admission_graph"],
                                values["seeds"], values["actual"], values["context"])


def prepare(folder, *, document_id, row_key, graph, pre_admission_graph,
            seeds=None, actual=None, context=None):
    if not isinstance(document_id, str) or not document_id or len(document_id) > 128:
        raise ValueError("Document identity required")
    if not isinstance(row_key, str) or not row_key or len(row_key) > 512:
        raise ValueError("Row identity required")
    values = dict(graph=graph, pre_admission_graph=pre_admission_graph,
                  seeds=seeds, actual=actual, context=context)
    route, binding = _checked_route(values), _binding(values)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    request = dict(schema=SCHEMA, job_id=uuid.uuid4().hex, document_id=document_id,
                   row_key=row_key, method_version=method.VERSION, sources=source_hashes(),
                   binding=binding, route=route, inputs=Codec(folder).encode(values),
                   input_stage=INPUT_STAGE, gt_read=False)
    write_json(folder / "request.json", request)
    write_json(folder / "host-request.json", dict(schema=HOST_SCHEMA, job_id=request["job_id"],
        document_id=document_id, request_sha256=sha(folder / "request.json")))
    return request


def load_inputs(folder, expected_sha):
    folder = Path(folder)
    if sha(folder / "request.json") != expected_sha:
        raise ValueError("Request checksum differs")
    request = read_json(folder / "request.json")
    if (request.get("schema") != SCHEMA or request.get("method_version") != method.VERSION
            or request.get("input_stage") != INPUT_STAGE or request.get("gt_read") is not False):
        raise ValueError("Unsupported unified request")
    if request.get("sources") != source_hashes():
        raise ValueError("Bound method source changed")
    values = Codec(folder).decode(request["inputs"])
    if _checked_route(values) != request.get("route") or _binding(values) != request.get("binding"):
        raise ValueError("Unified normal input binding or route differs")
    return request, values


def execute(folder, expected_sha):
    folder = Path(folder)
    request, values = load_inputs(folder, expected_sha)
    if (folder / "cancel.request").exists():
        return 2
    graph = method.refine_graph(values["graph"], binding=request["binding"],
        pre_admission_graph=values["pre_admission_graph"], seed_points=values["seeds"],
        actual_points=values["actual"], local_context=values["context"])
    if (folder / "cancel.request").exists():
        return 2
    write_json(folder / "result.json", json_ready(graph))
    result_sha = sha(folder / "result.json")
    payload = dict(schema="creator-live-review-1", run_id=request["job_id"],
        document_id=request["document_id"], row_key=request["row_key"],
        control_label="input quantized parent", gate_status="UNASSESSED",
        coordinate_space="saved_method_coordinates_without_display_transform",
        research_status="G2_NOT_ACCEPTED_RESEARCH_ONLY", source_result_sha256=result_sha)
    for role, item in (("candidate", graph), ("control", values["graph"])):
        segments = json_ready(item["segments"])
        raw = json.dumps(segments, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
        payload[role] = dict(state=item["state"], segments=segments,
                             geometry_sha256=hashlib.sha256(raw).hexdigest())
    write_json(folder / "review.json", payload)
    write_json(folder / "ready.json", dict(job_id=request["job_id"], document_id=request["document_id"],
        request_sha256=expected_sha, result_sha256=result_sha, review_sha256=sha(folder / "review.json")))
    return 0
