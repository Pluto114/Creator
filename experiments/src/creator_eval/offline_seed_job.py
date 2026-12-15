"""Data-only, single-use offline tasks for the existing live seed-axis method.

This is a saved-normal-input API, not a photo reconstruction API. No pickle,
evaluation file, saved candidate or executable supplied by a request is used.
"""

import hashlib
import json
import math
import os
import re
import uuid
from pathlib import Path

import numpy as np

from . import live_seed_axis as live
from .rod_fixture_finite import json_ready

SCHEMA = "creator-offline-seed-request-1"
MAX_JSON = 64 * 1024 * 1024
MAX_ARRAY_BYTES = 512 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Publish once; never replace a prior terminal or a prior attempt."""
    path = Path(path)
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8")
    if len(raw) > MAX_JSON:
        raise ValueError("JSON budget exceeded")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows rename refuses an existing destination; hard-link publication
    # provides the same no-replace property on all supported filesystems.
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def read_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("JSON budget exceeded")
    def reject(value):
        raise ValueError("Nonfinite JSON token: " + value)
    return json.loads(raw, parse_constant=reject)


class Codec:
    """Explicit containers, scalar missing slots and numeric NPY arrays."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.count = self.bytes = self.nodes = 0

    def budget(self, depth):
        self.nodes += 1
        if depth > 80 or self.nodes > 1000000:
            raise ValueError("Tree budget exceeded")

    def encode(self, value, depth=0):
        self.budget(depth)
        # Detector JSON can contain millions of ordinary scalar values. Keep
        # these exact JSON subtrees compact instead of wrapping every scalar.
        if isinstance(value, (list, dict)) and plain_json(value, depth):
            return {"type": "json", "value": value}
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf" or value.ndim > 8:
                raise ValueError("Only numeric/boolean arrays are supported")
            self.bytes += value.nbytes
            if self.bytes > MAX_ARRAY_BYTES:
                raise ValueError("Array budget exceeded")
            name = f"arrays/{self.count:06d}.npy"
            self.count += 1
            path = self.folder / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                np.save(stream, value, allow_pickle=False)
            return {"type": "array", "path": name, "dtype": value.dtype.str,
                    "shape": list(value.shape), "sha256": sha(path)}
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return {"type": "nonfinite", "value": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
        if value is None or isinstance(value, (str, bool, int, float)):
            return {"type": "scalar", "value": value}
        if isinstance(value, dict):
            return {"type": "dict", "items": [[self.encode(k, depth+1), self.encode(v, depth+1)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"type": "tuple" if isinstance(value, tuple) else "list",
                    "items": [self.encode(v, depth+1) for v in value]}
        raise ValueError("Unsupported normal input type: " + type(value).__name__)

    def decode(self, node, depth=0):
        self.budget(depth)
        kind = node["type"]
        if kind == "json":
            if not plain_json(node["value"], depth):
                raise ValueError("Invalid compact JSON subtree")
            return node["value"]
        if kind == "scalar":
            value = node["value"]
            if value is not None and not isinstance(value, (str, bool, int, float)):
                raise ValueError("Invalid scalar")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Use explicit missing slots")
            return value
        if kind == "nonfinite":
            if node["value"] not in ("nan", "inf", "-inf"):
                raise ValueError("Unknown missing slot")
            return float(node["value"])
        if kind == "array":
            name = node["path"]
            if not isinstance(name, str) or not re.fullmatch(r"arrays/[0-9]{6}\.npy", name):
                raise ValueError("Invalid array path")
            path = (self.folder / name).resolve()
            if not path.is_relative_to(self.folder) or path.stat().st_size > MAX_ARRAY_BYTES + 4096:
                raise ValueError("Array path/budget differs")
            if sha(path) != node["sha256"]:
                raise ValueError("Array checksum differs")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (array.dtype.kind not in "biuf" or array.ndim > 8
                    or array.dtype.str != node["dtype"] or list(array.shape) != node["shape"]):
                raise ValueError("Array dtype/shape differs")
            self.bytes += array.nbytes
            if self.bytes > MAX_ARRAY_BYTES:
                raise ValueError("Array budget exceeded")
            return np.array(array)
        if kind in ("tuple", "list"):
            values = [self.decode(v, depth+1) for v in node["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "dict":
            result = {}
            for k, v in node["items"]:
                key = self.decode(k, depth+1)
                if not isinstance(key, (str, int, tuple)) or key in result:
                    raise ValueError("Invalid/duplicate mapping key")
                result[key] = self.decode(v, depth+1)
            return result
        raise ValueError("Unknown data tag")


def plain_json(value, depth=0):
    if depth > 80:
        raise ValueError("Tree depth exceeded")
    if type(value) in (str, bool, int) or value is None:
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(plain_json(v, depth+1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and plain_json(v, depth+1) for k, v in value.items())
    return False


def source_hashes():
    # Single direct source inventory, not a traversal of experiment ancestors.
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / "scripts/run_offline_seed_job.py",
              ROOT / "reconstruction/src/creator_recon/infrastructure/process_supervisor.py",
              ROOT / "blender_addon/creator_recon/bridge/review_payload.py"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def prepare(folder, *, document_id, row_key, graph, seeds=None, actual=None, context=None):
    if not isinstance(document_id, str) or not document_id or len(document_id) > 128:
        raise ValueError("Document identity required")
    if not isinstance(row_key, str) or not row_key or len(row_key) > 512:
        raise ValueError("Row identity required")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    codec = Codec(folder)
    values = dict(graph=graph, seeds=seeds, actual=actual, context=context)
    request = dict(schema=SCHEMA, job_id=uuid.uuid4().hex, document_id=document_id,
                   row_key=row_key, method_version=live.VERSION, sources=source_hashes(),
                   binding=live.input_binding(graph, seeds, actual, context),
                   inputs=codec.encode(values), input_stage="saved_quantized_parent", gt_read=False)
    write_json(folder / "request.json", request)
    # The host reads this small sidecar; full arrays and request hashing stay
    # in the external process. The completion must match this exact identity.
    write_json(folder / "host-request.json", dict(schema="creator-offline-host-1",
        job_id=request["job_id"], document_id=document_id,
        request_sha256=sha(folder / "request.json")))
    return request


def load_inputs(folder, expected_sha):
    folder = Path(folder)
    if sha(folder / "request.json") != expected_sha:
        raise ValueError("Request checksum differs")
    request = read_json(folder / "request.json")
    if (request["schema"] != SCHEMA or request["method_version"] != live.VERSION
            or request["input_stage"] != "saved_quantized_parent" or request["gt_read"] is not False):
        raise ValueError("Unsupported request")
    if request["sources"] != source_hashes():
        raise ValueError("Bound method source changed")
    values = Codec(folder).decode(request["inputs"])
    if set(values) != {"graph", "seeds", "actual", "context"}:
        raise ValueError("Only normal method inputs are accepted")
    if live.input_binding(values["graph"], values["seeds"], values["actual"], values["context"]) != request["binding"]:
        raise ValueError("Normal input binding differs")
    return request, values


def execute(folder, expected_sha):
    folder = Path(folder)
    request, values = load_inputs(folder, expected_sha)
    if (folder / "cancel.request").exists():
        return 2
    graph = live.refine_graph(values["graph"], binding=request["binding"],
        seed_points=values["seeds"], actual_points=values["actual"], local_context=values["context"])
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
        raw = json.dumps(segments, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
        payload[role] = dict(state=item["state"], segments=segments, geometry_sha256=hashlib.sha256(raw).hexdigest())
    write_json(folder / "review.json", payload)
    write_json(folder / "ready.json", dict(job_id=request["job_id"], document_id=request["document_id"],
        request_sha256=expected_sha, result_sha256=result_sha, review_sha256=sha(folder / "review.json")))
    return 0
