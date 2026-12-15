"""Small, bounded, data-only saved-result format. No core package dependency."""

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "creator-saved-review-1"
LIVE_SCHEMA = "creator-live-review-1"
MAX_BYTES = 8 * 1024 * 1024
MAX_SEGMENTS = 10000


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _text(value, name, maximum=512):
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"Invalid {name}")


def validate(payload):
    if not isinstance(payload, dict) or payload.get("schema") not in (SCHEMA, LIVE_SCHEMA):
        raise ValueError("Unsupported saved-result schema")
    for key in ("run_id", "row_key", "control_label"):
        _text(payload.get(key), key)
    live = payload["schema"] == LIVE_SCHEMA
    if live:
        _text(payload.get("document_id"), "document identity", 128)
        if payload.get("gate_status") != "UNASSESSED":
            raise ValueError("Live jobs have no evaluation result")
    value = payload.get("source_result_sha256" if live else "source_evaluation_sha256", "")
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid evaluation SHA256")
    if payload.get("gate_status") not in ("PASSED_FIXED_BATCH", "FAILED_FIXED_BATCH", "UNASSESSED"):
        raise ValueError("Explicit fixed-batch status required")
    if payload.get("coordinate_space") != "saved_method_coordinates_without_display_transform":
        raise ValueError("Unknown coordinate space")
    if payload.get("research_status") != "G2_NOT_ACCEPTED_RESEARCH_ONLY":
        raise ValueError("Explicit research acceptance status required")
    for role in ("candidate", "control"):
        item = payload.get(role)
        if not isinstance(item, dict):
            raise ValueError("Candidate and control records required")
        _text(item.get("state"), role + " state")
        segments = item.get("segments")
        if not isinstance(segments, list) or len(segments) > MAX_SEGMENTS:
            raise ValueError("Segment budget exceeded or missing geometry")
        for segment in segments:
            if not isinstance(segment, list) or len(segment) != 2:
                raise ValueError("Expected finite segment pairs")
            for point in segment:
                if not isinstance(point, list) or len(point) != 3:
                    raise ValueError("Expected XYZ coordinates")
                if any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or not math.isfinite(x) or abs(x) > 1e8 for x in point):
                    raise ValueError("Invalid coordinate")
            if segment[0] == segment[1]:
                raise ValueError("Zero-length segment")
        if item.get("geometry_sha256") != digest(segments):
            raise ValueError("Saved geometry checksum differs")
    return payload


def load(path, document_id=None, expected_job=None):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Saved review exceeds 8 MiB")
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Invalid review JSON") from exc
    validate(payload)
    if expected_job is not None and payload["schema"] != LIVE_SCHEMA:
        raise ValueError("Expected a completed live job")
    checksum = hashlib.sha256(raw).hexdigest()
    if payload["schema"] == LIVE_SCHEMA:
        if not document_id or document_id != payload["document_id"]:
            raise ValueError("Result belongs to another Blender document")
        if (path.parent / "cancel.request").exists():
            raise ValueError("Cancelled result cannot be imported")
        with (path.parent / "completion.json").open("rb") as stream:
            completion_raw = stream.read(MAX_BYTES + 1)
        if len(completion_raw) > MAX_BYTES:
            raise ValueError("Completion budget exceeded")
        completion = json.loads(completion_raw)
        if expected_job is not None and any(completion.get(key) != expected_job.get(key)
                for key in ("job_id", "document_id", "request_sha256")):
            raise ValueError("Result differs from the submitted job")
        if (completion.get("state") != "complete" or completion.get("exit_code") != 0
                or completion.get("job_id") != payload["run_id"]
                or completion.get("document_id") != document_id
                or completion.get("review_sha256") != checksum
                or completion.get("result_sha256") != payload["source_result_sha256"]):
            raise ValueError("Completed job binding differs")
        for name, field in (("result.json", "result_sha256"), ("request.json", "request_sha256")):
            with (path.parent / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != completion.get(field):
                    raise ValueError("Completed artifact checksum differs")
    return payload, checksum
