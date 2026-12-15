"""Explicit, stdlib-only recovery checks for completed calibrated-photo tasks.

This is not called from timers. Legacy tasks without this versioned completion
contract remain viewable through their existing review path, not recoverable.
"""

import hashlib
import json
from pathlib import Path

from .review_loader import load
from .review_payload import digest

MAX_REQUEST_BYTES = 4 * 1024 * 1024


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path, maximum=16 * 1024):
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Task history metadata exceeds its budget")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate history key")
            result[key] = value
        return result
    def reject(value):
        raise ValueError("Nonfinite history metadata: " + value)
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("History metadata must be an object")
    return value


def _model_version(root, model):
    """Check pinned local version and sizes; inference hashes weights externally."""
    lock = _read(root / "configs/models.lock.json")
    matches = [item for item in lock.get("models", []) if item.get("repo_id") == model.get("repo_id")
               and item.get("revision") == model.get("revision")]
    if len(matches) != 1 or model.get("upstream_commit") != lock.get("upstream_commit"):
        raise ValueError("Current model version differs")
    entry = matches[0]
    expected = {item["name"]: item for item in entry["files"]}
    files = model.get("files")
    if not isinstance(files, list) or len(files) != len(expected):
        raise ValueError("Model file inventory differs")
    seen = set()
    for item in files:
        name = item.get("name")
        reference = expected.get(name)
        relative = f"models/da3-{entry['name']}/{entry['revision']}/{name}"
        path = root / relative
        if (name in seen or reference is None or item.get("path") != relative
                or item.get("bytes") != reference["bytes"] or item.get("sha256") != reference["sha256"]
                or not path.resolve().is_relative_to(root) or not path.is_file()
                or path.stat().st_size != reference["bytes"]):
            raise ValueError("Current model file version or size differs")
        seen.add(name)


def verify_completed(folder, *, project_root, document_id, expected_job=None):
    folder, root = Path(folder), Path(project_root)
    if not folder.is_absolute() or not root.is_absolute():
        raise ValueError("Task and project paths must be absolute")
    folder, root = folder.resolve(), root.resolve()
    host = _read(folder / "host-request.json")
    if host.get("schema") != "creator-photo-host-1" or host.get("document_id") != document_id:
        raise ValueError("Only completed photo tasks for this document can be restored")
    identity = {key: host.get(key) for key in ("job_id", "document_id", "request_sha256")}
    if (not isinstance(identity["job_id"], str) or not identity["job_id"]
            or not isinstance(document_id, str) or not document_id
            or expected_job is not None and identity != expected_job):
        raise ValueError("History task identity differs")
    if not (folder / "completion.json").is_file():
        raise ValueError("Task is unfinished or orphaned; no process ownership is restored")
    completion = _read(folder / "completion.json")
    if (completion.get("schema") != "creator-photo-completion-1"
            or completion.get("state") != "complete"
            or type(completion.get("exit_code")) is not int or completion["exit_code"] != 0
            or completion.get("error") is not None or (folder / "cancel.request").exists()
            or any(completion.get(key) != value for key, value in identity.items())):
        raise ValueError("History is cancelled, failed or has incompatible completion identity")
    if _sha(folder / "request.json") != identity["request_sha256"]:
        raise ValueError("History request checksum differs")
    request = _read(folder / "request.json", MAX_REQUEST_BYTES)
    if (request.get("schema") != "creator-photo-request-1"
            or any(request.get(key) != identity[key] for key in ("job_id", "document_id"))
            or not isinstance(request.get("method_version"), str) or not request["method_version"]
            or not isinstance(request.get("model"), dict) or not request["model"]
            or any(completion.get(key) != request[key] for key in ("method_version", "model"))):
        raise ValueError("History method or model version differs")
    sources = request.get("sources")
    if (not isinstance(sources, dict) or not sources
            or completion.get("sources_sha256") != digest(sources)):
        raise ValueError("History source manifest differs")
    for relative, checksum in sources.items():
        source = root / relative
        if (Path(relative).is_absolute() or not source.resolve().is_relative_to(root)
                or not source.is_file() or _sha(source) != checksum):
            raise ValueError("Current method source differs: " + relative)
    _model_version(root, request["model"])
    ready = _read(folder / "ready.json")
    hashes = {name + "_sha256": _sha(folder / (name + ".json")) for name in ("result", "review")}
    if (ready != dict(identity, **hashes)
            or any(completion.get(key) != value for key, value in hashes.items())):
        raise ValueError("History result/review binding differs")
    load(folder / "review.json", document_id=document_id, expected_job=identity)
    return host
