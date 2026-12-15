"""Dispatch sealed-normal examples without changing legacy/live review contracts."""

import hashlib
import json
from pathlib import Path

from . import acceptance_payload, review_payload


def load(path, document_id=None, expected_job=None):
    with Path(path).open("rb") as stream:
        raw = stream.read(review_payload.MAX_BYTES + 1)
    if len(raw) > review_payload.MAX_BYTES:
        raise ValueError("Saved review exceeds 8 MiB")
    try:
        payload = json.loads(raw, object_pairs_hook=acceptance_payload.unique_object,
                             parse_constant=acceptance_payload.reject_constant)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Invalid review JSON") from exc
    if isinstance(payload, dict) and payload.get("schema") == acceptance_payload.SCHEMA:
        if expected_job is not None:
            raise ValueError("An acceptance example is not a completed live job")
        acceptance_payload.validate(payload)
        return payload, hashlib.sha256(raw).hexdigest()
    # The existing worker/document/completion checks remain authoritative.
    return review_payload.load(path, document_id=document_id, expected_job=expected_job)
