"""Lossless JSON receipt sidecars for sealed research rows.

Only the selection and finite receipts in ``graph.multiview_evidence`` are
replaced. The caller persists/binds compact rows and the returned manifest.
Objects have canonical JSON bytes and SHA256 filenames. A shared directory may
contain objects from other batches; each manifest declares exactly its objects.
There is no persistent reader cache and no trust based on object identity.
"""

import copy
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections import Counter
from pathlib import Path

VERSION = "g2-evidence-sidecar-1"
REF = "$creator_evidence_ref"
FIELDS = ("selection", "finite")
_MANIFEST_KEYS = {"version", "row_count", "compact_rows_sha256", "objects", "statistics"}
_STAT_KEYS = {"receipt_references", "unique_objects", "referenced_bytes", "unique_bytes",
              "new_objects", "existing_objects"}


class EvidenceIntegrityError(ValueError):
    """The supplied bytes or inventory do not satisfy their declared binding."""


def _check_json(value, active=None):
    active = set() if active is None else active
    kind = type(value)
    if kind in (str, int, bool) or value is None:
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return
    if kind not in (list, dict):
        raise TypeError("Only ordinary JSON objects, arrays and scalar types are supported")
    marker = id(value)
    if marker in active:
        raise ValueError("Cyclic JSON input")
    active.add(marker)
    try:
        if kind is dict:
            if any(type(key) is not str for key in value):
                raise TypeError("JSON object keys must be strings")
            values = value.values()
        else:
            values = value
        for item in values:
            _check_json(item, active)
    finally:
        active.remove(marker)


def canonical_bytes(value):
    """Canonical finite JSON; preserves JSON numeric types and negative zero."""
    _check_json(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _sha(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Lowercase SHA256 digest required")
    return value


def _nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError("Nonnegative integer required")
    return value


def _reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024))


def _store(path, *, create):
    path = Path(path).expanduser().absolute()
    if ".." in path.parts:
        raise ValueError("Parent traversal in store path is not allowed")
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if _reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("Store and its parents must be ordinary directories")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    info = path.lstat()
    if _reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("Store must be an ordinary directory")
    return path


def _snapshot(info):
    if _reparse(info) or not stat.S_ISREG(info.st_mode):
        raise EvidenceIntegrityError("Receipt object must be a regular non-reparse file")
    return tuple(getattr(info, name) for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))


def _read(store, digest, size=None):
    path = store / (_sha(digest) + ".json")
    before = _snapshot(path.lstat())
    if size is not None and before[2] != size:
        raise EvidenceIntegrityError("Object size differs from manifest")
    with path.open("rb") as stream:
        if _snapshot(os.fstat(stream.fileno())) != before:
            raise EvidenceIntegrityError("Object changed before reading")
        data = stream.read()
        if _snapshot(os.fstat(stream.fileno())) != before or _snapshot(path.lstat()) != before:
            raise EvidenceIntegrityError("Object changed while reading")
    if _digest(data) != digest or (size is not None and len(data) != size):
        raise EvidenceIntegrityError("Object SHA256 or size mismatch")
    try:
        value = json.loads(data.decode("utf-8"))
        if canonical_bytes(value) != data:
            raise EvidenceIntegrityError("Object is not canonical finite JSON")
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise EvidenceIntegrityError("Invalid receipt object JSON") from exc
    return data


def _publish(store, digest, data):
    path = store / (digest + ".json")
    if path.exists() or path.is_symlink():
        if _read(store, digest, len(data)) != data:
            raise EvidenceIntegrityError("Existing object differs")
        return False
    fd, name = tempfile.mkstemp(prefix=".sidecar-", suffix=".tmp", dir=store)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Exclusive publication: a competing writer's file is never replaced.
            os.link(temporary, path)
        except FileExistsError:
            if _read(store, digest, len(data)) != data:
                raise EvidenceIntegrityError("Competing object differs")
            return False
        return True
    finally:
        temporary.unlink()


def _rows(rows):
    if type(rows) is not list or any(type(row) is not dict for row in rows):
        raise TypeError("Rows must be a list of ordinary JSON objects")


def _receipt_container(row):
    graph = row.get("graph")
    return graph.get("multiview_evidence") if type(graph) is dict else None


def pack_rows(rows, store_dir):
    """Return independent compact rows and their manifest; never edit input rows.

    Existing content-addressed objects may be reused only after byte verification.
    Partial failure can leave valid unreferenced objects, never a success manifest
    or an overwritten object. The caller must use exclusive manifest publication.
    """
    _rows(rows)
    store = _store(store_dir, create=True)
    compact, inventory, known = [], {}, set()
    new_count, existing_count = 0, 0
    for row in rows:
        value = dict(row)
        receipts = _receipt_container(row)
        if type(receipts) is dict:
            value["graph"] = dict(row["graph"])
            value["graph"]["multiview_evidence"] = dict(receipts)
            for field in FIELDS:
                payload = receipts.get(field)
                if field not in receipts or payload is None:
                    continue
                if type(payload) is dict and REF in payload:
                    raise ValueError("Raw receipt conflicts with the reserved reference marker")
                data = canonical_bytes(payload)
                digest = _digest(data)
                if digest not in known:
                    created = _publish(store, digest, data)
                    new_count += int(created)
                    existing_count += int(not created)
                    known.add(digest)
                    inventory[digest] = dict(bytes=len(data), references=0)
                inventory[digest]["references"] += 1
                value["graph"]["multiview_evidence"][field] = {REF: digest}
        compact.append(value)
    # Validate all untouched fields too. A caller cannot hide NaN in row metadata.
    compact_bytes = canonical_bytes(compact)
    compact = json.loads(compact_bytes)
    stats = dict(receipt_references=sum(v["references"] for v in inventory.values()),
        unique_objects=len(inventory), referenced_bytes=sum(v["bytes"] * v["references"] for v in inventory.values()),
        unique_bytes=sum(v["bytes"] for v in inventory.values()), new_objects=new_count, existing_objects=existing_count)
    manifest = dict(version=VERSION, row_count=len(rows), compact_rows_sha256=_digest(compact_bytes),
        objects=dict(sorted(inventory.items())), statistics=stats)
    return compact, manifest


def _manifest(value):
    if type(value) is not dict or set(value) != _MANIFEST_KEYS or value["version"] != VERSION:
        raise ValueError("Unknown or malformed sidecar manifest")
    _nonnegative(value["row_count"])
    _sha(value["compact_rows_sha256"])
    objects, stats = value["objects"], value["statistics"]
    if type(objects) is not dict or type(stats) is not dict or set(stats) != _STAT_KEYS:
        raise ValueError("Malformed object inventory or statistics")
    for digest, entry in objects.items():
        _sha(digest)
        if type(entry) is not dict or set(entry) != {"bytes", "references"}:
            raise ValueError("Malformed object record")
        if _nonnegative(entry["bytes"]) == 0 or _nonnegative(entry["references"]) == 0:
            raise ValueError("Declared objects must be nonempty and referenced")
    for number in stats.values():
        _nonnegative(number)
    expected = dict(receipt_references=sum(v["references"] for v in objects.values()),
        unique_objects=len(objects), referenced_bytes=sum(v["bytes"] * v["references"] for v in objects.values()),
        unique_bytes=sum(v["bytes"] for v in objects.values()))
    if any(stats[k] != v for k, v in expected.items()) or stats["new_objects"] + stats["existing_objects"] != len(objects):
        raise EvidenceIntegrityError("Manifest counts differ from exact object inventory")


def unpack_rows(compact_rows, store_dir, manifest):
    """Verify this batch's complete inventory and reconstruct independent rows.

    Each call checks every referenced file again. Bytes are cached only within
    this call, and each occurrence is decoded separately to avoid mutable aliasing.
    Unrelated objects in a shared store are neither needed nor read.
    """
    _rows(compact_rows)
    _manifest(manifest)
    if len(compact_rows) != manifest["row_count"] or _digest(canonical_bytes(compact_rows)) != manifest["compact_rows_sha256"]:
        raise EvidenceIntegrityError("Compact rows are detached from their manifest")
    refs = Counter()
    for row in compact_rows:
        receipts = _receipt_container(row)
        if type(receipts) is not dict:
            continue
        for field in FIELDS:
            value = receipts.get(field)
            if value is None:
                continue
            if type(value) is not dict or set(value) != {REF}:
                raise ValueError("Compact receipt must be exactly one SHA reference")
            refs[_sha(value[REF])] += 1
    if dict(refs) != {digest: item["references"] for digest, item in manifest["objects"].items()}:
        raise EvidenceIntegrityError("Manifest inventory is not exactly the referenced objects")
    store = _store(store_dir, create=False)
    data = {digest: _read(store, digest, manifest["objects"][digest]["bytes"]) for digest in refs}
    result = copy.deepcopy(compact_rows)
    for row in result:
        receipts = _receipt_container(row)
        if type(receipts) is dict:
            for field in FIELDS:
                value = receipts.get(field)
                if value is not None:
                    receipts[field] = json.loads(data[value[REF]])
    return result
