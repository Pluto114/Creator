"""Small bundled example catalog. No model, external project or process access."""

import json
import re
from pathlib import Path

CATALOG_SCHEMA = "creator-acceptance-catalog-1"
MAX_CATALOG_BYTES = 128 * 1024
_cache = None
_enum_storage = []  # Blender requires callback strings to remain alive.
_empty_items = [("NO_SAMPLES", "No packaged examples", "Install the acceptance sample ZIP")]


def load_catalog(folder=None):
    folder = (Path(folder) if folder is not None else Path(__file__).resolve().parents[1] / "examples").resolve()
    with (folder / "catalog.json").open("rb") as stream:
        raw = stream.read(MAX_CATALOG_BYTES + 1)
    if len(raw) > MAX_CATALOG_BYTES:
        raise ValueError("Example catalog exceeds its budget")
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != CATALOG_SCHEMA:
        raise ValueError("Unsupported example catalog")
    entries = value.get("entries")
    if not isinstance(entries, list) or not 0 < len(entries) <= 128:
        raise ValueError("Invalid example inventory")
    identities, paths = set(), set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Invalid example entry")
        identity, label, filename, checksum = [item.get(k) for k in ("id", "label", "path", "sha256")]
        if not isinstance(identity, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", identity):
            raise ValueError("Invalid example identity")
        if not isinstance(label, str) or not 0 < len(label) <= 240:
            raise ValueError("Invalid example label")
        if (not isinstance(filename, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.review)?\.json", filename)
                or filename == "catalog.json" or not (folder / filename).resolve().is_relative_to(folder)):
            raise ValueError("Example path escapes its catalog")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError("Invalid example checksum")
        if identity in identities or filename in paths:
            raise ValueError("Duplicate example entry")
        identities.add(identity)
        paths.add(filename)
    return value


def _bundled():
    global _cache
    folder = Path(__file__).resolve().parents[1] / "examples"
    path = folder / "catalog.json"
    stat = path.stat()
    identity = (str(path), stat.st_mtime_ns, stat.st_size)
    if _cache is None or _cache[0] != identity:
        value = load_catalog(folder)
        items = [(entry["id"], entry["label"], entry["label"]) for entry in value["entries"]]
        _enum_storage.append(items)
        _cache = (identity, value, items)
    return folder, _cache[1], _cache[2]


def enum_items(_self, _context):
    try:
        return _bundled()[2]
    except (OSError, ValueError, TypeError, KeyError):
        return _empty_items


def sample_path(identity):
    folder, value, _ = _bundled()
    entry = next((item for item in value["entries"] if item["id"] == identity), None)
    if entry is None:
        raise ValueError("Select a packaged acceptance example")
    return folder / entry["path"], entry["sha256"]
