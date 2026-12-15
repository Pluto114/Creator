"""Bounded-memory, byte-preserving gzip archives for completed diagnostics.

No JSON parsing, field removal, or algorithm execution occurs here. The caller
persists the returned small manifest separately. Verification reads only the
archive and does not create a restored copy. Existing destinations are never
overwritten; publication requires same-directory hard-link support (e.g. NTFS).

Source metadata is checked before/after reading and before publication. This
detects ordinary concurrent changes, not adversarial modification with restored
metadata; the digest always binds the exact bytes actually read. These functions
do not reduce the original pipeline's fitting or JSON construction costs.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import stat
import tempfile
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

VERSION = "diagnostic-byte-archive-1"
DEFAULT_CHUNK_SIZE = 1024 * 1024
MINIMUM_CHUNK_SIZE = 4096
MAXIMUM_CHUNK_SIZE = 16 * 1024 * 1024


class ArtifactIntegrityError(ValueError):
    """Bytes or source identity do not match the supplied archive contract."""


def _chunk_size(value):
    if type(value) is not int or not MINIMUM_CHUNK_SIZE <= value <= MAXIMUM_CHUNK_SIZE:
        raise ValueError("chunk_size must be an integer between 4096 and 16777216")
    return value


def _sha256(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A lowercase SHA256 hex digest is required")
    return value


def _snapshot(value):
    if not stat.S_ISREG(value.st_mode):
        raise ValueError("A regular file is required")
    return {name: int(getattr(value, "st_" + name))
            for name in ("dev", "ino", "size", "mtime_ns", "ctime_ns")}


def _unchanged(path, stream, before):
    after = _snapshot(os.fstat(stream.fileno()))
    if after != before or _snapshot(path.stat()) != before:
        raise ArtifactIntegrityError("Source changed while streaming: " + str(path))
    return after


def _unused_destination(path, forbidden):
    path = Path(path).expanduser()
    # Test before resolving so an existing/broken symlink is never followed.
    if path.exists() or path.is_symlink():
        raise FileExistsError("Destination already exists: " + str(path))
    path = path.parent.resolve(strict=True) / path.name
    if path in forbidden:
        raise ValueError("Destination must differ from the source and archive")
    return path


def _temporary(destination):
    fd, name = tempfile.mkstemp(prefix="." + destination.name + ".", suffix=".tmp", dir=destination.parent)
    return Path(name), os.fdopen(fd, "wb")


def _publish(temporary, destination):
    # Unlike os.replace or POSIX rename, link fails if a competing writer wins.
    os.link(temporary, destination)


class _HashingWriter:
    def __init__(self, stream):
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def write(self, data):
        count = self.stream.write(data)
        if count != len(data):
            raise OSError("Short archive write")
        self.digest.update(data)
        self.size += count
        return count


class _HashingReader:
    def __init__(self, stream):
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        self.size += len(data)
        return data


def archive_file(source, archive, *, compression_level=1, chunk_size=DEFAULT_CHUNK_SIZE,
                 expected_source_sha256=None):
    """Read source once, exclusively publish gzip, and return its JSON manifest.

    gzip filename and mtime are fixed, so identical bytes/options produce the
    same gzip bytes under the same compressor implementation. The original file
    is retained. The manifest is returned only after successful publication.
    """
    chunk_size = _chunk_size(chunk_size)
    if type(compression_level) is not int or not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be an integer between 0 and 9")
    if expected_source_sha256 is not None:
        _sha256(expected_source_sha256)
    source = Path(source).expanduser().resolve(strict=True)
    archive = _unused_destination(archive, {source})
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    temporary, output = _temporary(archive)
    try:
        with output, source.open("rb") as incoming:
            before = _snapshot(os.fstat(incoming.fileno()))
            if _snapshot(source.stat()) != before:
                raise ArtifactIntegrityError("Source identity changed before streaming")
            original_hash, original_size = hashlib.sha256(), 0
            compressed = _HashingWriter(output)
            with gzip.GzipFile(filename="", mode="wb", fileobj=compressed,
                               compresslevel=compression_level, mtime=0) as encoder:
                while data := incoming.read(chunk_size):
                    original_hash.update(data)
                    original_size += len(data)
                    encoder.write(data)
            after = _unchanged(source, incoming, before)
            original_sha256 = original_hash.hexdigest()
            if original_size != before["size"]:
                raise ArtifactIntegrityError("Source byte count changed while streaming")
            if expected_source_sha256 is not None and original_sha256 != expected_source_sha256:
                raise ArtifactIntegrityError("Source does not match expected SHA256")
            output.flush()
            os.fsync(output.fileno())
        if _snapshot(source.stat()) != before:
            raise ArtifactIntegrityError("Source changed before archive publication")
        _publish(temporary, archive)
        return dict(version=VERSION, started_at_utc=started_at,
                    completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter() - started,
                    source=dict(path=str(source), sha256=original_sha256, bytes=original_size,
                                stat_before=before, stat_after=after,
                                expected_sha256_checked=expected_source_sha256 is not None),
                    archive=dict(path=str(archive), format="gzip", sha256=compressed.digest.hexdigest(),
                                 bytes=compressed.size, compression_level=compression_level, mtime=0),
                    archive_to_source_ratio=compressed.size / original_size if original_size else None,
                    chunk_size=chunk_size, publication="exclusive_hard_link", original_retained=True,
                    content_policy="exact_original_bytes_no_parsing_or_field_removal")
    finally:
        temporary.unlink(missing_ok=True)


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("version") != VERSION:
        raise ValueError("Unsupported diagnostic archive manifest")
    for name in ("source", "archive"):
        entry = manifest.get(name)
        if not isinstance(entry, dict):
            raise ValueError("Missing manifest " + name)
        _sha256(entry.get("sha256"))
        if type(entry.get("bytes")) is not int or entry["bytes"] < 0:
            raise ValueError("Manifest byte counts must be nonnegative integers")
        if not isinstance(entry.get("path"), str) or not Path(entry["path"]).is_absolute():
            raise ValueError("Manifest paths must be absolute")
    if manifest["archive"].get("format") != "gzip":
        raise ValueError("Only gzip archives are supported")
    before, after = (manifest["source"].get(key) for key in ("stat_before", "stat_after"))
    fields = {"dev", "ino", "size", "mtime_ns", "ctime_ns"}
    if (not isinstance(before, dict) or set(before) != fields
            or any(type(value) is not int for value in before.values())
            or before != after or before["size"] != manifest["source"]["bytes"]):
        raise ValueError("Manifest source stability receipt is inconsistent")


def _verify(archive, manifest, chunk_size, restored=None):
    started = time.perf_counter()
    digest, size = hashlib.sha256(), 0
    with archive.open("rb") as stream:
        before = _snapshot(os.fstat(stream.fileno()))
        if before["size"] != manifest["archive"]["bytes"]:
            raise ArtifactIntegrityError("Compressed byte count differs from manifest")
        compressed = _HashingReader(stream)
        try:
            with gzip.GzipFile(fileobj=compressed, mode="rb") as decoder:
                while data := decoder.read(chunk_size):
                    size += len(data)
                    if size > manifest["source"]["bytes"]:
                        raise ArtifactIntegrityError("Decompressed size exceeds manifest")
                    digest.update(data)
                    if restored is not None:
                        restored.write(data)
        except (gzip.BadGzipFile, EOFError, zlib.error) as error:
            raise ArtifactIntegrityError("Invalid or truncated gzip archive") from error
        _unchanged(archive, stream, before)
    if (size != manifest["source"]["bytes"] or digest.hexdigest() != manifest["source"]["sha256"]
            or compressed.size != manifest["archive"]["bytes"]
            or compressed.digest.hexdigest() != manifest["archive"]["sha256"]):
        raise ArtifactIntegrityError("Archive digest or byte count differs from manifest")
    return dict(state="verified", version=VERSION, archive_path=str(archive),
                source_sha256=digest.hexdigest(), source_bytes=size,
                archive_sha256=compressed.digest.hexdigest(), archive_bytes=compressed.size,
                chunk_size=chunk_size, elapsed_seconds=time.perf_counter() - started,
                original_source_reread=False, restored_file_written=restored is not None)


def verify_archive(archive, manifest, *, chunk_size=DEFAULT_CHUNK_SIZE):
    """Verify compressed and original byte digests without a restored file."""
    chunk_size = _chunk_size(chunk_size)
    _validate_manifest(manifest)
    return _verify(Path(archive).expanduser().resolve(strict=True), manifest, chunk_size)


def restore_archive(archive, destination, manifest, *, chunk_size=DEFAULT_CHUNK_SIZE):
    """Restore to a new path only after both digests and byte counts verify."""
    chunk_size = _chunk_size(chunk_size)
    _validate_manifest(manifest)
    archive = Path(archive).expanduser().resolve(strict=True)
    original = Path(manifest["source"]["path"]).resolve()
    destination = _unused_destination(destination, {original, archive})
    temporary, output = _temporary(destination)
    try:
        with output:
            result = _verify(archive, manifest, chunk_size, output)
            output.flush()
            os.fsync(output.fileno())
        _publish(temporary, destination)
        result["restored_path"] = str(destination)
        return result
    finally:
        temporary.unlink(missing_ok=True)
