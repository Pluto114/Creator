"""Versioned complete context fingerprint without ndarray-to-JSON expansion."""

import hashlib
import json
import struct

import numpy as np

VERSION = "evidence-context-fingerprint-1"


def _plain(value):
    if value is None or type(value) in (str, bool, int, float):
        return True
    if type(value) is list:
        return all(_plain(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _plain(item) for key, item in value.items())
    return False


def context_fingerprint(context):
    """Read all current content on every call, including unknown supported fields.

Plain JSON subtrees use the C encoder. Arrays retain dtype, shape and exact
C-order element bytes, including NaN payloads. Layout/strides are not semantic.
This digest deliberately differs from the old JSON-expanded context digest.
    """
    digest = hashlib.sha256(VERSION.encode("ascii"))

    def block(tag, data):
        digest.update(tag)
        digest.update(struct.pack(">Q", len(data)))
        digest.update(data)

    def emit(value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields is not None:
                raise TypeError("Object/structured context arrays are not supported")
            block(b"A", value.dtype.str.encode("ascii"))
            block(b"S", json.dumps(value.shape, separators=(",", ":")).encode("ascii"))
            digest.update(struct.pack(">Q", value.nbytes))
            if value.size:
                if value.flags.c_contiguous:
                    digest.update(memoryview(value).cast("B"))
                else:
                    iterator = np.nditer(value, flags=["external_loop", "buffered", "zerosize_ok"],
                        op_flags=["readonly"], order="C", buffersize=65536)
                    for chunk in iterator:
                        digest.update(memoryview(np.ascontiguousarray(chunk)).cast("B"))
            return
        if isinstance(value, np.generic):
            block(b"N", value.dtype.str.encode("ascii"))
            block(b"V", value.tobytes())
            return
        if _plain(value):
            block(b"J", json.dumps(value, sort_keys=True, separators=(",", ":"),
                ensure_ascii=True, allow_nan=True).encode("utf-8"))
            return
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise TypeError("String context dictionary keys required")
            digest.update(b"D" + struct.pack(">Q", len(value)))
            for key in sorted(value):
                block(b"K", key.encode("utf-8", errors="surrogatepass"))
                emit(value[key])
            return
        if type(value) in (list, tuple):
            digest.update((b"L" if type(value) is list else b"T") + struct.pack(">Q", len(value)))
            for item in value:
                emit(item)
            return
        raise TypeError("Unsupported context field type: " + type(value).__name__)

    emit(context)
    return digest.hexdigest()
