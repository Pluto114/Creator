"""Restore only saved camera/RGB/assignment evidence; never load point arrays.

Unused coordinate files are SHA-verified on first use and at verify_unchanged(),
with NPY dtype/shape headers checked. Their coordinate semantic hashes remain
historical declarations, not newly recomputed in-memory coordinate checks.
"""

import hashlib
import json
import math
import time
from pathlib import Path

import g2_acceptance_saved_inputs as old
import numpy as np
from creator_eval import unified_seed_axis
from creator_eval.evidence_fingerprint import VERSION as FINGERPRINT_VERSION
from creator_eval.evidence_fingerprint import _plain as _plain_json
from creator_eval.evidence_fingerprint import context_fingerprint
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, CASES, ARMS, SCALES, SOURCE_RUNS = old.ROOT, old.CASES, old.ARMS, old.SCALES, old.SOURCE_RUNS
read, write, digest, require, relative, source_folder = old.read, old.write, old.digest, old.require, old.relative, old.source_folder
VERSION = "saved-evidence-inputs-1"
_JSON_CHUNK_ITEMS = 8192


def legacy_context_digest(context):
    """Exactly the old JSON hash, streamed with bounded ndarray list chunks."""
    result = hashlib.sha256()

    def text(value):
        result.update(value.encode("utf-8"))

    def encoded(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=True)

    def emit(value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields is not None:
                raise TypeError("Object/structured context arrays are not supported")
            if value.size <= _JSON_CHUNK_ITEMS:
                text(encoded(value.tolist()))
            elif value.ndim == 1:
                text("[")
                for start in range(0, len(value), _JSON_CHUNK_ITEMS):
                    if start:
                        text(",")
                    text(encoded(value[start:start+_JSON_CHUNK_ITEMS].tolist())[1:-1])
                text("]")
            else:
                text("[")
                for index, item in enumerate(value):
                    if index:
                        text(",")
                    emit(item)
                text("]")
        elif isinstance(value, np.generic):
            text(encoded(value.item()))
        elif _plain_json(value):
            text(encoded(value))
        elif isinstance(value, dict):
            if any(type(key) is not str for key in value):
                raise TypeError("String context keys required")
            text("{")
            for index, key in enumerate(sorted(value)):
                if index:
                    text(",")
                text(encoded(key) + ":")
                emit(value[key])
            text("}")
        elif isinstance(value, (list, tuple)):
            text("[")
            for index, item in enumerate(value):
                if index:
                    text(",")
                emit(item)
            text("]")
        else:
            text(encoded(value))

    emit(context)
    return result.hexdigest()


def npy_header(path):
    """Read the header only, never the coordinate/mask payload."""
    with Path(path).open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Unsupported saved NPY header version")
        offset = stream.tell()
    require(not dtype.hasobject and offset + math.prod(shape) * dtype.itemsize == Path(path).stat().st_size,
        "Saved NPY header/payload size differs")
    return dict(dtype=dtype.str, shape=list(shape), fortran_order=order, data_offset=offset, payload_materialized=False)


class SavedEvidenceCase(old.SavedCase):
    """Same sealed case/camera validation, without SavedCase's array restore."""

    def __init__(self, resolution, case_id):
        self._files, self._legacy_by_fingerprint = {}, {}
        self.counts = dict(first_file_sha_checks=0, final_file_sha_checks=0, point_arrays_materialized=0,
            coordinate_semantic_hash_recomputations=0, legacy_context_hash_computations=0,
            context_fingerprint_calls=0, legacy_context_hash_seconds=0., context_fingerprint_seconds=0.)
        super().__init__(resolution, case_id)
        self._base_fingerprint = self._fingerprint(self.context)
        self._row_hashes = {canonical_hash(row) for field in ("rows", "parent_rows") for row in self.normal[field]}
        self.restore_receipts = []

    def _fingerprint(self, context):
        tick = time.perf_counter()
        result = context_fingerprint(context)
        self.counts["context_fingerprint_calls"] += 1
        self.counts["context_fingerprint_seconds"] += time.perf_counter()-tick
        return result

    def check(self, path, sealed=True):
        path = Path(path).resolve()
        require(path.is_relative_to(self.folder) and not path.name.startswith("native-flow.")
            and path.name != "evaluation.json", "Evidence input escaped allowed case/files")
        key = relative(path)
        if key not in self._files:
            self._files[key] = dict(sha256=digest(path), bytes=path.stat().st_size)
            self.counts["first_file_sha_checks"] += 1
        item = self._files[key]
        if sealed:
            require(self.output_binding["files"][key] == item, "Sealed source file differs: " + key)
        self.hashes[key] = item["sha256"]
        return path

    def verify_unchanged(self):
        """Required before case sealing: re-read every used file, including arrays."""
        for key, item in self._files.items():
            path = ROOT / key
            require(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"], "Used source changed: " + key)
            self.counts["final_file_sha_checks"] += 1
        require(self._fingerprint(self.context) == self._base_fingerprint, "Base context mutated")
        for cached in self.cache.values():
            require(self._fingerprint(cached["local"]) == cached["fingerprint"], "Restored local context mutated")
        return dict(verified=True, used_file_count=len(self._files), file_sha_scope="first_use_and_preseal_full_file",
            point_arrays_materialized=False, coordinate_semantic_hashes_recomputed=False)

    def _receipt(self, reference):
        path = self.check(ROOT / reference["receipt_path"])
        require(self.hashes[relative(path)] == reference["receipt_sha256"], "Seed receipt SHA differs")
        key = reference["scope_sha256"]
        if key not in self.cache:
            receipt = read(path)
            require(canonical_hash(receipt["scope"]) == receipt["scope_sha256"] == key
                and receipt["source_binding"] == self.saved["source_binding"] and receipt["gt_read"] is False,
                "Original seed scope/source binding differs")
            require(set(receipt["artifacts"]) == {"seed-points", "actual-points", "packed-seed-mask"}, "Exact saved artifact inventory required")
            headers = {}
            for name, item in receipt["artifacts"].items():
                artifact = self.check(ROOT / item["path"])
                require(self.hashes[relative(artifact)] == item["file_sha256"], "Saved artifact file SHA differs")
                header = npy_header(artifact)
                expected_shape = ([receipt["seed_count"], 3] if name == "seed-points" else
                    [receipt["actual_point_count"], 3] if name == "actual-points" else [(receipt["scope"]["unique_input_count"]+7)//8])
                expected_dtype = np.dtype("uint8" if name == "packed-seed-mask" else "float64").str
                require(header["shape"] == expected_shape and header["dtype"] == expected_dtype, "Saved artifact header dtype/shape differs")
                headers[name] = dict(header, file_sha256=item["file_sha256"])
            assignments = receipt["selected_assignments"]
            require(canonical_hash(assignments) == receipt["selected_assignments_sha256"], "Saved assignments differ")
            local = dict(self.context, association=dict(self.context["association"], assignments=assignments, chain_count=len(assignments)))
            self.cache[key] = dict(local=local, receipt=receipt, headers=headers, receipt_path=relative(path), fingerprint=self._fingerprint(local))
        cached = self.cache[key]
        require(cached["receipt_path"] == relative(path), "Scope reused with another receipt path")
        return cached

    def restore(self, row):
        require(canonical_hash(row) in self._row_hashes, "Full row differs from sealed original normal")
        require(self._fingerprint(self.context) == self._base_fingerprint, "Base camera/RGB context mutated")
        graph, pre = row["pre_unified_graph"], row["pre_admission_graph"]
        require(canonical_hash(graph) == row["quantized_graph_sha256"] and canonical_hash(pre) == row["pre_admission_sha256"], "Saved pregraphs differ")
        branch = unified_seed_axis.route(graph, pre)
        require(branch == row["unified_route"], "Saved route differs")
        reference, local, headers, legacy_sha = row["seed_recovery"], None, {}, None
        if branch == "passthrough":
            require(reference is None, "Passthrough must not carry seed recovery")
            restored = unified_seed_axis.input_binding(graph, pre)
            fingerprint = self._base_fingerprint
        else:
            require(isinstance(reference, dict), "Active route requires saved recovery receipt")
            cached = self._receipt(reference)
            local, receipt, headers = cached["local"], cached["receipt"], cached["headers"]
            fingerprint = self._fingerprint(local)
            require(fingerprint == cached["fingerprint"], "Restored local context mutated")
            if fingerprint not in self._legacy_by_fingerprint:
                tick = time.perf_counter()
                value = legacy_context_digest(local)
                self.counts["legacy_context_hash_computations"] += 1
                self.counts["legacy_context_hash_seconds"] += time.perf_counter()-tick
                require(value == row["unified_input_binding"]["local_context_content_sha256"], "Old exact context JSON SHA differs")
                self._legacy_by_fingerprint[fingerprint] = value
            legacy_sha = self._legacy_by_fingerprint[fingerprint]
            scope = receipt["scope"]
            selected_graph = pre if branch == "rejected_seed" else graph
            selected = selected_graph["selected_readout"]
            require(all(scope[name] == row[name] for name in ("cohort", "case_id", "process_res", "base_snapshot_id"))
                and scope["native_segments_sha256"] == canonical_hash(row["native_segments"])
                and scope["voxel_size_m"] == selected_graph["voxel_size"]
                and scope["support_set_sha256"] == selected["support_set_sha256"]
                and scope["actual_points_sha256"] == selected["actual_points_sha256"], "Saved selected scope differs")
            require(all(reference[name] == receipt[name] for name in ("seed_count", "actual_point_count",
                "seed_points_sha256", "actual_points_sha256", "support_set_sha256")), "Saved point-hash declarations differ")
            restored = dict(method_version=unified_seed_axis.VERSION, route=branch,
                pre_admission_graph_sha256=canonical_hash(pre), parent_graph_sha256=canonical_hash(graph),
                seed_points_sha256=receipt["seed_points_sha256"], actual_points_sha256=receipt["actual_points_sha256"],
                local_context_content_sha256=legacy_sha)
        require(restored == row["unified_input_binding"], "Complete historical input binding differs")
        evidence = dict(version=VERSION, route=branch, original_unified_input_binding=restored,
            context_fingerprint_version=FINGERPRINT_VERSION, context_content_fingerprint=fingerprint,
            legacy_context_content_sha256=legacy_sha, legacy_context_sha_recomputed=local is not None,
            unused_array_headers=headers, point_arrays_materialized=False, coordinate_semantic_hashes_recomputed=False,
            packed_mask_payload_hash_recomputed=False, file_sha_scope="first_use_and_required_verify_unchanged_before_case_seal")
        self.restore_receipts.append(evidence)
        return dict(pre_admission_graph=pre, local_context=local, evidence_binding=evidence)
