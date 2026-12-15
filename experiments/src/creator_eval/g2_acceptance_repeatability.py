"""File-free, exact repeatability receipts for the frozen G2 replay inventory.

Unknown fields participate in the hashes. Only the literal paths below describe
execution metadata or relocatable worker paths. Opaque derived hashes are kept:
an unexplained provenance difference must never become a passing full audit.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

VERSION = "g2-acceptance-repeatability-1"
REQUIRED_ARTIFACTS = ("rgb", "native_flow", "context", "integration", "case_normal", "prediction_arrays")
OUTPUT_FIELDS = ("native_state", "native_source_state", "native_segments", "error", "graph",
                 "pre_admission_graph", "pre_unified_graph", "unified_route", "unified_input_binding")

_ROW_META = (("repeat",), ("reader_elapsed_seconds",))
_ROW_PATHS = (("seed_recovery", "receipt_path"),)
_BINDING_PATHS = (("base_path",), ("context_path",), ("native_flow", "path"))
_STAGES = ("hybrid_image_families", "native_flow", "depth_controls", "context_and_boundary")
METADATA_PATHS = {
    "row": _ROW_META,
    "rgb": (("elapsed_seconds",),),
    "native_flow": (),
    "context": (),
    "integration": (("elapsed_seconds",),) + tuple(("stage_elapsed_seconds", s) for s in _STAGES),
    "case_normal": (("pid",), ("repeat",), ("elapsed_seconds",), ("readout_elapsed_seconds",))
        + tuple((track, "*", *p) for track in ("rows", "parent_rows") for p in _ROW_META)
        + tuple(("stage_elapsed_seconds", s) for s in
                ("fresh_rgb_calibration", "fresh_da3", "fresh_parent_and_source_aware_strategy")),
    "prediction_arrays": (), "environment": (), "input": (), "generic": (),
    "worker": (("repeat",), ("pid",), ("elapsed_seconds",)),
}
PATH_PATHS = {
    "row": _ROW_PATHS,
    "rgb": (),
    "native_flow": (("family_receipts", "*", "path"),),
    "context": tuple(("source_binding", *p) for p in _BINDING_PATHS),
    "integration": tuple(("source_binding", *p) for p in _BINDING_PATHS)
        + tuple(("same_batch_reuse_receipts", "*", "source_binding", *p) for p in _BINDING_PATHS)
        + (("patches", "*", "enabled_path"), ("patches", "*", "withdrawn_path")),
    "case_normal": tuple((track, "*", *p) for track in ("rows", "parent_rows") for p in _ROW_PATHS),
    "prediction_arrays": (), "environment": (), "input": (), "generic": (),
    "worker": (("case_path",),),
}


def _matches(path, patterns):
    return any(len(path) == len(pattern) and all(
        (want == "*" and type(got) is int) or got == want
        for got, want in zip(path, pattern)) for pattern in patterns)


def _json_scalar(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def semantic_receipt(document, kind, run_prefix=None):
    """Stream three complete JSON-tree digests without copying the document.

    The original digest covers canonical JSON, not the file's whitespace/ZIP
    bytes. ``semantic_sha256`` retains JSON number representations; the numeric
    digest additionally identifies exactly equal int/float values and signed
    zero. No tolerance, truncation, array sampling or global string replacement
    is used. All normalization originals are retained in the returned receipt.
    """
    if kind not in METADATA_PATHS:
        raise ValueError("Unsupported artifact kind: " + str(kind))
    if run_prefix is not None and (not isinstance(run_prefix, str) or not run_prefix
                                   or run_prefix.endswith(("/", "\\"))):
        raise ValueError("run_prefix must be a nonempty worker directory without trailing separator")
    original, semantic, numeric = (hashlib.sha256() for _ in range(3))
    changes = []

    def emit(raw, sem=None, num=None):
        original.update(raw)
        semantic.update(raw if sem is None else sem)
        numeric.update(raw if num is None else num)

    def visit(value, path):
        if isinstance(value, dict):
            if any(type(key) is not str for key in value):
                raise ValueError("JSON object keys must be strings")
            emit(b"{", num=b"D{")
            for index, key in enumerate(sorted(value)):
                if index:
                    emit(b",")
                token = _json_scalar(key)
                emit(token + b":", num=b"K" + token + b":")
                visit(value[key], (*path, key))
            emit(b"}")
            return
        if isinstance(value, list):
            emit(b"[", num=b"L[")
            for index, item in enumerate(value):
                if index:
                    emit(b",")
                visit(item, (*path, index))
            emit(b"]")
            return
        if type(value) not in (str, int, float, bool, type(None)):
            raise ValueError("Receipts require JSON-compatible values")
        if type(value) is float and not math.isfinite(value):
            raise ValueError("Nonfinite numbers cannot enter an exact receipt")
        normalized, rule = value, None
        if _matches(path, METADATA_PATHS[kind]):
            # The key remains: absent metadata is different from present metadata.
            if type(value) not in (int, float):
                raise ValueError("Declared execution metadata must be numeric")
            normalized, rule = "<execution-metadata>", "declared_execution_scalar"
        elif _matches(path, PATH_PATHS[kind]) and run_prefix is not None:
            if not isinstance(value, str):
                raise ValueError("Declared artifact location must be a string")
            if value == run_prefix or value.startswith(run_prefix + "/"):
                suffix = value[len(run_prefix):]
                if any(part in (".", "..") for part in suffix.split("/")) or "\\" in suffix:
                    raise ValueError("Artifact location contains noncanonical path components")
                normalized, rule = "<case>" + suffix, "declared_worker_prefix"
        if rule is not None:
            changes.append(dict(path=list(path), original=value, normalized=normalized, rule=rule))
        if type(normalized) in (int, float):
            numerator, denominator = (normalized, 1) if type(normalized) is int else normalized.as_integer_ratio()
            number = f"N{numerator}/{denominator}".encode("ascii")
        elif type(normalized) is str:
            number = b"S" + _json_scalar(normalized)
        elif type(normalized) is bool:
            number = b"B1" if normalized else b"B0"
        else:
            number = b"Z"
        emit(_json_scalar(value), _json_scalar(normalized), number)

    visit(document, ())
    return dict(version=VERSION, kind=kind, original_json_sha256=original.hexdigest(),
                semantic_sha256=semantic.hexdigest(), exact_numeric_sha256=numeric.hexdigest(),
                normalizations=changes, full_document=True)


def _receipt_comparable(receipt):
    """Only this helper's original-value audit fields differ across runs."""
    if not isinstance(receipt, dict) or receipt.get("version") != VERSION or receipt.get("full_document") is not True:
        raise ValueError("Missing complete versioned semantic receipt")
    for field in ("original_json_sha256", "semantic_sha256", "exact_numeric_sha256"):
        digest = receipt.get(field)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Malformed receipt digest: " + field)
    value = {k: v for k, v in receipt.items() if k not in ("original_json_sha256", "normalizations")}
    value["normalizations"] = [{k: v for k, v in record.items() if k != "original"}
                               for record in receipt["normalizations"]]
    return value


def _hash(value):
    return semantic_receipt(value, "generic")["semantic_sha256"]


def _slot_key(row, track):
    if not isinstance(row, dict) or type(row.get("repeat")) is not int or row["repeat"] not in (0, 1):
        raise ValueError("Rows require repeat 0 or 1")
    if any(not isinstance(row.get(name), str) for name in ("case_id", "variant")):
        raise ValueError("Rows require string case_id and variant")
    fraction = row.get("fraction")
    if type(fraction) not in (int, float) or not math.isfinite(fraction):
        raise ValueError("Rows require a finite numeric fraction")
    return row["repeat"], row["case_id"], track, row["variant"], fraction


def compare_repeatability(normal, *, expected_case_ids, arms, scales):
    """Audit both repetitions in one complete normal inventory.

    ``repeatability_pass`` is the strict complete-trace gate. The separately
    named output gate can pass while opaque provenance digests still differ.
    Equal empty or abstained outputs can be reproducible, never a quality pass.
    Input/receipt acquisition and file-byte binding belong to the caller.
    """
    expected_case_ids, arms, scales = tuple(expected_case_ids), tuple(arms), tuple(scales)
    for name, values in (("cases", expected_case_ids), ("arms", arms), ("scales", scales)):
        if not values or len(set(values)) != len(values):
            raise ValueError("Expected " + name + " must be nonempty and unique")
    expected = {(rep, case, track, arm, scale) for rep in (0, 1) for case in expected_case_ids
                for track in ("parent", "strategy") for arm in arms for scale in scales}
    expected_cases = {(rep, case) for rep in (0, 1) for case in expected_case_ids}
    issues, inventory, row_map, workers, cases = [], [], {}, {}, {}
    empty = Counter({name: 0 for name in ("empty_graph_rows", "nonempty_graph_rows",
                                        "empty_native_rows", "nonempty_native_rows", "abstained_rows")})
    failures = []
    normal_receipt = semantic_receipt(normal, "generic")
    for flag in ("execution_complete", "all_workers_complete", "evaluation_allowed"):
        if normal.get(flag) is not True:
            failures.append(dict(kind="normal_execution_incomplete", field=flag, value=normal.get(flag)))

    def indexed(name, target):
        records = normal.get(name)
        if not isinstance(records, list):
            issues.append(dict(kind="missing_inventory", inventory=name))
            return
        for index, record in enumerate(records):
            key = (record.get("repeat"), record.get("case_id")) if isinstance(record, dict) else (None, None)
            if type(key[0]) is not int or key not in expected_cases:
                issues.append(dict(kind="unexpected_case", inventory=name, index=index, key=list(key)))
            elif key in target:
                issues.append(dict(kind="duplicate_case", inventory=name, index=index, key=list(key)))
            else:
                target[key] = record
        for key in sorted(expected_cases - target.keys()):
            issues.append(dict(kind="missing_case", inventory=name, key=list(key)))

    indexed("workers", workers)
    indexed("repeatability_cases", cases)
    for key, worker in workers.items():
        if (type(worker.get("exit_code")) is not int or worker["exit_code"] != 0
                or worker.get("timed_out") is not False
                or worker.get("success") is not True or worker.get("process_tree_drained") is not True
                or worker.get("state") in ("error", "failed", "failure", "unavailable")):
            failures.append(dict(kind="worker_execution_failure", key=list(key), worker=worker))
    for track, field in (("strategy", "rows"), ("parent", "parent_rows")):
        records = normal.get(field)
        if not isinstance(records, list):
            issues.append(dict(kind="missing_inventory", inventory=field))
            continue
        for index, row in enumerate(records):
            try:
                key = _slot_key(row, track)
            except ValueError as error:
                issues.append(dict(kind="malformed_row", inventory=field, index=index, reason=str(error)))
                continue
            worker = workers.get(key[:2], {})
            receipt = semantic_receipt(row, "row", worker.get("case_path"))
            graph = row.get("graph")
            item = dict(key=list(key), index=index, inventory=field, receipt=receipt,
                        native_state=row.get("native_state"), native_source_state=row.get("native_source_state"),
                        error=row.get("error"), graph_state=graph.get("state") if isinstance(graph, dict) else None)
            inventory.append(item)
            if key not in expected:
                issues.append(dict(kind="unexpected_slot", key=list(key)))
            if key in row_map:
                issues.append(dict(kind="duplicate_slot", key=list(key)))
            else:
                row_map[key] = (row, receipt)
            if (any(name not in row for name in OUTPUT_FIELDS) or row.get("error") is not None
                    or row.get("gt_read") is not False or row.get("native_state") != "complete"
                    or not isinstance(row.get("native_source_state"), str)
                    or not isinstance(graph, dict) or graph.get("state") != "complete"
                    or not isinstance(graph.get("segments"), list) or not isinstance(row.get("native_segments"), list)):
                failures.append(dict(kind="slot_execution_failure", key=list(key), index=index,
                                     error=row.get("error"), native_state=row.get("native_state"), graph=graph))
            if isinstance(graph, dict) and isinstance(graph.get("segments"), list):
                empty["empty_graph_rows" if not graph["segments"] else "nonempty_graph_rows"] += 1
            if isinstance(row.get("native_segments"), list):
                empty["empty_native_rows" if not row["native_segments"] else "nonempty_native_rows"] += 1
            if row.get("native_source_state") not in ("accepted", "complete", "base"):
                empty["abstained_rows"] += 1
    for key in sorted(expected - row_map.keys()):
        issues.append(dict(kind="missing_slot", key=list(key)))

    row_comparisons = []
    for case in expected_case_ids:
        for track in ("parent", "strategy"):
            for arm in arms:
                for scale in scales:
                    pair = [row_map.get((rep, case, track, arm, scale)) for rep in (0, 1)]
                    record = dict(key=[case, track, arm, scale], compared=all(value is not None for value in pair))
                    if record["compared"]:
                        (left, lr), (right, rr) = pair
                        outputs = [{name: row[name] for name in OUTPUT_FIELDS if name in row} for row in (left, right)]
                        record.update(output_equal=_hash(outputs[0]) == _hash(outputs[1]),
                            full_row_equal=_hash(_receipt_comparable(lr)) == _hash(_receipt_comparable(rr)),
                            exact_numeric_equal=lr["exact_numeric_sha256"] == rr["exact_numeric_sha256"],
                            original_json_equal=lr["original_json_sha256"] == rr["original_json_sha256"])
                    row_comparisons.append(record)

    worker_comparisons = []
    for case in expected_case_ids:
        pair = [workers.get((rep, case)) for rep in (0, 1)]
        record = dict(case_id=case, compared=all(value is not None for value in pair))
        if record["compared"]:
            receipts = [semantic_receipt(worker, "worker", worker.get("case_path")) for worker in pair]
            record["semantic_equal"] = _hash(_receipt_comparable(receipts[0])) == _hash(_receipt_comparable(receipts[1]))
            record["receipts"] = receipts
        worker_comparisons.append(record)
    case_comparisons, fixed_equal = [], True
    for case in expected_case_ids:
        pair = [cases.get((rep, case)) for rep in (0, 1)]
        result = dict(case_id=case, compared=all(value is not None for value in pair), artifacts=[])
        if result["compared"]:
            left, right = pair
            for field in ("environment_semantics", "input_semantics"):
                equal = field in left and field in right and _hash(left[field]) == _hash(right[field])
                result[field + "_equal"] = equal
                fixed_equal = fixed_equal and equal
            la, ra = (value.get("artifact_receipts", {}) for value in pair)
            for kind in sorted(set(REQUIRED_ARTIFACTS) | set(la) | set(ra)):
                comparison = dict(kind=kind, compared=kind in la and kind in ra)
                if comparison["compared"]:
                    try:
                        lc, rc = (_receipt_comparable(a[kind]) for a in (la, ra))
                        comparison.update(semantic_equal=_hash(lc) == _hash(rc),
                            exact_numeric_equal=la[kind]["exact_numeric_sha256"] == ra[kind]["exact_numeric_sha256"],
                            original_json_equal=la[kind]["original_json_sha256"] == ra[kind]["original_json_sha256"],
                            originals=[la[kind]["original_json_sha256"], ra[kind]["original_json_sha256"]])
                        if la[kind].get("kind") != kind or ra[kind].get("kind") != kind:
                            raise ValueError("Artifact kind differs from receipt key")
                    except (KeyError, TypeError, ValueError) as error:
                        comparison.update(semantic_equal=False, error=str(error))
                else:
                    issues.append(dict(kind="missing_artifact", case_id=case, artifact=kind))
                result["artifacts"].append(comparison)
            # Unknown case fields remain comparable; only repeat is a run label.
            known = {"repeat", "case_id", "environment_semantics", "input_semantics", "artifact_receipts"}
            result["extra_fields_equal"] = _hash({k: v for k, v in left.items() if k not in known}) == _hash(
                {k: v for k, v in right.items() if k not in known})
        else:
            fixed_equal = False
        case_comparisons.append(result)
    complete = not issues and len(row_map) == len(expected)
    execution_ok = not failures
    output_equal = all(item.get("output_equal") is True for item in row_comparisons)
    trace_equal = all(item.get("semantic_equal") is True for item in worker_comparisons) and all(
        item.get("full_row_equal") is True for item in row_comparisons) and all(
        item.get("compared") is True and item.get("extra_fields_equal") is True
        and all(a.get("semantic_equal") is True for a in item["artifacts"]) for item in case_comparisons)
    output_pass = complete and execution_ok and fixed_equal and output_equal
    passed = output_pass and trace_equal
    return dict(version=VERSION, state="repeatable" if passed else "not_verified",
        repeatability_pass=passed, output_repeatability_pass=output_pass,
        complete_trace_semantics_equal=trace_equal, output_semantics_equal=output_equal,
        fixed_environment_and_inputs_equal=fixed_equal, inventory_complete=complete,
        execution_successful=execution_ok, expected_slot_count=len(expected), observed_slot_count=len(inventory),
        slot_inventory=inventory, inventory_issues=issues, execution_failures=failures,
        row_comparisons=row_comparisons, case_comparisons=case_comparisons, worker_comparisons=worker_comparisons,
        output_counts=dict(empty), all_outputs_empty=empty["empty_graph_rows"] == len(expected) and complete,
        quality_pass=None, quality_state="not_assessed", normal_input_receipt=normal_receipt,
        policy=dict(unknown_fields="retained", numeric_tolerance=None,
                    output_field_scope=list(OUTPUT_FIELDS),
                    opaque_derived_hashes="retained_without_unverified_rebinding", gt_read=False))
