"""Exact numerical replay of one frozen fixture-conditioned camera export.

This file-free verifier checks conversion arithmetic, not physical camera
accuracy, learned poses, RGB provenance, batch ordering, or source identity.
The caller must bind the profile to upstream source and run metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping

import numpy as np

PROFILE = "fixture640x480_upper_bound504_patch14_no_crop_float32_after_resize_v1"
VERSION = "camera_export_lineage_v1"


def _sha_json(value):
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Camera records must contain finite JSON-compatible values") from exc
    return hashlib.sha256(payload).hexdigest()


def _size(value, expected, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) is not int for v in value) or tuple(value) != expected):
        raise ValueError(f"Unsupported {name}: this profile requires {list(expected)}")
    return list(value)


def _matrix64(value, shape, name):
    try:
        original = np.asarray(value)
        has_bool = any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat)
        if original.shape != shape or original.dtype.kind not in "iuf" or has_bool:
            raise ValueError(f"{name} requires a numeric matrix of shape {shape}")
        matrix = original.astype(np.float64, copy=True)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} requires a finite numeric matrix") from exc
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite")
    return matrix


def _export32(value, shape, name):
    # Never coerce here: a caller that lost the archive dtype cannot certify it.
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype("<f4"):
        raise ValueError(f"{name} must retain the archive little-endian float32 dtype")
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} requires finite values and shape {shape}")
    return value.copy()


def _array_binding(array):
    header = dict(dtype=array.dtype.str, shape=list(array.shape), order="C")
    payload = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
    return dict(**header, sha256=hashlib.sha256(payload + b"\n" + array.tobytes(order="C")).hexdigest(),
                hash_scope="canonical_dtype_shape_order_header_lf_then_C_order_bytes")


def _compare(expected, observed):
    if expected.dtype != observed.dtype or expected.shape != observed.shape:
        raise ValueError("Internal comparison dtype/shape mismatch")
    uint = np.dtype("<u4") if expected.dtype.itemsize == 4 else np.dtype("<u8")
    expected_bits = np.ascontiguousarray(expected).view(uint)
    observed_bits = np.ascontiguousarray(observed).view(uint)
    numeric_equal = expected == observed
    bits_equal = expected_bits == observed_bits
    differences = []
    width = expected.dtype.itemsize * 2
    for row, column in np.argwhere(~bits_equal):
        ev, ov = float(expected[row, column]), float(observed[row, column])
        differences.append(dict(index=[int(row), int(column)], expected=ev, observed=ov,
            delta_observed_minus_expected=ov-ev, expected_hex=ev.hex(), observed_hex=ov.hex(),
            expected_bits_hex=f"{int(expected_bits[row, column]):0{width}x}",
            observed_bits_hex=f"{int(observed_bits[row, column]):0{width}x}",
            numeric_equal=bool(numeric_equal[row, column])))
    return dict(numeric_equal=bool(numeric_equal.all()), representation_equal=bool(bits_equal.all()),
        element_count=int(expected.size), numeric_difference_count=int((~numeric_equal).sum()),
        representation_difference_count=int((~bits_equal).sum()), differences=differences,
        expected=expected.tolist(), observed=observed.tolist(),
        expected_array=_array_binding(expected), observed_array=_array_binding(observed))


def audit_camera_export_lineage(calibration_camera, exported_intrinsics, exported_extrinsics,
                                native_view, *, source_size_wh, prediction_size_wh, profile=PROFILE):
    """Compare the four conversion edges exactly; never certify camera accuracy.

    Only the known full-frame 640x480 -> 504x378 path is supported. Profile
    provenance, image and frame ordering, report/archive hashes, and the absence
    of cropping must be checked by the caller. Unknown profiles or malformed
    inputs raise ValueError; finite numerical differences return ``mismatch``.
    IEEE signed-zero differences are reported separately from numerical
    differences, and prevent a verified result. No inputs are modified.
    """
    if profile != PROFILE:
        raise ValueError("Unsupported camera export profile; crop/other resize paths are not verified")
    source_size = _size(source_size_wh, (640, 480), "source_size_wh")
    prediction_size = _size(prediction_size_wh, (504, 378), "prediction_size_wh")
    if not isinstance(calibration_camera, Mapping) or not isinstance(native_view, Mapping):
        raise ValueError("Calibration and native camera records must be mappings")
    view_id = calibration_camera.get("view_id")
    if not isinstance(view_id, str) or not view_id or native_view.get("view_id") != view_id:
        raise ValueError("Calibration and native view_id must agree")
    rgb_sha = native_view.get("rgb_sha256")
    if not isinstance(rgb_sha, str) or re.fullmatch(r"[0-9a-f]{64}", rgb_sha) is None:
        raise ValueError("Native view must supply a lowercase RGB SHA256 binding")
    _size(native_view.get("size_wh"), (640, 480), "native size_wh")
    try:
        original_k = _matrix64(calibration_camera["K_index"], (3, 3), "calibration K_index")
        original_e = _matrix64(calibration_camera["world_to_camera_cv"], (3, 4), "calibration extrinsics")
        native_k = _matrix64(native_view["K_index"], (3, 3), "native K_index")
        native_e = _matrix64(native_view["world_to_camera_cv"], (3, 4), "native extrinsics")
    except KeyError as exc:
        raise ValueError(f"Missing camera field: {exc.args[0]}") from exc
    if original_k[0, 0] <= 0 or original_k[1, 1] <= 0:
        raise ValueError("Calibration focal lengths must be positive")
    k = _export32(exported_intrinsics, (3, 3), "exported_intrinsics")
    e = _export32(exported_extrinsics, (3, 4), "exported_extrinsics")

    edge = original_k.copy()
    edge[:2, 2] += .5
    resized = edge.copy()
    resized[:1] *= 504 / float(640)
    resized[1:2] *= 378 / float(480)
    # The upstream patch14 resize still scales K, even though both ratios are 1.
    resized[:1] *= 1.
    resized[1:2] *= 1.
    with np.errstate(over="ignore", invalid="ignore"):
        expected_k = resized.astype(np.float32)
        expected_e = original_e.astype(np.float32)
        scale = np.array([504, 378]) / np.array([640, 480], dtype=np.float64)
        lifted = np.diag([*(1 / scale), 1.]) @ k.astype(np.float64)
        lifted[:2, 2] -= .5
    if not all(np.isfinite(a).all() for a in (edge, resized, expected_k, expected_e, lifted)):
        raise ValueError("Nonfinite camera conversion result")
    widened_e = e.astype(np.float64)
    comparisons = dict(conditioned_intrinsics=_compare(expected_k, k),
        conditioned_extrinsics=_compare(expected_e, e),
        lifted_native_intrinsics=_compare(lifted, native_k),
        native_extrinsics=_compare(widened_e, native_e))
    verified = all(row["representation_equal"] for row in comparisons.values())
    native_projection = {key: native_view[key] for key in
                         ("view_id", "rgb_sha256", "size_wh", "K_index", "world_to_camera_cv")}
    binding = dict(calibration_camera_sha256=_sha_json(calibration_camera),
        native_camera_projection_sha256=_sha_json(native_projection), view_id=view_id,
        rgb_sha256=rgb_sha, source_size_wh=source_size, prediction_size_wh=prediction_size,
        exported_intrinsics=_array_binding(k), exported_extrinsics=_array_binding(e), profile=profile)
    binding["input_sha256"] = _sha_json(binding)
    return dict(version=VERSION, profile=profile,
        state="verified_numeric_export_lineage" if verified else "mismatch",
        scope="conversion_arithmetic_only_given_caller_bound_profile",
        signed_zero_policy="numeric_equality_allows_signed_zero_but_verification_requires_equal_IEEE_payloads",
        input_binding=binding, comparisons=comparisons,
        stages=dict(calibration_K_index=original_k.tolist(), calibration_world_to_camera_cv=original_e.tolist(),
            edge_intrinsics_binary64=edge.tolist(), processed_intrinsics_before_binary32=resized.tolist(),
            expected_conditioned_intrinsics=expected_k.tolist(), expected_conditioned_extrinsics=expected_e.tolist(),
            observed_export_intrinsics=k.tolist(), observed_export_extrinsics=e.tolist(),
            expected_lifted_native_intrinsics=lifted.tolist(), expected_native_extrinsics=widened_e.tolist(),
            observed_native_K_index=native_k.tolist(), observed_native_world_to_camera_cv=native_e.tolist()),
        original_to_native_numeric_delta=dict(scope="numerical_difference_only_not_physical_error_or_uncertainty",
            K_index=(native_k-original_k).tolist(), world_to_camera_cv=(native_e-original_e).tolist()),
        counts=dict(camera_count=1, comparison_count=4,
            compared_matrix_elements=sum(row["element_count"] for row in comparisons.values()),
            numeric_difference_count=sum(row["numeric_difference_count"] for row in comparisons.values()),
            representation_difference_count=sum(row["representation_difference_count"] for row in comparisons.values()),
            model_runs=0, fits=0, radius_geometry_evaluations=0),
        profile_provenance_verified=False, physical_accuracy_certified=False,
        learned_pose_accuracy_certified=False, physical_uncertainty_certified=False,
        publication_allowed=False, source_exclusion_allowed=False, identity_decision_allowed=False)
