"""Re-rank two saved axes on the same original quantized image bands.

This is an image-centering preference inside a one-voxel finite-shape guard,
not a claim of physical identity or endpoint correctness. No fitting occurs.
"""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import seed_axis_candidate_selection as legacy
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "quantized-margin-selection-1"
POLICY = dict(version=VERSION, candidates="two_previously_saved_original_and_seed_candidates",
    ranking="raw_max_excess_then_raw_excess_rms_then_max_normalized_center_residual_then_equal_view_center_rms_then_negative_prebridge_length_then_coordinates",
    normalized_residual="abs(projected_x-(left+right)/2)/((right-left)/2+original_quantization_half_width)",
    normalized_margin="one_minus_normalized_center_residual",
    view_weighting="equal_views_then_equal_original_bands_within_view",
    finite_guard="same_prebridge_and_final_component_counts_and_corresponding_axis_projected_endpoint_shifts_at_most_existing_voxel_size",
    finite_reference="original_candidate_unit_axis_with_canonical_sign_and_sorted_component_intervals",
    finite_guard_failure="retain_exact_legacy_selected_graph", exact_tie="original",
    training_rmse_ranked=False, new_fits=0, new_geometry_generation=False,
    saved_candidate_reuse=True, new_axis_band_audits=2, gt_used=False,
    physical_identity_proven=False, finite_endpoint_correctness_proven=False)


def _identity(audit):
    return [{name: row[name] for name in ("view_id", "row", "left", "right",
        "quantization_half_width_px", "quantization_source")} for row in audit]


def margin_score(audit):
    """Equal-view mean squares and worst original-band normalized residual."""
    grouped, records = {}, []
    for row in audit:
        left, right, x = row["left"], row["right"], row["projected_x"]
        q = admission._quantization(row["quantization_half_width_px"])
        if (row["state"] != "supported" or x is None or not np.isfinite([left, right, x]).all()
                or left >= right):
            raise ValueError("Resolved supported original quantized bands required")
        u = float(abs(x - (left + right) / 2.) / ((right - left) / 2. + q))
        if not np.isfinite(u):
            raise ValueError("Finite normalized band residual required")
        grouped.setdefault(row["view_id"], []).append(u)
        records.append(dict(view_id=row["view_id"], row=row["row"], normalized_center_residual=u,
                            normalized_boundary_margin=1. - u))
    if len(grouped) < 2:
        raise ValueError("At least two original marked views required")
    views = [dict(view_id=view, original_band_count=len(values), view_weight=1. / len(grouped),
        per_band_weight=1. / (len(grouped) * len(values)), mean_squared_center_residual=float(np.mean(np.square(values))),
        minimum_normalized_boundary_margin=float(1. - max(values))) for view, values in sorted(grouped.items())]
    return dict(max_normalized_center_residual=max(max(values) for values in grouped.values()),
        equal_view_center_rms=float(np.sqrt(np.mean([v["mean_squared_center_residual"] for v in views]))),
        views=views, bands=records, original_band_identity_sha256=canonical_hash(_identity(audit)))


def finite_guard(original, seed, voxel_size):
    """Keep the old decision unless both saved finite shapes are comparable."""
    if isinstance(voxel_size, (bool, np.bool_)) or not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Existing positive voxel size required")
    model = original["model"]
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite original reference axis required")
    direction = direction / np.linalg.norm(direction)
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    checks = []
    for field in ("prebridge_segments", "segments"):
        arrays = [_segments(candidate[field]) for candidate in (original, seed)]
        if not all(len(array) for array in arrays):
            raise ValueError("Nonempty saved finite components required")
        intervals = []
        for segments in arrays:
            values = np.sort((segments - center) @ direction, axis=1)
            values = values[np.lexsort((values[:, 1], values[:, 0]))]
            if not np.isfinite(values).all() or np.any(values[:, 1] <= values[:, 0]):
                raise ValueError("Positive finite reference-axis component spans required")
            intervals.append(values)
        same_count = len(intervals[0]) == len(intervals[1])
        shifts = np.abs(intervals[1] - intervals[0]) if same_count else None
        checks.append(dict(field=field, original_component_count=len(intervals[0]), seed_component_count=len(intervals[1]),
            original_intervals=intervals[0].tolist(), seed_intervals=intervals[1].tolist(),
            endpoint_absolute_shifts_m=None if shifts is None else shifts.tolist(),
            same_component_count=same_count, passed=same_count and bool(np.all(shifts <= voxel_size))))
    return dict(passed=all(item["passed"] for item in checks), existing_voxel_size_m=float(voxel_size),
        reference_center=center.tolist(), reference_unit_direction=direction.tolist(), checks=checks,
        scope="One existing voxel of projected endpoint movement permitted; no physical endpoint correctness is asserted")


def _validate_summary(candidate):
    digest = candidate["full_graph_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Saved full-graph provenance SHA required")
    center, direction = (np.asarray(candidate["model"][name], float) for name in ("centroid", "direction"))
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite nondegenerate saved model required")
    direction = direction / np.linalg.norm(direction)
    for field in ("segments", "prebridge_segments"):
        segments = _segments(candidate[field])
        if not len(segments):
            raise ValueError("Nonempty saved candidate required")
        tolerance = admission.NUMERICAL_EPS_FACTOR * np.finfo(float).eps * max(1., float(np.abs(segments).max()), float(np.abs(center).max()))
        if np.linalg.norm(np.cross(segments-center, direction), axis=2).max() > tolerance:
            raise ValueError("Saved finite geometry must lie on its recorded candidate axis")


def _same_summary_graph(candidate, graph):
    selected = graph["selected_readout"]
    return (canonical_hash(candidate["segments"]) == canonical_hash(graph["segments"])
        and canonical_hash(candidate["prebridge_segments"]) == canonical_hash(selected["rgb_cell_clip"]["segments"])
        and canonical_hash(candidate["model"]) == canonical_hash(selected["graph"]["model"]))


def _rank(candidate, audit, score):
    excess = np.asarray([row["excess_px"] for row in audit], float)
    if not np.isfinite(excess).all() or np.any(excess < 0):
        raise ValueError("Finite raw band excess required")
    raw = (float(excess.max()), float(np.sqrt(np.mean(excess**2))))
    stored = candidate["rank"]
    if len(stored) != 5 or tuple(stored[:2]) != raw:
        raise ValueError("Saved raw band rank differs from same-model re-audit")
    clipped = _segments(candidate["prebridge_segments"])
    length = float(np.linalg.norm(clipped[:, 1] - clipped[:, 0], axis=1).sum())
    coordinates = tuple(clipped.ravel())
    if stored[3] != -length or tuple(stored[4]) != coordinates:
        raise ValueError("Saved balanced candidate rank is detached from prebridge geometry")
    return (raw[0], raw[1], score["max_normalized_center_residual"], score["equal_view_center_rms"], -length, coordinates)


def _compact_graph(parent, candidate, audit, choice):
    segments = _segments(candidate["segments"]).copy()
    selected = dict(source="saved_" + choice + "_axis", saved_candidate=True,
        graph=dict(state="complete", model=copy.deepcopy(candidate["model"])),
        rgb_cell_clip=dict(segments=_segments(candidate["prebridge_segments"]).copy(), reused_saved_finite_geometry=True))
    binding = dict(policy=copy.deepcopy(admission.POLICY), accepted=True, status="admitted", abstained=False,
        parent_segments_sha256=canonical_hash(segments), parent_segment_count=len(segments), parent_state="complete",
        parent_selected_candidate=0, parent_selected_actual_readout=copy.deepcopy(selected), band_audit=copy.deepcopy(audit),
        removed_length_m=0., quantization_only_acceptance=any(r["quantization_only_support"] for r in audit))
    return dict(state="complete", segments=segments, components=len(segments), voxel_size=parent["voxel_size"],
        origin=copy.deepcopy(parent.get("origin", [0., 0., 0.])), selected_candidate=0,
        selected_source=selected["source"], selected_readout=selected, axis_admission=binding)


def select_saved(parent_graph, candidate_pair, bands, legacy_graph):
    """Use projection-bearing bands from quantized_foreground_bands(context).

The caller must bind saved summaries to their sealed normal. The original
summary is also checked against its complete parent here; the absent complete
seed graph cannot be re-hashed and its saved provenance SHA is only retained.
    """
    if set(candidate_pair) != {"original", "seed"}:
        raise ValueError("Exactly the two bound saved candidates required")
    original, seed = (candidate_pair[name] for name in ("original", "seed"))
    for candidate in (original, seed):
        _validate_summary(candidate)
    legacy.rank(parent_graph)  # Eligibility only; its training RMSE is never ranked.
    if original["full_graph_sha256"] != canonical_hash(parent_graph) or not _same_summary_graph(original, parent_graph):
        raise ValueError("Saved original candidate is detached from its complete parent")
    legacy_receipt = legacy_graph["seed_axis_selection"]
    choice = legacy_receipt["selected_candidate"]
    if (legacy_graph["state"] != "complete" or legacy_receipt["policy"] != legacy.POLICY
            or choice not in candidate_pair or not _same_summary_graph(candidate_pair[choice], legacy_graph)):
        raise ValueError("Exact original legacy selection and saved candidate binding required")
    audits = {name: admission.axis_band_audit(candidate["model"], bands) for name, candidate in candidate_pair.items()}
    if canonical_hash(audits["original"]) != canonical_hash(parent_graph["axis_admission"]["band_audit"]):
        raise ValueError("Same original measured bands and projection must reproduce the parent audit")
    if canonical_hash(_identity(audits["original"])) != canonical_hash(_identity(audits["seed"])):
        raise ValueError("Same candidate-independent original bands required")
    scores = {name: margin_score(audit) for name, audit in audits.items()}
    ranks = {name: _rank(candidate_pair[name], audits[name], scores[name]) for name in candidate_pair}
    guard = finite_guard(original, seed, parent_graph["voxel_size"])
    receipt = dict(policy=copy.deepcopy(POLICY), parent_graph_sha256=canonical_hash(parent_graph),
        candidate_pair_sha256=canonical_hash(candidate_pair), legacy_graph_sha256=canonical_hash(legacy_graph),
        bands_with_projection_sha256=canonical_hash(bands), candidate_summaries=copy.deepcopy(candidate_pair),
        candidate_audits=audits, margin_scores=scores, ranks=ranks, finite_guard=guard,
        saved_candidates=True, fresh_fit_calls=0, axis_band_audit_calls=2,
        absent_full_seed_graph_rehashed=False, original_complete_graph_verified=True,
        legacy_selected_candidate=choice)
    if guard["passed"]:
        choice = "seed" if ranks["seed"] < ranks["original"] else "original"
        result = _compact_graph(parent_graph, candidate_pair[choice], audits[choice], choice)
        receipt["status"] = "saved_" + choice + "_selected"
    else:
        result = copy.deepcopy(legacy_graph)
        receipt["status"] = "finite_guard_rejected_legacy_retained"
    receipt.update(selected_candidate=choice, selected_segments_sha256=canonical_hash(result["segments"]),
        selected_prebridge_segments_sha256=canonical_hash(result["selected_readout"]["rgb_cell_clip"]["segments"]))
    result["quantized_margin_selection"] = receipt
    return result
