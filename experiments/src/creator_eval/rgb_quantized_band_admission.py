"""Admission consistent with the detector's declared pixel quantization model.

The half-pixel allowance is not a calibrated confidence interval or proof of
silhouette/target identity. In particular, narrow pairs remain photometric
evidence. Original bands are selected before their declared uncertainty is used.
"""

import copy

import numpy as np

from .rgb_bracketed_occupancy_readout import BracketedOccupancyReadout
from .rgb_mark_admissibility_readout import axis_band_audit as strict_axis_band_audit
from .rod_fixture_finite import canonical_hash
from .stroke_selected_axis_readout import foreground_bands

VERSION = "quantized-band-admission-1"
NUMERICAL_EPS_FACTOR = 64
POLICY = dict(version=VERSION, numerical_eps_factor=NUMERICAL_EPS_FACTOR,
    acceptance="selected_actual_axis_inside_every_original_band_plus_declared_quantization",
    scope="detector_quantization_consistency_not_calibration_confidence_or_physical_identity",
    quantization_source="matched_raw_candidate_quantization_half_width_px",
    supported_quantization_half_width_px=.5,
    pixel_convention="original_RGB_integer_pixel_centers_edges_at_half_pixels",
    band_selection="unchanged_narrowest_original_enclosing_band_before_expansion",
    calibration_padding_px=0., native_geometry_changed=False,
    axis_refitted=False, alternative_axis_selected=False, new_annotations=0)


def _quantization(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError("Explicit numeric detector quantization required")
    if not np.isfinite(value) or value != POLICY["supported_quantization_half_width_px"]:
        raise ValueError("Only the frozen detector's half-pixel model is supported")
    return float(value)


def quantized_foreground_bands(context):
    """Bind the unchanged chosen band to its original measured candidate(s)."""
    bands = foreground_bands(context)
    frames = context["raw_frames"]
    if ([f["view_id"] for f in frames] != [v["view_id"] for v in context["views"]]
            or len({f["view_id"] for f in frames}) != len(frames)):
        raise ValueError("Original raw frame/view order and unique IDs required")
    sources = {}
    for frame, view in zip(frames, context["views"]):
        if (frame["observations"].get("pixel_convention") != POLICY["pixel_convention"]
                or not np.array_equal(frame["size_wh"], view["size_wh"])):
            raise ValueError("Original pixel convention and matching image dimensions required")
        by_y = {}
        for ri, row in enumerate(frame["observations"]["rows"]):
            y = row["y"]
            if type(y) is not int or y in by_y:
                raise ValueError("Unique original integer pixel rows required")
            by_y[y] = (ri, row)
        sources[frame["view_id"]] = (frame, by_y)
    for anchor in context["association"]["anchors"]:
        frame = sources[anchor["view_id"]][0]
        rgb_sha = frame.get("rgb_sha256")
        if (not isinstance(rgb_sha, str) or len(rgb_sha) != 64
                or any(c not in "0123456789abcdef" for c in rgb_sha)
                or anchor.get("rgb_sha256") != rgb_sha):
            raise ValueError("Original marked RGB hash must match the raw frame")
    result = []
    for band in bands:
        frame, by_y = sources[band["view_id"]]
        if band["row"] not in by_y:
            raise ValueError("Chosen band has no original pixel row")
        ri, row = by_y[band["row"]]
        if row["status"] not in ("observed", "ambiguous"):
            raise ValueError("Chosen band requires an original measured row")
        if ((row["status"] == "observed" and len(row["candidates"]) != 1)
                or (row["status"] == "ambiguous" and len(row["candidates"]) < 2)):
            raise ValueError("Original row state and candidate cardinality must agree")
        matches = [(ci, pair) for ci, pair in enumerate(row["candidates"])
            if pair["left_edge"]["x"] == band["left"] and pair["right_edge"]["x"] == band["right"]]
        if not matches:
            raise ValueError("Chosen band detached from original measured edges")
        # Identical measured bands may have duplicate candidates; require every
        # matching source to agree, rather than choosing a more permissive one.
        values = [_quantization(pair.get("quantization_half_width_px")) for _, pair in matches]
        result.append(dict(band, quantization_half_width_px=values[0],
            raw_row_index=ri, raw_candidate_indices=[ci for ci, _ in matches],
            rgb_sha256=frame.get("rgb_sha256"),
            candidate_kinds=[pair.get("candidate_kind", "resolved_double_edge") for _, pair in matches]))
    return result


def axis_band_audit(model, bands):
    """Preserve unexpanded residuals and classify against declared quantization."""
    audit = strict_axis_band_audit(model, bands)
    for row, band in zip(audit, bands):
        q = _quantization(band.get("quantization_half_width_px"))
        original = row["state"]
        row.update(unexpanded_state=original, quantization_half_width_px=q,
            admissible_left=row["left"]-q, admissible_right=row["right"]+q,
            quantization_only_support=False,
            quantization_source={k: copy.deepcopy(band[k]) for k in
                ("raw_row_index", "raw_candidate_indices", "rgb_sha256", "candidate_kinds") if k in band})
        if row["projected_x"] is not None:
            row["state"] = "supported" if row["excess_px"] <= q+row["numerical_tolerance_px"] else "contradicted"
            row["quantization_only_support"] = row["state"] == "supported" and original != "supported"
    return audit


def admit_graph(graph, context):
    """Apply output-only admission to a full readout or its saved compact graph."""
    result = copy.deepcopy(graph)
    segments = np.asarray(graph["segments"], float)
    if segments.size == 0:
        segments = segments.reshape(0, 2, 3)
    if segments.ndim != 3 or segments.shape[1:] != (2, 3) or not np.isfinite(segments).all():
        raise ValueError("Finite actual Mx2x3 parent output required")
    receipt = dict(policy=dict(POLICY), parent_segments_sha256=canonical_hash(segments),
        parent_segment_count=len(segments), parent_state=graph["state"],
        parent_selected_candidate=graph.get("selected_candidate"),
        removed_length_m=0., band_audit=[], accepted=None, abstained=False)
    result["axis_admission"] = receipt
    if graph["state"] != "complete" or not len(segments):
        receipt["status"] = "parent_unavailable" if graph["state"] != "complete" else "parent_empty"
        return result
    selected = graph.get("selected_candidate")
    if isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer)) or selected < 0:
        raise ValueError("Nonempty output must identify its selected actual readout")
    if "selected_readout" in graph:
        selected_readout = graph["selected_readout"]
    else:
        readouts = graph.get("readouts", [])
        if selected >= len(readouts):
            raise ValueError("Selected actual readout index out of range")
        selected_readout = readouts[selected]
    if not isinstance(selected_readout, dict) or not isinstance(selected_readout.get("graph"), dict):
        raise ValueError("Selected actual readout metadata required")
    model = selected_readout["graph"].get("model")
    if not isinstance(model, dict):
        raise ValueError("Selected actual TLS model required")
    bands = quantized_foreground_bands(context)
    audit = axis_band_audit(model, bands)
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    direction = direction/np.linalg.norm(direction)
    tolerance_m = NUMERICAL_EPS_FACTOR*np.finfo(float).eps*max(1., float(np.abs(segments).max()), float(np.abs(center).max()))
    if np.linalg.norm(np.cross(segments-center, direction), axis=2).max() > tolerance_m:
        raise ValueError("Parent output must lie on its recorded selected actual axis")
    accepted = all(row["state"] == "supported" for row in audit)
    receipt.update(band_audit=audit, accepted=accepted,
        quantization_only_acceptance=accepted and any(r["quantization_only_support"] for r in audit),
        status="admitted" if accepted else "abstained", abstained=not accepted,
        parent_selected_actual_readout=copy.deepcopy(selected_readout))
    if not accepted:
        receipt["removed_length_m"] = float(np.linalg.norm(segments[:, 1]-segments[:, 0], axis=1).sum())
        reason = ("selected_axis_contradicts_original_mark_bands" if any(row["state"] == "contradicted" for row in audit)
                  else "selected_axis_mark_projection_unresolved")
        result.update(segments=np.empty((0, 2, 3)), components=0, reason=reason,
            selected_candidate=None, selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
    return result


class QuantizedBandReadout(BracketedOccupancyReadout):
    """Live adapter; the development batch can reuse identical saved graphs."""

    def __call__(self, segments, call_policy):
        return admit_graph(super().__call__(segments, call_policy), self.context)
