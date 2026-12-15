"""Conservative output admission for the already selected actual TLS axis.

The original readout ranks axes by foreground-band disagreement, but can emit
the least-disagreeing axis even when every candidate violates a marked band.
This intervention only abstains: it does not choose another axis, fit geometry,
change native patches, move endpoints, or claim recovery from an empty result.
"""

import copy

import numpy as np

from .rgb_bracketed_occupancy_readout import BracketedOccupancyReadout
from .rod_fixture_finite import canonical_hash
from .stroke_selected_axis_readout import foreground_bands

VERSION = "measured-band-admission-1"
NUMERICAL_EPS_FACTOR = 64
POLICY = dict(version=VERSION, numerical_eps_factor=NUMERICAL_EPS_FACTOR,
    acceptance="selected_actual_axis_inside_every_original_enclosing_mark_band",
    scope="infinite_selected_axis_consistency_not_finite_segment_mark_coverage_or_target_identity",
    geometric_tolerance_px=0., native_geometry_changed=False,
    axis_refitted=False, alternative_axis_selected=False, new_annotations=0)


def axis_band_audit(model, bands):
    """Test the same original mark-row bands with scale-aware roundoff only."""
    if not isinstance(model, dict) or not {"centroid", "direction"} <= model.keys():
        raise ValueError("Selected actual axis centroid and direction required")
    try:
        center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Numeric selected actual axis required") from exc
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite nondegenerate selected actual axis required")
    if not bands or len({band["view_id"] for band in bands}) < 2:
        raise ValueError("Original bands from at least two marked views required")
    audit = []
    for band in bands:
        projection = np.asarray(band["projection"], float)
        left, right, row = float(band["left"]), float(band["right"]), float(band["row"])
        if (projection.shape != (3, 4) or not np.isfinite(projection).all()
                or not np.isfinite([left, right, row]).all() or left >= right):
            raise ValueError("Finite original projection and positive measured band required")
        line = np.cross(projection[:, :3] @ center+projection[:, 3], projection[:, :3] @ direction)
        projected_x, excess, tolerance = None, None, None
        if np.isfinite(line).all() and abs(line[0]) > 1e-10*np.linalg.norm(line[:2]):
            projected_x = float(-(line[1]*row+line[2])/line[0])
            if np.isfinite(projected_x):
                excess = max(left-projected_x, projected_x-right, 0.)
                tolerance = NUMERICAL_EPS_FACTOR*np.finfo(float).eps*max(1., abs(left), abs(right), abs(projected_x))
            else:
                projected_x = None
        state = "unresolved" if projected_x is None else ("supported" if excess <= tolerance else "contradicted")
        audit.append(dict(view_id=band["view_id"], row=row, left=left, right=right,
            projected_x=projected_x, excess_px=excess, numerical_tolerance_px=tolerance, state=state))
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
    bands = foreground_bands(context)
    audit = axis_band_audit(model, bands)
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    direction = direction/np.linalg.norm(direction)
    tolerance_m = NUMERICAL_EPS_FACTOR*np.finfo(float).eps*max(1., float(np.abs(segments).max()), float(np.abs(center).max()))
    if np.linalg.norm(np.cross(segments-center, direction), axis=2).max() > tolerance_m:
        raise ValueError("Parent output must lie on its recorded selected actual axis")
    accepted = all(row["state"] == "supported" for row in audit)
    receipt.update(band_audit=audit, accepted=accepted,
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


class MarkAdmissibilityReadout(BracketedOccupancyReadout):
    """Live adapter; the development batch can reuse identical saved graphs."""

    def __call__(self, segments, call_policy):
        return admit_graph(super().__call__(segments, call_policy), self.context)
