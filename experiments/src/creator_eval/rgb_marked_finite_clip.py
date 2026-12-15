"""Intersect existing finite output with measured support in every marked view.

This is a conservative subset operation on an already admitted actual axis.
Candidate unions are possible photometric support, never target identity or
calibration confidence. Unknown rows cannot supply positive support.
"""

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from .occupied_axis_readout import NUMERICAL_LENGTH_FLOOR_M
from .rgb_segment_cells import DEFAULTS, _roots
from .rod_fixture_finite import canonical_hash

VERSION = "marked-quantized-finite-clip-1"
POLICY = dict(version=VERSION,
    support="intersection_of_raw_candidate_unions_in_every_original_marked_view",
    quantization_half_width_px=.5, calibration_padding_px=0.,
    scope="possible_photometric_support_not_target_identity_or_calibration_confidence",
    row_rule="floor_projected_y_plus_half", positive_depth_threshold=1e-10,
    numerical_length_floor_m=NUMERICAL_LENGTH_FLOOR_M,
    geometry="subsegments_of_parent_only", axis_refitted=False,
    alternative_axis_selected=False, bridge_holes=False, new_annotations=0)


def _segments(values):
    result = np.asarray(values, float)
    if not result.size:
        result = result.reshape(0, 2, 3)
    if result.ndim != 3 or result.shape[1:] != (2, 3) or not np.isfinite(result).all():
        raise ValueError("Finite Mx2x3 parent segments required")
    if len(result) and np.any(np.linalg.norm(result[:, 1]-result[:, 0], axis=1) <= 1e-12):
        raise ValueError("Nondegenerate finite parent segments required")
    return result


def _marked_views(context):
    # This retains the original mark-band choice and validates raw/frame/anchor
    # bindings before any whole-row candidate unions are constructed.
    bands = admission.quantized_foreground_bands(context)
    marked = {band["view_id"] for band in bands}
    result = []
    for frame, view in zip(context["raw_frames"], context["views"]):
        if view["view_id"] not in marked:
            continue
        width, height = frame["size_wh"]
        if any(type(v) is not int or v < 1 for v in (width, height)):
            raise ValueError("Original positive integer image dimensions required")
        rows = frame["observations"]["rows"]
        capacity = max([1]+[len(row["candidates"]) for row in rows])
        left = np.full((height, capacity), np.nan)
        right = np.full_like(left, np.nan)
        seen = set()
        for row in rows:
            y, state = row["y"], row["status"]
            if (type(y) is not int or not 0 <= y < height or y in seen
                    or state not in {"observed", "ambiguous", "unknown", "absent"}):
                raise ValueError("Unique in-image raw rows with explicit states required")
            seen.add(y)
            if state in {"unknown", "absent"}:
                continue
            candidates = row["candidates"]
            if ((state == "observed" and len(candidates) != 1)
                    or (state == "ambiguous" and len(candidates) < 2)):
                raise ValueError("Original row state and candidate cardinality differ")
            for index, pair in enumerate(candidates):
                a, b = pair["left_edge"]["x"], pair["right_edge"]["x"]
                if not np.isfinite([a, b]).all() or not 0 <= a < b <= width-1:
                    raise ValueError("Original finite ordered in-image pair required")
                q = admission._quantization(pair.get("quantization_half_width_px"))
                left[y, index], right[y, index] = a-q, b+q
        k, e = np.asarray(view["K_index"], float), np.asarray(view["world_to_camera_cv"], float)
        if (k.shape != (3, 3) or e.shape != (3, 4)
                or not np.isfinite(k).all() or not np.isfinite(e).all()
                or not np.allclose(k[2], [0., 0., 1.], atol=1e-10, rtol=0)):
            raise ValueError("Finite original pinhole projection required")
        result.append(dict(view_id=view["view_id"], projection=k @ e,
            left=left, right=right, size_wh=[width, height], rgb_sha256=frame["rgb_sha256"]))
    if len(result) != len(marked) or len(result) < 2:
        raise ValueError("Every distinct original marked view required")
    return result


def _memberships(points, views):
    result = np.zeros((len(points), len(views)), bool)
    for index, view in enumerate(views):
        p = view["projection"]
        projected = points @ p[:, :3].T+p[:, 3]
        valid = projected[:, 2] > POLICY["positive_depth_threshold"]
        xy = np.zeros((len(points), 2))
        xy[valid] = projected[valid, :2]/projected[valid, 2, None]
        width, height = view["size_wh"]
        valid &= (np.isfinite(xy).all(axis=1) & (xy[:, 0] >= -.5)
            & (xy[:, 0] < width-.5) & (xy[:, 1] >= -.5) & (xy[:, 1] < height-.5))
        ids = np.flatnonzero(valid)
        y = np.floor(xy[ids, 1]+.5).astype(int)
        for slot in range(view["left"].shape[1]):
            a, b = view["left"][y, slot], view["right"][y, slot]
            result[ids, index] |= np.isfinite(a) & (xy[ids, 0] >= a) & (xy[ids, 0] <= b)
    return result


def _events(segment, views):
    parts = [np.array([0., 1.])]
    for view in views:
        p = view["projection"]
        projected = segment @ p[:, :3].T+p[:, 3]
        origin, delta = projected[0], projected[1]-projected[0]
        if delta[2] != 0:
            root = (POLICY["positive_depth_threshold"]-origin[2])/delta[2]
            if 0 < root < 1:
                parts.append(np.array([root]))
        width, height = view["size_wh"]
        parts.append(_roots(origin, delta, 1, np.arange(height+1)-.5))
        parts.append(_roots(origin, delta, 0, [-.5, width-.5]))
        for field in ("left", "right"):
            values = view[field]
            parts.append(_roots(origin, delta, 0, np.unique(values[np.isfinite(values)])))
    return np.unique(np.concatenate(parts))


def clip_segments(segments, context):
    """Enumerate all membership cells; preserve each parent's separate domain."""
    segments = _segments(segments)
    if not len(segments):
        return dict(segments=segments.copy(), marked_view_ids=[], segment_audit=[],
            retained_parent_intervals=[], cell_count=0, membership_checks=0,
            trimmed_open_endpoints=0, discarded_numerical_runs=0)
    views = _marked_views(context)
    output, intervals, audits = [], [], []
    cells, work, trims, discarded = 0, 0, 0, 0

    def query(points):
        nonlocal work
        work += len(points)*len(views)
        if work > DEFAULTS["maximum_membership_checks"]:
            raise OverflowError("marked_finite_membership_budget_exceeded")
        return _memberships(points, views)

    for parent_index, segment in enumerate(segments):
        events = _events(segment, views)
        cells += len(events)-1
        if cells > DEFAULTS["maximum_cells"]:
            raise OverflowError("marked_finite_cell_budget_exceeded")
        delta = segment[1]-segment[0]
        length = float(np.linalg.norm(delta))
        middles = (events[:-1]+events[1:])/2
        membership = query(segment[0]+middles[:, None]*delta)
        positive = membership.all(axis=1)
        boundary = query(segment[0]+events[:, None]*delta).all(axis=1)
        audits.append(dict(parent_segment_index=parent_index, cell_count=len(positive),
            parent_length_m=length, supported_open_length_m=float(np.diff(events)[positive].sum()*length),
            unsupported_length_by_view_m={v["view_id"]:float(np.diff(events)[~membership[:, i]].sum()*length)
                for i, v in enumerate(views)}))
        index = 0
        while index < len(positive):
            if not positive[index]:
                index += 1
                continue
            first = index
            while index+1 < len(positive) and positive[index+1] and boundary[index+1]:
                index += 1
            pair = [float(events[first]), float(events[index+1])]
            for side, target, supported in ((0, float(middles[first]), boundary[first]),
                                           (1, float(middles[index]), boundary[index+1])):
                if supported:
                    continue
                value = pair[side]
                for _ in range(8):
                    value = float(np.nextafter(value, target))
                if not query((segment[0]+value*delta)[None]).all():
                    value = pair[side]+(target-pair[side])*1e-9
                if not query((segment[0]+value*delta)[None]).all():
                    raise OverflowError("marked_finite_endpoint_numerically_unresolved")
                pair[side] = value
                trims += 1
            clipped = segment[0]+np.asarray(pair)[:, None]*delta
            # Keep unchanged endpoints bitwise, including whole retained graphs.
            if pair[0] == 0.:
                clipped[0] = segment[0]
            if pair[1] == 1.:
                clipped[1] = segment[1]
            if pair[1] <= pair[0] or np.linalg.norm(clipped[1]-clipped[0]) <= NUMERICAL_LENGTH_FLOOR_M:
                discarded += 1
            else:
                if not query(clipped).all():
                    raise OverflowError("marked_finite_emitted_endpoint_unresolved")
                output.append(clipped)
                intervals.append(dict(parent_segment_index=parent_index, t=pair))
            index += 1
    return dict(segments=np.asarray(output, float).reshape(-1, 2, 3),
        marked_view_ids=[v["view_id"] for v in views], segment_audit=audits,
        retained_parent_intervals=intervals, cell_count=cells, membership_checks=work,
        trimmed_open_endpoints=trims, discarded_numerical_runs=discarded)


def clip_graph(graph, context):
    """Subset an admitted graph; retain the prior axis admission as history."""
    parent = _segments(graph["segments"])
    result = copy.deepcopy(graph)
    receipt = dict(policy=dict(POLICY), parent_segments_sha256=canonical_hash(parent),
        parent_segment_count=len(parent), parent_state=graph["state"],
        removed_length_m=0., status="parent_unavailable" if graph["state"] != "complete" else "parent_empty")
    result["finite_support_clip"] = receipt
    if graph["state"] != "complete" or not len(parent):
        return result
    if (graph.get("axis_admission", {}).get("policy") != admission.POLICY
            or graph["axis_admission"].get("status") != "admitted"
            or graph["axis_admission"].get("accepted") is not True):
        raise ValueError("Already quantized-admitted parent graph required")
    selected = graph.get("selected_candidate")
    if isinstance(selected, (bool, np.bool_)) or not isinstance(selected, (int, np.integer)) or selected < 0:
        raise ValueError("Original selected actual candidate required")
    selected_readout = graph.get("selected_readout")
    if selected_readout is None:
        selected_readout = graph["readouts"][selected]
    model = selected_readout["graph"]["model"]
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12):
        raise ValueError("Finite original selected axis required")
    direction = direction/np.linalg.norm(direction)
    tolerance = 64*np.finfo(float).eps*max(1., float(np.abs(parent).max()), float(np.abs(center).max()))
    if np.linalg.norm(np.cross(parent-center, direction), axis=2).max() > tolerance:
        raise ValueError("Parent output must lie on its recorded selected actual axis")
    clipped = clip_segments(parent, context)
    output = clipped.pop("segments")
    receipt.update(clipped, removed_length_m=max(0., float(
        np.linalg.norm(parent[:, 1]-parent[:, 0], axis=1).sum()
        -np.linalg.norm(output[:, 1]-output[:, 0], axis=1).sum())),
        status="retained" if np.array_equal(parent, output) else ("clipped" if len(output) else "abstained"))
    result.update(segments=output, components=len(output),
        output_support_policy=POLICY["support"], continuous_rgb_support_required=True)
    if not len(output):
        result.update(reason="no_finite_support_in_every_marked_view", selected_candidate=None,
            selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
    return result
