"""Contract finite output to same-chain, two-sided measured-row witnesses.

All witnesses lie on the already selected axis. Neither native endpoints nor
image measurements generate new geometry. Original gaps are never joined.
"""

import copy

import numpy as np

from . import rgb_segment_cells as cells
from .finite_mark_witness import _segments
from .live_seed_axis import context_digest
from .occupied_axis_readout import NUMERICAL_LENGTH_FLOOR_M
from .rgb_candidate_readout import POLICY as RGB_POLICY
from .rod_fixture_finite import canonical_hash

VERSION = "finite-interval-witness-1"
POLICY = dict(version=VERSION, minimum_views=RGB_POLICY["minimum_views"],
    horizontal_padding_px=RGB_POLICY["horizontal_padding_px"],
    witness="adjacent_integer_measured_rows_on_unchanged_axis_same_saved_chain",
    row_crossings="positive_depth_original_image_rows_including_outside_parent_parameter_range",
    support="original_segment_intersection_original_raw_cells_intersection_three_view_row_center_coverage",
    native_geometry="bound_for_audit_only_never_used_for_clipping",
    horizontal_views="numerically_unresolved_row_crossing_contributes_no_longitudinal_vote",
    new_axis_fits=0, new_geometry=False, bridge_original_gaps=False,
    minimum_length_m=NUMERICAL_LENGTH_FLOOR_M, budgets=dict(cells.DEFAULTS),
    finite_endpoint_correctness_proven=False, gt_used=False)
_ROUND = 64 * np.finfo(float).eps
_UPSTREAM = ("seed_axis_selection", "live_seed_axis", "balanced_seed_axis", "seed_axis",
             "seed_axis_bracketed", "rejected_seed_axis", "quantized_margin_selection")
_BRIDGE_FIELDS = ("bridged_gap_count", "bridged_length_m", "previous_rgb_clipped_components",
                  "maximum_internal_rgb_hole_voxels", "actual_occupied_component_required",
                  "rgb_outer_endpoints_preserved", "continuous_rgb_support_required")


def input_binding(graph, context, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        graph_sha256=canonical_hash(graph), context_content_sha256=context_digest(context),
        native_segments_sha256=canonical_hash(_segments(native_segments)))


def _union(intervals):
    output = []
    for left, right in sorted(intervals):
        if right <= left:
            continue
        if output and left <= output[-1][1]:
            output[-1][1] = max(output[-1][1], right)
        else:
            output.append([float(left), float(right)])
    return output


def _intersection(first, second):
    result, i, j = [], 0, 0
    while i < len(first) and j < len(second):
        left, right = max(first[i][0], second[j][0]), min(first[i][1], second[j][1])
        if right > left:
            result.append([left, right])
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return result


class _Budget:
    def __init__(self):
        self.cells = self.checks = 0

    def add(self, *, cells_count=0, checks=0):
        self.cells += int(cells_count)
        self.checks += int(checks)
        if (self.cells > POLICY["budgets"]["maximum_cells"]
                or self.checks > POLICY["budgets"]["maximum_membership_checks"]):
            raise OverflowError("finite_interval_witness_budget_exceeded")


def _validate_context(context):
    views, memberships = context["views"], context["row_members"]
    association = context["association"]
    if (association["fallback_to_raw_union"] or len(views) < POLICY["minimum_views"]
            or len(views) != len(memberships)
            or len({view["view_id"] for view in views}) != len(views)):
        raise ValueError("Complete same-chain context with distinct original views required")
    for view, members in zip(views, memberships):
        left, right = np.asarray(view["left"]), np.asarray(view["right"])
        members = np.asarray(members)
        k, e = np.asarray(view["K_index"]), np.asarray(view["world_to_camera_cv"])
        if (left.ndim != 2 or right.shape != left.shape or left.shape[0] < 1
                or members.ndim != 3 or members.shape[:2] != left.shape or members.dtype != np.bool_
                or k.shape != (3, 3) or e.shape != (3, 4) or not np.isfinite(k).all() or not np.isfinite(e).all()
                or np.isinf(left).any() or np.isinf(right).any()
                or not np.array_equal(np.isnan(left), np.isnan(right))
                or np.any(left[np.isfinite(left)] >= right[np.isfinite(right)])):
            raise ValueError("Original finite pinhole matrices, measured bands and boolean memberships required")
    for assignment in association["assignments"]:
        if len(assignment) != len(views):
            raise ValueError("Each saved chain must identify every view")
        for indices, members in zip(assignment, memberships):
            values = np.asarray(indices)
            if len(values) and (values.ndim != 1 or values.dtype.kind not in "iu"
                    or np.any(values < 0) or np.any(values >= members.shape[2])):
                raise ValueError("In-range integer saved chain indices required")


def _view_rows(segment, view, members, budget):
    """Find original integer-row witnesses on the complete supporting line."""
    projected = (segment @ view["world_to_camera_cv"][:, :3].T
                 + view["world_to_camera_cv"][:, 3]) @ view["K_index"].T
    origin, delta = projected[0], projected[1] - projected[0]
    determinant = delta[1] * origin[2] - origin[1] * delta[2]
    scale = max(abs(delta[1] * origin[2]), abs(origin[1] * delta[2]), np.finfo(float).tiny)
    if not np.isfinite(projected).all() or not np.isfinite(determinant):
        raise ValueError("Nonfinite projected original axis")
    height = len(view["left"])
    hits = np.zeros((height, members.shape[2]), bool)
    roots = np.full(height, np.nan)
    if abs(determinant) <= _ROUND * scale:
        return roots, hits, dict(view_id=view["view_id"], usable=False,
            reason="horizontal_or_numerically_unresolved_row_crossing", positive_rows=0)
    rows = np.arange(height)
    denominator = delta[1] - rows * delta[2]
    indices = np.flatnonzero(denominator != 0)
    roots[indices] = (rows[indices] * origin[2] - origin[1]) / denominator[indices]
    projected_rows = origin + roots[indices, None] * delta
    valid = np.isfinite(projected_rows).all(axis=1) & (projected_rows[:, 2] > 1e-10)
    indices, projected_rows = indices[valid], projected_rows[valid]
    x = projected_rows[:, 0] / projected_rows[:, 2]
    for slot in range(view["left"].shape[1]):
        left, right = view["left"][indices, slot], view["right"][indices, slot]
        inside = np.isfinite(left) & (x >= left - POLICY["horizontal_padding_px"]) & (x <= right + POLICY["horizontal_padding_px"])
        selected = indices[inside]
        budget.add(checks=len(indices) + len(selected) * members.shape[2])
        hits[selected] |= members[selected, slot]
    return roots, hits, dict(view_id=view["view_id"], usable=True, reason=None,
        positive_rows=int(np.any(hits, axis=1).sum()), positive_depth_row_crossings=len(indices),
        outside_parent_positive_rows=int(np.sum(np.any(hits, axis=1) & ((roots < 0) | (roots > 1)))))


def _view_intervals(roots, hits, indices, budget):
    if not len(indices):
        return []
    budget.add(checks=len(hits) * len(indices))
    supported = np.any(hits[:, indices], axis=1)
    pairs = np.flatnonzero(supported[:-1] & supported[1:])
    result = []
    for row in pairs:
        left, right = sorted((float(roots[row]), float(roots[row + 1])))
        left, right = max(0., left), min(1., right)
        if right > left:
            result.append([left, right])
    return _union(result)


def _three_view_coverage(intervals, budget):
    # Each view is already unioned, so its sweep count is never greater than 1.
    events = {}
    for view_intervals in intervals:
        for left, right in view_intervals:
            events[left] = events.get(left, 0) + 1
            events[right] = events.get(right, 0) - 1
    coordinates = sorted(events)
    budget.add(cells_count=max(0, len(coordinates) - 1))
    count, result = 0, []
    for index, left in enumerate(coordinates[:-1]):
        count += events[left]
        if count >= POLICY["minimum_views"]:
            result.append([left, coordinates[index + 1]])
    return _union(result)


def witnessed_segments(segments, context):
    parent = _segments(segments)
    _validate_context(context)
    budget, output, audit = _Budget(), [], []
    for parent_index, segment in enumerate(parent):
        raw = cells.clip_segments(segment[None], context, NUMERICAL_LENGTH_FLOOR_M)
        budget.add(cells_count=raw["cell_count"], checks=raw["membership_checks"])
        direction = segment[1] - segment[0]
        squared_length = float(direction @ direction)
        raw_intervals = _union([sorted(((pair - segment[0]) @ direction / squared_length).tolist())
                               for pair in raw["segments"]])
        rows = [_view_rows(segment, view, members, budget)
                for view, members in zip(context["views"], context["row_members"])]
        caches, witness = [{} for _ in rows], []
        assignments_checked = 0
        usable = sum(item[2]["usable"] for item in rows)
        if usable >= POLICY["minimum_views"]:
            for assignment in context["association"]["assignments"]:
                intervals = []
                for indices, (roots, hits, _), cache in zip(assignment, rows, caches):
                    key = tuple(int(index) for index in indices)
                    if key not in cache:
                        cache[key] = _view_intervals(roots, hits, key, budget)
                    intervals.append(cache[key])
                witness = _union(witness + _three_view_coverage(intervals, budget))
                assignments_checked += 1
                if witness == [[0., 1.]]:
                    break
        kept = _intersection(_intersection(raw_intervals, witness), [[0., 1.]])
        kept = [pair for pair in kept if (pair[1] - pair[0]) * np.sqrt(squared_length) > NUMERICAL_LENGTH_FLOOR_M]
        output.extend(segment[0] + np.asarray(pair)[:, None] * direction for pair in kept)
        audit.append(dict(parent_segment_index=parent_index, views=[item[2] for item in rows],
            usable_longitudinal_views=usable, assignments_checked=assignments_checked,
            assignment_total=len(context["association"]["assignments"]),
            status="witnessed" if kept else "insufficient_longitudinal_views" if usable < POLICY["minimum_views"] else "no_same_chain_two_sided_row_witness",
            original_raw_intervals=raw_intervals, row_center_intervals=witness,
            kept_intervals=kept, raw_cell_count=raw["cell_count"], raw_membership_checks=raw["membership_checks"]))
    return dict(segments=np.asarray(output, float).reshape(-1, 2, 3), segment_audit=audit,
        cell_work=budget.cells, membership_work=budget.checks)


def refine_graph(graph, *, binding, context, native_segments):
    if binding != input_binding(graph, context, native_segments):
        raise ValueError("Frozen finite-interval input binding differs")
    if graph.get("state") != "complete":
        raise ValueError("Complete source graph required; invalid input cannot become geometric abstention")
    parent = _segments(graph["segments"])
    witness = witnessed_segments(parent, context)
    result = copy.deepcopy(graph)
    output = witness.pop("segments")
    upstream = {key: result.pop(key) for key in _UPSTREAM if key in result}
    bridge_fields = {key: result.pop(key) for key in _BRIDGE_FIELDS if key in result}
    previous_admission = copy.deepcopy(result.get("axis_admission"))
    previous_selected = copy.deepcopy(result.get("selected_readout"))
    before = float(np.linalg.norm(parent[:, 1] - parent[:, 0], axis=1).sum())
    after = float(np.linalg.norm(output[:, 1] - output[:, 0], axis=1).sum())
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        parent_segments_sha256=canonical_hash(parent), output_segments_sha256=canonical_hash(output),
        parent_segment_count=len(parent), output_segment_count=len(output),
        parent_length_m=before, output_length_m=after, removed_length_m=max(0., before-after),
        status="empty_parent" if not len(parent) else "geometric_abstention" if not len(output) else "finite_subset",
        original_axis_admission=previous_admission, original_selected_readout=previous_selected,
        upstream_receipts=upstream, historical_bridge_fields=bridge_fields,
        native_endpoints_used=False, new_axis_fits=0, **witness)
    result.update(segments=output, components=len(output), finite_interval_witness=receipt,
        output_support_policy=POLICY["support"])
    if len(output) and isinstance(previous_selected, dict):
        selected = copy.deepcopy(previous_selected)
        selected["rgb_cell_clip"] = dict(selected.get("rgb_cell_clip", {}),
            segments=output.copy(), finite_interval_rebound=True,
            finite_interval_policy_sha256=canonical_hash(POLICY))
        result["selected_readout"] = selected
        index = result.get("selected_candidate")
        if isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_)):
            if 0 <= index < len(result.get("readouts", [])):
                result["readouts"][index] = copy.deepcopy(selected)
    if previous_admission is not None:
        result["axis_admission"].update(parent_segments_sha256=canonical_hash(output),
            parent_segment_count=len(output), finite_interval_rebound=True)
        if len(output) and isinstance(previous_selected, dict):
            result["axis_admission"]["parent_selected_actual_readout"] = copy.deepcopy(result["selected_readout"])
    if len(parent) and not len(output):
        result.update(reason="no_three_view_same_chain_two_sided_measured_row_interval",
            selected_candidate=None, selected_source=None, selected_band_score=None)
        if "selected_readout" in result:
            result["selected_readout"] = None
        if previous_admission is not None:
            result["axis_admission"].update(accepted=False, status="finite_interval_abstained",
                parent_selected_candidate=None, parent_selected_actual_readout=None)
    return result
