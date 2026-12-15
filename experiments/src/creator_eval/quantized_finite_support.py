"""Contract a saved parent only where every chain has measured-band conflicts.

Missing measurements, flat-background-like absent rows and out-of-frame points
are unknown. They never create a contradiction. No new bridge is constructed.
"""
import copy

import numpy as np

from . import evidence_fingerprint as fingerprint
from . import rgb_segment_cells as cells
from .finite_interval_witness import _validate_context
from .finite_mark_witness import _segments
from .rgb_candidate_readout import POLICY as RGB_POLICY
from .rod_fixture_finite import canonical_hash

VERSION = 'quantized-finite-support-1'
POLICY = dict(version=VERSION, minimum_positive_views=RGB_POLICY['minimum_views'],
    horizontal_padding_px=RGB_POLICY['horizontal_padding_px'],
    row_cells='floor(y+0.5), half-open image range [-0.5,height-0.5)',
    contradiction='at_least_one_observed_chain_band_and_outside_all_observed_chain_bands',
    unknown='no_chain_band_missing_absent_out_of_image_or_nonpositive_depth',
    reject_chain='contradictory_views > total_views - minimum_positive_views',
    delete_cell='every_saved_assignment_rejected',
    scope='fixed observed candidate-band model; not proof of physical absence',
    parent_identity='each_original_parent_processed_separately_no_new_bridge_or_extension',
    parent_endpoints='copy_exact_original_coordinate_when_parameter_is_zero_or_one',
    short_retained_intervals='retain_if_representable_else_raise_never_silently_drop',
    new_axis_fits=0, gt_used=False, budgets=dict(cells.DEFAULTS))


def input_binding(graph, context, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        parent_graph_sha256=canonical_hash(graph),
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        context_fingerprint_version=fingerprint.VERSION,
        native_segments_sha256=canonical_hash(_segments(native_segments)))


class _Budget:
    def __init__(self):
        self.cells = self.checks = 0

    def add(self, cells_count=0, checks=0):
        self.cells += cells_count
        self.checks += checks
        if self.cells > POLICY['budgets']['maximum_cells'] or self.checks > POLICY['budgets']['maximum_membership_checks']:
            raise OverflowError('quantized_finite_support_budget_exceeded')


def _columns(array):
    packed = np.packbits(array, axis=0, bitorder='little')
    return [int.from_bytes(packed[:, i].tobytes(), 'little') for i in range(array.shape[1])]


def _evidence(points, context):
    """Return per-view packed known/support memberships; NaN bands are unknown."""
    values = []
    for view, members in zip(context['views'], context['row_members']):
        e, k = view['world_to_camera_cv'], view['K_index']
        projected = (points @ e[:, :3].T + e[:, 3]) @ k.T
        if not np.isfinite(projected).all():
            raise ValueError('Nonfinite projected parent points')
        valid = projected[:, 2] > 1e-10
        xy = np.zeros((len(points), 2))
        xy[valid] = projected[valid, :2] / projected[valid, 2, None]
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite image coordinates')
        valid &= (xy[:, 1] >= -.5) & (xy[:, 1] < len(members)-.5)
        # Horizontal FOV is explicit in original support views.
        if 'size_wh' in view:
            valid &= (xy[:, 0] >= -.5) & (xy[:, 0] < view['size_wh'][0]-.5)
        ids = np.flatnonzero(valid)
        ys = np.floor(xy[ids, 1]+.5).astype(int)
        known = np.zeros((len(points), members.shape[2]), bool)
        supported = np.zeros_like(known)
        for slot in range(members.shape[1]):
            left, right = view['left'][ys, slot], view['right'][ys, slot]
            observed = np.isfinite(left)
            known[ids[observed]] |= members[ys[observed], slot]
            inside = observed & (xy[ids, 0] >= left-POLICY['horizontal_padding_px']) & (xy[ids, 0] <= right+POLICY['horizontal_padding_px'])
            supported[ids[inside]] |= members[ys[inside], slot]
        values.append((_columns(known), _columns(supported)))
    return values


def _classify(points, context, budget):
    assignments = context['association']['assignments']
    nviews = len(context['views'])
    threshold = nviews-POLICY['minimum_positive_views']+1
    budget.add(checks=len(points)*len(assignments)*nviews)
    evidence = _evidence(points, context)
    universe = (1 << len(points))-1
    rejected = universe
    chain_conflicts = []
    caches = [{} for _ in evidence]
    for assignment in assignments:
        bits_by_view = []
        at_least = [universe]+[0]*threshold
        for indices, (known, supported), cache in zip(assignment, evidence, caches):
            key = tuple(int(i) for i in indices)
            if key not in cache:
                seen = inside = 0
                for i in key:
                    seen |= known[i]
                    inside |= supported[i]
                cache[key] = seen & ~inside & universe
            bits = cache[key]
            bits_by_view.append(bits)
            for level in range(threshold, 0, -1):
                at_least[level] |= at_least[level-1] & bits
        rejected &= at_least[threshold]
        chain_conflicts.append(bits_by_view)
    array = np.unpackbits(np.frombuffer(rejected.to_bytes((len(points)+7)//8, 'little'), np.uint8),
        bitorder='little', count=len(points)).astype(bool)
    return array, chain_conflicts


def _point(segment, parameter):
    if parameter == 0:
        return segment[0].copy()
    if parameter == 1:
        return segment[1].copy()
    return segment[0]+parameter*(segment[1]-segment[0])


def contradicted_segments(segments, context):
    parent = _segments(segments)
    _validate_context(context)
    if not context['association']['assignments']:
        raise ValueError('At least one complete saved assignment required')
    for view in context['views']:
        size = view.get('size_wh')
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(v) is not int or v < 1 for v in size)
                or size[1] != len(view['left'])):
            raise ValueError('Original positive image dimensions required to distinguish field-of-view unknowns')
    budget, output, audits = _Budget(), [], []
    for parent_index, segment in enumerate(parent):
        events = cells.segment_events(segment, context)
        # Horizontal FOV boundaries also change known/unknown classification.
        additional = []
        for view in context['views']:
            if 'size_wh' in view:
                e, k = view['world_to_camera_cv'], view['K_index']
                projected = (segment @ e[:, :3].T+e[:, 3]) @ k.T
                additional.extend(cells._roots(projected[0], projected[1]-projected[0], 0,
                    [-.5, view['size_wh'][0]-.5]).tolist())
        events = np.unique(np.r_[events, additional])
        budget.add(cells_count=len(events)-1)
        middles = (events[:-1]+events[1:])/2
        mids = np.asarray([_point(segment, t) for t in middles])
        boundaries = np.asarray([_point(segment, t) for t in events])
        rejected, conflicts = _classify(mids, context, budget)
        rejected_boundaries, _ = _classify(boundaries, context, budget)
        kept, deleted, evidence_catalog = [], [], []
        evidence_ids = {}
        for index in np.flatnonzero(rejected):
            signature = tuple(tuple(v for v, bits in enumerate(chain) if bits & (1 << int(index)))
                for chain in conflicts)
            if signature not in evidence_ids:
                evidence_ids[signature] = len(evidence_catalog)
                evidence_catalog.append([dict(assignment_index=i, contradicting_view_ids=[context['views'][v]['view_id'] for v in views])
                    for i, views in enumerate(signature)])
            proof = evidence_ids[signature]
            left, right = float(events[index]), float(events[index+1])
            if deleted and deleted[-1]['right'] == left and deleted[-1]['evidence_id'] == proof:
                deleted[-1]['right'] = right
            else:
                deleted.append(dict(left=left, right=right, evidence_id=proof))
        index = 0
        while index < len(middles):
            if rejected[index]:
                index += 1
                continue
            first = index
            while index+1 < len(middles) and not rejected[index+1] and not rejected_boundaries[index+1]:
                index += 1
            pair = [float(events[first]), float(events[index+1])]
            for side, target, is_rejected in ((0, middles[first], rejected_boundaries[first]),
                                              (1, middles[index], rejected_boundaries[index+1])):
                if not is_rejected:
                    continue
                original = pair[side]
                value = original
                for _ in range(8):
                    value = float(np.nextafter(value, target))
                if _classify(_point(segment, value)[None], context, budget)[0][0]:
                    value = original+(target-original)*1e-9
                if _classify(_point(segment, value)[None], context, budget)[0][0]:
                    raise OverflowError('Contradiction boundary numerically unresolved')
                pair[side] = value
            clipped = np.asarray([_point(segment, t) for t in pair])
            if pair[1] <= pair[0] or not np.isfinite(clipped).all() or np.linalg.norm(clipped[1]-clipped[0]) <= 1e-12:
                raise OverflowError('Retained parent cell not representable as a valid finite segment')
            kept.append(pair)
            output.append(clipped)
            index += 1
        audits.append(dict(parent_segment_index=parent_index, kept_intervals=kept,
            rejected_open_intervals=deleted, rejection_evidence=evidence_catalog,
            rejected_boundary_count=int(rejected_boundaries.sum()), cell_count=len(middles),
            rejected_cell_count=int(rejected.sum()),
            status='parent_retained' if kept == [[0., 1.]] else 'partially_contradicted' if kept else 'fully_contradicted'))
    return dict(segments=np.asarray(output, float).reshape(-1, 2, 3), segment_audit=audits,
        cell_work=budget.cells, membership_work=budget.checks)


def refine_graph(graph, *, binding, context, native_segments):
    if binding != input_binding(graph, context, native_segments):
        raise ValueError('Frozen quantized finite input differs')
    if graph.get('state') != 'complete':
        raise ValueError('Complete parent graph required')
    parent = _segments(graph['segments'])
    result = contradicted_segments(parent, context)
    if binding != input_binding(graph, context, native_segments):
        raise ValueError('Quantized finite input mutated')
    output = result.pop('segments')
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        parent_segment_count=len(parent), output_segment_count=len(output),
        output_segments_sha256=canonical_hash(output),
        removed_length_m=float(np.linalg.norm(parent[:, 1]-parent[:, 0], axis=1).sum()
            -np.linalg.norm(output[:, 1]-output[:, 0], axis=1).sum()),
        fresh_fit_calls=0, native_endpoints_used=False, new_bridge_created=False, **result)
    return dict(state='complete', segments=output, components=len(output), quantized_finite_support=receipt)
