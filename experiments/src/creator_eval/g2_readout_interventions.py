"""Frozen development interventions on matched, already generated geometry.

These readouts diagnose the presence of base points and curve sampling grids.
They are not deployable CandidateViews and do not change the production reader.
"""

import numpy as np

from . import bracketed_occupancy_readout as reader
from .common_readout import sample_segments
from .rgb_chain_support import chain_support_mask
from .rgb_single_axis_readout import MAXIMUM_CURVE_SAMPLES

INTERVENTIONS = ("native_only", "matched_base_fixed_fine_sampling")


def read_intervention(adapter, segments, call_policy, intervention):
    """Keep context/geometry fixed; remove base OR halve curve sampling step.

    ``adapter`` is the ordinary BracketedOccupancyReadout for this snapshot.
    Its already supported points are reused, never selected using scores.
    For the second intervention callers use the frozen coarse reader size.
    """
    if intervention not in INTERVENTIONS:
        raise ValueError("Unknown frozen readout intervention")
    if set(call_policy) != {"voxel_size", "origin"}:
        raise ValueError("Only common frozen voxel_size and origin accepted")
    size = call_policy["voxel_size"]
    origin = np.asarray(call_policy["origin"], float)
    if (isinstance(size, (bool, np.bool_)) or not np.isfinite(size) or size <= 0
            or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("Positive finite voxel size and finite 3D origin required")
    segments = np.asarray(segments, float)
    if (segments.ndim != 3 or segments.shape[1:] != (2, 3)
            or not np.isfinite(segments).all()):
        raise ValueError("Finite Mx2x3 actual segments required")

    remove_base = intervention == "native_only"
    sample_size = size if remove_base else size / 2
    samples = sample_segments(segments, sample_size / 2, MAXIMUM_CURVE_SAMPLES)
    selected = chain_support_mask(samples, adapter.context)
    base_points = np.empty((0, 3)) if remove_base else adapter.points
    values = np.concatenate((base_points, samples[selected]))
    graph = reader.readout(values, size, origin, adapter.context)
    graph.update(
        intervention=intervention, diagnostic_only=True, deployable_candidate=False,
        full_input_point_count=0 if remove_base else adapter.input_point_count,
        source_full_input_point_count=adapter.input_point_count,
        supported_base_point_count=len(base_points),
        source_supported_base_point_count=len(adapter.points),
        full_input_segment_count=len(segments),
        full_curve_sample_count=len(samples),
        supported_curve_sample_count=int(selected.sum()),
        reader_voxel_size_m=float(size), sample_voxel_size_m=float(sample_size),
        curve_sampling_spacing_m=float(sample_size / 2),
        chain_context_sha256=adapter.context["sha256"],
        call_policy=call_policy,
        anchor_point_count=adapter.context["association"]["anchor_point_count"],
        anchor_claims_sha256=adapter.context["association"]["anchors_sha256"],
        input_support_intervention=True, extra_annotations=0,
        native_geometry_changed=False, context_changed=False,
    )
    return graph
