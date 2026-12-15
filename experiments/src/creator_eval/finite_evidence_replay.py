"""Replay the frozen finite witness geometry with full binary content binding.

Only the original finite geometry and full context affect the witness. Upstream
graph metadata is provenance, not a reason to recompute identical geometry.
"""
import copy

import numpy as np

from . import evidence_fingerprint as fingerprint
from . import finite_interval_witness as witness
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "finite-evidence-replay-1"
POLICY = dict(version=VERSION, geometry_policy=witness.POLICY,
    context_fingerprint_version=fingerprint.VERSION,
    original_geometry_kernel="finite_interval_witness.witnessed_segments",
    fresh_fit_calls=0, native_endpoints_used=False, upstream_metadata_used_for_geometry=False)


def input_binding(graph, context, native_segments):
    return dict(method_version=VERSION, policy_sha256=canonical_hash(POLICY),
        state=graph["state"], parent_segments_sha256=canonical_hash(_segments(graph["segments"])),
        context_content_fingerprint=fingerprint.context_fingerprint(context),
        context_fingerprint_version=fingerprint.VERSION,
        native_segments_sha256=canonical_hash(_segments(native_segments)))


def refine_graph(graph, *, binding, context, native_segments):
    if binding != input_binding(graph, context, native_segments):
        raise ValueError("Finite evidence input changed")
    if graph["state"] != "complete":
        raise ValueError("Complete finite input required")
    parent = _segments(graph["segments"])
    result = witness.witnessed_segments(parent, context)
    if binding != input_binding(graph, context, native_segments):
        raise ValueError("Finite witness mutated its input")
    output = result.pop("segments")
    before = float(np.linalg.norm(parent[:, 1]-parent[:, 0], axis=1).sum())
    after = float(np.linalg.norm(output[:, 1]-output[:, 0], axis=1).sum())
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        output_segments_sha256=canonical_hash(output), parent_segment_count=len(parent),
        output_segment_count=len(output), parent_length_m=before, output_length_m=after,
        removed_length_m=max(0., before-after),
        status="empty_parent" if not len(parent) else "geometric_abstention" if not len(output) else "finite_subset",
        fresh_fit_calls=0, native_endpoints_used=False, **result)
    return dict(state="complete", segments=output, components=len(output), finite_evidence_replay=receipt)
