"""Dispatch bound normal inputs to the two frozen seed-axis algorithms.

No candidate is cached and no geometry rule changes. Return the child graph
unchanged so complete output identity remains comparable to both references.
This is a saved-input computation entry, not a photo reconstruction pipeline.
"""

import copy

import numpy as np

from . import live_seed_axis as live
from . import rejected_seed_axis as rejected
from . import rgb_quantized_band_admission as admission
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "unified-seed-axis-1"
POLICY = dict(version=VERSION, live_version=live.VERSION, rejected_version=rejected.VERSION,
    input_stage="original_pre_admission_graph_and_quantized_parent",
    routes=["admitted_seed", "rejected_seed", "passthrough"],
    cached_candidates=False, child_graph_unchanged=True, thresholds_changed=False,
    errors_propagate=True, photo_to_output=False)


def route(graph, pre_admission_graph):
    """Require a coherent original pre/post pair before choosing a branch."""
    pre = pre_admission_graph
    if not isinstance(pre, dict) or graph.get("state") != "complete" or pre.get("state") != "complete":
        raise ValueError("Complete quantized parent and original pre-admission graph required")
    if "axis_admission" in pre:
        raise ValueError("Original unadmitted pregraph required")
    parent, output = _segments(pre["segments"]), _segments(graph["segments"])
    receipt = graph.get("axis_admission", {})
    if (receipt.get("policy") != admission.POLICY
            or receipt.get("parent_segments_sha256") != canonical_hash(parent)
            or receipt.get("parent_segment_count") != len(parent)
            or receipt.get("parent_state") != pre["state"]
            or receipt.get("parent_selected_candidate") != pre.get("selected_candidate")):
        raise ValueError("Original quantized pre/post identity differs")
    expected = "parent_empty" if not len(parent) else "admitted" if len(output) else "abstained"
    if receipt.get("status") != expected:
        raise ValueError("Quantized parent status differs from original geometry")
    # Passthrough has no camera context. Bind every field preserved/cleared by
    # admission, including the discarded readout, before trusting its route.
    # These are normal-record consistency checks, not source authentication.
    paired = copy.deepcopy(pre)
    paired["axis_admission"] = receipt
    if len(parent):
        selected = pre["selected_candidate"]
        old = pre["selected_readout"] if "selected_readout" in pre else pre["readouts"][selected]
        if (old.get("source") != pre.get("selected_source")
                or canonical_hash(old) != canonical_hash(receipt.get("parent_selected_actual_readout"))):
            raise ValueError("Original pre/post selected readout differs")
        if not len(output):
            reason = ("selected_axis_contradicts_original_mark_bands"
                if any(row["state"] == "contradicted" for row in receipt["band_audit"])
                else "selected_axis_mark_projection_unresolved")
            paired.update(segments=np.empty((0, 2, 3)), components=0, reason=reason,
                selected_candidate=None, selected_source=None, selected_band_score=None)
            if "selected_readout" in paired:
                paired["selected_readout"] = None
    if canonical_hash(paired) != canonical_hash(graph):
        raise ValueError("Original pre/post preserved fields differ")
    if len(output):
        if (receipt.get("accepted") is not True or not np.array_equal(parent, output)
                or graph.get("selected_source") != pre.get("selected_source")
                or graph.get("selected_candidate") != pre.get("selected_candidate")):
            raise ValueError("Admitted parent changed original geometry or identity")
        return "admitted_seed" if graph.get("selected_source") == "fixed_seed_expansion" else "passthrough"
    if len(parent) and receipt.get("accepted") is not False:
        raise ValueError("Empty rejected parent must preserve rejection")
    return "rejected_seed" if rejected.eligible(graph, pre) else "passthrough"


def input_binding(graph, pre_admission_graph, seeds=None, actual=None, local_context=None):
    return dict(method_version=VERSION, route=route(graph, pre_admission_graph),
        pre_admission_graph_sha256=canonical_hash(pre_admission_graph),
        **live.input_binding(graph, seeds, actual, local_context))


def refine_graph(graph, *, binding, pre_admission_graph, seed_points=None,
                 actual_points=None, local_context=None):
    current = input_binding(graph, pre_admission_graph, seed_points, actual_points, local_context)
    if binding != current:
        raise ValueError("Frozen unified input binding differs")
    branch = current["route"]
    supplied = (seed_points, actual_points, local_context)
    if branch == "passthrough":
        if any(value is not None for value in supplied):
            raise ValueError("Passthrough must not carry unused reconstruction inputs")
    elif any(value is None for value in supplied):
        raise ValueError("Original seeds, actual points and local context required")
    if branch == "rejected_seed":
        return rejected.recover_graph(pre_admission_graph, graph,
            binding=rejected.input_binding(pre_admission_graph, graph, *supplied),
            seed_points=seed_points, actual_points=actual_points, local_context=local_context)
    if branch == "admitted_seed":
        verified = admission.admit_graph(pre_admission_graph, local_context)
        if canonical_hash(verified) != canonical_hash(graph):
            raise ValueError("Original pregraph does not reproduce the admitted parent")
    return live.refine_graph(graph, binding=live.input_binding(graph, *supplied),
        seed_points=seed_points, actual_points=actual_points, local_context=local_context)
