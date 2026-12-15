"""Execute the frozen seed-axis refinement stages from bound normal inputs.

This starts at an existing quantized parent, not at photos or a base cloud.
The caller must recover the original seed group and local camera/RGB context.
No saved seed-axis candidate, evaluation, truth or result cache is accepted.
"""
import copy
import hashlib
import json

from . import seed_anchored_axis as anchored
from . import seed_anchored_bracketed_axis as bracketed
from . import seed_axis_candidate_selection as selection
from .rod_fixture_finite import canonical_hash, json_ready

VERSION = "live-seed-axis-1"
POLICY = dict(version=VERSION, stages=[anchored.VERSION, bracketed.VERSION, selection.VERSION],
    input_stage="original_quantized_parent_and_bound_seed_actual_local_context",
    cached_seed_candidates=False, thresholds_changed=False, photo_to_output=False)


def context_digest(context):
    """Hash complete in-memory context, including NaN slots for absent RGB bands.

    Python's deterministic NaN/Infinity JSON tokens are used only for this digest,
    not as an interchange format. Inputs are trusted normal records, not signed.
    """
    return hashlib.sha256(json.dumps(json_ready(context), sort_keys=True,
        separators=(",", ":"), allow_nan=True).encode("utf-8")).hexdigest()


def input_binding(graph, seeds=None, actual=None, local_context=None):
    """Caller freezes these identities after independently recovering inputs."""
    return dict(parent_graph_sha256=canonical_hash(graph),
        seed_points_sha256=None if seeds is None else canonical_hash(seeds),
        actual_points_sha256=None if actual is None else canonical_hash(actual),
        local_context_content_sha256=None if local_context is None else context_digest(local_context))


def refine_graph(graph, *, binding, seed_points=None, actual_points=None, local_context=None):
    """Rebuild, restore bracketed holes, then rank once; raise on input errors."""
    if graph.get("state") != "complete":
        raise ValueError("Complete normal parent required; failed inputs cannot become successful jobs")
    current = input_binding(graph, seed_points, actual_points, local_context)
    if current != binding:
        raise ValueError("Frozen live input binding differs")
    eligible = bool(len(graph["segments"])) and graph.get("selected_source") == "fixed_seed_expansion"
    if eligible:
        if seed_points is None or actual_points is None or local_context is None:
            raise ValueError("Original seeds, actual points and local context required")
    elif any(value is not None for value in (seed_points, actual_points, local_context)):
        raise ValueError("Passthrough rows must not carry unused reconstruction inputs")
    seed_graph = anchored.rebuild_graph(graph, seed_points, actual_points, local_context)
    restored = bracketed.restore_graph(seed_graph)
    result = selection.select_graph(graph, restored)
    seed_receipt, bridge_receipt = seed_graph["seed_axis"], restored["seed_axis_bracketed"]
    result["live_seed_axis"] = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        seed_graph_sha256=canonical_hash(seed_graph), bracketed_graph_sha256=canonical_hash(restored),
        seed_status=seed_receipt["status"], bridge_status=bridge_receipt["status"],
        seed_axis_fit_calls=seed_receipt["seed_axis_fit_calls"],
        rgb_clip_calls=seed_receipt["rgb_clip_calls"], admission_calls=seed_receipt["admission_calls"],
        bridge_calls=bridge_receipt["bridge_calls"], selection_calls=1,
        selected_graph_sha256=canonical_hash(result), cached_seed_candidates=False)
    return result
