"""Try a bound seed-only axis when quantized admission rejected the old axis.

Unlike the admitted-parent live entry, this consumes the original pre-admission
graph explicitly. It never labels a rejected old axis as admitted. All numeric
fitting, finite support, RGB clipping and quantization rules remain unchanged.
"""

import copy

import numpy as np

from . import live_seed_axis as live
from . import rgb_quantized_band_admission as admission
from . import rgb_segment_cells as cells
from . import seed_anchored_axis as anchored
from .bracketed_occupancy_readout import bridge_internal_holes
from .finite_mark_witness import _segments
from .foreground_support import _points
from .occupied_axis_readout import NUMERICAL_LENGTH_FLOOR_M
from .rod_fixture_finite import canonical_hash

VERSION = "rejected-seed-axis-1"
POLICY = dict(version=VERSION, eligibility="quantized_rejected_nonempty_fixed_seed_pregraph",
    fit=anchored.POLICY["axis_fit"], occupancy=anchored.POLICY["occupancy"],
    admission=admission.POLICY, rgb_holes="original_bracketed_at_most_1v_same_occupied_component",
    numeric_thresholds_changed=False, case_specific_branch=False, physical_identity_proven=False)


def eligible(quantized_graph, pre_graph):
    return (quantized_graph.get("state") == "complete" and not len(quantized_graph["segments"])
        and quantized_graph.get("axis_admission", {}).get("status") == "abstained"
        and pre_graph.get("state") == "complete" and bool(len(pre_graph["segments"]))
        and pre_graph.get("selected_source") == "fixed_seed_expansion")


def input_binding(pre_graph, quantized_graph, seeds, actual, local_context):
    return dict(pre_admission_graph_sha256=canonical_hash(pre_graph),
        quantized_graph_sha256=canonical_hash(quantized_graph),
        **live.input_binding(pre_graph, seeds, actual, local_context))


def recover_graph(pre_graph, quantized_graph, *, binding, seed_points, actual_points, local_context):
    if input_binding(pre_graph, quantized_graph, seed_points, actual_points, local_context) != binding:
        raise ValueError("Frozen rejected-seed input binding differs")
    if not eligible(quantized_graph, pre_graph) or "axis_admission" in pre_graph:
        raise ValueError("Original unadmitted graph and empty quantized rejection required")
    if (local_context is None or local_context["sha256"] != pre_graph["chain_context_sha256"]
            or local_context["association"]["fallback_to_raw_union"]):
        raise ValueError("Original complete local context required")
    # Recompute only the old admission, not the old reader. This binds the
    # discarded pregraph, actual axis, marked bands and rejection together.
    verified = admission.admit_graph(pre_graph, local_context)
    if canonical_hash(verified) != canonical_hash(quantized_graph):
        raise ValueError("Pre-admission graph does not reproduce this quantized rejection")
    selected = pre_graph["selected_candidate"]
    old = pre_graph["selected_readout"] if "selected_readout" in pre_graph else pre_graph["readouts"][selected]
    actual = _points(actual_points)
    if (old["source"] != "fixed_seed_expansion" or len(actual) != old["actual_point_count"]
            or canonical_hash(actual) != old["actual_points_sha256"]):
        raise ValueError("Original actual point identity differs")
    candidate = anchored.anchored_axis(seed_points, actual, pre_graph["voxel_size"], pre_graph.get("origin", [0., 0., 0.]))
    receipt = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        parent_admission_checks=1, seed_axis_fit_calls=1, rgb_clip_calls=0,
        candidate_admission_calls=0, bridge_calls=0,
        support_set_sha256=old["support_set_sha256"],
        selected_assignments_sha256=canonical_hash(local_context["association"]["assignments"]),
        candidate_graph=copy.deepcopy(candidate), status="empty_seed_axis")
    result = copy.deepcopy(quantized_graph)
    output = _segments(candidate["segments"])
    if not len(output):
        result["rejected_seed_axis"] = receipt
        return result
    clipped = cells.clip_segments(output, local_context, NUMERICAL_LENGTH_FLOOR_M)
    receipt["rgb_clip_calls"] = 1
    if not len(clipped["segments"]):
        receipt["status"] = "no_rgb_supported_seed_axis"
        result["rejected_seed_axis"] = receipt
        return result
    proposal = copy.deepcopy(pre_graph)
    readout = copy.deepcopy(old)
    readout.update(graph=candidate, axis_fit_policy=anchored.POLICY["axis_fit"],
                   band_score=None, rgb_cell_clip=clipped)
    proposal.update(segments=clipped["segments"], components=len(clipped["segments"]),
        reason=None, selected_band_score=None, selected_readout=readout)
    if "readouts" in proposal:
        proposal["readouts"][selected] = copy.deepcopy(readout)
    proposal = admission.admit_graph(proposal, local_context)
    receipt.update(candidate_admission_calls=1, candidate_admission=copy.deepcopy(proposal["axis_admission"]))
    if proposal["axis_admission"]["accepted"] is not True:
        receipt["status"] = "seed_axis_abstained"
        result["rejected_seed_axis"] = receipt
        return result
    # Both segment sets were constructed on this same admitted seed axis.
    bridged = bridge_internal_holes(_segments(proposal["segments"]), output, pre_graph["voxel_size"])
    proposal.update(bridged, components=len(bridged["segments"]), axis_refitted=True,
        previous_rgb_clipped_components=len(clipped["segments"]), maximum_internal_rgb_hole_voxels=1.,
        actual_occupied_component_required=True, rgb_outer_endpoints_preserved=True,
        continuous_rgb_support_required=False,
        output_support_policy="short_rgb_holes_bracketed_within_one_actual_occupancy_component")
    proposal["axis_admission"].update(parent_segments_sha256=canonical_hash(proposal["segments"]),
        parent_segment_count=len(proposal["segments"]), cached_same_axis_admission=True)
    receipt.update(status="recovered", bridge_calls=1,
        output_segments_sha256=canonical_hash(proposal["segments"]),
        output_length_m=float(np.linalg.norm(proposal["segments"][:, 1]-proposal["segments"][:, 0], axis=1).sum()))
    proposal["rejected_seed_axis"] = receipt
    return proposal
