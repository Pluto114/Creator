"""Add the original-seed axis to the existing normal readout ranking."""
import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import seed_anchored_bracketed_axis as bracketed
from .finite_mark_witness import _segments
from .rod_fixture_finite import canonical_hash

VERSION = "seed-axis-candidate-selection-1"
POLICY = dict(version=VERSION,
    ranking="raw_maximum_band_excess_then_excess_rms_then_negative_prebridge_length_then_axis_rmse_then_coordinates",
    candidates="original_selected_actual_axis_and_original_seed_only_axis",
    tie="retain_original_candidate", selection_uses_gt=False, new_fits=0,
    geometry="copy_complete_selected_bracketed_output_without_blending")


def rank(graph):
    audit = graph["axis_admission"]
    output = _segments(graph["segments"])
    selected = graph["selected_readout"]
    if (graph["state"] != "complete" or not len(output)
            or audit.get("policy") != admission.POLICY or audit.get("accepted") is not True
            or audit.get("status") != "admitted"
            or audit.get("parent_segments_sha256") != canonical_hash(output)
            or canonical_hash(audit["parent_selected_actual_readout"]) != canonical_hash(selected)):
        raise ValueError("Bound admitted candidate required")
    bands = audit["band_audit"]
    if len({row["view_id"] for row in bands}) < 2 or any(row["state"] != "supported" for row in bands):
        raise ValueError("Two original marked views required")
    excess = np.asarray([row["excess_px"] for row in bands], float)
    if not np.isfinite(excess).all() or np.any(excess < 0):
        raise ValueError("Finite raw mark-band excess required")
    clipped = _segments(selected["rgb_cell_clip"]["segments"])
    if not len(clipped):
        raise ValueError("Original pre-bridge RGB output required")
    rmse = float(selected["graph"]["model"]["perpendicular_rmse"])
    if not np.isfinite(rmse) or rmse < 0:
        raise ValueError("Finite actual fit residual required")
    length = float(np.linalg.norm(clipped[:, 1] - clipped[:, 0], axis=1).sum())
    return (float(excess.max()), float(np.sqrt(np.mean(excess**2))), -length,
            rmse, tuple(clipped.ravel()))


def band_identity(graph):
    return [{k: row[k] for k in ("view_id", "row", "left", "right", "quantization_half_width_px", "quantization_source")}
            for row in graph["axis_admission"]["band_audit"]]


def select_graph(quantized_graph, seed_bracketed_graph):
    seed = seed_bracketed_graph["seed_axis"]
    if (seed_bracketed_graph["seed_axis_bracketed"]["policy"] != bracketed.POLICY
            or seed["parent_graph_sha256"] != canonical_hash(quantized_graph)):
        raise ValueError("Seed candidate must derive from this exact original graph")
    receipt = dict(policy=dict(POLICY), original_graph_sha256=canonical_hash(quantized_graph),
        seed_graph_sha256=canonical_hash(seed_bracketed_graph), new_fits=0, new_admission_calls=0,
        original_rank=None, seed_rank=None, selected_candidate="original")
    chosen = quantized_graph
    if not seed["seed_axis_fit_calls"]:
        receipt["status"] = "original_passthrough"
    elif seed["status"] in ("empty_refit", "refit_abstained"):
        receipt["status"] = "original_retained_seed_unavailable"
    elif seed["status"] == "refit_admitted":
        original_rank, seed_rank = rank(quantized_graph), rank(seed_bracketed_graph)
        if canonical_hash(band_identity(quantized_graph)) != canonical_hash(band_identity(seed_bracketed_graph)):
            raise ValueError("Candidate ranks require identical original marked bands")
        receipt.update(original_rank=original_rank, seed_rank=seed_rank)
        if seed_rank < original_rank:
            chosen = seed_bracketed_graph
            receipt.update(status="seed_selected", selected_candidate="seed")
        else:
            receipt["status"] = "original_selected"
    else:
        raise ValueError("Completed seed candidate required")
    result = copy.deepcopy(chosen)
    receipt["selected_segments_sha256"] = canonical_hash(result["segments"])
    result["seed_axis_selection"] = receipt
    return result
