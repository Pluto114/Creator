"""One-factor replacement of admitted original/seed candidate selection.

Both existing candidate axes are scored against the same two frozen support
strata. Fits, finite occupancy, RGB clipping and all other routes are unchanged.
This preference is not a physical uncertainty or endpoint-preservation proof.
"""

from __future__ import annotations

import copy

import numpy as np

from . import rgb_quantized_band_admission as admission
from . import seed_anchored_axis as anchored
from . import seed_anchored_bracketed_axis as bracketed
from . import seed_axis_candidate_selection as legacy_selection
from . import single_axis_readout as axis
from . import unified_seed_axis as legacy
from .foreground_support import _points
from .rod_fixture_finite import canonical_hash

VERSION = "balanced-seed-axis-1"
POLICY = dict(version=VERSION, changed_route="admitted_seed",
    unchanged_routes=["rejected_seed", "passthrough"], legacy_version=legacy.VERSION,
    strata=["unique_original_seeds", "unique_actual_minus_seeds"],
    representatives="existing_voxel_representatives_per_stratum_same_world_grid",
    residual="perpendicular_distance_to_infinite_candidate_axis_divided_by_existing_voxel_size",
    huber="0.5*u^2_for_u<=1_else_u-0.5", huber_delta_m="existing_voxel_size",
    weighting="equal_nonempty_strata_then_equal_voxel_representatives_within_each_stratum",
    ranking="raw_maximum_band_excess_then_excess_rms_then_balanced_huber_then_negative_prebridge_length_then_coordinates",
    exact_tie="retain_original", training_rmse_used_for_ranking=False,
    new_candidate_fits=0, existing_seed_fit_recomputed=True, candidate_geometry_modified=False,
    existing_occupancy_clipping_admission_and_bridging_unchanged=True,
    finite_endpoint_preservation_proven=False, physical_identity_proven=False,
    within_voxel_sampling_invariant=False, gt_used=False)


def route(graph, pre_admission_graph):
    return legacy.route(graph, pre_admission_graph)


def input_binding(graph, pre_admission_graph, seeds=None, actual=None, local_context=None):
    binding = legacy.input_binding(graph, pre_admission_graph, seeds, actual, local_context)
    binding["method_version"] = VERSION
    binding["selection_policy_sha256"] = canonical_hash(POLICY)
    return binding


def shared_support(seed_points, actual_points, voxel_size, origin):
    """Construct one candidate-independent support/weight set, without fitting."""
    seeds, actual = _points(seed_points), _points(actual_points)
    origin = np.asarray(origin, float)
    if (origin.shape != (3,) or not np.isfinite(origin).all()
            or isinstance(voxel_size, (bool, np.bool_)) or not np.isfinite(voxel_size) or voxel_size <= 0):
        raise ValueError("Original positive voxel size and finite origin required")
    if not len(seeds) or not len(actual):
        raise ValueError("Nonempty original seeds and actual support required")
    if max(len(actual), len(seeds)) > axis.DEFAULTS["maximum_axis_samples"]:
        raise OverflowError("point_budget_exceeded")
    unique_seeds, unique_actual = np.unique(seeds, axis=0), np.unique(actual, axis=0)
    seed_keys = set(map(tuple, unique_seeds))
    if not seed_keys <= set(map(tuple, unique_actual)):
        raise ValueError("Original seeds must be contained in the same frozen actual support")
    extra_mask = np.fromiter((tuple(point) not in seed_keys for point in unique_actual),
                             dtype=bool, count=len(unique_actual))
    extras = unique_actual[extra_mask]
    layers, records = [], []
    for name, points in (("seeds", unique_seeds), ("expanded_minus_seeds", extras)):
        if len(points):
            unique, representatives = axis.voxel_representatives(points, voxel_size, origin)
            layers.append((name, representatives))
            records.append(dict(name=name, nonempty=True, unique_point_count=len(unique),
                unique_points_sha256=canonical_hash(unique), representative_count=len(representatives),
                representatives_sha256=canonical_hash(representatives)))
        else:
            records.append(dict(name=name, nonempty=False, unique_point_count=0,
                unique_points_sha256=canonical_hash(points), representative_count=0,
                representatives_sha256=canonical_hash(np.empty((0, 3)))))
    for record in records:
        record["layer_weight"] = 1. / len(layers) if record["nonempty"] else 0.
        record["per_representative_weight"] = record["layer_weight"] / record["representative_count"] if record["nonempty"] else 0.
    receipt = dict(seed_points_sha256=canonical_hash(seeds), actual_points_sha256=canonical_hash(actual),
        voxel_size=float(voxel_size), origin=origin.tolist(), layers=records,
        nonempty_layer_count=len(layers), weighting=POLICY["weighting"], candidate_independent=True)
    receipt["shared_support_sha256"] = canonical_hash(receipt)
    return layers, receipt


def balanced_axis_loss(model, layers, voxel_size):
    """The same fixed representatives and weights are used for each model."""
    if not layers or isinstance(voxel_size, (bool, np.bool_)) or not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Nonempty shared support and positive voxel size required")
    center, direction = np.asarray(model["centroid"], float), np.asarray(model["direction"], float)
    length = np.linalg.norm(direction)
    if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(direction).all() or not np.isfinite(length) or length <= 1e-12):
        raise ValueError("Finite nondegenerate candidate axis required")
    direction = direction / length
    reports = []
    for name, representatives in layers:
        if not len(representatives):
            raise ValueError("Only nonempty frozen strata enter the balanced mean")
        residual = np.linalg.norm(np.cross(representatives-center, direction), axis=1) / voxel_size
        if not np.isfinite(residual).all():
            raise ValueError("Nonfinite shared-support residual")
        # Split evaluation avoids squaring large values in the linear branch.
        loss = residual - .5
        inside = residual <= 1.
        loss[inside] = .5 * residual[inside]**2
        mean = float(np.mean(loss))
        if not np.isfinite(mean):
            raise ValueError("Nonfinite balanced Huber loss")
        reports.append(dict(name=name, representative_count=len(representatives), mean_huber=mean,
                            residual_dimensionless=True))
    value = float(np.mean([row["mean_huber"] for row in reports]))
    return dict(value=value, layers=reports, model_sha256=canonical_hash(model),
        normalized_axis=dict(centroid=center.tolist(), direction=direction.tolist()),
        training_perpendicular_rmse_not_ranked=model.get("perpendicular_rmse"))


def _candidate_summary(graph, rank, loss):
    selected = graph["selected_readout"]
    return dict(full_graph_sha256=canonical_hash(graph), segments=copy.deepcopy(graph["segments"]),
        segment_count=len(graph["segments"]), prebridge_segments=copy.deepcopy(selected["rgb_cell_clip"]["segments"]),
        model=copy.deepcopy(selected["graph"]["model"]), rank=rank, shared_support_loss=loss)


def select_graph(original, seed_graph, *, seed_points, actual_points):
    """Copy one complete existing candidate; never blend or change endpoints."""
    seed = seed_graph["seed_axis"]
    if (seed_graph["seed_axis_bracketed"]["policy"] != bracketed.POLICY
            or seed["parent_graph_sha256"] != canonical_hash(original)
            or seed["seed_axis_fit_calls"] != 1
            or seed["seed_points_sha256"] != canonical_hash(seed_points)
            or seed["actual_points_sha256"] != canonical_hash(actual_points)):
        raise ValueError("Fresh seed candidate and frozen support must bind this exact parent")
    selected = original["selected_readout"]
    if (selected["actual_point_count"] != len(actual_points)
            or selected["actual_points_sha256"] != canonical_hash(actual_points)):
        raise ValueError("Original selected actual support differs")
    layers, support = shared_support(seed_points, actual_points, original["voxel_size"], original.get("origin", [0., 0., 0.]))
    receipt = dict(policy=copy.deepcopy(POLICY), original_graph_sha256=canonical_hash(original),
        seed_graph_sha256=canonical_hash(seed_graph), shared_support=support,
        new_fits=0, new_admission_calls=0, shared_support_axis_score_calls=0,
        original_rank=None, seed_rank=None, candidates={}, selected_candidate="original")
    chosen = original
    if seed["status"] in ("empty_refit", "refit_abstained"):
        receipt["status"] = "original_retained_seed_unavailable"
    elif seed["status"] == "refit_admitted":
        # Reuse only frozen eligibility and raw-band/prebridge validation. The
        # legacy fourth element is training RMSE and is deliberately discarded.
        old_rank, seed_rank = legacy_selection.rank(original), legacy_selection.rank(seed_graph)
        if canonical_hash(legacy_selection.band_identity(original)) != canonical_hash(legacy_selection.band_identity(seed_graph)):
            raise ValueError("Both candidate ranks require identical original marked bands")
        losses = [balanced_axis_loss(graph["selected_readout"]["graph"]["model"], layers, original["voxel_size"])
                  for graph in (original, seed_graph)]
        ranks = [(prior[0], prior[1], loss["value"], prior[2], prior[4])
                 for prior, loss in zip((old_rank, seed_rank), losses)]
        receipt.update(original_rank=ranks[0], seed_rank=ranks[1], shared_support_axis_score_calls=2,
            candidates={name: _candidate_summary(graph, rank, loss) for name, graph, rank, loss in
                zip(("original", "seed"), (original, seed_graph), ranks, losses)})
        if ranks[1] < ranks[0]:
            chosen = seed_graph
            receipt.update(status="seed_selected", selected_candidate="seed")
        else:
            receipt["status"] = "original_selected"
    else:
        raise ValueError("Completed admitted/abstained/empty seed candidate required")
    result = copy.deepcopy(chosen)
    receipt["selected_segments_sha256"] = canonical_hash(result["segments"])
    result["seed_axis_selection"] = receipt
    return result


def refine_graph(graph, *, binding, pre_admission_graph, seed_points=None, actual_points=None, local_context=None):
    current = input_binding(graph, pre_admission_graph, seed_points, actual_points, local_context)
    if binding != current:
        raise ValueError("Frozen balanced input binding differs")
    branch = current["route"]
    if branch != "admitted_seed":
        old_binding = legacy.input_binding(graph, pre_admission_graph, seed_points, actual_points, local_context)
        result = legacy.refine_graph(graph, binding=old_binding, pre_admission_graph=pre_admission_graph,
            seed_points=seed_points, actual_points=actual_points, local_context=local_context)
        result["balanced_seed_axis"] = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
            route=branch, active=False, delegated_version=legacy.VERSION,
            delegated_graph_sha256=canonical_hash(result), shared_support_axis_score_calls=0,
            geometry_modified_by_balanced_selector=False)
        return result
    if any(value is None for value in (seed_points, actual_points, local_context)):
        raise ValueError("Original seeds, actual support and local context required")
    verified = admission.admit_graph(pre_admission_graph, local_context)
    if canonical_hash(verified) != canonical_hash(graph):
        raise ValueError("Original pregraph does not reproduce the admitted parent")
    seed_graph = anchored.rebuild_graph(graph, seed_points, actual_points, local_context)
    restored = bracketed.restore_graph(seed_graph)
    result = select_graph(graph, restored, seed_points=seed_points, actual_points=actual_points)
    seed_receipt, bridge_receipt = seed_graph["seed_axis"], restored["seed_axis_bracketed"]
    result["live_seed_axis"] = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        seed_graph_sha256=canonical_hash(seed_graph), bracketed_graph_sha256=canonical_hash(restored),
        seed_status=seed_receipt["status"], bridge_status=bridge_receipt["status"],
        seed_axis_fit_calls=seed_receipt["seed_axis_fit_calls"], rgb_clip_calls=seed_receipt["rgb_clip_calls"],
        admission_calls=seed_receipt["admission_calls"], bridge_calls=bridge_receipt["bridge_calls"],
        selection_calls=1, selected_graph_sha256=canonical_hash(result), cached_seed_candidates=False)
    result["balanced_seed_axis"] = dict(policy=copy.deepcopy(POLICY), input_binding=copy.deepcopy(binding),
        route=branch, active=True, delegated_version=None,
        shared_support_axis_score_calls=result["seed_axis_selection"]["shared_support_axis_score_calls"],
        geometry_modified_by_balanced_selector=False, copied_candidate=result["seed_axis_selection"]["selected_candidate"],
        selected_segments_sha256=canonical_hash(result["segments"]))
    return result
