"""Reproduce only the already selected seed group, with its original input and point hashes."""

import hashlib
import sys

import numpy as np
import run_g2_native_stroke_identity as original
from creator_eval import foreground_support
from creator_eval.chain_partition_readout import support_groups
from creator_eval.common_readout import sample_segments
from creator_eval.rgb_candidate_readout import POLICY, support_votes
from creator_eval.rgb_chain_support import chain_support_mask
from creator_eval.rgb_single_axis_readout import MAXIMUM_CURVE_SAMPLES
from creator_eval.rod_fixture_finite import canonical_hash

g2 = original.g2
BASE_PLAN_RUN = dict(legacy="g2-compatible-legacy-regression-20261030-002", guard="g2-safe-pruned-search-dev-20261024-001")


def needs_seed(graph):
    return bool(len(graph["segments"])) and graph.get("selected_source") == "fixed_seed_expansion"


def same_snapshot(first, second):
    return (first["case_id"], first["process_res"]) == (second["case_id"], second["process_res"])


def checked(condition, message):
    if not condition:
        raise ValueError(message)


class SelectedSeedReplay:
    def __init__(self, run, binding, counts):
        self.run = run
        self.binding = binding
        self.counts = counts
        self.cache = {}
        self.failures = {}
        for name, expected_hash in binding["input_hashes"].items():
            checked(g2.digest(g2.ROOT / name) == expected_hash, "Saved raw or context input differs from frozen binding")
        raw, rods, saved = [g2.read(g2.ROOT / binding[key]) for key in ("raw_path", "rods_path", "context_path")]
        counts["row_member_context_restores"] += 1
        self.context = original.restore_context(raw, rods, saved)
        checked(self.context["sha256"] == binding["context_sha256"], "Restored context hash differs")
        counts["base_snapshot_loads"] += 1
        base = g2.point.compose(g2.ROOT / binding["base_path"])
        checked(base["base_snapshot_id"] == binding["base_snapshot_id"], "Restored base identity differs")
        self.base_count = len(base["points"])
        counts["direct_base_support_vote_calls"] += 1
        votes = support_votes(base["points"], self.context["views"], POLICY)
        counts["base_chain_mask_calls"] += 1
        mask = chain_support_mask(base["points"], self.context, votes)
        self.supported_base = np.asarray(base["points"], dtype=float)[mask].copy()

    def recover(self, parent):
        graph = parent["graph"]
        selected = graph["selected_readout"]
        checked(needs_seed(graph) and selected["source"] == "fixed_seed_expansion", "Original fixed seed source required")
        checked(parent["base_snapshot_id"] == self.binding["base_snapshot_id"]
            and graph["chain_context_sha256"] == self.context["sha256"], "Selected graph input binding differs")
        checked(self.base_count == graph["full_input_point_count"]
            and len(self.supported_base) == graph["supported_base_point_count"], "Original supported base count differs")
        scope = dict(cohort=parent["cohort"], case_id=parent["case_id"], process_res=parent["process_res"],
            base_snapshot_id=parent["base_snapshot_id"], base_path=self.binding["base_path"],
            context_sha256=self.context["sha256"], context_path=self.binding["context_path"],
            native_segments_sha256=canonical_hash(parent["native_segments"]), voxel_size_m=graph["voxel_size"],
            origin=[0., 0., 0.], selected_source=selected["source"], selected_candidate=graph["selected_candidate"],
            support_set_sha256=selected["support_set_sha256"], actual_points_sha256=selected["actual_points_sha256"],
            actual_point_count=selected["actual_point_count"], unique_input_count=graph["unique_count"],
            full_curve_sample_count=graph["full_curve_sample_count"], supported_curve_sample_count=graph["supported_curve_sample_count"])
        cache_key = canonical_hash(scope)
        if cache_key in self.failures:
            raise ValueError("Bound recovery already failed: " + self.failures[cache_key])
        reused = cache_key in self.cache
        if reused:
            self.counts["seed_recovery_cache_hits"] += 1
        else:
            try:
                self.cache[cache_key] = self.replay(parent, scope, cache_key)
            except Exception as exc:
                self.failures[cache_key] = repr(exc)
                raise
        seed_points, reference = self.cache[cache_key]
        return seed_points, dict(reference, reused=reused)

    def replay(self, parent, scope, cache_key):
        size = scope["voxel_size_m"]
        segments = np.asarray(parent["native_segments"], dtype=float).reshape(-1, 2, 3)
        self.counts["native_curve_sample_calls"] += 1
        samples = sample_segments(segments, size / 2, MAXIMUM_CURVE_SAMPLES)
        self.counts["curve_chain_mask_calls"] += 1
        curve_mask = chain_support_mask(samples, self.context)
        checked(len(samples) == scope["full_curve_sample_count"] and int(curve_mask.sum()) == scope["supported_curve_sample_count"],
            "Native curve point samples differ from original reader")
        unique = np.unique(np.concatenate((self.supported_base, samples[curve_mask])), axis=0)
        checked(len(unique) == scope["unique_input_count"], "Rebuilt reader input count differs")
        self.counts["bound_assignment_grouping_calls"] += 1
        groups = support_groups(unique, self.context)
        matches = [group for group in groups if group["support_set_sha256"] == scope["support_set_sha256"]]
        checked(len(matches) == 1, "Exactly one group must match the selected seed mask")
        group = matches[0]
        seed_ids = np.asarray(group["indices"], dtype=int)
        mask = np.zeros(len(unique), bool)
        mask[seed_ids] = True
        packed_mask = np.packbits(mask, bitorder="little")
        checked(hashlib.sha256(packed_mask.tobytes()).hexdigest() == scope["support_set_sha256"], "Rebuilt seed mask differs")
        local = dict(self.context, association=dict(self.context["association"],
            assignments=group["assignments"], chain_count=len(group["assignments"])))
        self.counts["local_pool_chain_mask_calls"] += 1
        pool = np.flatnonzero(chain_support_mask(unique, local))
        local_seed_ids = np.searchsorted(pool, seed_ids)
        checked(np.array_equal(pool[local_seed_ids], seed_ids), "Seed group is outside its own original local pool")
        previous_profile = sys.getprofile()
        fit_code = foreground_support.fit_line_tls.__code__

        def count_tls(frame, event, arg):
            if event == "call" and frame.f_code is fit_code:
                self.counts["historical_seed_tls_calls"] += 1

        self.counts["original_expansion_replays"] += 1
        sys.setprofile(count_tls)
        try:
            expansion = foreground_support.fixed_seed_expansion(unique[pool], local_seed_ids, size, np.zeros(3))
        finally:
            sys.setprofile(previous_profile)
        checked(expansion["state"] == "complete" and expansion["reason"] is None, "Original seed expansion unavailable")
        actual_ids = pool[expansion["indices"]]
        points = unique[actual_ids]
        checked(len(points) == scope["actual_point_count"] and canonical_hash(points) == scope["actual_points_sha256"],
            "Restored selected actual point count or hash differs")
        checked(np.isin(seed_ids, actual_ids).all(), "Original expansion did not retain every seed")
        seed_points = unique[seed_ids]
        folder = self.run / "recovered-seeds" / cache_key
        folder.mkdir(parents=True, exist_ok=False)
        artifacts = {}
        for name, array in (("seed-points", seed_points), ("actual-points", points), ("packed-seed-mask", packed_mask)):
            path = folder / (name + ".npy")
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            artifacts[name] = dict(path=g2.relative(path), file_sha256=g2.digest(path))
        seed_hash = canonical_hash(seed_points)
        receipt = dict(scope=scope, scope_sha256=cache_key, raw_path=self.binding["raw_path"], rods_path=self.binding["rods_path"],
            native_segments=parent["native_segments"], native_sample_spacing_m=size / 2, unique_input_sha256=canonical_hash(unique),
            selected_assignment_count=len(group["assignments"]), selected_assignments_sha256=canonical_hash(group["assignments"]),
            local_pool_count=len(pool), seed_count=len(seed_points), expansion_only_count=len(points)-len(seed_points),
            actual_point_count=len(points), seed_points_sha256=seed_hash, actual_points_sha256=canonical_hash(points),
            support_set_sha256=scope["support_set_sha256"], verified_actual_count_and_hash=True, artifacts=artifacts, gt_read=False)
        path = folder / "receipt.json"
        g2.write(path, receipt)
        reference = dict(scope_sha256=cache_key, receipt_path=g2.relative(path), receipt_sha256=g2.digest(path),
            seed_points_sha256=seed_hash, seed_count=len(seed_points), actual_point_count=len(points),
            support_set_sha256=scope["support_set_sha256"], actual_points_sha256=scope["actual_points_sha256"])
        return seed_points, reference
