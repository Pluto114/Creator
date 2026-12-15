"""Record the actual OLS inputs separately from rematched candidate support.

This module preserves the old pool computation, including finite sampling and
stable deduplication. A receipt proves a retained line's arithmetic lineage;
it does not prove target identity or completeness of all image explanations.
"""

from __future__ import annotations

import numpy as np

from .rod_candidate_pool import _PackedRows
from .rod_fixture_finite import canonical_hash
from .rod_multiview_candidates import _as_line, _line_x

VERSION = "image-pool-fit-provenance-1"
SCOPE = "retained_candidate_fit_lineage_only_not_physical_identity_or_search_completeness"


def _flag(value):
    if not isinstance(value, bool):
        raise ValueError("require_refit_support must be an explicit boolean")
    return value


def _package(pool, receipts, observations, config, require_refit_support):
    entries = [dict(receipt, candidate_index=index, candidate_sha256=canonical_hash(candidate))
               for index, (candidate, receipt) in enumerate(zip(pool["candidates"], receipts))]
    return dict(pool=pool, provenance=dict(
        version=VERSION, scope=SCOPE,
        observations_sha256=canonical_hash(observations), config_sha256=canonical_hash(config),
        require_refit_support=require_refit_support, pool_sha256=canonical_hash(pool),
        candidates=entries,
    ))


def enumerate_image_line_pool_with_provenance(observations, config, *, require_refit_support=False):
    """Return the unchanged pool plus actual initial-fit receipts.

    The pool computation is copied from rod_candidate_pool so frozen callers
    remain untouched. The sidecar adds no keys to pool/candidates and is never
    used to rank, filter, merge, refit, or choose a physical identity.
    """
    require_refit_support = _flag(require_refit_support)
    receipts = {}
    rows = [(index, row) for index, row in enumerate(observations["rows"]) if row["candidates"]]
    sampling = {
        "seed": int(config["seed"]),
        "requested_trials": int(config["trials"]),
        "attempted_trials": 0,
        "raw_row_count": len(observations["rows"]),
        "rows_with_candidates": len(rows),
        "row_pair_too_close": 0,
        "sampled_candidate_pairs": 0,
        "insufficient_initial_support": 0,
        "insufficient_initial_y_span": 0,
        "hypotheses_before_deduplication": 0,
    }
    result = {
        "candidates": [],
        "sampling": sampling,
        "deduplication": {"input_count": 0, "duplicate_count": 0, "retained_count": 0},
        "scope": "complete_ranked_pool_from_fixed_legacy_ransac_sample_not_all_image_explanations",
        "maximum_models_applied": False,
    }
    if require_refit_support:
        sampling.update(insufficient_refit_support=0, insufficient_refit_y_span=0)
        result["scope"] = "complete_fixed_sample_pool_with_final_support_validation"
        result["refit_support_validated"] = True
    if len(rows) < config["minimum_rows"]:
        result["reason"] = "too_few_rows_with_candidates"
        return _package(result, [], observations, config, require_refit_support)
    packed = _PackedRows(rows)
    rng = np.random.default_rng(int(config["seed"]))
    hypotheses = []
    for trial_index in range(int(config["trials"])):
        sampling["attempted_trials"] += 1
        first, second = rng.choice(len(rows), 2, replace=False)
        a, b = rows[first][1], rows[second][1]
        if abs(b["y"] - a["y"]) < 20:
            sampling["row_pair_too_close"] += 1
            continue
        # RNG调用顺序也得留下来。先抽候选再筛行距，会悄悄换掉整池证据。
        first_choice = int(rng.integers(len(a["candidates"])))
        xa = a["candidates"][first_choice]["center_x"]
        second_choice = int(rng.integers(len(b["candidates"])))
        xb = b["candidates"][second_choice]["center_x"]
        sampling["sampled_candidate_pairs"] += 1
        slope = float((xb - xa) / (b["y"] - a["y"]))
        intercept = float(xa - slope * a["y"])
        matches = packed.support(slope, intercept, config["inlier_distance_px"])
        if len(matches) < config["minimum_rows"]:
            sampling["insufficient_initial_support"] += 1
            continue
        ys = np.array([observations["rows"][i]["y"] for i, _, _ in matches], float)
        if np.ptp(ys) < config["minimum_y_span"]:
            sampling["insufficient_initial_y_span"] += 1
            continue
        xs = np.array([
            observations["rows"][i]["candidates"][j]["center_x"] for i, j, _ in matches
        ])
        fit_row_matches = matches
        slope, intercept = np.linalg.lstsq(
            np.c_[ys, np.ones(len(ys))], xs, rcond=None
        )[0]
        matches = packed.support(float(slope), float(intercept), config["inlier_distance_px"])
        if require_refit_support:
            # 初筛过了不等于重新拟合后还合格。先挡住缩水的支持集，再排序去重；
            # 在最终池里删会太晚，不合格项可能已经挤掉旁边的有效解释。
            if len(matches) < config["minimum_rows"]:
                sampling["insufficient_refit_support"] += 1
                continue
            final_ys = np.array([observations["rows"][i]["y"] for i, _, _ in matches], float)
            if np.ptp(final_ys) < config["minimum_y_span"]:
                sampling["insufficient_refit_y_span"] += 1
                continue
        residuals = np.array([value for _, _, value in matches])
        widths, enclosed = [], []
        for row_index, candidate_index, _ in matches:
            candidates = observations["rows"][row_index]["candidates"]
            chosen = candidates[candidate_index]
            widths.append(chosen["width"])
            enclosed.append(any(
                other["width"] > chosen["width"] + 1
                and other["left_edge"]["x"] <= chosen["left_edge"]["x"]
                and other["right_edge"]["x"] >= chosen["right_edge"]["x"]
                for other_index, other in enumerate(candidates)
                if other_index != candidate_index
            ))
        # Keep these summaries and their order identical to the reference. This
        # control must not make a hypothesis look better while making it faster.
        hypotheses.append({
            "line": _as_line(slope, intercept),
            "slope": float(slope),
            "intercept": float(intercept),
            "support_rows": len(matches),
            "residual_median_px": float(np.median(residuals)),
            "width_median_px": float(np.median(widths)),
            "width_p10_px": float(np.quantile(widths, 0.1)),
            "width_p90_px": float(np.quantile(widths, 0.9)),
            "enclosing_wider_row_fraction": float(np.mean(enclosed)),
            "row_matches": matches,
        })
        receipts[id(hypotheses[-1])] = dict(
            trial_index=trial_index,
            sampled_pairs=[[rows[first][0], first_choice], [rows[second][0], second_choice]],
            fit_row_matches=fit_row_matches,
        )
    sampling["hypotheses_before_deduplication"] = len(hypotheses)
    hypotheses.sort(key=lambda row: (-row["support_rows"], row["residual_median_px"]))
    kept = []
    ys = np.array([row["y"] for _, row in rows], float)
    for item in hypotheses:
        if any(
            np.median(np.abs(_line_x(item["line"], ys) - _line_x(old["line"], ys)))
            < config["deduplicate_separation_px"]
            for old in kept
        ):
            continue
        kept.append(item)
    result.update(
        candidates=kept,
        reason="fixed_sample_exhausted",
        deduplication={
            "input_count": len(hypotheses),
            "duplicate_count": len(hypotheses) - len(kept),
            "retained_count": len(kept),
        },
    )
    return _package(result, [receipts[id(item)] for item in kept], observations, config, require_refit_support)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sample_pairs_by_trial(rows, config):
    """Replay only random draws, not support, OLS or model search."""
    rng = np.random.default_rng(int(config["seed"]))
    result = {}
    for trial in range(int(config["trials"])):
        first, second = rng.choice(len(rows), 2, replace=False)
        a, b = rows[first][1], rows[second][1]
        if abs(b["y"] - a["y"]) < 20:
            continue
        first_choice = int(rng.integers(len(a["candidates"])))
        second_choice = int(rng.integers(len(b["candidates"])))
        result[trial] = [[rows[first][0], first_choice], [rows[second][0], second_choice]]
    return result


def validate_pool_provenance(result, observations, config, *, require_refit_support=False):
    """Check retained OLS lineage against raw inputs in the same numeric runtime.

    Recompute each retained seed support, OLS and final support; replay random
    draws to verify the claimed trial. This is not a repeat of the whole search:
    rejected/deduplicated trials are not fitted. Completeness and equality to a
    historical pool require a separate complete-pool comparison by the caller.
    Hashes bind values, not authorship. No receipt licenses identity selection.
    """
    _flag(require_refit_support)
    _require(set(result) == {"pool", "provenance"}, "Expected pool and provenance")
    pool, provenance = result["pool"], result["provenance"]
    _require(set(provenance) == {"version", "scope", "observations_sha256", "config_sha256",
        "require_refit_support", "pool_sha256", "candidates"}, "Unexpected provenance fields")
    expected = dict(version=VERSION, scope=SCOPE, observations_sha256=canonical_hash(observations),
        config_sha256=canonical_hash(config), require_refit_support=require_refit_support,
        pool_sha256=canonical_hash(pool))
    _flag(provenance["require_refit_support"])
    _require(all(provenance[key] == value for key, value in expected.items()),
        "Provenance detached from observations, configuration or complete pool")
    candidates, receipts = pool["candidates"], provenance["candidates"]
    _require(len(candidates) == len(receipts), "Every retained candidate needs exactly one receipt")
    rows = [(index, row) for index, row in enumerate(observations["rows"]) if row["candidates"]]
    if len(rows) < config["minimum_rows"]:
        _require(not candidates, "Too few raw rows for a retained candidate")
    samples = _sample_pairs_by_trial(rows, config) if candidates else {}
    packed = _PackedRows(rows) if candidates else None
    trials, changed, rank = set(), 0, []
    for index, (candidate, receipt) in enumerate(zip(candidates, receipts)):
        _require(set(receipt) == {"candidate_index", "candidate_sha256", "trial_index",
            "sampled_pairs", "fit_row_matches"}, "Unexpected candidate receipt fields")
        for name in ("candidate_index", "trial_index"):
            _require(type(receipt[name]) is int, "Receipt indices must be integers")
        trial = receipt["trial_index"]
        _require(receipt["candidate_index"] == index and trial not in trials
            and trial in samples, "Detached candidate order or invalid/repeated trial")
        trials.add(trial)
        _require(receipt["candidate_sha256"] == canonical_hash(candidate), "Candidate hash differs")
        _require(canonical_hash(receipt["sampled_pairs"]) == canonical_hash(samples[trial]),
            "Sampled pair differs from the declared random sequence")
        (first, first_choice), (second, second_choice) = samples[trial]
        a, b = observations["rows"][first], observations["rows"][second]
        xa, xb = a["candidates"][first_choice]["center_x"], b["candidates"][second_choice]["center_x"]
        slope = float((xb - xa) / (b["y"] - a["y"]))
        intercept = float(xa - slope * a["y"])
        matches = packed.support(slope, intercept, config["inlier_distance_px"])
        _require(canonical_hash(matches) == canonical_hash(receipt["fit_row_matches"]),
            "Recorded fit rows differ from the actual pre-OLS support")
        _require(len(matches) >= config["minimum_rows"], "Insufficient initial fit rows")
        ys = np.array([observations["rows"][i]["y"] for i, _, _ in matches], float)
        _require(np.ptp(ys) >= config["minimum_y_span"], "Insufficient initial fit span")
        xs = np.array([observations["rows"][i]["candidates"][j]["center_x"] for i, j, _ in matches])
        slope, intercept = np.linalg.lstsq(np.c_[ys, np.ones(len(ys))], xs, rcond=None)[0]
        _require(candidate["slope"] == float(slope) and candidate["intercept"] == float(intercept)
            and np.array_equal(candidate["line"], _as_line(slope, intercept)),
            "Candidate line is not the OLS of its recorded fit inputs")
        final = packed.support(float(slope), float(intercept), config["inlier_distance_px"])
        _require(canonical_hash(final) == canonical_hash(candidate["row_matches"]),
            "Final support does not match the fitted line")
        _require(candidate["support_rows"] == len(final), "Final support count differs")
        if require_refit_support:
            _require(len(final) >= config["minimum_rows"], "Insufficient final support")
            final_ys = np.array([observations["rows"][i]["y"] for i, _, _ in final], float)
            _require(np.ptp(final_ys) >= config["minimum_y_span"], "Insufficient final support span")
        initial_pairs = {(i, j) for i, j, _ in matches}
        final_pairs = {(i, j) for i, j, _ in final}
        changed += initial_pairs != final_pairs
        residual_median = float(np.median([value for _, _, value in final]))
        _require(candidate["residual_median_px"] == residual_median, "Final ranking residual differs")
        rank.append((-len(final), residual_median, trial))
    _require(rank == sorted(rank), "Retained candidate stable rank differs")
    return dict(state="valid", candidate_count=len(candidates),
        changed_support_candidate_count=int(changed), scope=SCOPE)
