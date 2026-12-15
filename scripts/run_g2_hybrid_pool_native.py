"""Reuse saved normalized/fallback families and run eight native snapshots once."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_self_consistent_pool as previous
from creator_eval import rod_hybrid_pool as method

ROOT, read, write, digest, require = previous.ROOT, previous.read, previous.write, previous.digest, previous.require
g2, finite, canonical_hash = previous.g2, previous.finite, previous.canonical_hash
RUN_ID = "g2-hybrid-pool-native-dev-20261105-001"
CONFIG = ROOT / "configs/g2_hybrid_pool_native_dev_v1.json"
SOURCE = ROOT / ".runtime/experiments/g2-self-consistent-pool-dev-20261105-001"
ARMS = previous.ARMS
SCOPE = "actual_cap8_of_supplied_retained_hybrid_family_not_all_family_or_image_identity"
FLAGS = dict(gt_read=False, new_image_tls_calls=0, rng_enumeration_calls=0, new_model_calls=0,
    context_build_calls=0, common_readout_calls=0, boundary_refinement_calls=0, downstream_96_calls=0,
    new_scores=0, profiler_enabled=False)


def freeze(run):
    started = time.perf_counter()
    require(not run.exists(), "New immutable run required")
    config = read(CONFIG)
    require(config["run_id"] == RUN_ID and config["method_version"] == method.VERSION
        and config["candidate_cap"] == 8, "Fixed hybrid configuration differs")
    for name in ("plan.json", "normal.json"):
        require(digest(SOURCE / name) == config["source_artifacts_sha256"][name], "Saved normalization source changed")
    old, normal = read(SOURCE / "plan.json"), read(SOURCE / "normal.json")
    require(normal["gt_read"] is False and len(normal["rows"]) == 40 and len(old["snapshots"]) == 8
        and normal["counts"]["refine_pool_calls"] == 20 and normal["counts"]["failed_pool_slots"] == 0,
        "Complete original normalization receipts required")
    # Compact existing dependency inventory; no repository scan or raw reloading here.
    hashes = dict(old["source_hashes"])
    for path in (Path(__file__).resolve(), Path(method.__file__).resolve(), ROOT / "tests/test_g2_hybrid_pool.py"):
        hashes[g2.relative(path)] = digest(path)
    run.mkdir(parents=True)
    shutil.copy2(CONFIG, run / "frozen-config.json")
    for name, sha in hashes.items():
        require(digest(ROOT / name) == sha, "Direct source changed: " + name)
        target = run / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    direct = {g2.relative(SOURCE / name): sha for name, sha in config["source_artifacts_sha256"].items()}
    for row in normal["rows"]:
        direct[g2.relative(SOURCE / row["result_path"])] = row["result_sha256"]
    for snapshot in old["snapshots"]:
        for key in ("raw_path", "rods_path"):
            direct[snapshot[key]] = old["direct_input_hashes"][snapshot[key]]
    plan = dict(run_id=RUN_ID, config=config, config_sha256=digest(CONFIG), rows=normal["rows"],
        snapshots=old["snapshots"], source_hashes=hashes, direct_input_hashes=direct,
        source_normal_sha256=config["source_artifacts_sha256"]["normal.json"], **FLAGS)
    write(run / "plan.json", plan)
    write(run / "frozen-manifest.json", dict(state="frozen", plan_sha256=digest(run / "plan.json"),
        elapsed_seconds=time.perf_counter() - started))
    print("HYBRID_NATIVE_FROZEN", RUN_ID, flush=True)


class BoundInputs:
    """Read each used content identity once, hash those same bytes, then reuse it."""

    def __init__(self, hashes):
        self.hashes, self.cache, self.receipts, self.counts = hashes, {}, [], Counter()

    def load(self, relative):
        sha = self.hashes[relative]
        reused = sha in self.cache
        if not reused:
            data = (ROOT / relative).read_bytes()
            require(hashlib.sha256(data).hexdigest() == sha, "Direct used content changed: " + relative)
            self.cache[sha] = (json.loads(data.decode("utf-8-sig")), relative)
            self.counts["unique_content_reads"] += 1
        else:
            self.counts["content_reuses"] += 1
        value, actual = self.cache[sha]
        self.receipts.append(dict(requested_path=relative, content_sha256=sha,
            actual_read_path=actual, reused_content=reused))
        return value


def build_native(snapshot, raw, rods, records, families, counts):
    frames = [dict(frame) for frame in raw["frames"]]
    require(len(records) == 5, "All five explicit hybrid families required")
    for row in records:
        family = families[row["input_sha256"]]
        require(family["family_source_accounting_complete"], "Incomplete hybrid source accounting")
        frame = frames[row["frame_index"]]
        frame["pool"] = family["pool"]
        frame["pool_sha256"] = canonical_hash(frame["pool"])
        frame["full_pool_count"] = len(frame["pool"]["candidates"])
        frame["retained_pool_count"] = min(frame["full_pool_count"], 8)
    result = dict(state="complete", error=None, family_version=method.VERSION,
        native_input_scope=SCOPE, normalization_complete=all(r["normalization_complete"] for r in records),
        family_source_accounting_complete=True, evidence_sha256=canonical_hash(frames),
        camera_sha256=canonical_hash(rods["cameras"]), arms={}, reference_native=snapshot["controls"])
    if snapshot["cohort"] == "guard":
        print("HYBRID_NATIVE_STAGE", snapshot["case_id"], snapshot["process_res"], "original_guard_start", flush=True)
        counts["guard_fixture_calls"] += 1
        artifact = finite.reconstruct_fixture_narrow(frames, rods["cameras"], snapshot["method"])
        artifact["pool_budget"]["search_scope"] = SCOPE
        artifact["image_pool_method_version"] = method.VERSION
        artifact["method_sha256_scope"] = "unchanged_downstream_parameters_not_complete_image_generator"
        counts["guard_association_seed_attempts"] += artifact["association"]["attempted_combination_count"]
        result["native_artifact"] = artifact
        result["arms"] = {item["method"]: dict(state=item["state"], segments=item["segments"])
            for item in artifact["methods"]}
    else:
        views = previous.native.native_views(dict(frames=frames), rods, snapshot["method"])
        observations = [frame["observations"] for frame in frames]
        print("HYBRID_NATIVE_STAGE", snapshot["case_id"], snapshot["process_res"], "association_start", flush=True)
        counts["legacy_association_calls"] += 1
        base = previous.association.associate_all_assignments(views, snapshot["method"]["association_common"])
        counts["legacy_association_seed_attempts"] += base["attempted_combination_count"]
        require(base["search_complete"], "Native association did not exhaust its actual cap8 search")
        print("HYBRID_NATIVE_STAGE", snapshot["case_id"], snapshot["process_res"], "cylinder_start", flush=True)
        counts["legacy_cylinder_calls"] += 1
        cylinder = previous.select_supported_cylinders(base, views, observations,
            snapshot["method"]["extent"], snapshot["method"]["cylinder_screen"])
        require(cylinder["search_complete"], "Incomplete cylinder search")
        result.update(association=base, cylinder_proposal=cylinder, bundles={})
        for arm, proposal in (("baseline", base), ("cylinder_support", cylinder)):
            print("HYBRID_NATIVE_STAGE", snapshot["case_id"], snapshot["process_res"], arm, "finite_start", flush=True)
            counts["legacy_bundle_calls"] += 1
            bundle = previous.foreground.build_anchor_proposals(proposal, views, observations,
                snapshot["method"]["extent"], snapshot["method"]["cylinder_screen"] if arm == "cylinder_support" else None)
            result["bundles"][arm] = bundle
            counts["legacy_finite_proposals"] += len(bundle["proposals"])
        for arm in ARMS:
            print("HYBRID_NATIVE_STAGE", snapshot["case_id"], snapshot["process_res"], arm, "identity_start", flush=True)
            counts["legacy_identity_calls"] += 1
            result["arms"][arm] = previous.identity.select_stroke_identity(result["bundles"][arm], views,
                observations, snapshot["anchors"])
    for arm, value in result["arms"].items():
        require(value["state"] == "accepted" or len(value["segments"]) == 0, "Nonaccepted native output must be empty")
        value["reference_state"] = snapshot["controls"][arm]["state"]
        value["same_reference_geometry"] = canonical_hash(value["segments"]) == canonical_hash(snapshot["controls"][arm]["segments"])
    return result


def normal(run):
    started = time.perf_counter()
    plan, frozen = read(run / "plan.json"), read(run / "frozen-manifest.json")
    require(plan["run_id"] == RUN_ID and digest(run / "plan.json") == frozen["plan_sha256"]
        and digest(run / "frozen-config.json") == plan["config_sha256"], "Frozen plan changed")
    require(not (run / "normal-started.json").exists(), "No normal retries")
    for name, sha in plan["source_hashes"].items():
        require(digest(ROOT / name) == sha, "Frozen source changed: " + name)
    write(run / "normal-started.json", dict(pid=os.getpid(), gt_read=False))
    inputs, families, family_hashes, failures, rows, counts = BoundInputs(plan["direct_input_hashes"]), {}, {}, {}, [], Counter()
    for row in plan["rows"]:
        key = row["input_sha256"]
        if key not in families and key not in failures:
            try:
                raw = inputs.load(row["raw_path"])
                frame = raw["frames"][row["frame_index"]]
                saved = inputs.load(g2.relative(SOURCE / row["result_path"]))
                counts["hybrid_conversion_calls"] += 1
                family = method.build_hybrid_pool(saved, frame["pool"], frame["observations"],
                    plan["config"]["image_hypotheses"])
                require(family["family_source_accounting_complete"]
                    and family["normalization_complete"] == row["normalization_complete"]
                    and finite.json_ready(family["pool"]["candidates"]) == saved["pool"]["candidates"],
                    "Hybrid conversion changed candidate inventory or normalization state")
                families[key] = finite.json_ready(family)
                target = run / "families" / (key + ".json")
                target.parent.mkdir(exist_ok=True)
                write(target, family)
                family_hashes[key] = digest(target)
                counts.update({"unique_" + k: v for k, v in family["counts"].items()})
            except Exception as exc:
                failures[key] = repr(exc)
        else:
            counts["family_reuses"] += 1
        family = families.get(key)
        item = {k: row[k] for k in ("cohort", "case_id", "process_res", "view_id", "frame_index", "input_sha256", "normalization_complete")}
        item.update(error=failures.get(key), family_source_accounting_complete=bool(family),
            source_refinement_sha256=row["result_sha256"], result_path="families/" + key + ".json" if family else None,
            result_sha256=family_hashes.get(key),
            fallback_source_count=family["counts"]["fallback_sources"] if family else None,
            cap8_fallback_sources=[i for line in family["lineage"][:8] if line["state"] != "converged"
                for i in line["source_indices"]] if family else None)
        rows.append(item)
    require(len(rows) == 40, "All 40 family slots required")
    pool_elapsed = time.perf_counter() - started
    write(run / "family-normal.json", dict(rows=rows, counts=dict(counts), elapsed_seconds=pool_elapsed, **FLAGS))
    print("HYBRID_FAMILIES_COMPLETE", len(rows), dict(counts), flush=True)
    snapshots = []
    for snapshot in plan["snapshots"]:
        before = time.perf_counter()
        matching = [r for r in rows if all(r[k] == snapshot[k] for k in ("cohort", "case_id", "process_res"))]
        try:
            require(all(r["family_source_accounting_complete"] for r in matching), "Family source accounting failed")
            counts["native_snapshot_calls"] += 1
            artifact = build_native(snapshot, inputs.load(snapshot["raw_path"]), inputs.load(snapshot["rods_path"]),
                matching, families, counts)
        except Exception as exc:
            artifact = dict(state="error", error=repr(exc), arms={arm: dict(state="error", segments=None) for arm in ARMS})
            counts["failed_native_snapshots"] += 1
        artifact.update({k: snapshot[k] for k in ("cohort", "case_id", "process_res")})
        artifact["elapsed_seconds"] = time.perf_counter() - before
        target = run / "native" / f"{snapshot['case_id']}-{snapshot['process_res']}.json"
        target.parent.mkdir(exist_ok=True)
        write(target, finite._export_diagnostics(artifact))
        summary = {k: artifact[k] for k in ("cohort", "case_id", "process_res", "state", "error", "elapsed_seconds")}
        summary.update(result_path=str(target.relative_to(run)), result_sha256=digest(target),
            arms={arm: {k: finite.json_ready(value[k]) for k in
                ("state", "segments", "reference_state", "same_reference_geometry") if k in value}
                for arm, value in artifact["arms"].items()})
        snapshots.append(summary)
        print("HYBRID_NATIVE_SNAPSHOT", snapshot["case_id"], snapshot["process_res"], summary["arms"], flush=True)
    counts.update(inputs.counts)
    counts["failed_family_slots"] = sum(r["error"] is not None for r in rows)
    counts["native_arm_slots"] = sum(len(s["arms"]) for s in snapshots)
    gains = [s for s in snapshots if s["case_id"] == "chair01" and s["process_res"] == 504
        and s["state"] == "complete" and s["arms"]["baseline"]["state"] == "accepted"
        and s["arms"]["baseline"]["reference_state"] != "accepted"]
    data = dict(run_id=RUN_ID, rows=rows, snapshots=snapshots, counts=dict(counts),
        chair504_baseline_structural_gain=bool(gains), quality_acceptance_claimed=False,
        count_basis="zero new image-pool TLS; native 3D fitting executes through declared entrypoints; no profiler",
        scope=SCOPE, input_read_receipts=inputs.receipts, plan_sha256=frozen["plan_sha256"],
        stage_elapsed_seconds=dict(family=pool_elapsed, native=sum(s["elapsed_seconds"] for s in snapshots)),
        elapsed_seconds=time.perf_counter() - started, **FLAGS)
    write(run / "normal.json", data)
    write(run / "manifest.json", dict(state="normal_complete", plan_sha256=frozen["plan_sha256"],
        normal_sha256=digest(run / "normal.json"), gt_read=False))
    write(run / "run-timing.json", dict(elapsed_seconds=time.perf_counter() - started, **FLAGS))
    print("HYBRID_NATIVE_COMPLETE", dict(counts), "chair504_structural_gain", bool(gains), flush=True)
    return int(bool(counts["failed_family_slots"] or counts["failed_native_snapshots"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "normal"))
    args = parser.parse_args()
    sys.addaudithook(previous.prior.normal_guard)
    return globals()[args.stage](ROOT / ".runtime/experiments" / RUN_ID) or 0


if __name__ == "__main__":
    raise SystemExit(main())
