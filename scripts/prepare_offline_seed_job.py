"""Recover one explicitly selected normal row and prepare a portable data task.

This adapter uses the 11/05 frozen input plan, not saved output candidates.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import run_g2_live_seed_axis as source
from creator_eval import offline_seed_job as job


def prepare(destination, document_id, case, resolution, variant, fraction, cohort):
    started = time.perf_counter()
    run = source.RUN
    plan, frozen = source.read(run / "plan.json"), source.read(run / "frozen-manifest.json")
    if source.digest(run / "plan.json") != frozen["plan_sha256"]:
        raise ValueError("Original input plan changed")
    if source.digest(run / "parent-normal.json") != plan["parent_normal_sha256"]:
        raise ValueError("Original parent inventory changed")
    wanted = (cohort, case, resolution, variant, fraction)
    keys = ("cohort", "case_id", "process_res", "variant", "fraction")
    matches = [r for r in source.read(run / "parent-normal.json")["rows"] if tuple(r[k] for k in keys) == wanted]
    if len(matches) != 1:
        raise ValueError("Exactly one original row required")
    parent = matches[0]
    counts = Counter()
    seeds = actual = context = None
    if source.base.replay.needs_seed(parent["graph"]):
        binding = next(b for b in plan["cohorts"][cohort]["bindings"] if source.base.replay.same_snapshot(parent, b))
        reference = next(r["reference"] for r in plan["recovered_refs"] if source.base.row_key(r) == source.base.row_key(parent))
        original = source.base.OriginalLocalContext(Path(destination), binding, counts)
        seeds, actual, context, _ = original.recover_saved(parent, reference)
    request = job.prepare(destination, document_id=document_id, row_key=" / ".join(map(str, wanted)),
                          graph=parent["graph"], seeds=seeds, actual=actual, context=context)
    job.write_json(Path(destination) / "preparation.json", dict(source_run=run.name,
        source_plan_sha256=frozen["plan_sha256"], parent_inventory_sha256=plan["parent_normal_sha256"],
        request_sha256=job.sha(Path(destination) / "request.json"), counts=dict(counts),
        gt_read=False, saved_candidate_reads=0, elapsed_seconds=time.perf_counter()-started))
    print("PREPARED", request["job_id"], request["row_key"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--cohort", default="legacy", choices=("legacy", "guard"))
    args = parser.parse_args()
    sys.addaudithook(source.normal_guard)
    prepare(args.destination, args.document_id, args.case, args.resolution, args.variant, args.fraction, args.cohort)
