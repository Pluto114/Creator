"""Recover one normal input row for a new unified offline-axis task."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import offline_axis_job as job  # noqa: E402


def prepare(destination, document_id, case, resolution, variant, fraction, cohort):
    import g2_unified_seed_inputs as source

    started = time.perf_counter()
    plan = source.load_plan()
    wanted = (cohort, case, resolution, variant, fraction)
    keys = ("cohort", "case_id", "process_res", "variant", "fraction")
    matches = [row for row in plan["rows"] if tuple(row[key] for key in keys) == wanted]
    if len(matches) != 1:
        raise ValueError("Exactly one original row required")
    row = matches[0]
    recovery = source.UnifiedSeedInputs(plan)
    values = recovery.recover_one(row)
    checked = job.method.input_binding(row["graph"], values["pre_admission_graph"],
        values["seed_points"], values["actual_points"], values["local_context"])
    if checked != values["binding"] or checked["route"] != values["route"]:
        raise ValueError("Recovered unified input binding differs")
    request = job.prepare(destination, document_id=document_id, row_key=" / ".join(map(str, wanted)),
        graph=row["graph"], pre_admission_graph=values["pre_admission_graph"],
        seeds=values["seed_points"], actual=values["actual_points"], context=values["local_context"])
    job.write_json(Path(destination) / "preparation.json", dict(source_identities=plan["source_identities"],
        request_sha256=job.sha(Path(destination) / "request.json"), counts=dict(recovery.counts),
        route=request["route"], seed_recovery=values["seed_recovery"],
        gt_read=False, saved_candidate_reads=0, elapsed_seconds=time.perf_counter()-started))
    print("PREPARED_UNIFIED_AXIS", request["job_id"], request["row_key"], request["route"], flush=True)
    return request


if __name__ == "__main__":
    import g2_unified_seed_inputs as source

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
