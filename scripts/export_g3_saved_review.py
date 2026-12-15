"""Export one declared frozen comparison without fitting or scoring geometry."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("review_payload", ROOT / "blender_addon/creator_recon/bridge/review_payload.py")
FORMAT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FORMAT)
KEYS = ("cohort", "case_id", "process_res", "variant", "fraction")


def export(source, destination, case, resolution, variant, fraction, cohort="legacy", control="quantized"):
    raw = Path(source).read_bytes()
    evaluation = json.loads(raw)
    wanted = (cohort, case, resolution, variant, fraction)
    def selected(rows):
        matches = [row for row in rows if tuple(row[k] for k in KEYS) == wanted]
        if len(matches) != 1:
            raise ValueError("Exactly one matching row is required")
        return matches[0]
    row = selected(evaluation["rows"])
    peer = selected(evaluation["cached_" + control + "_controls"])
    passed = evaluation["summary"].get("fixed_batch_gate_passed")
    payload = dict(schema=FORMAT.SCHEMA, run_id=evaluation["run_id"],
        row_key=" / ".join(map(str, wanted)), control_label="cached " + control + " parent",
        gate_status="PASSED_FIXED_BATCH" if passed is True else "FAILED_FIXED_BATCH" if passed is False else "UNASSESSED",
        coordinate_space="saved_method_coordinates_without_display_transform",
        research_status="G2_NOT_ACCEPTED_RESEARCH_ONLY",
        source_evaluation_sha256=hashlib.sha256(raw).hexdigest())
    for role, record in (("candidate", row), ("control", peer)):
        segments = record["graph"]["segments"]
        payload[role] = dict(state=record["graph"]["state"], segments=segments,
                             geometry_sha256=FORMAT.digest(segments))
    FORMAT.validate(payload)
    data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > FORMAT.MAX_BYTES:
        raise ValueError("Export exceeds viewer budget")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(data)
    return dict(path=str(destination.resolve()), sha256=hashlib.sha256(data).hexdigest(),
                source_evaluation_sha256=payload["source_evaluation_sha256"],
                candidate_segments=len(row["graph"]["segments"]), control_segments=len(peer["graph"]["segments"]),
                gate_status=payload["gate_status"], new_scores=0, new_fits=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--cohort", choices=["legacy", "guard"], default="legacy")
    parser.add_argument("--control", choices=["quantized", "strict"], default="quantized")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination, args.case, args.resolution, args.variant,
                            args.fraction, args.cohort, args.control), indent=2))
