"""Run the frozen file-free comparator on both complete normal inventories."""

import json
import sys
import time

import run_g2_acceptance_replay as runner
from creator_eval.g2_acceptance_repeatability import compare_repeatability


def main():
    started = time.perf_counter()
    sys.addaudithook(runner.normal_guard)
    plan, frozen = runner.frozen_plan()
    normal = runner.read(runner.RUN / "normal.json")
    manifest = runner.read(runner.RUN / "manifest.json")
    runner.require(normal["gt_read"] is False and manifest["gt_read"] is False
        and normal["plan_sha256"] == manifest["plan_sha256"] == frozen["plan_sha256"]
        and runner.digest(runner.RUN / "normal.json") == manifest["normal_sha256"],
        "Comparator normal must be bound and truth-free")
    verified_artifact_bindings = 0
    for worker in normal["workers"]:
        if worker["success"]:
            folder = runner.case_folder(worker["repeat"], worker["case_id"])
            runner.require(runner.digest(folder / "completed.json") == worker["completion_sha256"],
                           "Case completion changed")
            completion = runner.read(folder / "completed.json")
            for field, filename in (("normal_sha256", "normal.json"),
                                   ("repeatability_case_sha256", "repeatability-case.json"),
                                   ("output_binding_sha256", "output-binding.json")):
                runner.require(runner.digest(folder / filename) == worker[field] == completion[field],
                               "Case receipt changed: " + filename)
            runner.verify_output_binding(folder, runner.read(folder / "output-binding.json"))
            verified_artifact_bindings += 1
    result = compare_repeatability(normal, expected_case_ids=runner.CASES,
                                   arms=runner.ARMS, scales=runner.SCALES)
    result.update(normal_sha256=manifest["normal_sha256"], plan_sha256=frozen["plan_sha256"],
        verified_artifact_bindings=verified_artifact_bindings,
        elapsed_seconds=time.perf_counter() - started, gt_read=False, actual_model_calls=0,
        large_native_file_rescans=0, formal_G2_GO=False)
    path = runner.RUN / "repeatability.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: result[name] for name in (
        "state", "output_repeatability_pass", "repeatability_pass", "expected_slot_count",
        "observed_slot_count", "inventory_complete", "execution_successful",
        "fixed_environment_and_inputs_equal", "verified_artifact_bindings", "elapsed_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
