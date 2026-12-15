"""Run a prepared unified saved-input axis job; cancel by creating job/cancel.request.

Supervisor alone publishes completion after child exit and output verification.
Ctrl+C requests cancellation. Cancelled/failed jobs are never importable.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/src"), str(ROOT / "reconstruction/src")]
from creator_eval import offline_axis_job as job  # noqa: E402
from creator_recon.infrastructure.process_supervisor import OwnedProcess  # noqa: E402


def supervise(folder, grace=1.0, expected_sha=None):
    folder = Path(folder).resolve()
    request_sha = job.sha(folder / "request.json")
    if expected_sha is not None and expected_sha != request_sha:
        raise ValueError("Host-bound request checksum differs")
    request = job.read_json(folder / "request.json")
    job.write_json(folder / "started.json", dict(request_sha256=request_sha, started=time.time()))
    state, error, code, cancel_at = "failed", None, None, None
    start = time.perf_counter()
    try:
        with OwnedProcess([sys.executable, "-B", __file__, "worker", str(folder), "--sha", request_sha],
                          cwd=ROOT, log_path=folder / "worker.log") as child:
            job.write_json(folder / "owner.json", dict(pid=child.pid, mechanism="Windows_Job_Object_kill_on_close"))
            while child.poll() is None:
                try:
                    if (folder / "cancel.request").exists():
                        if cancel_at is None:
                            cancel_at = time.monotonic()
                        if time.monotonic() - cancel_at >= grace:
                            child.terminate()
                    time.sleep(.05)
                except KeyboardInterrupt:
                    (folder / "cancel.request").touch(exist_ok=True)
            code = child.poll()
        if (folder / "cancel.request").exists():
            state = "cancelled"
        elif code != 0:
            error = "Worker exit code " + str(code)
        else:
            ready = job.read_json(folder / "ready.json")
            expected = dict(job_id=request["job_id"], document_id=request["document_id"], request_sha256=request_sha,
                            result_sha256=job.sha(folder / "result.json"), review_sha256=job.sha(folder / "review.json"))
            if ready != expected or job.sha(folder / "request.json") != request_sha:
                raise ValueError("Incomplete or changed worker outputs")
            spec = importlib.util.spec_from_file_location("review_format", ROOT / "blender_addon/creator_recon/bridge/review_payload.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.validate(job.read_json(folder / "review.json"))
            state = "complete"
    except Exception as exc:
        error = repr(exc)
    terminal = dict(state=state, job_id=request["job_id"], document_id=request["document_id"],
                    request_sha256=request_sha, exit_code=code, error=error,
                    elapsed_seconds=time.perf_counter()-start)
    if state == "complete":
        terminal.update(result_sha256=ready["result_sha256"], review_sha256=ready["review_sha256"])
    job.write_json(folder / "completion.json", terminal)
    print(terminal, flush=True)
    return 0 if state == "complete" else 2 if state == "cancelled" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "worker"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sha")
    parser.add_argument("--expected-sha")
    args = parser.parse_args()
    if args.stage == "worker":
        if not args.sha or not (args.folder / "owner.json").exists():
            # The supervisor publishes ownership immediately after suspended assignment.
            deadline = time.monotonic() + 10
            while args.sha and not (args.folder / "owner.json").exists() and time.monotonic() < deadline:
                time.sleep(.02)
        if not args.sha or not (args.folder / "owner.json").exists():
            raise SystemExit("Owned supervisor required")
        raise SystemExit(job.execute(args.folder, args.sha))
    raise SystemExit(supervise(args.folder, expected_sha=args.expected_sha))
