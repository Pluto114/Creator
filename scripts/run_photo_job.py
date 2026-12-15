"""Owned Windows photo-job supervisor; fixed entry for CLI and Blender."""

import argparse
import ctypes
import importlib.util
import os
import sys
import time
from pathlib import Path

import g3_photo_job as job

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reconstruction/src"))
from creator_recon.infrastructure.process_supervisor import OwnedProcess  # noqa: E402


class _Accounting(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("user", "kernel", "period_user", "period_kernel")] + [
        (name, ctypes.c_uint32) for name in ("faults", "total", "active", "terminated")]


def active_processes(child):
    function = child.kernel.QueryInformationJobObject
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    function.restype = ctypes.c_int
    info = _Accounting()
    child._check(function(child.job, 1, ctypes.byref(info), ctypes.sizeof(info), None))
    return int(info.active)


def supervise(folder, expected_sha=None, grace=1.0):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(ROOT) or folder == ROOT:
        raise ValueError("Photo job folder must be within the project")
    if any((folder / name).exists() for name in ("started.json", "completion.json", "cancel.request")):
        raise ValueError("Task already started; prepare a new directory")
    request_sha = job.sha(folder / "request.json")
    if expected_sha is not None and expected_sha != request_sha:
        raise ValueError("Host-bound request checksum differs")
    request = job.read(folder / "request.json")
    if request.get("schema") != "creator-photo-request-1":
        raise ValueError("Unsupported photo request")
    job.write(folder / "started.json", dict(request_sha256=request_sha, started=time.time()))
    state, error, code, cancel_at = "failed", None, None, None
    start, ready = time.perf_counter(), None
    try:
        # These values are inherited by the owned child, not changed globally.
        os.environ["PYTHONHASHSEED"] = "0"
        with OwnedProcess([sys.executable, "-B", __file__, "worker", str(folder), "--sha", request_sha],
                cwd=ROOT, log_path=folder / "worker.log") as child:
            job.write(folder / "owner.json", dict(pid=child.pid,
                mechanism="Windows_Job_Object_suspended_launch_kill_on_close"))
            while True:
                code = child.poll()
                if code is not None and active_processes(child) == 0:
                    break
                try:
                    if time.perf_counter() - start > 1800:
                        raise TimeoutError("Photo job exceeded 1800 seconds")
                    if (folder / "cancel.request").exists():
                        if cancel_at is None:
                            cancel_at = time.monotonic()
                        if time.monotonic() - cancel_at >= grace:
                            child.terminate()
                    time.sleep(.05)
                except KeyboardInterrupt:
                    (folder / "cancel.request").touch(exist_ok=True)
        if (folder / "cancel.request").exists():
            state = "cancelled"
        elif code != 0:
            error = "Worker exit code " + str(code)
        else:
            ready = job.read(folder / "ready.json")
            expected = dict(job_id=request["job_id"], document_id=request["document_id"],
                request_sha256=request_sha, result_sha256=job.sha(folder / "result.json"),
                review_sha256=job.sha(folder / "review.json"))
            if ready != expected or job.sha(folder / "request.json") != request_sha:
                raise ValueError("Incomplete or changed photo outputs")
            spec = importlib.util.spec_from_file_location("review_format",
                ROOT / "blender_addon/creator_recon/bridge/review_payload.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.validate(job.read(folder / "review.json"))
            state = "complete"
    except Exception as exc:
        error = repr(exc)
    terminal = dict(schema="creator-photo-completion-1", state=state,
        job_id=request["job_id"], document_id=request["document_id"], request_sha256=request_sha,
        method_version=request["method_version"], model=request["model"],
        sources_sha256=job.canonical(request["sources"]), exit_code=code, error=error,
        elapsed_seconds=time.perf_counter()-start)
    if state == "complete":
        terminal.update(result_sha256=ready["result_sha256"], review_sha256=ready["review_sha256"],
            artifacts_sha256=job.sha(folder / "artifacts.json"))
    job.write(folder / "completion.json", terminal)
    print(state, error, flush=True)
    return 0 if state == "complete" else 2 if state == "cancelled" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "worker"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sha")
    parser.add_argument("--expected-sha")
    args = parser.parse_args()
    if args.stage == "worker":
        deadline = time.monotonic() + 10
        while args.sha and not (args.folder / "owner.json").exists() and time.monotonic() < deadline:
            time.sleep(.02)
        if not args.sha or not (args.folder / "owner.json").exists():
            raise SystemExit("Owned supervisor required")
        try:
            code = job.execute(args.folder, args.sha)
        except InterruptedError:
            code = 2
        except Exception as exc:
            job.write(args.folder / "failure.json", dict(error=repr(exc),
                stage=job.read(args.folder / "status.json").get("stage")))
            raise
        raise SystemExit(code)
    raise SystemExit(supervise(args.folder, expected_sha=args.expected_sha))
