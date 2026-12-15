"""Small stdlib host controller; no Blender or reconstruction imports.

The host reads only bounded sidecar/status JSON. The external runner verifies
the large request and algorithms; explicit import verifies completed geometry.
"""

import json
import time
from pathlib import Path

from .photo_prepare import DesktopOwnedProcess as OwnedProcess
from .photo_prepare import verify_desktop_sidecar

MAX_STATUS_BYTES = 16 * 1024
CANCEL_GRACE_SECONDS = 2.0
RUNNERS = {
    "creator-offline-host-1": "scripts/run_offline_seed_job.py",
    "creator-offline-axis-host-1": "scripts/run_offline_axis_job.py",
    "creator-photo-host-1": "scripts/run_photo_job.py",
}


def _read_small(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_STATUS_BYTES + 1)
    if len(raw) > MAX_STATUS_BYTES:
        raise ValueError("Task metadata exceeds 16 KiB")
    def reject(value):
        raise ValueError("Nonfinite task metadata: " + value)
    value = json.loads(raw, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("Task metadata must be an object")
    return value


def _identity(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class JobController:
    """Own at most one external process tree in one host document session."""

    def __init__(self):
        self.status = "idle"
        self.error = None
        self.folder = None
        self.document_id = self.job_id = self.request_sha256 = None
        self._context = self._process = self._cancel_at = None
        self.schema = self.project_root = None

    @property
    def ready(self):
        """Caller must poll with the current context immediately before import."""
        return self.status == "complete" and self._context is not None

    def start(self, folder, *, python, project_root, document_id, context_token):
        if self._process is not None:
            raise ValueError("A task is already owned by this host")
        if not _identity(document_id) or context_token is None:
            raise ValueError("Document and session identity required")
        folder, python, project_root = map(Path, (folder, python, project_root))
        if not all(p.is_absolute() for p in (folder, python, project_root)):
            raise ValueError("Task, Python and project paths must be absolute")
        folder, python, project_root = [p.resolve() for p in (folder, python, project_root)]
        if not folder.is_dir() or not python.is_file():
            raise ValueError("Task or Python path is unavailable")
        if not (folder / "request.json").is_file():
            raise ValueError("Prepared request is unavailable")
        if any((folder / name).exists() for name in ("started.json", "completion.json", "cancel.request", "host.log")):
            raise ValueError("Task already started, cancelled or completed; prepare a new task")
        metadata = _read_small(folder / "host-request.json")
        schema = metadata.get("schema")
        if (not isinstance(schema, str) or schema not in RUNNERS
                or metadata.get("document_id") != document_id
                or not _identity(metadata.get("job_id"))
                or not _sha(metadata.get("request_sha256"))):
            raise ValueError("Prepared task identity differs")
        # Request metadata never supplies an executable or arbitrary script.
        runner = project_root / RUNNERS[schema]
        if not runner.is_file():
            raise ValueError("Fixed runner path is unavailable")
        self.folder, self.document_id = folder, document_id
        self.schema, self.project_root = schema, project_root
        self.job_id, self.request_sha256 = metadata["job_id"], metadata["request_sha256"]
        self._context, self._cancel_at, self.error = context_token, None, None
        try:
            self._process = OwnedProcess(
                [python, "-B", runner, "run", folder, "--expected-sha", self.request_sha256],
                cwd=project_root, log_path=folder / "host.log")
        except Exception as exc:
            self.status, self.error = "failed", str(exc)
            self._context = None
            raise
        self.status = "running"

    def restore(self, folder, *, project_root, document_id, context_token):
        """Explicitly recover verified completed photo history, never a PID."""
        if self._process is not None:
            raise ValueError("A task is already owned by this host")
        if not _identity(document_id) or context_token is None:
            raise ValueError("Document and session identity required")
        from .photo_history import verify_completed
        metadata = verify_completed(folder, project_root=project_root, document_id=document_id)
        verify_desktop_sidecar(folder, project_root)
        self.folder, self.project_root = Path(folder).resolve(), Path(project_root).resolve()
        self.document_id = document_id
        self.schema = metadata["schema"]
        self.job_id, self.request_sha256 = metadata["job_id"], metadata["request_sha256"]
        self._context, self._cancel_at, self.error = context_token, None, None
        self.status = "complete"

    def verify_import(self):
        """Explicit import may hash artifacts; timer polling never does."""
        if self.schema == "creator-photo-host-1":
            from .photo_history import verify_completed
            verify_completed(self.folder, project_root=self.project_root,
                document_id=self.document_id, expected_job=dict(job_id=self.job_id,
                    document_id=self.document_id, request_sha256=self.request_sha256))
            verify_desktop_sidecar(self.folder, self.project_root)

    def _close(self):
        """Closing the kill-on-close handle is nonblocking; never wait in UI."""
        process, self._process = self._process, None
        if process is not None:
            process.close()

    def _request_cancel(self):
        # Never touch a completed directory. The caller checks the live process
        # first; if completion was just published, let the next poll settle it.
        if self.folder is not None and not (self.folder / "completion.json").exists():
            with (self.folder / "cancel.request").open("ab"):
                pass

    def _finished(self, code):
        completion = _read_small(self.folder / "completion.json")
        if (completion.get("job_id") != self.job_id
                or completion.get("document_id") != self.document_id
                or completion.get("request_sha256") != self.request_sha256):
            raise ValueError("Completed task identity differs")
        state = completion.get("state")
        expected_code = {"complete": 0, "cancelled": 2, "failed": 1}.get(state)
        if expected_code is None or code != expected_code:
            raise ValueError("Task exit and completion state differ")
        if state == "complete":
            if (type(completion.get("exit_code")) is not int or completion["exit_code"] != 0
                    or completion.get("error") is not None
                    or (self.folder / "cancel.request").exists()
                    or not all(_sha(completion.get(k)) for k in ("result_sha256", "review_sha256"))
                    or not all((self.folder / name).is_file() for name in ("result.json", "review.json"))):
                raise ValueError("Completed result is incomplete or cancelled")
        self.status = state
        self.error = completion.get("error")

    def poll(self, context_token):
        if self._context is not None and context_token != self._context:
            try:
                if self._process is not None and self._process.poll() is None:
                    self._request_cancel()
            except Exception as exc:
                self.error = str(exc)
            finally:
                self._close()
                self._context = None
                self.status = "detached"
            return self.status
        if self._process is None:
            if self.status == "complete":
                try:
                    # Import is explicit and may happen long after the worker
                    # exited. Recheck its small terminal against our original
                    # identities, never trust a replaced directory's status.
                    self._finished(0)
                except Exception as exc:
                    self.status, self.error = "failed", str(exc)
            return self.status
        try:
            code = self._process.poll()
            if code is None:
                if self._cancel_at is not None and time.monotonic() - self._cancel_at >= CANCEL_GRACE_SECONDS:
                    self._close()
                    self.status = "cancelled"
                    self.error = "Host closed the owned process tree after cancellation grace"
                return self.status
            self._close()
            self._finished(code)
        except Exception as exc:
            self._close()
            self.status, self.error = "failed", str(exc)
        return self.status

    def cancel(self):
        if self._process is None:
            return self.status
        self.poll(self._context)
        if self._process is not None and self._cancel_at is None:
            self._request_cancel()
            self._cancel_at = time.monotonic()
            self.status = "cancelling"
        return self.status

    def shutdown(self):
        """Release handles before file load, disable or interpreter shutdown."""
        try:
            if self._process is not None and self._process.poll() is None:
                self._request_cancel()
        except Exception:
            # A read-only/deleted job directory must not prevent handle cleanup
            # during a Blender load or unregister callback.
            pass
        finally:
            try:
                self._close()
            finally:
                self.status, self.error = "idle", None
                self.folder = self.document_id = self.job_id = self.request_sha256 = None
                self.schema = self.project_root = None
                self._context = self._cancel_at = None
