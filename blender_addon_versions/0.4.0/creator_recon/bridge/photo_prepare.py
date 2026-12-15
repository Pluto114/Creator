"""Stdlib desktop preparation controller and fixed environment bootstrap."""

import hashlib
import json
import uuid
from pathlib import Path

from .owned_process import OwnedProcess

HELPER = "scripts/prepare_photo_from_host.py"


def _identity(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def _read_small(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("Preparation metadata exceeds 16 KiB")
    def reject(value):
        raise ValueError("Nonfinite preparation metadata: " + value)
    value = json.loads(raw, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("Preparation metadata must be an object")
    return value


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def host_sources():
    root = Path(__file__).resolve().parents[1]
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*.py"))}


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_desktop_sidecar(folder, project_root):
    path = Path(folder) / "desktop-preparation.json"
    if not path.exists():
        return
    value = _read_small(path)
    if (value.get("schema") != "creator-desktop-preparation-provenance-1"
            or value.get("request_sha256") != sha(Path(folder) / "request.json")
            or value.get("helper_sha256") != sha(Path(project_root) / HELPER)
            or value.get("host_sources") != host_sources()):
        raise ValueError("Desktop preparation provenance differs")


class DesktopOwnedProcess(OwnedProcess):
    """Only the known photo runner is redirected through a fixed bootstrap."""

    def __init__(self, args, *, cwd, log_path):
        args, root = list(args), Path(cwd).resolve()
        if len(args) == 7 and Path(args[2]).resolve() == root / "scripts/run_photo_job.py":
            if args[3] != "run" or args[5] != "--expected-sha":
                raise ValueError("Unexpected fixed photo runner arguments")
            verify_desktop_sidecar(args[4], root)
            args[2] = root / HELPER
        super().__init__(args, cwd=cwd, log_path=log_path)


class PrepareController:
    def __init__(self):
        self.status, self.error = "idle", None
        self.folder = self.task_folder = None
        self._process = self._context = self._request = self._request_sha = None

    @property
    def ready(self):
        return self.status == "complete" and self._context is not None

    def start(self, manifest, *, python, project_root, document_id, context_token, fraction=.005):
        if self._process is not None:
            raise ValueError("Preparation already owns a process")
        if not _identity(document_id) or context_token is None or fraction not in (.0025, .005):
            raise ValueError("Valid document, context and frozen scale are required")
        root, python, manifest = [Path(value) for value in (project_root, python, manifest)]
        if not all(path.is_absolute() for path in (root, python, manifest)):
            raise ValueError("Absolute project, Python and manifest paths required")
        root, python, manifest = [p.resolve() for p in (root, python, manifest)]
        if (not python.is_file() or not (root / HELPER).is_file() or not manifest.is_file()
                or not manifest.is_relative_to(root / "data/inputs")):
            raise ValueError("Configured helper/Python or permitted input manifest unavailable")
        operation = uuid.uuid4().hex
        self.folder = root / ".runtime/preparations" / operation
        self.task_folder = root / ".runtime/jobs" / ("workbench-" + operation)
        self.folder.mkdir(parents=True, exist_ok=False)
        self._request = dict(schema="creator-desktop-prepare-1", operation_id=operation,
            manifest=str(manifest), manifest_sha256=sha(manifest), destination=str(self.task_folder),
            document_id=document_id, fraction=fraction, helper_sha256=sha(root / HELPER),
            host_sources=host_sources())
        write(self.folder / "request.json", self._request)
        self._request_sha = sha(self.folder / "request.json")
        self._context, self.error = context_token, None
        try:
            self._process = OwnedProcess([python, "-B", root / HELPER, "prepare", self.folder,
                "--expected-sha", self._request_sha], cwd=root, log_path=self.folder / "worker.log")
        except Exception as error:
            self.status, self.error = "failed", str(error)
            raise
        self.status = "running"

    def _close(self):
        process, self._process = self._process, None
        if process is not None:
            process.close()

    def _cancel(self):
        if self.folder is not None:
            (self.folder / "cancel.request").touch(exist_ok=True)
        self._close()
        # Reserve even a not-yet-created destination. A cancelled operation can
        # never later publish an apparently fresh runnable task at this path.
        if self.task_folder is not None:
            self.task_folder.mkdir(parents=True, exist_ok=True)
            (self.task_folder / "cancel.request").touch(exist_ok=True)

    def poll(self, context_token):
        if self._context is not None and self._context != context_token:
            if self._process is not None:
                self._cancel()
            self._context, self.status = None, "detached"
            return self.status
        if self._process is None:
            return self.status
        try:
            code = self._process.poll()
            if code is None:
                return self.status
            self._close()
            terminal = _read_small(self.folder / "completion.json")
            if (terminal.get("schema") != "creator-desktop-prepared-1"
                    or terminal.get("operation_id") != self._request["operation_id"]
                    or terminal.get("document_id") != self._request["document_id"]
                    or terminal.get("preparation_sha256") != self._request_sha
                    or terminal.get("task_folder") != str(self.task_folder)):
                raise ValueError("Preparation terminal identity differs")
            state = terminal.get("state")
            if {"complete": 0, "failed": 1, "cancelled": 2}.get(state) != code:
                raise ValueError("Preparation exit and state differ")
            if state == "complete":
                host = _read_small(self.task_folder / "host-request.json")
                if ((self.folder / "cancel.request").exists() or (self.task_folder / "cancel.request").exists()
                        or host.get("schema") != "creator-photo-host-1"
                        or any(host.get(k) != terminal.get(k) for k in ("document_id", "job_id", "request_sha256"))
                        or sha(self.task_folder / "desktop-preparation.json") != terminal.get("sidecar_sha256")):
                    raise ValueError("Prepared task binding differs")
            self.status, self.error = state, terminal.get("error")
        except Exception as error:
            self._close()
            self.status, self.error = "failed", str(error)
        return self.status

    def cancel(self):
        if self._process is not None:
            self._cancel()
            self.status = "cancelled"
        return self.status

    def shutdown(self):
        if self._process is not None:
            self._cancel()
        self.__init__()
