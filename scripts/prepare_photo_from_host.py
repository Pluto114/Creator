"""Fixed desktop launch boundary for preparing/running existing photo jobs.

This helper sets process-local project caches without PowerShell or downloads.
Its provenance is an outer host receipt, not an extension of the frozen worker.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATHS = {
    "UV_CACHE_DIR": ".local/uv-cache", "UV_PYTHON_INSTALL_DIR": ".local/python",
    "PIP_CACHE_DIR": ".local/pip-cache", "TEMP": ".local/tmp", "TMP": ".local/tmp",
    "HF_HOME": "models/huggingface", "HF_HUB_CACHE": "models/huggingface/hub",
    "TORCH_HOME": "models/torch", "TORCH_EXTENSIONS_DIR": ".local/torch-extensions",
    "CUDA_CACHE_PATH": ".local/cuda-cache", "TRITON_CACHE_DIR": ".local/triton-cache",
    "XDG_CACHE_HOME": ".local/cache", "MPLCONFIGDIR": ".local/matplotlib",
    "IMAGEIO_USERDIR": ".local/imageio", "IPYTHONDIR": ".local/ipython",
    "JUPYTER_CONFIG_DIR": ".local/jupyter", "PRE_COMMIT_HOME": ".local/pre-commit",
    "NUMBA_CACHE_DIR": ".local/numba-cache",
}


def configure_environment(root=ROOT):
    root = Path(root).resolve()
    for key, relative in CACHE_PATHS.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Cache directory escapes project")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(UV_HTTP_TIMEOUT="600", HF_HUB_DISABLE_TELEMETRY="1",
        UV_LINK_MODE="hardlink", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    tools = str(root / ".venv-tools/Scripts")
    if tools not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = tools + os.pathsep + os.environ.get("PATH", "")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("Desktop request exceeds 16 KiB")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Desktop metadata must be an object")
    return result


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(operation, expected_sha):
    operation = Path(operation).resolve()
    if not operation.is_relative_to(ROOT / ".runtime/preparations"):
        raise ValueError("Preparation must use the fixed project directory")
    request_path = operation / "request.json"
    if sha(request_path) != expected_sha:
        raise ValueError("Desktop preparation request changed")
    request = read(request_path)
    if (request.get("schema") != "creator-desktop-prepare-1"
            or request.get("helper_sha256") != sha(__file__)):
        raise ValueError("Unsupported or changed desktop preparation helper")
    manifest, destination = [Path(request[key]).resolve() for key in ("manifest", "destination")]
    if (not manifest.is_relative_to(ROOT / "data/inputs")
            or not destination.is_relative_to(ROOT / ".runtime/jobs")
            or sha(manifest) != request["manifest_sha256"]):
        raise ValueError("Desktop manifest or destination binding differs")
    terminal = dict(schema="creator-desktop-prepared-1", operation_id=request["operation_id"],
        document_id=request["document_id"], preparation_sha256=expected_sha,
        task_folder=str(destination), state="failed", error=None)
    code = 1
    try:
        if (operation / "cancel.request").exists():
            raise InterruptedError("Preparation cancelled")
        from prepare_photo_job import prepare as prepare_existing
        prepared = prepare_existing(destination, manifest=manifest,
            document_id=request["document_id"], fraction=request["fraction"])
        if (operation / "cancel.request").exists():
            (destination / "cancel.request").touch(exist_ok=True)
            raise InterruptedError("Preparation cancelled")
        sidecar = dict(schema="creator-desktop-preparation-provenance-1",
            operation_id=request["operation_id"], preparation_sha256=expected_sha,
            document_id=request["document_id"], job_id=prepared["job_id"],
            request_sha256=sha(destination / "request.json"),
            helper_sha256=request["helper_sha256"], host_sources=request["host_sources"],
            manifest_sha256=request["manifest_sha256"],
            boundary="Outer desktop helper/host checks; frozen photo worker does not read this sidecar")
        write(destination / "desktop-preparation.json", sidecar)
        terminal.update(state="complete", job_id=prepared["job_id"],
            request_sha256=sidecar["request_sha256"], sidecar_sha256=sha(destination / "desktop-preparation.json"))
        code = 0
    except InterruptedError as error:
        terminal.update(state="cancelled", error=str(error))
        code = 2
    except Exception as error:
        terminal["error"] = repr(error)
    write(operation / "completion.json", terminal)
    return code


def run(folder, expected_sha):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(ROOT / ".runtime/jobs") or sha(folder / "request.json") != expected_sha:
        raise ValueError("Desktop computation request binding differs")
    if any((folder / name).exists() for name in ("started.json", "completion.json", "cancel.request", "desktop-launch.json")):
        raise ValueError("Task has already started or was cancelled; use a new task")
    sidecar_path = folder / "desktop-preparation.json"
    sidecar = read(sidecar_path) if sidecar_path.exists() else None
    if sidecar is not None and (sidecar.get("request_sha256") != expected_sha
            or sidecar.get("helper_sha256") != sha(__file__)):
        raise ValueError("Desktop helper changed since preparation")
    write(folder / "desktop-launch.json", dict(schema="creator-desktop-launch-1",
        request_sha256=expected_sha, helper_sha256=sha(__file__),
        sidecar_sha256=sha(sidecar_path) if sidecar is not None else None,
        caches={key: os.environ[key] for key in CACHE_PATHS},
        boundary="Outer launcher; unchanged fixed photo runner verifies its own request and sources"))
    from run_photo_job import supervise
    return supervise(folder, expected_sha=expected_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected-sha", required=True)
    args = parser.parse_args()
    configure_environment()
    raise SystemExit(prepare(args.folder, args.expected_sha) if args.stage == "prepare"
        else run(args.folder, args.expected_sha))
