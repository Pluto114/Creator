"""Read-only local delivery preflight; never extract, install, prepare, or infer."""

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

PYTHON_PROBE = r"""
import importlib.metadata as metadata
import importlib.util
import json
import sys
result = dict(python=list(sys.version_info[:3]), executable=sys.executable,
              pillow_available=importlib.util.find_spec('PIL') is not None)
try:
    result['pillow_version'] = metadata.version('Pillow')
    distribution = metadata.distribution('depth-anything-3')
    direct = json.loads(distribution.read_text('direct_url.json') or '{}')
    result['da3_commit'] = direct.get('vcs_info', {}).get('commit_id')
except (metadata.PackageNotFoundError, ValueError) as error:
    result['metadata_error'] = str(error)
print(json.dumps(result))
"""


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_name(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative path: " + repr(name))
    return name


def load_pinned(path, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha(path) != expected:
        raise ValueError("Pinned metadata SHA differs: " + str(path))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_archive(path, expected_sha, files):
    if sha(path) != expected_sha:
        raise ValueError("Pinned archive SHA differs: " + str(path))
    for name in files:
        relative_name(name)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for item in archive.infolist():
            relative_name(item.filename)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Archive symlink: " + item.filename)
        if len(names) != len({name.casefold() for name in names}):
            raise ValueError("Duplicate or case-colliding archive member")
        if set(names) != set(files):
            raise ValueError("Archive member inventory differs")
        if archive.testzip() is not None:
            raise ValueError("Archive CRC differs")
        total = 0
        for name, expected in files.items():
            with archive.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            size = archive.getinfo(name).file_size
            if actual != expected["sha256"] or ("bytes" in expected and size != expected["bytes"]):
                raise ValueError("Archive member SHA/size differs: " + name)
            total += size
    return dict(path=str(path), sha256=expected_sha, member_count=len(files), uncompressed_bytes=total)


def check_files(root, files):
    """Return every missing/changed/escaping file without changing the project."""
    root, problems = Path(root).resolve(), []
    for name, expected in files.items():
        relative_name(name)
        path = (root / name).resolve()
        code = None
        if not path.is_relative_to(root):
            code = "path_escape"
        elif not path.is_file():
            code = "missing"
        elif "bytes" in expected and path.stat().st_size != expected["bytes"]:
            code = "size_mismatch"
        elif sha(path) != expected["sha256"]:
            code = "sha_mismatch"
        if code:
            problems.append(dict(code=code, path=name))
    return problems


def probe_python(python, expected_commit):
    python = Path(python)
    if not python.is_absolute() or not python.is_file():
        return dict(state="failed", error="An existing absolute Python executable is required")
    try:
        process = subprocess.run([str(python), "-I", "-B", "-c", PYTHON_PROBE],
            capture_output=True, text=True, timeout=30, check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if process.returncode:
            return dict(state="failed", error="Fixed metadata probe exited nonzero", returncode=process.returncode)
        result = json.loads(process.stdout)
        result["state"] = "passed" if (result.get("python", [])[:2] == [3, 11]
            and result.get("pillow_available") is True and result.get("pillow_version")
            and result.get("da3_commit") == expected_commit) else "failed"
        return result
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return dict(state="failed", error=str(error))


def check_delivery(*, bundle, manifest, addon, addon_receipt, project_root, python,
                   bundle_sha256, manifest_sha256, addon_sha256, addon_receipt_sha256):
    report = dict(schema="creator-delivery-preflight-1", state="failed",
        scope="Local package/source/preparation prerequisites only; no model or second-machine validation",
        project_root=str(Path(project_root).resolve()), packages={}, issues=[],
        model_calls=0, gt_read=False, installs=0, network_calls=0)
    try:
        source = load_pinned(manifest, manifest_sha256)
        host = load_pinned(addon_receipt, addon_receipt_sha256)
        if source.get("schema") != "creator-workbench-reproduction-input-bundle-1":
            raise ValueError("Unsupported reproduction manifest")
        if host.get("schema") != "g3-workbench-addon-build-1":
            raise ValueError("Unsupported add-on receipt")
        if source["zip"]["sha256"] != bundle_sha256 or host["zip_sha256"] != addon_sha256:
            raise ValueError("Explicit archive hashes differ from pinned manifests")
        files = dict(source["files"])
        inner = source["internal_manifest_path"]
        if inner in files:
            raise ValueError("Internal manifest collides with payload")
        files[inner] = dict(sha256=source["internal_manifest_sha256"])
        report["packages"]["reproduction"] = check_archive(bundle, bundle_sha256, files)
        report["packages"]["addon"] = check_archive(addon, addon_sha256, host["files"])
        if (len(files) != source["zip"]["member_count"]
                or len(host["files"]) != host["member_count"]):
            raise ValueError("Declared member count differs")
        external = source["required_external_sources"]
        if (len(external) != source["required_external_source_count"]
                or len({item["path"] for item in external}) != len(external)):
            raise ValueError("External source inventory differs")
        for name, expected in [(item["path"], item) for item in external + source["model"]["files"]]:
            if name in files and files[name]["sha256"] != expected["sha256"]:
                raise ValueError("Conflicting file requirements: " + name)
            files[name] = expected
        report["issues"] = check_files(project_root, files)
        report["checked_project_file_count"] = len(files)
        report["external_source_count"] = len(external)
        report["model_files"] = [item["path"] for item in source["model"]["files"]]
        report["python"] = probe_python(python, source["model"]["upstream_commit"])
        if report["python"]["state"] != "passed":
            report["issues"].append(dict(code="python_prerequisite", path=str(python)))
        report["state"] = "passed" if not report["issues"] else "missing_or_incompatible_prerequisites"
        report["limits"] = [
            "Does not execute any script from the archives or create a task",
            "Python probe checks metadata and Pillow availability; it does not load DA3 or exercise GPU dependencies",
            "Archive and copied-source integrity cannot prove the external Python will execute those same source copies",
            "Passed preflight does not establish inference, Blender UI, second-machine, or reconstruction-quality success",
        ]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        report["issues"].append(dict(code="invalid_delivery", detail=str(error)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "manifest", "addon", "addon-receipt", "project-root", "python"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("bundle-sha256", "manifest-sha256", "addon-sha256", "addon-receipt-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--report", type=Path, help="Optional new report; existing files are never overwritten")
    args = vars(parser.parse_args())
    destination = args.pop("report")
    report = check_delivery(**args)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if destination:
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return 0 if report["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
