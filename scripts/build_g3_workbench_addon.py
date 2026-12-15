"""Build the isolated 0.4.0 workbench host; preserve frozen 0.3.0 sources."""

import argparse
import ast
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "blender_addon_versions/0.4.0/creator_recon"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(examples, output):
    examples, output = Path(examples).resolve(), Path(output).resolve()
    receipt_path = output.with_suffix(".build.json")
    if output.exists() or receipt_path.exists():
        raise ValueError("Use a new delivery destination; existing releases are immutable")
    spec = importlib.util.spec_from_file_location("acceptance_catalog", SOURCE / "bridge/catalog.py")
    catalog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(catalog)
    inventory = catalog.load_catalog(examples)
    files = {}
    for path in sorted(SOURCE.rglob("*.py")):
        if path.is_symlink() or not path.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError("Add-on source escapes its directory")
        raw = path.read_bytes()
        ast.parse(raw.decode("utf-8"), filename=str(path))
        files["creator_recon/" + path.relative_to(SOURCE).as_posix()] = raw
    files["creator_recon/examples/catalog.json"] = (examples / "catalog.json").read_bytes()
    for entry in inventory["entries"]:
        raw = (examples / entry["path"]).read_bytes()
        if sha(raw) != entry["sha256"]:
            raise ValueError("Example differs from its catalog: " + entry["id"])
        files["creator_recon/examples/" + entry["path"]] = raw
    if "creator_recon/__init__.py" not in files or not inventory["entries"]:
        raise ValueError("Missing add-on entry or examples")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            member = zipfile.ZipInfo(name, date_time=(2026, 11, 11, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o644 << 16
            archive.writestr(member, files[name])
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(files):
            raise ValueError("ZIP inventory or integrity differs")
    receipt = dict(schema="g3-workbench-addon-build-1", output=str(output), zip_sha256=sha(output.read_bytes()),
        zip_bytes=output.stat().st_size, member_count=len(files), example_count=len(inventory["entries"]),
        files={name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(files.items())},
        scope="Manifest preparation, editable candidate copies and research tasks; external runtime and local models required",
        old_release_overwritten=False, new_model_calls=0, new_score_calls=0)
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return {key: receipt[key] for key in ("output", "zip_sha256", "zip_bytes", "member_count", "example_count")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.examples, args.output), ensure_ascii=False))

