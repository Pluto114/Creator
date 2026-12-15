"""Build/verify a local allowlisted source review ZIP; never stage or publish."""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

SCHEMA = "creator-source-review-bundle-1"
MAX_FILE_BYTES = 4 * 1024 * 1024
ROOT_FILES = {"README.md", ".editorconfig", ".gitattributes", ".gitignore", ".python-version", "ruff.toml"}
COMPONENTS = ("reconstruction", "backends/da3", "experiments")
TREES = {
    "scripts": {".py", ".ps1"}, "tests": {".py", ".json", ".md"},
    "configs": {".json"}, "schemas": {".json", ".md"},
    ".github/workflows": {".yml", ".yaml"}, "blender_addon": {".py", ".md"},
    "blender_addon_versions/0.4.0": {".py", ".md"}, "docs": {".md"},
}
BLOCKED_DIRS = {".git", "data", "models", ".runtime", ".local", ".validation", ".idea", ".vscode",
    "venv", "env", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "build", "dist",
    "runs", "cache", "node_modules", "results", "eval_gt", "evaluation"}
BLOCKED_FILES = {"credentials.json", "secrets.json", "token.json", "id_rsa", "id_ed25519", "auth.json"}
SHOWCASE = {"comparison.png", "comparison.svg", "plantstand01-view00.png", "README.md"}
REQUIRED = {".github/workflows/ci.yml", "scripts/build_g3_photo_addon.py", "scripts/build_g3_workbench_addon.py",
    "blender_addon/creator_recon/__init__.py", "blender_addon_versions/0.4.0/creator_recon/__init__.py",
    "examples/acceptance/catalog.json", "README.md", "ruff.toml"}
for _component in COMPONENTS:
    REQUIRED.update(f"{_component}/{name}" for name in ("pyproject.toml", "uv.lock", "README.md"))
    TREES[f"{_component}/src"] = {".py"}
    TREES[f"{_component}/tests"] = {".py", ".json", ".md"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def source_id(files):
    return hashlib.sha256(canonical(files)).hexdigest()


def relative(name):
    if (not isinstance(name, str) or not name or ":" in name or "\\" in name
            or PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("Unsafe relative path: " + repr(name))
    return name


def checked_path(root, name):
    path = root / relative(name)
    # Windows junctions/reparse points can also redirect a directory inside root.
    current = path
    while current != root:
        if current.is_symlink() or (current.exists() and getattr(current.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("Source link/reparse point is not permitted: " + name)
        current = current.parent
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Source escapes project: " + name)
    return path


def blocked_name(name):
    lower = name.lower()
    return (lower in BLOCKED_FILES or lower.startswith(".env") or lower.endswith((".pem", ".key")))


def collect(root):
    """Inventory explicit source trees; never descend into environments or results."""
    root, files, excluded = Path(root).resolve(), {}, {}

    def exclude(name, reason):
        excluded[name] = reason

    def add(name):
        path = checked_path(root, name)
        if blocked_name(path.name):
            exclude(name, "credential-like filename rejected without reading")
            return
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("Allowlisted source exceeds 4 MiB: " + name)
        files[name] = dict(sha256=sha(path), bytes=path.stat().st_size)

    for item in root.iterdir():
        name = item.name
        if item.is_file() and name in ROOT_FILES:
            add(name)
        elif name not in {PurePosixPath(tree).parts[0] for tree in TREES} | {"examples", "backends"}:
            exclude(name + ("/" if item.is_dir() else ""), "outside explicit source allowlist; not traversed")
    for parent, allowed in {".github": {"workflows"}, "backends": {"da3"},
            "blender_addon_versions": {"0.4.0"}, "examples": {"acceptance"}}.items():
        folder = root / parent
        if folder.exists():
            checked_path(root, parent)
            for item in folder.iterdir():
                if item.name not in allowed:
                    exclude(item.relative_to(root).as_posix() + ("/" if item.is_dir() else ""),
                        "outside explicit source subtree; not traversed")
    for component in COMPONENTS:
        for name in ("pyproject.toml", "uv.lock", "README.md"):
            path = root / component / name
            if path.is_file():
                add(path.relative_to(root).as_posix())
        folder = root / component
        if folder.is_dir():
            for item in folder.iterdir():
                if item.name not in ("src", "tests", "pyproject.toml", "uv.lock", "README.md"):
                    exclude(item.relative_to(root).as_posix() + ("/" if item.is_dir() else ""), "outside package source allowlist; not traversed")
    for tree, suffixes in TREES.items():
        base = root / tree
        if not base.exists():
            continue
        checked_path(root, tree)
        for directory, directories, names in os.walk(base, followlinks=False):
            folder = Path(directory)
            keep = []
            for name in sorted(directories):
                path = folder / name
                rel = path.relative_to(root).as_posix()
                if name.lower() in BLOCKED_DIRS or name.lower().startswith(".venv") or name.endswith(".egg-info"):
                    exclude(rel + "/", "environment/cache/data/results directory; not traversed")
                else:
                    checked_path(root, rel)
                    keep.append(name)
            directories[:] = keep
            for name in sorted(names):
                path = folder / name
                rel = path.relative_to(root).as_posix()
                if path.suffix.lower() in suffixes or rel == "configs/README.md":
                    add(rel)
                elif folder == root / "docs/assets/showcase" and name in SHOWCASE:
                    add(rel)
                else:
                    exclude(rel, "extension/file outside explicit source allowlist; not read")
    catalog_path = root / "examples/acceptance/catalog.json"
    if catalog_path.is_file():
        add("examples/acceptance/catalog.json")
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog.get("schema") != "creator-acceptance-catalog-1":
            raise ValueError("Unsupported example catalog")
        allowed = {"catalog.json", "README.md"}
        for item in catalog["entries"]:
            name = relative(item["path"])
            if "/" in name or not name.endswith(".review.json") or name in allowed:
                raise ValueError("Unexpected/duplicate catalog example")
            allowed.add(name)
            add("examples/acceptance/" + name)
            if files["examples/acceptance/" + name]["sha256"] != item["sha256"]:
                raise ValueError("Catalog example changed: " + name)
        if (catalog_path.parent / "README.md").is_file():
            add("examples/acceptance/README.md")
        for item in catalog_path.parent.iterdir():
            if item.name not in allowed:
                exclude(item.relative_to(root).as_posix(), "not declared by acceptance catalog; not read")
    if len(files) != len({name.casefold() for name in files}):
        raise ValueError("Case-colliding source paths")
    return dict(sorted(files.items())), dict(sorted(excluded.items()))


def git_snapshot(root):
    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
            timeout=30, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        return result.stdout.decode("utf-8")
    head = git("rev-parse", "HEAD").strip()
    parts = iter(git("status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0"))
    entries = []
    for record in parts:
        if not record:
            continue
        value = dict(status=record[:2], path=record[3:])
        if "R" in record[:2] or "C" in record[:2]:
            value["original_path"] = next(parts)
        entries.append(value)
    return dict(head=head, entries=entries, action="Read only; no staging or commit")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def check_tree(root, files):
    issues = []
    root = Path(root).resolve()
    for name, record in files.items():
        path = checked_path(root, name)
        if not path.is_file():
            issues.append(dict(path=name, issue="missing"))
        elif path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            issues.append(dict(path=name, issue="changed"))
    return issues


def verify_archive(archive, files):
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        if len(names) != len({name.casefold() for name in names}) or set(names) != set(files):
            raise ValueError("Archive inventory differs or duplicates members")
        for item in package.infolist():
            relative(item.filename)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Archive symlink")
        if package.testzip() is not None:
            raise ValueError("Archive CRC failure")
        for name, record in files.items():
            with package.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != record["sha256"] or package.getinfo(name).file_size != record["bytes"]:
                raise ValueError("Archive content differs: " + name)


def build(root, output_dir, expected_head):
    root, output = Path(root).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Use a new immutable output directory")
    before = git_snapshot(root)
    if before["head"] != expected_head:
        raise ValueError("Git HEAD differs from the approved baseline")
    files, exclusions = collect(root)
    missing = sorted(REQUIRED - files.keys())
    if missing:
        raise ValueError("Missing required source files: " + ", ".join(missing))
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "source-review.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for name, record in files.items():
            data = checked_path(root, name).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Source changed during build: " + name)
            info = zipfile.ZipInfo(name, (2026, 11, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            package.writestr(info, data)
    verify_archive(archive, files)
    after_files, _ = collect(root)
    if after_files != files or git_snapshot(root)["head"] != expected_head:
        raise ValueError("Source inventory/content or HEAD changed during build")
    write_json(output / "source-review.exclusions.json", dict(schema="creator-source-exclusions-1",
        policy="Excluded directories are not traversed; unknown files are omitted, never inferred as dependencies",
        max_file_bytes=MAX_FILE_BYTES, excluded=exclusions,
        limits=["No GT/model/runtime payload; approved small acceptance reviews and showcase figures only",
            "Source-only tests may refer to excluded historical data; CI determines actual executable closure"]))
    write_json(output / "source-review.git-status.json", before)

    def artifact(path):
        return dict(path=path.name, sha256=sha(path), bytes=path.stat().st_size)

    manifest = dict(schema=SCHEMA, source_id=source_id(files), baseline_head=expected_head,
        provisional=False, files=files, payload_file_count=len(files),
        payload_bytes=sum(record["bytes"] for record in files.values()),
        archive=dict(**artifact(archive), member_count=len(files)),
        exclusions=artifact(output / "source-review.exclusions.json"),
        git_status=artifact(output / "source-review.git-status.json"),
        scope="Local complete allowlisted source/CI review candidate; not an installed runtime",
        review_only=True, publication_authorized=False, ci_validated=False,
        policy=dict(trees={name: sorted(suffixes) for name, suffixes in TREES.items()},
            root_files=sorted(ROOT_FILES), explicit_files=["configs/README.md"],
            showcase_files=sorted(SHOWCASE), max_file_bytes=MAX_FILE_BYTES),
        external_requirements=["Pinned Python packages/build backend and CI toolchain",
            "For photo computation only: separate replay inputs, 93 DA3 bound sources and model weights",
            "Independent CI receipt for this exact source_id/manifest; human/licensing/publication approval"])
    write_json(output / "source-review.manifest.json", manifest)
    return dict(source_id=manifest["source_id"], archive=manifest["archive"],
        manifest=artifact(output / "source-review.manifest.json"), excluded_count=len(exclusions))


def verify(manifest, manifest_sha256, archive, source_root, compare_root=None):
    if sha(manifest) != manifest_sha256:
        raise ValueError("Manifest SHA differs")
    record = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or source_id(record["files"]) != record["source_id"]:
        raise ValueError("Manifest/source identity differs")
    if sha(archive) != record["archive"]["sha256"]:
        raise ValueError("Archive SHA differs")
    verify_archive(archive, record["files"])
    for name in ("exclusions", "git_status"):
        companion = checked_path(Path(manifest).resolve().parent, record[name]["path"])
        if sha(companion) != record[name]["sha256"] or companion.stat().st_size != record[name]["bytes"]:
            raise ValueError("Companion metadata differs: " + name)
    issues = check_tree(source_root, record["files"])
    if compare_root:
        issues += [dict(**item, root="comparison") for item in check_tree(compare_root, record["files"])]
    return dict(passed=not issues, source_id=record["source_id"],
        source_manifest_sha256=manifest_sha256, checked_files=len(record["files"]), issues=issues,
        limit="Byte and inventory verification only; clean-directory CI is needed to test hidden runtime dependencies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("build")
    create.add_argument("--root", type=Path, required=True)
    create.add_argument("--output-dir", type=Path, required=True)
    create.add_argument("--expected-head", required=True)
    validate = commands.add_parser("verify")
    for name in ("manifest", "archive", "source-root"):
        validate.add_argument("--" + name, type=Path, required=True)
    validate.add_argument("--manifest-sha256", required=True)
    validate.add_argument("--compare-root", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    result = build(**args) if action == "build" else verify(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
