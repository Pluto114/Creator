"""Full release checks with the installed DA3 CPU-preprocessor test boundary.

The failed first candidate and its runner remain unchanged. No earlier passed
stages are inherited: this entry point executes the entire plan again.
"""

import argparse
import base64
import hashlib
import importlib.metadata
import inspect
import json
import sys
from pathlib import Path

import verify_g3_release_candidate as original

ORIGINAL_SHA256 = "b60ebd5e8d4ecb236cac3be480fe4e11c94941480cd6172aa8dd0811dc1504c9"
DA3_VERSION = "0.0.0"
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
DA3_REPOSITORY = "https://github.com/ByteDance-Seed/Depth-Anything-3.git"
_original_stages = original.stages


def check_da3(root):
    """Check installed metadata and CPU preprocessing source; load no model."""
    lock = original.read(root / "configs/models.lock.json")
    distribution = importlib.metadata.distribution("depth-anything-3")
    direct = json.loads(distribution.read_text("direct_url.json"))
    original.require(distribution.version == DA3_VERSION and lock["upstream_commit"] == DA3_COMMIT
        and direct.get("url") == DA3_REPOSITORY
        and direct.get("vcs_info", {}).get("commit_id") == DA3_COMMIT,
        "Installed DA3 version, origin or pinned commit differs")
    from depth_anything_3.utils.io.input_processor import InputProcessor

    relative = "depth_anything_3/utils/io/input_processor.py"
    path = Path(inspect.getfile(InputProcessor)).resolve()
    original.require(path == Path(distribution.locate_file(relative)).resolve(),
        "InputProcessor is not from the pinned installed distribution")
    record = next((item for item in distribution.files if item.as_posix() == relative), None)
    checksum = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode().rstrip("=")
    original.require(record is not None and record.hash is not None and record.hash.mode == "sha256"
        and record.hash.value == checksum and record.size == path.stat().st_size,
        "Installed InputProcessor differs from its package RECORD")
    print(json.dumps(dict(python=sys.executable, da3_version=distribution.version,
        da3_commit=DA3_COMMIT, repository=DA3_REPOSITORY, input_processor=str(path),
        input_processor_sha256=original.sha(path),
        dependency_versions={name: importlib.metadata.version(name) for name in
            ("torch", "torchvision", "imageio", "tqdm", "numpy", "Pillow")},
        model_calls=0, weight_files_opened=False, check="Installed CPU preprocessor provenance"), indent=2))


def stages(args, root, output, tests):
    result = _original_stages(args, root, output, tests)
    script = str(root / "scripts/verify_g3_release_candidate_v2.py")
    process_python = str((args.process_test_python or args.python).resolve())
    result.insert(0, dict(id="snapshot-fixture-directories", command=[str(args.tools_python.resolve()),
        "-B", script, "--worker", "fixture-directories", "--root", str(root)]))
    result.insert(1, dict(id="installed-da3-cpu-preprocessor", command=[process_python, "-B", script,
        "--worker", "da3-environment", "--root", str(root)]))
    return result


def main():
    original.require(original.sha(original.__file__) == ORIGINAL_SHA256, "Frozen v1 runner differs")
    original.PROCESS_TESTS = {**original.PROCESS_TESTS,
        "test_g2_acceptance_756_runner.py": "Installed DA3 CPU InputProcessor and camera adapter; no model inference"}
    original.stages = stages
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--tools-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--process-test-python", type=Path)
    parser.add_argument("--uv", type=Path)
    parser.add_argument("--uv-cache", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--stage-timeout", type=float, default=300)
    parser.add_argument("--worker", choices=("fixture-directories", "da3-environment"))
    args = parser.parse_args()
    if args.worker == "fixture-directories":
        # Existing tests use a project-relative parent for their own temporary
        # synthetic fixtures. Create it only in this clean candidate snapshot.
        folder = args.root.resolve() / ".local/tmp"
        original.require(not folder.exists(), "Use a clean snapshot; fixture temp parent already exists")
        folder.mkdir(parents=True)
        print(json.dumps(dict(fixture_temp=str(folder), copied_history=False)))
        return 0
    if args.worker == "da3-environment":
        check_da3(args.root.resolve())
        return 0
    original.require(args.output is not None, "--output is required")
    return original.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
