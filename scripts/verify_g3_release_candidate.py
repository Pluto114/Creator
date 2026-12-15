"""Run the release checks once, in order, without models or online installs.

Use a clean extracted source bundle locally. CI may use a clean checkout. The
first failed stage stops the run and its logs/remaining plan are retained.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

# Preserve the pre-release workflow order; expand each pattern alphabetically,
# retaining only the first occurrence of each test file. G3 extends coverage.
TEST_PATTERNS = """
test_native_diagnostics.py test_line_controls.py
test_common_readout*.py test_mixed*.py test_section_evidence.py
test_evidence_integration.py test_section_sampling_evidence.py test_sampling*.py
test_section_supported_evidence.py test_section_support_controls.py test_supported_integration.py
test_section_local_evidence.py test_ridge_local_evidence.py test_local_evidence_controls.py
test_local_integration.py test_section_context_evidence.py test_context_integration.py
test_ridge*sampling*.py test_bundle*.py test_ridge_bundle_evidence.py
test_ridge_plane_evidence.py test_consensus_integration.py test_ridge_fold_consensus.py
test_section_metric_grouping.py test_g1_base_support.py test_g1_object_pack.py
test_g1_object_rgb.py test_g1_object_point_patch.py test_g1_object_readout.py test_g1_object_robust_readout.py
test_single_axis_readout*.py test_robust_axis_readout*.py
test_fixture_single_axis_readout.py test_fixture_robust_axis_readout.py test_ci_unittest_runner.py
test_ci_temp_setup.py test_support_axis_readout*.py test_fixture_support_axis_readout.py
test_g1_object_support_readout.py test_independent_axis_readout*.py test_fixture_independent_axis_readout.py
test_g1_object_independent_readout.py test_guided_block_axis_readout*.py test_fixture_guided_block_axis_readout.py
test_g1_object_guided_block_readout.py test_context_block_axis_readout*.py test_fixture_context_block_axis_readout.py
test_g1_object_context_block_readout.py
test_rod_observations.py test_rod_evidence*.py test_rod_selected_boundary_patch.py
test_rod_foreground_axis_patch.py test_rod_width_boundary_patch.py test_rod_width_finite_patch.py
test_rod_junction_patch.py test_raster_band_readout.py test_camera_background.py
test_camera_all_view_validation.py test_camera_training_groups.py test_camera_training_audit.py
test_camera_native_sensitivity.py test_camera_envelope_challenges.py test_camera_evidence_challenges.py
test_rod_validation_evidence*.py test_section_model_diagnostic.py test_section_model_trainonly.py
test_heldout_view_pose.py test_heldout_view_oracle.py test_rod_heldout_views.py test_fixture*.py
test_rod_fixture*.py test_rod_camera_envelope*.py test_camera_bundle*.py test_camera_point_snapshot.py
test_heldout_metrics.py test_rod_geometry_audit.py test_rod_profile_controls.py test_rod_multiview*.py
test_rod_identity*.py test_rod_reference*.py test_rod_height*.py test_rod_candidate*.py
test_background_correspondences.py test_correspondence*.py test_track_image_controls.py
test_g3_photo_history.py test_g3_photo_prepare.py test_g3_delivery.py test_g3_*.py
""".split()
ADDONS = {
    "0.3.0": ("build_g3_photo_addon.py", "ffeeea8669bf3b10a5b7919371d03949d12a5f9b498821b2d5e2a2c121c1e656"),
    "0.4.0": ("build_g3_workbench_addon.py", "8a2fdd7cd9773c171461c9b4bd4fa38a5d9a08fbcba2f513d73b4f2664682b0b"),
}
EXCLUDED = {".git", ".runtime", ".local", ".pytest_cache", ".ruff_cache", "__pycache__", "dist", "build"}
PROCESS_TESTS = {"test_g3_offline_seed_job.py": "Windows descendant checks require psutil",
    "test_g2_acceptance_source_inventory.py": "Installed Torch pseudo-module inventory; no inference"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def source_files(root):
    for directory, directories, files in os.walk(root):
        directories[:] = sorted(name for name in directories if name not in EXCLUDED
            and not name.startswith(".venv") and name != "venv")
        for name in sorted(files):
            path = Path(directory) / name
            require(not path.is_symlink(), "Source symlink is not permitted: " + str(path))
            yield path


def inventory(root):
    return {path.relative_to(root).as_posix(): dict(sha256=sha(path), bytes=path.stat().st_size)
        for path in source_files(root)}


def verify_sources(root, members):
    for relative, value in members.items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and path.is_file()
            and sha(path) == value["sha256"] and path.stat().st_size == value["bytes"],
            "Source member differs: " + relative)


def expand_tests(root):
    result = []
    for pattern in TEST_PATTERNS:
        found = sorted((root / "tests").glob(pattern))
        require(found, "Test pattern matched no files: " + pattern)
        for path in found:
            if path.name not in result:
                result.append(path.name)
    for path in sorted((root / "tests").glob("test_*.py")):
        if path.name not in result:
            result.append(path.name)
    return result


def worker(action, root):
    if action == "ast":
        paths = [p for p in source_files(root) if p.suffix == ".py"]
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        print(json.dumps(dict(python_sources=len(paths))))
    elif action == "environment":
        found = {}
        for name in ("numpy", "PIL", "cv2", "scipy"):
            spec = importlib.util.find_spec(name)
            require(spec is not None, "Test dependency missing: " + name)
            found[name] = spec.origin
        for name, relative in (("creator_recon", "reconstruction/src"),
                ("creator_da3", "backends/da3/src"), ("creator_eval", "experiments/src")):
            spec = importlib.util.find_spec(name)
            require(spec is not None and Path(spec.origin).resolve().is_relative_to(root / relative),
                "Project import escapes tested snapshot: " + name)
            found[name] = spec.origin
        versions = {}
        for name in ("numpy", "Pillow", "scipy", "psutil", "pytest", "torch", "opencv-python", "opencv-python-headless"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        print(json.dumps(dict(python=sys.executable, origins=found, versions=versions), indent=2))


def make_environment(root, output):
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.update(PYTHONPATH=os.pathsep.join(str(root / rel) for rel in
        ("reconstruction/src", "backends/da3/src", "experiments/src")),
        PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
        TEMP=str(output / "tmp"), TMP=str(output / "tmp"), TMPDIR=str(output / "tmp"),
        RUFF_CACHE_DIR=str(output / "ruff-cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PIP_NO_INDEX="1", UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never")
    return env


def stages(args, root, output, tests):
    python, tools_python = str(args.python.resolve()), str(args.tools_python.resolve())
    process_python = str((args.process_test_python or args.python).resolve())
    script = str(root / "scripts/verify_g3_release_candidate.py")
    result = [dict(id="test-environment", command=[python, "-B", script, "--worker", "environment", "--root", str(root)]),
        dict(id="ruff", command=[tools_python, "-B", "-m", "ruff", "check", "."]),
        dict(id="all-source-ast", command=[tools_python, "-B", script, "--worker", "ast", "--root", str(root)]),
        dict(id="scaffold-three-clis", command=[tools_python, "-B", "scripts/check_scaffold.py"]),
        dict(id="core-pytest", command=[python, "-B", "-m", "pytest", "reconstruction/tests", "-x",
            "-p", "no:cacheprovider", "--junitxml", str(output / "core-pytest.xml")])]
    if process_python != python:
        result.insert(1, dict(id="process-test-environment", command=[process_python, "-B", script,
            "--worker", "environment", "--root", str(root)]))
    result += [dict(id="unittest-" + name.removesuffix(".py"),
        interpreter_reason=PROCESS_TESTS.get(name, "Main test environment"),
        command=[process_python if name in PROCESS_TESTS else python, "-B", "-m", "unittest",
            "discover", "-s", "tests", "-p", name, "-v", "-f"]) for name in tests]
    for version, (builder, checksum) in ADDONS.items():
        path = output / "artifacts" / ("creator_recon-" + version + ".zip")
        result.append(dict(id="addon-" + version, command=[tools_python, "-B", "scripts/" + builder,
            "--examples", "examples/acceptance", "--output", str(path)], artifact=str(path), expected_sha256=checksum))
    for project in ("reconstruction", "backends/da3", "experiments"):
        destination = output / "artifacts" / project
        if args.uv:
            command = [str(args.uv.resolve()), "build", "--offline", "--no-python-downloads", "--no-sources",
                "--python", tools_python, "--cache-dir", str(args.uv_cache.resolve()),
                "--out-dir", str(destination), "--no-create-gitignore", "--verbose", project]
        else:
            command = [tools_python, "-B", "-m", "build", "--no-isolation", "--outdir", str(destination), project]
        result.append(dict(id="python-build-" + project.replace("/", "-"), command=command))
    return result


def run(args):
    root, output = args.root.resolve(), args.output.resolve()
    require(not output.exists(), "Use a new check output directory; never overwrite a failed run")
    require(not any((root / name).exists() for name in ("data", "models", ".runtime")),
        "Use a clean source snapshot or checkout without data, models or existing .runtime")
    require(not args.uv or args.uv_cache is not None, "--uv requires an explicit --uv-cache")
    members = inventory(root)
    source_id = hashlib.sha256(json.dumps(members, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest_sha = None
    if args.source_manifest:
        manifest = read(args.source_manifest)
        verify_sources(root, manifest["files"])
        require(members == manifest["files"], "Extracted source inventory differs from source manifest")
        source_id, manifest_sha = manifest["source_id"], sha(args.source_manifest)
    tests = expand_tests(root)
    output.mkdir(parents=True)
    for name in ("logs", "tmp", "artifacts"):
        (output / name).mkdir()
    # Several existing contracts create analytic fixtures here. No historical
    # runtime tree is copied or consulted.
    (root / ".runtime").mkdir(exist_ok=True)
    plan = stages(args, root, output, tests)
    write(output / "plan.json", dict(source_id=source_id, source_manifest_sha256=manifest_sha,
        patterns=TEST_PATTERNS, test_files=tests, stages=plan))
    write(output / "source-inventory.json", members)
    receipt = dict(schema="creator-release-ci-1", passed=False, source_id=source_id,
        source_manifest_sha256=manifest_sha, root=str(root), output=str(output), stages=[],
        remaining_stage_ids=[stage["id"] for stage in plan], environments=dict(python=str(args.python.resolve()),
            process_test_python=str((args.process_test_python or args.python).resolve()),
            process_test_files=PROCESS_TESTS, tools_python=str(args.tools_python.resolve()),
            uv=str(args.uv.resolve()) if args.uv else None, uv_cache=str(args.uv_cache.resolve()) if args.uv else None,
            build_mode="uv-offline-cached-isolation" if args.uv else "build-no-isolation"),
        validation_kind="automated_local_or_ci", manual_user_experience=False, second_machine_validation=False,
        model_calls=0, historical_data_present=False, downloads_enabled=False, offline=True,
        machine_id=sys.platform + "-" + hashlib.sha256(platform.node().encode()).hexdigest()[:16])
    started = time.perf_counter()
    environment = make_environment(root, output)
    try:
        for index, stage in enumerate(plan):
            item = dict(stage, passed=False, exit_code=None, test_count=None)
            log = output / "logs" / (f"{index:03d}-" + stage["id"] + ".log")
            item["log"] = log.relative_to(output).as_posix()
            before = time.perf_counter()
            print("RELEASE_CHECK_START", stage["id"], flush=True)
            try:
                with log.open("x", encoding="utf-8") as stream:
                    process = subprocess.run(stage["command"], cwd=root, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, timeout=args.stage_timeout,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
                item["exit_code"] = process.returncode
                content = log.read_text(encoding="utf-8", errors="replace")
                counts = re.findall(r"^Ran (\d+) tests? in", content, re.MULTILINE)
                if counts:
                    item["test_count"] = int(counts[-1])
                if stage["id"] == "core-pytest" and (output / "core-pytest.xml").is_file():
                    suites = ET.parse(output / "core-pytest.xml").getroot()
                    item["test_count"] = sum(int(suite.get("tests", 0)) for suite in suites.iter("testsuite"))
                require(process.returncode == 0, "Stage exited " + str(process.returncode))
                if "artifact" in stage:
                    item["actual_sha256"] = sha(stage["artifact"])
                    require(item["actual_sha256"] == stage["expected_sha256"], "Frozen add-on SHA differs")
                item["passed"] = True
            except Exception as error:
                item["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
            item.update(duration_seconds=time.perf_counter()-before, log_sha256=sha(log) if log.exists() else None)
            receipt["stages"].append(item)
            receipt["remaining_stage_ids"] = [pending["id"] for pending in plan[index+1:]]
            write(output / "logs" / (f"{index:03d}-" + stage["id"] + ".json"), item)
            print("RELEASE_CHECK_END", stage["id"], "passed=" + str(item["passed"]), flush=True)
            if not item["passed"]:
                break
        verify_sources(root, members)
        receipt["source_members_unchanged"] = True
        receipt["passed"] = not receipt["remaining_stage_ids"] and all(item["passed"] for item in receipt["stages"])
    except Exception as error:
        receipt["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    receipt.update(duration_seconds=time.perf_counter()-started, suite_completed=receipt["passed"],
        total_test_count=sum(item["test_count"] or 0 for item in receipt["stages"]),
        artifacts=[dict(path=path.relative_to(output).as_posix(), bytes=path.stat().st_size, sha256=sha(path))
            for path in sorted((output / "artifacts").rglob("*")) if path.is_file()])
    write(output / "receipt.json", receipt)
    print(json.dumps(dict(passed=receipt["passed"], receipt=str(output / "receipt.json"),
        sha256=sha(output / "receipt.json"), completed_stages=len(receipt["stages"]),
        remaining_stages=len(receipt["remaining_stage_ids"]), tests=receipt["total_test_count"])))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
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
    parser.add_argument("--worker", choices=("ast", "environment"))
    options = parser.parse_args()
    if options.worker:
        worker(options.worker, options.root.resolve())
    else:
        require(options.output is not None, "--output is required")
        raise SystemExit(run(options))
