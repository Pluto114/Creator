"""Keep the original Torch inventory assertions with an explicit layout fixture.

Only DA3 enumeration paths are mirrored. Actual installed Torch runtime module
identities are not mocked. The synthetic diagnostic placeholder is not a copy
of, or evidence for, the original historical diagnostic source.
"""

import argparse
import base64
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import verify_g3_release_candidate_v2 as previous

original = previous.original
_previous_stages = previous.stages
_original_write = original.write
PREVIOUS_SHA256 = "8de22fa9fa54a09b1f41ce95dbfc2ab27625b3499908b7e62a5b4c63f3a9b161"
INVENTORY_TEST = "test_g2_acceptance_source_inventory.py"


def write_with_outcomes(path, value):
    if value.get("schema") == "creator-release-ci-1":
        totals = dict(tests_reported=0, skipped=0, expected_failures=0,
            unexpected_successes=0, failures=0, errors=0, successful=0)
        for stage in value["stages"]:
            if stage.get("test_count") is None:
                continue
            counts = dict(tests_reported=stage["test_count"], skipped=0, expected_failures=0,
                unexpected_successes=0, failures=0, errors=0)
            if stage["id"] == "core-pytest":
                tree = ET.parse(Path(value["output"]) / "core-pytest.xml").getroot()
                for suite in tree.iter("testsuite"):
                    for key in ("skipped", "failures", "errors"):
                        counts[key] += int(suite.get(key, 0))
                counts["expected_failures"] = sum(item.get("type") == "pytest.xfail" for item in tree.iter("skipped"))
                counts["skipped"] -= counts["expected_failures"]
            else:
                text = (Path(value["output"]) / stage["log"]).read_text(encoding="utf-8", errors="replace")
                terminal = next((line for line in reversed(text.splitlines())
                    if line.startswith(("OK", "FAILED"))), "")
                for key in ("skipped", "expected_failures", "unexpected_successes", "failures", "errors"):
                    match = re.search(r"(?:^|[(,])\s*" + re.escape(key.replace("_", " ")) + r"=(\d+)", terminal)
                    if match:
                        counts[key] = int(match[1])
            counts["successful"] = counts["tests_reported"] - sum(counts[key] for key in
                ("skipped", "expected_failures", "unexpected_successes", "failures", "errors"))
            stage["test_outcomes"] = counts
            for key in totals:
                totals[key] += counts[key]
        value["test_outcomes"] = totals
    _original_write(path, value)


def inventory_fixture(root, receipt_path):
    previous.check_da3(root)
    distribution = importlib.metadata.distribution("depth-anything-3")
    spec = importlib.util.find_spec("depth_anything_3")
    original.require(spec is not None and len(spec.submodule_search_locations) == 1,
        "Expected one installed DA3 namespace location")
    installed = Path(spec.submodule_search_locations[0]).resolve()
    fixture = root / ".runtime/source-inventory-fixture"
    namespace = fixture / "depth_anything_3"
    placeholder = root / ".runtime/diagnostics/g2-acceptance-replay-runner-20261109-001/test_runner_contract.py"
    original.require(not fixture.exists() and not placeholder.exists(), "Use a new layout fixture destination")
    records = {item.as_posix(): item for item in distribution.files}
    files = []
    for path in sorted(installed.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".json", ".yaml", ".yml"):
            continue
        relative = path.relative_to(installed)
        record = records.get("depth_anything_3/" + relative.as_posix())
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        encoded = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
        original.require(record is not None and record.hash is not None and record.hash.mode == "sha256"
            and record.hash.value == encoded and record.size == len(raw), "DA3 source differs from RECORD: " + str(path))
        target = namespace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        original.require(original.sha(target) == checksum, "DA3 source-layout copy differs")
        files.append(dict(installed=str(path), mirrored=target.relative_to(root).as_posix(),
            sha256=checksum, bytes=len(raw)))
    original.require(len(files) == 93, "Pinned DA3 source/config inventory differs")
    placeholder.parent.mkdir(parents=True)
    with placeholder.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write('"""Synthetic path-existence fixture; not historical diagnostic source or evidence."""\n')
    mirrored_spec = importlib.machinery.ModuleSpec("depth_anything_3", loader=None, is_package=True)
    mirrored_spec.submodule_search_locations = [str(namespace)]
    actual_find_spec = importlib.util.find_spec

    def layout_spec(name, package=None):
        return mirrored_spec if name == "depth_anything_3" else actual_find_spec(name, package)

    result = None
    try:
        with patch("importlib.util.find_spec", side_effect=layout_spec):
            suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern=INVENTORY_TEST)
            original.require(suite.countTestCases() == 3, "Original Torch inventory test inventory changed")
            result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    finally:
        original.write(receipt_path, dict(schema="creator-torch-source-layout-fixture-1",
            passed=result is not None and result.wasSuccessful(),
            test_file="tests/" + INVENTORY_TEST, test_file_sha256=original.sha(root / "tests" / INVENTORY_TEST),
            method_file="scripts/run_g2_acceptance_replay_v2.py",
            method_file_sha256=original.sha(root / "scripts/run_g2_acceptance_replay_v2.py"),
            tests_run=result.testsRun if result else 0, original_assertions_modified=False,
            actual_torch_runtime=True, patched_operation="find_spec('depth_anything_3') enumeration location only",
            da3_version=distribution.version, da3_commit=previous.DA3_COMMIT, files=files,
            synthetic_placeholder=dict(path=placeholder.relative_to(root).as_posix(),
                sha256=original.sha(placeholder), historical_source=False),
            model_calls=0, historical_GT_reads=0, historical_diagnostic_source_read=False))
        print(json.dumps(dict(layout_fixture_receipt=str(receipt_path),
            layout_fixture_receipt_sha256=original.sha(receipt_path)), ensure_ascii=False), flush=True)
    return 0 if result is not None and result.wasSuccessful() else 1


def stages(args, root, output, tests):
    result = _previous_stages(args, root, output, tests)
    result.insert(2, dict(id="installed-open3d-ray-runtime", command=[
        str((args.process_test_python or args.python).resolve()), "-B",
        str(root / "scripts/verify_g3_release_candidate_v3.py"), "--worker", "ray-runtime",
        "--root", str(root), "--output", str(output / "open3d-runtime.json")]))
    for stage in result:
        if stage["id"].startswith("addon-"):
            stage["command"][2] = "scripts/build_g3_addon_canonical.py"
            stage["command"] += ["--version", stage["id"].removeprefix("addon-")]
        if stage["id"] == "unittest-test_g2_acceptance_source_inventory":
            stage.update(command=[str((args.process_test_python or args.python).resolve()), "-B",
                str(root / "scripts/verify_g3_release_candidate_v3.py"), "--worker", "torch-inventory-fixture",
                "--root", str(root), "--output", str(output / "torch-source-layout-fixture.json")],
                interpreter_reason="Real installed Torch; RECORD-verified DA3 source mirror and synthetic path fixture")
    return result


def main():
    original.require(original.sha(previous.__file__) == PREVIOUS_SHA256, "Frozen v2 runner differs")
    if "--worker" in sys.argv and sys.argv[sys.argv.index("--worker") + 1] in ("torch-inventory-fixture", "ray-runtime"):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--worker", choices=("torch-inventory-fixture", "ray-runtime"), required=True)
        parser.add_argument("--root", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        if args.worker == "ray-runtime":
            import open3d

            original.require(importlib.metadata.version("open3d") == "0.19.0", "Open3D version differs")
            open3d.t.geometry.RaycastingScene()
            record = dict(schema="creator-analytic-ray-runtime-1", passed=True,
                python=sys.executable, open3d_version=open3d.__version__, open3d_origin=open3d.__file__,
                cpu_raycasting_available=True, model_calls=0, historical_GT_reads=0)
            original.write(args.output, record)
            print(json.dumps(dict(**record, receipt=str(args.output), receipt_sha256=original.sha(args.output))), flush=True)
            return 0
        return inventory_fixture(args.root.resolve(), args.output.resolve())
    original.PROCESS_TESTS = {**original.PROCESS_TESTS,
        "test_thin_pack_gt.py": "Open3D CPU rays on freshly constructed analytic meshes; no historical GT"}
    original.write = write_with_outcomes
    previous.stages = stages
    return previous.main()


if __name__ == "__main__":
    raise SystemExit(main())
