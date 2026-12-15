"""Freeze and replay the narrow, non-physical camera export lineage contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval.camera_export_lineage import (  # noqa: E402
    PROFILE,
    audit_camera_export_lineage,
)

RUN = ROOT / ".runtime/experiments/g2-camera-export-lineage-dev-20261109-001"
OLD = ".runtime/experiments/g2-source-aware-rgb-gap-dev-20261107-001"
EXTRACT = ".runtime/diagnostics/g2-full-identity-audit-20261108-001"
UPSTREAM = "backends/da3/.venv/Lib/site-packages/"
SOURCES = [
    "experiments/src/creator_eval/camera_export_lineage.py",
    "tests/test_g2_camera_export_lineage.py",
    "scripts/run_g2_camera_export_lineage.py",
    "docs/experiments/2026-11-09-g2-camera-export-lineage-protocol.md",
    "experiments/src/creator_eval/fixture_depth_contract.py",
    "scripts/run_g2_source_aware_rgb_gap.py",
    "scripts/g2_source_aware_rgb_gap_pipeline.py",
    "scripts/g2_source_aware_rgb_gap_inputs.py",
    "scripts/smoke_da3.py",
    "scripts/thin_pack_oracle_worker.py",
    "configs/fixture_point_patch_v1.json",
    "docs/HANDOFF-2026-11-08-05.md",
    UPSTREAM + "depth_anything_3/utils/io/input_processor.py",
    UPSTREAM + "depth_anything_3/api.py",
    UPSTREAM + "depth_anything_3-0.0.0.dist-info/direct_url.json",
]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def prepare():
    RUN.mkdir(parents=True, exist_ok=False)
    old_plan = read(OLD + "/plan.json")
    cases = []
    inputs = {
        OLD + "/plan.json",
        EXTRACT + "/extraction-receipt.json",
        ".runtime/work-logs/20261108-g2-cylinder-premise-main-001.json",
    }
    for original in old_plan["cases"]:
        cid = original["case_id"]
        require(cid in ("gap01", "gap02"), "unexpected case")
        base = f"{OLD}/cases/{cid}"
        case = {
            "id": cid,
            "rgb_path": base + "/rgb.json",
            "depth_report_path": base + "/depth/report.json",
            "predictions_path": base + "/depth/prediction.npz",
            "bundle_manifest_path": base + "/bundle/base/manifest.json",
            "frames": [
                {"view_id": f["view_id"], "path": f["rgb"],
                 "image_sha256": f["rgb_sha256"], "size_wh": f["size_wh"]}
                for f in original["frames"]
            ],
            "native_views": [
                {"view_id": f"view_{i:02d}",
                 "path": f"{EXTRACT}/candidate-view-{i}.json" if cid == "gap02"
                 else base + "/native-flow.json",
                 "selector": None if cid == "gap02"
                 else ["result", "candidate", "views", i]}
                for i in range(5)
            ],
        }
        cases.append(case)
        inputs.update(case[k] for k in (
            "rgb_path", "depth_report_path", "predictions_path", "bundle_manifest_path"
        ))
        inputs.update(f["path"] for f in case["frames"] + case["native_views"])
    hashes, snapshots = {}, {}
    for index, source in enumerate(SOURCES):
        content = (ROOT / source).read_bytes()
        dest = RUN / "sources" / f"{index:02d}-{Path(source).name}"
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(content)
        hashes[source] = hashlib.sha256(content).hexdigest()
        snapshots[source] = dest.relative_to(RUN).as_posix()
    write(RUN / "plan.json", {
        "schema": "creator.camera-export-lineage.plan.v1", "run_id": RUN.name,
        "profile": PROFILE, "source_hashes": hashes, "source_snapshots": snapshots,
        "input_hashes": {p: sha(ROOT / p) for p in sorted(inputs)}, "cases": cases,
        "upstream_commit": read(UPSTREAM + "depth_anything_3-0.0.0.dist-info/direct_url.json")
            ["vcs_info"]["commit_id"],
        "scope": "seen synthetic numeric replay; no physical certification",
        "prefreeze_diagnostic_performed": True,
    })
    return {"state": "prepared", "sources": len(hashes), "inputs": len(inputs)}


def npy_header(stream):
    version = np.lib.format.read_magic(stream)
    require(version in ((1, 0), (2, 0)), "unsupported npy header version")
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    shape, fortran, dtype = reader(stream)
    return {"shape": list(shape), "fortran_order": fortran, "dtype": dtype.str}


def normal():
    started = time.perf_counter()
    plan = read(RUN / "plan.json")
    require(plan["profile"] == PROFILE, "profile mismatch")
    for path, digest in plan["source_hashes"].items():
        require(sha(ROOT / path) == digest, f"source changed: {path}")
        require(sha(RUN / plan["source_snapshots"][path]) == digest, "snapshot changed")
    for path, digest in plan["input_hashes"].items():
        require(sha(ROOT / path) == digest, f"input changed: {path}")
    original_plan = read(OLD + "/plan.json")
    require(original_plan["process_res"] == 504, "old resolution")
    historical_source_matches = {}
    for path, digest in plan["source_hashes"].items():
        if path in original_plan["source_hashes"]:
            require(digest == original_plan["source_hashes"][path], "historical producer source")
            historical_source_matches[path] = digest
    extraction = read(EXTRACT + "/extraction-receipt.json")
    version = read(UPSTREAM + "depth_anything_3-0.0.0.dist-info/direct_url.json")
    records, case_bindings = [], []
    for case in plan["cases"]:
        old_case = next(c for c in original_plan["cases"] if c["case_id"] == case["id"])
        rgb = read(case["rgb_path"])
        report = read(case["depth_report_path"])
        bundle = read(case["bundle_manifest_path"])["metadata"]
        require(rgb["case_id"] == case["id"], "case ID")
        require(canonical(rgb["cameras"]) == canonical(rgb["calibration"]["cameras"]),
                "original calibration binding")
        require(canonical(rgb["cameras"]) == report["camera_input_sha256"], "camera SHA")
        require(report["process_res"] == 504 and
                report["process_res_method"] == "upper_bound_resize", "processing method")
        require(report["ok"] is True and report["gt_read"] is False, "report state")
        require(report["use_ray_pose"] is False, "ray pose profile")
        require(report["api_observation"]["api_replaced_returned_extrinsics_with_input"]
                is True, "aligned input E required")
        require(report["upstream_commit"] == version["vcs_info"]["commit_id"], "upstream")
        prediction_sha = plan["input_hashes"][case["predictions_path"]]
        require(prediction_sha == report["prediction_sha256"] ==
                bundle["source_prediction_sha256"], "prediction SHA")
        with zipfile.ZipFile(ROOT / case["predictions_path"]) as archive:
            with archive.open("depth.npy") as stream:
                depth_header = npy_header(stream)
        require(depth_header == {"shape": [5, 378, 504], "fortran_order": False,
                                 "dtype": "<f4"}, "depth header")
        with np.load(ROOT / case["predictions_path"], allow_pickle=False) as arrays:
            intrinsics = arrays["intrinsics"]
            extrinsics = arrays["extrinsics"]
        require(intrinsics.shape == (5, 3, 3) and extrinsics.shape == (5, 3, 4),
                "export camera shapes")
        require(intrinsics.dtype.str == extrinsics.dtype.str == "<f4", "export dtype")
        for key, array in (("intrinsics", intrinsics), ("extrinsics", extrinsics)):
            require(report["outputs"][key] == {"shape": list(array.shape),
                    "dtype": str(array.dtype)}, "report output camera metadata")
        require(report["outputs"]["depth"] == {"shape": [5, 378, 504],
                "dtype": "float32"}, "report depth metadata")
        require(all(len(x) == 5 for x in (case["frames"], case["native_views"],
                rgb["frames"], rgb["cameras"], report["images"], bundle["frames"])),
                "view count")
        native_cache = {}
        for i, frame in enumerate(case["frames"]):
            fid = f"view_{i:02d}"
            original = rgb["frames"][i]
            old_frame = old_case["frames"][i]
            require(all(old_frame[k] == frame[v] for k, v in (
                ("view_id", "view_id"), ("rgb", "path"), ("rgb_sha256", "image_sha256"),
                ("size_wh", "size_wh"))), "original plan frame binding")
            camera = rgb["cameras"][i]
            native_ref = case["native_views"][i]
            if native_ref["path"] not in native_cache:
                native_cache[native_ref["path"]] = read(native_ref["path"])
            native = native_cache[native_ref["path"]]
            for key in native_ref["selector"] or []:
                native = native[key]
            require(all(x["view_id"] == fid for x in (
                frame, original, camera, native_ref, native)), "view order")
            image_sha = plan["input_hashes"][frame["path"]]
            require(image_sha == frame["image_sha256"] == original["rgb_sha256"] ==
                    native["rgb_sha256"] == report["images"][i]["sha256"] ==
                    bundle["frames"][i]["image_sha256"], "image SHA binding")
            require((ROOT / frame["path"]).resolve() ==
                    Path(report["images"][i]["path"]).resolve() ==
                    (ROOT / original["rgb"]).resolve(), "image path binding")
            with (ROOT / frame["path"]).open("rb") as stream:
                header = stream.read(24)
            require(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR",
                    "PNG header")
            require(list(struct.unpack(">II", header[16:24])) == frame["size_wh"] ==
                    original["size_wh"] == native["size_wh"] == [640, 480], "source size")
            require(bundle["frames"][i]["frame_id"] == fid and
                    bundle["frames"][i]["prediction_size_wh"] == [504, 378], "bundle frame")
            if case["id"] == "gap02":
                require(extraction["output_artifacts"][Path(native_ref["path"]).name]
                        ["sha256"] == plan["input_hashes"][native_ref["path"]],
                        "extraction receipt binding")
            records.append({"case_id": case["id"], "view_id": fid, "audit":
                audit_camera_export_lineage(camera, intrinsics[i], extrinsics[i], native,
                    source_size_wh=[640, 480], prediction_size_wh=[504, 378], profile=PROFILE)})
        case_bindings.append({"case_id": case["id"], "prediction_sha256": prediction_sha,
                              "depth_header": depth_header, "bound_views": 5})
    verified = sum(r["audit"]["state"] == "verified_numeric_export_lineage" for r in records)
    result = {
        "schema": "creator.camera-export-lineage.normal.v1", "profile": PROFILE,
        "plan_sha256": sha(RUN / "plan.json"), "records": records,
        "case_bindings": case_bindings,
        "historical_source_matches": historical_source_matches,
        "summary": {"records": len(records), "verified": verified,
                    "mismatch": len(records) - verified},
        "physical_accuracy_certified": False, "source_exclusion_allowed": False,
        "identity_decision_allowed": False, "publication_allowed": False,
        "depth_array_decoded": False, "large_native_archive_opened": False,
        "model_fit_detector_geometry_calls": 0, "gt_or_evaluation_read": False,
        "scope": "deterministic numeric replay; not unique historical causation or physical accuracy",
        "elapsed_seconds": time.perf_counter() - started,
    }
    write(RUN / "normal.json", result)
    return result["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "normal"))
    args = parser.parse_args()
    print(json.dumps(prepare() if args.mode == "prepare" else normal(), ensure_ascii=False))
