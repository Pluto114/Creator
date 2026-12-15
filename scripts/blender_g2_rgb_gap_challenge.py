"""Render one predeclared broken-rod family under two fixed RGB conditions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN_ID = "g2-rgb-gap-scenes-v1-20261030"
CASE_IDS = ["gap01", "gap02"]
OBJECT_GROUP = "synthetic-broken-upright-v1"
SOURCE_ASSET = "procedural-broken-upright-two-conditions-v1"
REFERENCE_SEED = 26103001
FIXED_GUIDE = [[319.5, 20], [319.5, 459]]
GUIDE_SOURCE = "fixed_screen_coordinates_independent_of_target_geometry"
TARGET = {
    "present": True,
    "endpoints": [[0, 0, -.70], [0, 0, .70]],
    "segments": [[[0, 0, -.70], [0, 0, -.18]], [[0, 0, .18], [0, 0, .70]]],
    "radius": .010,
    "material": "matte",
}
GAP = [[0, 0, -.18], [0, 0, .18]]
NEIGHBOR = {
    "endpoints": [[.05, 0, -.85], [.05, 0, .85]],
    "radius": .010,
    "role": "nearby_continuous_non_target_rod",
}


def validate_request(request):
    config = request["config"]
    generator = config["generator"]
    if config["run_id"] != RUN_ID:
        raise ValueError("Unexpected fixed RGB gap scene identity")
    if generator.get("guide_xyxy") != FIXED_GUIDE or generator.get("guide_source") != GUIDE_SOURCE:
        raise ValueError("Only the predeclared fixed screen guide is permitted")
    ids = [case["case_id"] for case in config["cases"]]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(CASE_IDS):
        raise ValueError("Unknown or duplicate fixed RGB condition")
    if config.get("object_family_count") != 1 or config.get("condition_count") != 2:
        raise ValueError("One object family with two conditions must remain explicit")
    for case in config["cases"]:
        cid = case["case_id"]
        if (case["acquisition_kind"] != "controlled_synthetic_test"
                or case["independent_capture"] is not False or case["split"] != "test"):
            raise ValueError("Only controlled synthetic confirmation conditions are declared")
        if "guide_endpoints" in case:
            raise ValueError("World-space target guides must never reach the renderer")
        if (case["object_group_id"] != OBJECT_GROUP or case["source_asset_id"] != SOURCE_ASSET
                or case["reference_seed"] != REFERENCE_SEED
                or case["capture_session_id"] != "synthetic-g2-20261030-" + cid):
            raise ValueError("Both conditions must share the declared family, asset and seed")
        if (case["target"] != TARGET or case["gap_segment"] != GAP or case["occluder"] is not False
                or case["lens_by_view_mm"] != [49] * 5):
            raise ValueError("Fixed finite target, true gap, lens or unoccluded acquisition changed")
        expected = [] if cid == "gap01" else [NEIGHBOR]
        if case["distractors"] != expected:
            raise ValueError("Only the second condition may add the fixed continuous neighbor")


def main():
    request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    validate_request(request)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import blender_rod_fixture_pack as fixture

    fixture.CAD = request["declared_cad"]
    fixture.ASSETS = Path(request["marker_assets"])
    prior = fixture.height.reference.prior
    prior.setup_static_scene = fixture.setup
    prior.position_camera = fixture.height.position
    prior.main()


if __name__ == "__main__":
    main()
