"""Render the two predeclared G2 assemblies with the existing fixture renderer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN_ID = "g2-independent-scenes-v1-20261022"
CASE_IDS = ["basket01", "truss01"]
FIXED_GUIDE = [[319.5, 20], [319.5, 459]]
GUIDE_SOURCE = "fixed_screen_coordinates_independent_of_target_geometry"


def validate_request(request):
    config = request["config"]
    generator = config["generator"]
    if config["run_id"] != RUN_ID:
        raise ValueError("Unexpected independent scene identity")
    if generator.get("guide_xyxy") != FIXED_GUIDE or generator.get("guide_source") != GUIDE_SOURCE:
        raise ValueError("Only the predeclared fixed screen guide is permitted")
    ids = [case["case_id"] for case in config["cases"]]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(CASE_IDS):
        raise ValueError("Unknown or duplicate G2 assembly identity")
    for case in config["cases"]:
        if (case["acquisition_kind"] != "controlled_synthetic_test"
                or case["independent_capture"] is not False or case["split"] != "test"):
            raise ValueError("Only controlled synthetic test assemblies are declared")
        if "guide_endpoints" in case:
            raise ValueError("World-space target guides must never reach the renderer")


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
