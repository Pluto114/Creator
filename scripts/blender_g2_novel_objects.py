"""Producer Blender entry: fixed new assemblies through the old renderer."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g2_novel_asset_recipes import CASE_IDS, FIXED_GUIDE, GUIDE_SOURCE, RUN_ID, expand_cases


def validate_request(request):
    config = request["config"]
    if (config["run_id"] != RUN_ID or config["generator"].get("guide_xyxy") != FIXED_GUIDE
            or config["generator"].get("guide_source") != GUIDE_SOURCE):
        raise ValueError("Novel run identity and target-independent fixed screen guide required")
    declared = {case["case_id"]: case for case in expand_cases(config)}
    ids = [case["case_id"] for case in config["cases"]]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(CASE_IDS):
        raise ValueError("Only predeclared novel object identities permitted")
    if any(case != declared[case["case_id"]] or "guide_endpoints" in case for case in config["cases"]):
        raise ValueError("Expanded asset differs from frozen producer declaration")


def main():
    request = json.loads(Path(sys.argv[sys.argv.index("--")+1]).read_text(encoding="utf-8"))
    validate_request(request)
    import blender_rod_fixture_pack as fixture

    fixture.CAD = request["declared_cad"]
    fixture.ASSETS = Path(request["marker_assets"])
    prior = fixture.height.reference.prior
    prior.setup_static_scene = fixture.setup
    prior.position_camera = fixture.height.position
    prior.main()


if __name__ == "__main__":
    main()
