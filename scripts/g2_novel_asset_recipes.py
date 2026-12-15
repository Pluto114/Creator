"""Producer-only deterministic recipes for two predeclared new assemblies."""

import math

RUN_ID = "g2-novel-objects-scenes-v1-20261110"
CASE_IDS = ["coatstand01", "plantstand01"]
TARGET_REQUESTS = {
    "coatstand01": "径向衣帽架的中心竖直立杆，完整局部直杆。",
    "plantstand01": "双层圆环花架朝向正面相机的前侧整根斜支腿；不包含圆环或其他支腿。",
}
FIXED_GUIDE = [[319.5, 20], [319.5, 459]]
GUIDE_SOURCE = "fixed_screen_coordinates_independent_of_target_geometry"


def radial(radius, angle_degrees, height):
    angle = math.radians(angle_degrees)
    return [round(radius*math.cos(angle), 15), round(radius*math.sin(angle), 15), height]


def rod(a, b, radius, role):
    return dict(endpoints=[a, b], radius=radius, role=role)


def expand_cases(config):
    """Expand fixed dimensions before rendering; no image/score input exists."""
    recipes = config["asset_recipes"]
    if [recipe["case_id"] for recipe in recipes] != CASE_IDS:
        raise ValueError("Both predeclared novel assets in fixed order required")
    cases = []
    for recipe in recipes:
        cid, p = recipe["case_id"], recipe["parameters"]
        context = []
        if cid == "coatstand01":
            target = [[0., 0., p["stem_bottom_m"]], [0., 0., p["stem_top_m"]]]
            for angle, height in zip(p["arm_angles_degrees"], p["arm_heights_m"]):
                end = radial(p["arm_reach_m"], angle, height+p["arm_rise_m"])
                context.append(rod([0., 0., height], end, p["arm_radius_m"], "radial_coat_arm"))
                context.append(rod(end, [end[0], end[1], end[2]+p["hook_height_m"]],
                                   p["arm_radius_m"], "upright_hook_tip"))
            for angle in p["base_angles_degrees"]:
                context.append(rod([0., 0., p["base_hub_height_m"]],
                    radial(p["base_reach_m"], angle, p["foot_height_m"]), p["base_radius_m"], "tripod_base_spoke"))
            target_radius = p["stem_radius_m"]
        elif cid == "plantstand01":
            legs = [rod(radial(p["foot_radius_m"], angle, p["foot_height_m"]),
                        radial(p["ring_radii_m"][-1], angle, p["ring_heights_m"][-1]),
                        p["leg_radius_m"], "plant_stand_slanted_leg") for angle in p["leg_angles_degrees"]]
            target, target_radius = legs[0]["endpoints"], p["leg_radius_m"]
            context.extend(legs[1:])
            for radius, height in zip(p["ring_radii_m"], p["ring_heights_m"]):
                vertices = [radial(radius, p["ring_phase_degrees"]+360*j/p["ring_segments"], height)
                            for j in range(p["ring_segments"])]
                for index, first in enumerate(vertices):
                    context.append(rod(first, vertices[(index+1) % len(vertices)],
                                       p["ring_tube_radius_m"], "polygonal_circular_tier_ring"))
                for angle in p["leg_angles_degrees"]:
                    context.append(rod([0., 0., height], radial(radius, angle, height),
                                       p["connector_radius_m"], "tier_radial_connector"))
        else:
            raise ValueError("Unknown predeclared asset")
        cases.append(dict(case_id=cid, acquisition_kind="controlled_synthetic_test",
            independent_capture=False, split="test", occluder=False, lens_by_view_mm=[49]*5,
            object_group_id=recipe["object_group_id"], source_asset_id=recipe["source_asset_id"],
            capture_session_id=recipe["capture_session_id"], reference_seed=recipe["reference_seed"],
            label=recipe["label"], target_request=TARGET_REQUESTS[cid],
            target=dict(present=True, endpoints=target, radius=target_radius, material="matte"),
            distractors=context))
    return cases
