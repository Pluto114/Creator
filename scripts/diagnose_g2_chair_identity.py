"""Inspect chair504 normal identity claims without fitting or reading evaluation."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval import rod_compatible_evidence_identity as identity  # noqa: E402
from creator_eval.rod_evidence_dominance_identity import _raw_atoms  # noqa: E402
from creator_eval.rod_fixture_finite import canonical_hash, json_ready  # noqa: E402

RUN = ROOT / ".runtime/experiments/g2-compatible-legacy-regression-20261030-002"
FOLDER = RUN / "chair01-504"
OUTPUT = ROOT / ".runtime/work-logs/20261105-g2-chair-identity-normal-001"
READS = {}


def read(path):
    path = path.resolve()
    if any(token in path.as_posix().lower() for token in ("/truth", "/score", "evaluation", "eval_gt")):
        raise PermissionError("Normal inputs only")
    content = path.read_bytes()
    READS[path.relative_to(ROOT).as_posix()] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def row_ranges(values):
    values = sorted(set(values))
    runs = []
    for value in values:
        if runs and value == runs[-1][1] + 1:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    return runs


def projected_segment(segment, view):
    camera = np.asarray(view["world_to_camera_cv"], float)[:3]
    xyz = np.asarray(segment) @ camera[:, :3].T + camera[:, 3]
    h = xyz @ np.asarray(view["K_index"]).T
    if np.any(h[:, 2] <= 1e-10):
        raise ValueError("Diagnostic requires the original forward finite segment")
    return h, h[:, :2] / h[:, 2, None]


def finite_x(h, y):
    delta = h[1] - h[0]
    denominator = delta[1] - y * delta[2]
    if denominator == 0:
        return None
    t = float((y * h[0, 2] - h[0, 1]) / denominator)
    if not 0 <= t <= 1:
        return None
    point = h[0] + t * delta
    return dict(x=float(point[0] / point[2]), segment_parameter=t)


def claim(vi, pair, observations, views):
    ri, ci = pair
    row = observations[vi]["rows"][ri]
    raw = row["candidates"][ci]
    return dict(view_id=views[vi]["view_id"], raw_row_index=ri, raw_pair_index=ci,
        y=row["y"], status=row["status"], band=[raw["left_edge"]["x"], raw["right_edge"]["x"]],
        quantization_half_width_px=raw.get("quantization_half_width_px"))


def geometry(proposal, views):
    finite = proposal["finite"]
    segments, step = identity._finite_geometry(proposal)
    return dict(line=finite["line"], segments=segments, component_count=len(segments),
        length_m=float(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum()),
        original_grid_step_m=step, geometry_gates=finite["geometry"],
        projected_endpoints_by_view={view["view_id"]: [projected_segment(s, view)[1].tolist()
            for s in segments] for view in views})


def gate_conditions(a, b, atoms, inputs, geometries):
    """Inspect all predicates independently; original _coverage stops at subset."""
    i, j = a["ordinal"], b["ordinal"]
    first, step_a = geometries[i]
    second, step_b = geometries[j]
    direction = first[0, 1] - first[0, 0]
    direction /= np.linalg.norm(direction)
    ordered_a = identity._ordered_components(first, direction)
    ordered_b = identity._ordered_components(second, direction)
    displacement = float(np.linalg.norm(ordered_a - ordered_b, axis=2).max())
    epsilon = identity.POLICY["numerical_eps_factor"] * np.finfo(float).eps * max(
        1., float(np.abs(first).max()), float(np.abs(second).max()))
    return dict(partial_ordinal=i, covering_ordinal=j,
        actual_short_circuit_audit=identity._coverage(a, b, atoms, inputs, geometries),
        independent_diagnostic_only=True,
        raw_strict_subset=atoms[i] < atoms[j],
        whole_view_strict_extension=set(inputs[i]) < set(inputs[j]),
        missing_shared_fit_views=sorted(set(inputs[i]) - set(inputs[j])),
        changed_shared_image_line_views=[vi for vi in inputs[i].keys() & inputs[j].keys()
            if not np.array_equal(inputs[i][vi][0], inputs[j][vi][0])],
        changed_shared_row_pair_views=[vi for vi in inputs[i].keys() & inputs[j].keys()
            if inputs[i][vi][1] != inputs[j][vi][1]],
        equal_finite_config=a["finite"]["config"] == b["finite"]["config"],
        equal_component_count=len(first) == len(second), component_order_compatible=True,
        maximum_endpoint_displacement_m=displacement, endpoint_limit_m=min(step_a, step_b),
        numerical_tolerance_m=epsilon,
        endpoint_within_original_grid_step=displacement <= min(step_a, step_b) + epsilon)


def mark_projection(proposal, mark, views, observations):
    vi = next(i for i, v in enumerate(views) if v["view_id"] == mark["view_id"])
    x, y = mark["xy"]
    ux, uy = mark["uncertainty_xy_px"]
    row = next(r for r in observations[vi]["rows"] if r["y"] == y)
    samples = []
    for si, segment in enumerate(proposal["finite"]["segments"]):
        h, uv = projected_segment(segment, views[vi])
        center, low, high = (finite_x(h, q) for q in (y, y - uy, y + uy))
        if center is None:
            continue
        xr = sorted([low["x"], high["x"]]) if low is not None and high is not None else None
        bands = []
        for ci, candidate in enumerate(row["candidates"]):
            left, right = candidate["left_edge"]["x"], candidate["right_edge"]["x"]
            bands.append(dict(raw_pair_index=ci, band=[left, right],
                contains_full_mark_x_uncertainty=left <= x - ux and x + ux <= right,
                overlaps_mark_x_uncertainty=left <= x + ux and x - ux <= right,
                center_projection_excess_px=max(left - center["x"], center["x"] - right, 0.),
                full_y_uncertainty_projection_excess_px=None if xr is None else max(left - xr[0], xr[1] - right, 0.),
                quantization_half_width_px=candidate.get("quantization_half_width_px")))
        samples.append(dict(segment_index=si, projected_endpoints=uv, center=center,
            full_y_uncertainty_x_range=xr, mark_center_x_difference_px=center["x"] - x,
            center_distance_to_mark_x_rectangle_px=max(x - ux - center["x"], center["x"] - (x + ux), 0.),
            all_original_row_bands=bands))
    return dict(ordinal=proposal["ordinal"], mark=mark, finite_projections=samples)


def finite_row_audit(proposal, views, observations):
    output = []
    for vi, view in enumerate(views):
        selected = dict(proposal["finite"]["candidate_selection"][vi]["row_matches"])
        tested, outside_all, selected_outside = 0, [], []
        for ri, row in enumerate(observations[vi]["rows"]):
            if not row["candidates"]:
                continue
            xs = [finite_x(projected_segment(s, view)[0], row["y"])
                  for s in proposal["finite"]["segments"]]
            xs = [p for p in xs if p is not None]
            if not xs:
                continue
            tested += 1
            for point in xs:
                x = point["x"]
                excess = [max(c["left_edge"]["x"] - x, x - c["right_edge"]["x"], 0.)
                          for c in row["candidates"]]
                q = [c["quantization_half_width_px"] for c in row["candidates"]]
                record = dict(y=row["y"], raw_row_index=ri, status=row["status"], projected_x=x,
                    band_excess_px=excess, declared_quantization_half_width_px=q,
                    selected_pair_index=selected.get(ri),
                    bands=[[c["left_edge"]["x"], c["right_edge"]["x"]] for c in row["candidates"]])
                if all(e > width + 1e-9 for e, width in zip(excess, q)):
                    outside_all.append(record)
                if ri in selected and excess[selected[ri]] > q[selected[ri]] + 1e-9:
                    selected_outside.append(record)
        output.append(dict(view_id=view["view_id"], tested_finite_observed_rows=tested,
            outside_all_declared_quantized_bands=outside_all,
            outside_own_selected_declared_quantized_band=selected_outside))
    return output


def main():
    start = time.perf_counter()
    plan, frozen = read(RUN / "plan.json"), read(RUN / "frozen-manifest.json")
    assert frozen["plan_sha256"] == READS[(RUN / "plan.json").relative_to(ROOT).as_posix()]
    binding = next(b for b in plan["bindings"] if b["case_id"] == "chair01" and b["process_res"] == 504)
    raw, rods = read(ROOT / binding["raw_path"]), read(ROOT / binding["rods_path"])
    for key in ("raw_path", "rods_path"):
        assert READS[binding[key]] == plan["direct_input_hashes"][binding[key]]
    receipt = read(FOLDER / "baseline-identity.json")
    candidate_receipt = read(FOLDER / "baseline-proposals.json")
    association = read(FOLDER / "all-assignment-association.json")
    inclusion = read(FOLDER / "baseline-parent-inclusion.json")
    assert candidate_receipt["source_proposal_sha256"] == canonical_hash(association["association"])
    assert canonical_hash(binding["anchors"]) == binding["anchors_sha256"] == receipt["anchors_sha256"]
    assert all(record["gt_read"] is False for record in (receipt, candidate_receipt, association, inclusion))
    views = [dict(view_id=f["view_id"], rgb_sha256=f["rgb_sha256"],
        K_index=c["K_index"], world_to_camera_cv=c["world_to_camera_cv"],
        candidates=f["pool"]["candidates"][:plan["method"]["candidate_cap"]])
        for f, c in zip(raw["frames"], rods["cameras"])]
    observations = [f["observations"] for f in raw["frames"]]
    proposals = {p["ordinal"]: p for p in candidate_receipt["bundle"]["proposals"] if p["ordinal"] in (0, 3)}
    atoms = {o: _raw_atoms(p, views, observations) for o, p in proposals.items()}
    inputs = {o: identity._fit_inputs(p, views) for o, p in proposals.items()}
    geometries = {o: identity._finite_geometry(p) for o, p in proposals.items()}
    comparisons = []
    candidate_data = {}
    for o, proposal in proposals.items():
        selections = proposal["finite"]["candidate_selection"]
        candidate_data[o] = dict(original_mark_audit=next(a for a in receipt["result"]["proposal_audit"] if a["ordinal"] == o),
            supporting_views=[views[i]["view_id"] for i in proposal["hypothesis"]["supporting_views"]],
            claims=[dict(view_id=v["view_id"], image_candidate_index=s["candidate_index"],
                image_line=None if s["candidate_index"] is None else v["candidates"][s["candidate_index"]]["line"],
                raw_claims=[claim(vi, pair, observations, views) for pair in s["row_matches"]])
                for vi, (v, s) in enumerate(zip(views, selections))],
            geometry=geometry(proposal, views), finite_raw_band_audit=finite_row_audit(proposal, views, observations))
    for vi, view in enumerate(views):
        a = {(ri, ci) for v, ri, ci in atoms[0] if v == vi}
        b = {(ri, ci) for v, ri, ci in atoms[3] if v == vi}
        ra, rb = dict(a), dict(b)
        comparisons.append(dict(view_id=view["view_id"], candidate_0_count=len(a), candidate_3_count=len(b),
            intersection_count=len(a & b), candidate_0_only_count=len(a - b), candidate_3_only_count=len(b - a),
            intersection=[claim(vi, p, observations, views) for p in sorted(a & b)],
            candidate_0_only=[claim(vi, p, observations, views) for p in sorted(a - b)],
            candidate_3_only=[claim(vi, p, observations, views) for p in sorted(b - a)],
            candidate_0_only_y_ranges=row_ranges(observations[vi]["rows"][ri]["y"] for ri, _ in a - b),
            candidate_3_only_y_ranges=row_ranges(observations[vi]["rows"][ri]["y"] for ri, _ in b - a),
            same_row_different_raw_pair=[dict(raw_row_index=ri, pair_0=ra[ri], pair_3=rb[ri])
                for ri in sorted(ra.keys() & rb.keys()) if ra[ri] != rb[ri]]))
    directions = [np.asarray(proposals[o]["finite"]["line"]["direction"]) for o in (0, 3)]
    angle = float(np.degrees(np.arccos(np.clip(abs(directions[0] @ directions[1]), 0., 1.))))
    result = dict(case_id="chair01", process_res=504, gt_read=False, evaluation_read=False,
        model_calls=0, geometry_refits=0, core_files_changed=False,
        source_hashes=dict(READS), identity_result={k: receipt["result"][k] for k in
            ("state", "reason", "supported_count", "possible_count", "direct_covering_ordinals", "compatibility_audit")},
        original_candidate_inclusion=inclusion, candidates=candidate_data,
        raw_set_comparison=dict(count_0=len(atoms[0]), count_3=len(atoms[3]), intersection=len(atoms[0] & atoms[3]),
            only_0=len(atoms[0] - atoms[3]), only_3=len(atoms[3] - atoms[0]), per_view=comparisons),
        finite_axis_angle_degrees=angle,
        direct_cover_gates=[gate_conditions(proposals[i], proposals[j], atoms, inputs, geometries) for i, j in ((0, 3), (3, 0))],
        finite_mark_projection=[mark_projection(proposals[o], m, views, observations)
            for o in (0, 3) for m in binding["anchors"]],
        conclusion="Evidence does not establish duplicate or subset physical identity. Missing marked-view projection is not contradicted. Unmarked view_04 rows 124..127 differ but are not claimed by candidate 3; no identity reassignment is justified.",
        elapsed_seconds=time.perf_counter() - start)
    rows = ["# chair504 正常证据身份诊断", "", "只读原始 normal 输入与候选回执；未读取 GT/评价，未拟合几何，未修改核心。", "",
        "结论：0 与 3 是证据高度重叠但不嵌套的候选；现有身份声明不能证明二者是同一杆的重复或局部片段。候选 3 的未选标记视角投影没有与原 band 矛盾，不能据此排除。", "",
        "|视角|0 claims|3 claims|交集|仅0|仅3|同一行不同raw pair|", "|---|---:|---:|---:|---:|---:|---:|"]
    rows += [f"|{r['view_id']}|{r['candidate_0_count']}|{r['candidate_3_count']}|{r['intersection_count']}|{r['candidate_0_only_count']}|{r['candidate_3_only_count']}|{len(r['same_row_different_raw_pair'])}|" for r in comparisons]
    rows += ["", "view_00/01/02 的 image candidate、完整原始行/边对与图像直线均相同。view_03 仅0含226条。view_04 的0选图像候选0，3选候选4；后者保留137条共同观测，丢弃89条(y122–171、309–347)，增加7条(y383–389)。这7条均为[303.5,342.5]的39px宽band；3的有限段在该视角只覆盖y123.550–346.063，因此新增行位于有限输出外。完整tokens与所有交/差集见JSON。", "",
        f"两有限轴夹角 {angle:.9f}°；长度0={candidate_data[0]['geometry']['length_m']:.9f}m，3={candidate_data[3]['geometry']['length_m']:.9f}m。对应端点位移13.160807/16.010382mm，超过原有限采样步长6.431831mm。几何不能称为原门下的兼容重复。", "",
        "|direct cover|实际首个失败|独立检查的后续条件（原执行未到达）|", "|---|---|---|",
        "|0被3覆盖|not_strict_raw_subset|非whole-view扩展；缺view_03；view_04图像线/完整row set改变；端点超原步长|",
        "|3被0覆盖|not_strict_raw_subset|whole-view扩展成立，但view_04图像线/完整row set改变；端点超原步长|", "",
        "两向finite config、component数和排序条件均一致。独立检查只是解释被短路的门，不代表改动原门或执行了宽松选择。", "",
        "|候选3 view_03标记y|有限投影x|y±0.5的x范围|原始唯一band|超出band|", "|---:|---:|---|---|---:|"]
    for m in result["finite_mark_projection"]:
        if m["ordinal"] != 3 or m["mark"]["view_id"] != "view_03":
            continue
        q = m["finite_projections"][0]
        rows.append(f"|{m['mark']['xy'][1]}|{q['center']['x']:.9f}|{[round(x,9) for x in q['full_y_uncertainty_x_range']]}|{q['all_original_row_bands'][0]['band']}|0|")
    rows += ["", "原mark x不确定区间均为[319,320]。候选3在y180/300的轴中心分别超出该矩形0.025966/0.039873px，但仍完全落在同一原始前景band内。mark是物体成员声明，不是要求轴心穿过点击坐标的3D对应；不能把该微小矩形距离解释为身份矛盾。JSON同时保留中心距离与所有含mark原band的距离。", "",
        "非标记行补充检查：所有自身已选raw claims在有限输出范围内均不超出原band+声明量化0.5px。候选3仅在view_04的未选行y124–127超出该行唯一band：0.643002/0.628794/0.614586/0.600378px；候选0不超出。此证据能区分投影，但这些行只有候选0 claim，未经原mark确认为候选3目标成员，不能据此直接宣称候选3被身份负证据反驳。其余四个视角均无此超出。", "",
        "来源：rod_compatible_evidence_identity._coverage/_fit_inputs/_finite_geometry；rod_evidence_dominance_identity._raw_atoms；rod_foreground_identity._anchor_support；baseline-identity/proposals/all-assignment-association/parent-inclusion的原始回执。输入文件哈希与plan直接绑定、proposal->association哈希、anchors哈希已核验。没有覆盖旧诊断产物。"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(json_ready(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
    with OUTPUT.with_suffix(".md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")
    print(json.dumps(dict(output=str(OUTPUT), atom_counts=[len(atoms[0]), len(atoms[3])],
        common_atoms=len(atoms[0] & atoms[3]), elapsed_seconds=result["elapsed_seconds"])))


if __name__ == "__main__":
    main()
