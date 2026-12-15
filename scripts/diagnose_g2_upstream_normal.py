"""Read-only attribution of the known G2 upstream regressions using normal files.

No truth, evaluation, scores, model invocation or recovery replay is read/run.
This reports computational reachability, not geometric correctness.
"""

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / ".runtime/experiments"
LIVE = EXPERIMENTS / "g2-live-seed-axis-dev-20261105-002"
LEGACY = EXPERIMENTS / "g2-compatible-legacy-regression-20261030-002"
HISTORICAL = EXPERIMENTS / "g2-resolution-dev-20261018-002"
OUTPUT = ROOT / ".runtime/work-logs/20261105-g2-upstream-normal-001"
READS = {}


def read(path):
    path = Path(path).resolve()
    if any(word in path.as_posix().lower() for word in ("evaluation", "eval_gt", "/score", "/truth")):
        raise PermissionError("Diagnostic is normal-only")
    raw = path.read_bytes()
    READS[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def key(row):
    return tuple(row[k] for k in ("case_id", "process_res", "variant", "fraction"))


def checked_normal(folder):
    normal, manifest = read(folder / "normal.json"), read(folder / "manifest.json")
    if normal["gt_read"] is not False or manifest["normal_sha256"] != digest(folder / "normal.json"):
        raise ValueError("Normal file identity differs")
    return normal


def main():
    start = time.perf_counter()
    plan, frozen = read(LIVE / "plan.json"), read(LIVE / "frozen-manifest.json")
    if frozen["plan_sha256"] != digest(LIVE / "plan.json"):
        raise ValueError("Live input plan differs")
    parents = read(LIVE / "parent-normal.json")
    if parents["gt_read"] is not False or plan["parent_normal_sha256"] != digest(LIVE / "parent-normal.json"):
        raise ValueError("Parent normal differs")
    live = {key(r): r for r in checked_normal(LIVE)["rows"] if r["cohort"] == "legacy"}
    historical = {key(r): r for r in checked_normal(HISTORICAL)["rows"]}
    legacy_plan, legacy_frozen = read(LEGACY / "plan.json"), read(LEGACY / "frozen-manifest.json")
    if (legacy_frozen["plan_sha256"] != digest(LEGACY / "plan.json")
            or legacy_plan["source_normal_sha256"] != digest(HISTORICAL / "normal.json")):
        raise ValueError("Direct legacy provenance differs")
    identity = {case: read(LEGACY / f"{case}-504/baseline-identity.json") for case in ("chair01", "aframe01")}
    boundary = {case: read(LEGACY / f"{case}-504/refinement.json") for case in identity}
    if any(value["gt_read"] is not False for value in [*identity.values(), *boundary.values()]):
        raise ValueError("Normal identity receipt required")
    rows = []
    for parent in parents["rows"]:
        if parent["cohort"] != "legacy" or parent["process_res"] != 504:
            continue
        old, result = historical[key(parent)], live[key(parent)]
        pre, graph = parent["pre_admission_graph"], parent["graph"]
        if canonical(pre) != parent["pre_admission_sha256"]:
            raise ValueError("Pre-admission graph binding differs")
        admission, selected = graph["axis_admission"], pre.get("selected_readout") or {}
        context = next(b for b in plan["cohorts"]["legacy"]["bindings"]
                       if (b["case_id"], b["process_res"]) == key(parent)[:2])
        base = next(b for b in legacy_plan["bindings"]
                    if (b["case_id"], b["process_res"]) == key(parent)[:2])
        if (context["raw_path"] != base["raw_path"] or context["rods_path"] != base["rods_path"]
                or context["context_sha256"] != base["context_sha256"]
                or parent["base_snapshot_id"] != base["base_snapshot_id"]):
            raise ValueError("Pre-admission recovery context/base differ")
        native_changed = old["native_segments"] != parent["native_segments"]
        rows.append(dict(case_id=parent["case_id"], process_res=504, variant=parent["variant"],
            fraction=parent["fraction"], historical_native_state=old["native_source_state"],
            current_native_state=parent["native_source_state"], native_changed=native_changed,
            historical_native_count=len(old["native_segments"]), current_native_count=len(parent["native_segments"]),
            historical_common_segments=len(old["graph"]["segments"]), pre_admission_segments=len(pre["segments"]),
            pre_admission_source=pre.get("selected_source"), selected_actual_count=selected.get("actual_point_count"),
            selected_support_set_sha256=selected.get("support_set_sha256"),
            selected_actual_points_sha256=selected.get("actual_points_sha256"),
            admission_status=admission["status"], post_admission_segments=len(graph["segments"]),
            post_admission_source=graph.get("selected_source"),
            maximum_excess_px=max((a["excess_px"] or 0 for a in admission["band_audit"]), default=0),
            live_segments=len(result["graph"]["segments"]),
            live_fit_calls=result["graph"]["live_seed_axis"]["seed_axis_fit_calls"],
            pre_admission_seed_eligible=bool(pre["segments"]) and pre.get("selected_source") == "fixed_seed_expansion",
            available_recovery_binding=dict(context_path=context["context_path"], input_hashes=context["input_hashes"],
                base_path=base["base_path"], base_snapshot_id=base["base_snapshot_id"])))
    sources = ["scripts/g2_selected_seed_replay.py", "scripts/run_g2_seed_anchored_axis.py",
               "scripts/run_g2_compatible_legacy_regression.py", "experiments/src/creator_eval/live_seed_axis.py",
               "experiments/src/creator_eval/rgb_quantized_band_admission.py",
               "experiments/src/creator_eval/rod_compatible_evidence_identity.py"]
    result = dict(gt_read=False, evaluation_read=False, new_model_calls=0, new_scores=0,
        recovery_executed=False, recovery_elapsed_seconds=None, rows=rows,
        normal_input_files=READS, source_hashes={p: digest(ROOT / p) for p in sources},
        identity_summary={case: {k: rec["result"][k] for k in
            ("state", "reason", "supported_count", "possible_count", "direct_covering_ordinals")}
            for case, rec in identity.items()},
        chair_compatibility=identity["chair01"]["result"]["compatibility_audit"],
        boundary_rejections={case: rec["refinement"]["rejection_reasons"] for case, rec in boundary.items()},
        recovery_source_contract=dict(entry="scripts/g2_selected_seed_replay.py:SelectedSeedReplay.recover",
            parent_change="copy row and use its bound pre_admission_graph as graph",
            required_binding="live raw/rods/context/input_hashes plus matching legacy base_path/base_snapshot_id",
            need_new_recovery=True, previous_saved_references_cover_504=False,
            operations=["restore original context", "base support votes and mask", "native curve sampling",
                "support grouping", "exact selected mask match", "original fixed seed expansion replay",
                "actual count/hash equality", "seed/actual/packed-mask receipt"]),
        elapsed_seconds=time.perf_counter()-start)
    with OUTPUT.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    md = """# G2 上游正常输入诊断 · 2026-11-05

仅读取正常文件和源码；没有读 GT/评价/分数，没有模型调用、评分或恢复实跑。

| 条件 | 10/18正常轨道 | 当前最早可定位变化 | 准入/当前入口 |
|---|---|---|---|
| chair504 baseline × 两尺度 | native accepted，1段；common 1段 | 10/30身份选择 unresolved：1 supported(0)、1 unresolved(3)，相互覆盖均失败 not_strict_raw_subset | native变空；common回退full_stroke，9/2段；准入通过；live不拟合 |
| chair504 baseline_boundary × 两尺度 | native accepted，1段；common 1段 | 上述baseline变空后，边界拒绝 no_four_view_native_boundary_support | 同上，问题早于当前候选排序 |
| Aframe504 全六分支 × 两尺度 | 完整逐行计数见JSON | 准入前均 fixed_seed_expansion，5/1段，实际点63/68 | max excess 0.607749/0.749238px > 原0.5px；准入清空几何、selected_source、selected_readout；live 0次拟合 |

这里明确报告Aframe全部12行，不从正常数据推断哪些行属于历史“8条clean损失”。主代理提供的历史归类是base/cylinder/TLS/RANSAC四分支×两尺度，本诊断不重算该质量结论。baseline/boundary另有原生身份未决，但也经过相同准入清空机制。

可检验的单一问题：准入顺序是否使一个可能合格的原种子轴候选永远不可达？当前live仅看准入后的空父图，因此无法回答。验证必须恢复原组，使用同一原标记带及量化门核查候选，而非推定放宽门或所有空输出都可补。

恢复接口在源码层面可用：SelectedSeedReplay.recover要求非空fixed_seed_expansion；将独立拷贝行的graph指向已摘要绑定的pre_admission_graph即可满足入口形状。需要从10/30正常计划补回504的base_path/base_snapshot_id，保留11/05绑定的context_path/input_hashes。恢复还会核验原支持点数、曲线采样、group mask、扩张后实际点数和SHA，不保证未执行前一定通过。

11/05计划没有504的base_path及对应保存seed引用，因为这些行被准入清空后从未被恢复。必须新运行恢复，不能调用旧29条的recover_saved假装已有引用。成本未测；源码包含上下文恢复、base投票、分组与一次原扩张TLS回放，每个唯一scope可缓存。没有在本诊断重复跑恢复。

实际命令：`. .\\scripts\\Enter-CreatorEnvironment.ps1; backends/da3/.venv/Scripts/python.exe -B scripts/diagnose_g2_upstream_normal.py`。直接输入SHA、源码SHA、24行正常计数和绑定见同名JSON。没有修改核心算法或冻结文件。
"""
    with OUTPUT.with_suffix(".md").open("x", encoding="utf-8") as stream:
        stream.write(md)
    print("UPSTREAM_NORMAL_DIAGNOSIS", len(rows), result["elapsed_seconds"])


if __name__ == "__main__":
    main()
