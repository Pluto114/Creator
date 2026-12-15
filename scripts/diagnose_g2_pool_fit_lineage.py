"""Read a completed pool replay receipt; inspect chair's actual fit row footprint."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/src"))
from creator_eval.rod_fixture_finite import canonical_hash  # noqa: E402

SOURCE = ROOT / ".runtime/experiments/g2-compatible-legacy-regression-20261030-002"
OUTPUT = ROOT / ".runtime/work-logs/20261105-g2-chair-fit-lineage-001.json"
READS = {}


def read(path):
    path = Path(path).resolve()
    relative = path.relative_to(ROOT).as_posix()
    if any(value in relative.lower() for value in ("/truth", "/score", "evaluation", "eval_gt")):
        raise PermissionError("Normal provenance inputs only")
    data = path.read_bytes()
    READS[relative] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def projected_ranges(proposal, camera):
    segments = np.asarray(proposal["finite"]["segments"], float).reshape(-1, 2, 3)
    matrix = np.asarray(camera["K_index"]) @ np.asarray(camera["world_to_camera_cv"])[:3]
    pixels = np.c_[segments.reshape(-1, 3), np.ones(len(segments) * 2)] @ matrix.T
    if not len(pixels) or np.any(pixels[:, 2] <= 1e-10):
        raise ValueError("Expected original forward finite components")
    ys = (pixels[:, 1] / pixels[:, 2]).reshape(-1, 2)
    return np.sort(ys, axis=1).tolist()


def main(recorded_path):
    started = time.perf_counter()
    if OUTPUT.exists():
        raise FileExistsError("Preserve the prior diagnostic")
    plan = read(SOURCE / "plan.json")
    binding = next(b for b in plan["bindings"] if b["case_id"] == "chair01" and b["process_res"] == 504)
    raw, rods = read(ROOT / binding["raw_path"]), read(ROOT / binding["rods_path"])
    for name in ("raw_path", "rods_path"):
        if READS[binding[name]] != plan["direct_input_hashes"][binding[name]]:
            raise ValueError("Original normal input differs")
    bundle = read(SOURCE / "chair01-504/baseline-proposals.json")["bundle"]
    recorded = read(recorded_path)
    frame, camera = raw["frames"][4], rods["cameras"][4]
    provenance, pool = recorded["provenance"], recorded["pool"]
    if (frame["view_id"] != "view_04"
            or provenance["observations_sha256"] != canonical_hash(frame["observations"])
            or provenance["config_sha256"] != canonical_hash(plan["method"]["image_hypotheses"])
            or provenance["pool_sha256"] != canonical_hash(pool)
            or canonical_hash(pool) != canonical_hash(frame["pool"])):
        raise ValueError("Provenance must exactly reproduce the original chair view04 pool")
    rows = frame["observations"]["rows"]

    def claims(pairs):
        result = []
        for ri, ci in sorted(pairs):
            row, band = rows[ri], rows[ri]["candidates"][ci]
            result.append(dict(raw_row_index=ri, raw_candidate_index=ci, y=row["y"],
                center_x=band["center_x"], band=[band["left_edge"]["x"], band["right_edge"]["x"]]))
        return result

    details, sets = [], {}
    for ordinal in (0, 3):
        proposal = next(p for p in bundle["proposals"] if p["ordinal"] == ordinal)
        selection = proposal["finite"]["candidate_selection"][4]
        index = selection["candidate_index"]
        candidate, receipt = pool["candidates"][index], provenance["candidates"][index]
        if receipt["candidate_index"] != index or receipt["candidate_sha256"] != canonical_hash(candidate):
            raise ValueError("Candidate receipt differs")
        fit = {(ri, ci) for ri, ci, _ in receipt["fit_row_matches"]}
        final = {(ri, ci) for ri, ci, _ in candidate["row_matches"]}
        if final != {tuple(pair) for pair in selection["row_matches"]}:
            raise ValueError("Finite proposal no longer binds final support")
        ranges = projected_ranges(proposal, camera)
        outside = {p for p in fit if not any(low <= rows[p[0]]["y"] <= high for low, high in ranges)}
        sets[ordinal] = dict(fit=fit, final=final)
        details.append(dict(proposal_ordinal=ordinal, image_candidate_index=index,
            trial_index=receipt["trial_index"], sampled_pairs=receipt["sampled_pairs"],
            stored_line=candidate["line"], fit_row_count=len(fit), final_row_count=len(final),
            fit_final_common_count=len(fit & final), fit_only=claims(fit - final),
            rematch_only=claims(final - fit), actual_fit_rows=claims(fit),
            original_projected_component_y_ranges=ranges,
            fit_row_centers_outside_finite_components=claims(outside),
            classification="row center versus union of original projected components; diagnostic only, not a pruning rule"))
    extra = sets[3]["final"] - sets[0]["final"]
    result = dict(case_id="chair01", process_res=504, view_id="view_04",
        gt_read=False, evaluation_read=False, model_calls=0, geometry_refits=0,
        source_hashes=READS, candidates=details,
        candidate_3_final_only_vs_0=claims(extra),
        extra_final_rows_in_actual_fit=claims(extra & sets[3]["fit"]),
        extra_final_rows_not_in_actual_fit=claims(extra - sets[3]["fit"]),
        scope="Deterministic replay reconstructs retained fit lineage after complete pool equality; no historical fit receipt existed.",
        conclusion="Participation can be established; causal sufficiency and physical identity cannot. Finite-external observations remain observations, not certified outliers.",
        elapsed_seconds=time.perf_counter() - started)
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(OUTPUT), candidates=[dict(
        ordinal=d["proposal_ordinal"], fit=d["fit_row_count"], final=d["final_row_count"],
        common=d["fit_final_common_count"], outside=len(d["fit_row_centers_outside_finite_components"]))
        for d in details], extra_final=len(extra), extra_in_fit=len(extra & sets[3]["fit"]),
        elapsed_seconds=result["elapsed_seconds"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recorded_pool", type=Path)
    main(parser.parse_args().recorded_pool)
