"""Fresh common/quantized/seed inputs from complete hybrid native evidence.

The reference normal supplies only original base/control geometry identities.
No reference graph or saved seed receipt is used for reconstruction.
"""

import copy
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import run_g2_quantized_band_admission as prior
from creator_eval import foreground_support
from creator_eval import rgb_quantized_band_admission as admission
from creator_eval import rgb_safe_pruned_chain_support as safe_pruned
from creator_eval import rgb_stroke_chain_support as stroke
from creator_eval import unified_seed_axis as unified
from creator_eval.chain_partition_readout import support_groups
from creator_eval.common_readout import sample_segments
from creator_eval.rgb_chain_support import chain_support_mask
from creator_eval.rgb_single_axis_readout import MAXIMUM_CURVE_SAMPLES
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, g2 = prior.ROOT, prior.g2
read, write, digest, require = prior.read, prior.write, prior.digest, prior.require
normal_guard, row_key = prior.normal_guard, prior.row_key
BASE_PLANS = dict(legacy="g2-compatible-legacy-regression-20261030-002",
    guard="g2-safe-pruned-search-dev-20261024-001")
VERSION = "hybrid-common-inputs-1"


def source_paths():
    """Only loaded local Python dependencies; no recursive repository scan."""
    paths = {Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and not any(
                    part.startswith(".venv") or part == ".local" for part in path.parts):
                paths.add(path)
    return paths


def same_snapshot(first, second):
    return all(first[k] == second[k] for k in ("cohort", "case_id", "process_res"))


def _run(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / ".runtime/experiments" / path


def _complete(folder):
    plan, data, manifest = [read(folder / n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(plan["gt_read"] is False and data["gt_read"] is False
        and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(folder / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == digest(folder / "plan.json"),
        "Complete bound normal required: " + folder.name)
    return plan, data, manifest


def load_sources(native_run, reference_run):
    """Freeze small metadata; large original base arrays are checked when used."""
    native_run, reference_run = _run(native_run), _run(reference_run)
    native_plan, native, native_manifest = _complete(native_run)
    reference_plan, reference, reference_manifest = _complete(reference_run)
    require(len(native["snapshots"]) == 8 and len(native["rows"]) == 40
        and len(reference["rows"]) == 96, "Complete 8-snapshot/40-family/96-row sources required")
    require(len({row_key(r) for r in reference["rows"]}) == 96, "Unique reference inventory required")
    for cohort in prior.CASES:
        prior.validate_rows([r for r in reference["rows"] if r["cohort"] == cohort], cohort)
    hashes = {g2.relative(folder / name): digest(folder / name)
        for folder in (native_run, reference_run) for name in ("plan.json", "normal.json", "manifest.json")}
    cohorts = copy.deepcopy(reference_plan["input_plan"]["cohorts"])
    base_plans = {}
    for cohort, name in BASE_PLANS.items():
        path = _run(name) / "plan.json"
        base_plans[cohort] = read(path)
        hashes[g2.relative(path)] = digest(path)
        cohorts[cohort]["bindings"] = []
    guard_plan = base_plans["guard"]
    require(guard_plan["chain_policy"] == safe_pruned.chain.DEFAULTS
        and guard_plan["execution_policy"] == safe_pruned.EXECUTION_DEFAULTS,
        "Original guard context policies required")
    snapshots = []
    for original in native_plan["snapshots"]:
        summary = [s for s in native["snapshots"] if same_snapshot(s, original)]
        require(len(summary) == 1, "Unique native snapshot receipt required")
        summary = summary[0]
        source = base_plans[original["cohort"]]
        bindings = [b for b in source["bindings"] if all(b[k] == original[k] for k in ("case_id", "process_res"))]
        require(len(bindings) == 1, "Unique original base binding required")
        binding = bindings[0]
        require(all(binding[k] == original[k] for k in ("raw_path", "rods_path", "anchors")),
            "Hybrid and original base evidence/camera/anchors differ")
        snapshot = copy.deepcopy(original)
        for key in ("base_path", "base_snapshot_id", "camera_span_m", "points_sha256", "point_ids_sha256"):
            if key in binding:
                snapshot[key] = binding[key]
        snapshot["native_path"] = g2.relative(native_run / summary["result_path"])
        hashes[snapshot["native_path"]] = summary["result_sha256"]
        snapshot["native_result_sha256"] = summary["result_sha256"]
        snapshot["families"] = copy.deepcopy([r for r in native["rows"] if same_snapshot(r, original)])
        require(len(snapshot["families"]) == 5, "Five full-pool family receipts required")
        for family in snapshot["families"]:
            require(family["error"] is None and family["family_source_accounting_complete"], "Complete hybrid family required")
            family["path"] = g2.relative(native_run / family["result_path"])
            hashes[family["path"]] = family["result_sha256"]
        for key in ("raw_path", "rods_path"):
            hashes[snapshot[key]] = native_plan["direct_input_hashes"][snapshot[key]]
        base_path = ROOT / snapshot["base_path"]
        manifest = read(base_path / "manifest.json")
        require(manifest["content_id"] == snapshot["base_snapshot_id"], "Original base manifest identity differs")
        hashes[g2.relative(base_path / "manifest.json")] = digest(base_path / "manifest.json")
        snapshot["base_array_hashes"] = {}
        for item in manifest["arrays"].values():
            path = base_path / item["file"]
            require(path.resolve().parent == base_path.resolve(), "Base array must remain inside its original snapshot")
            snapshot["base_array_hashes"][g2.relative(path)] = item["sha256"]
        snapshot["context_builder"] = "safe_pruned" if original["cohort"] == "guard" else "stroke_chain"
        if original["cohort"] == "legacy":
            policy_path = _run(BASE_PLANS["legacy"]) / f"{original['case_id']}-{original['process_res']}" / "context.json"
            saved = read(policy_path)
            require(saved["sha256"] == binding["context_sha256"] == canonical_hash(saved["association"])
                and saved["association"]["policy"] == safe_pruned.chain.DEFAULTS,
                "Original legacy context policy differs")
            snapshot["chain_policy"] = copy.deepcopy(saved["association"]["policy"])
        else:
            policy_path = _run(BASE_PLANS["guard"]) / "plan.json"
            snapshot["chain_policy"] = copy.deepcopy(guard_plan["chain_policy"])
        snapshot["context_policy_source"] = g2.relative(policy_path)
        hashes[snapshot["context_policy_source"]] = digest(policy_path)
        snapshot["execution_policy"] = copy.deepcopy(guard_plan["execution_policy"]) if original["cohort"] == "guard" else None
        snapshots.append(snapshot)
        cohorts[original["cohort"]]["bindings"].append(copy.deepcopy(snapshot))
    require(len({(s["cohort"], s["case_id"], s["process_res"]) for s in snapshots}) == 8,
        "Eight unique snapshot bindings required")
    # Deliberately exclude all old graph, seed, timing and output fields.
    fields = ("cohort", "case_id", "process_res", "variant", "fraction", "kind", "base_snapshot_id",
        "native_state", "native_source_state", "native_segments")
    rows = [{k: copy.deepcopy(row[k]) for k in fields if k in row} for row in reference["rows"]]
    return dict(version=VERSION, snapshots=snapshots, reference_rows=rows, cohorts=cohorts,
        direct_input_hashes=hashes, deferred_base_array_hashes={k: v for s in snapshots for k, v in s["base_array_hashes"].items()},
        source_identities={"native": dict(run_id=native_run.name, plan_sha256=native_manifest["plan_sha256"],
            normal_sha256=native_manifest["normal_sha256"]), "reference": dict(run_id=reference_run.name,
            plan_sha256=reference_manifest["plan_sha256"], normal_sha256=reference_manifest["normal_sha256"])},
        gt_read=False, reference_graphs_used_as_inputs=0, saved_seed_receipt_reads=0)


def inventory(plan):
    return dict(snapshots=len(plan["snapshots"]), rows=len(plan["reference_rows"]),
        family_slots=sum(len(s["families"]) for s in plan["snapshots"]),
        unique_families=len({f["path"] for s in plan["snapshots"] for f in s["families"]}))


class BoundInputs:
    def __init__(self, hashes, counts):
        self.hashes, self.counts, self.cache = hashes, counts, {}

    def load(self, path):
        sha = self.hashes[path]
        if sha not in self.cache:
            data = (ROOT / path).read_bytes()
            require(hashlib.sha256(data).hexdigest() == sha, "Direct input changed: " + path)
            self.cache[sha] = json.loads(data.decode("utf-8-sig"))
            self.counts["unique_json_content_reads"] += 1
        else:
            self.counts["json_content_reuses"] += 1
        return self.cache[sha]


def compact(graph):
    result = g2.sprint.compact(graph)
    selected, readouts = graph.get("selected_candidate"), graph.get("readouts", [])
    result["selected_readout"] = readouts[int(selected)] if isinstance(selected, (int, np.integer)) and 0 <= selected < len(readouts) else None
    return result


class FreshSeeds:
    """Replay the new reader's selected mask once per complete fresh scope."""

    def __init__(self, folder, binding, context, adapter, counts):
        self.folder, self.binding, self.context = folder, binding, context
        self.adapter, self.counts, self.cache, self.failures = adapter, counts, {}, {}

    def recover(self, row, graph):
        selected = graph["selected_readout"]
        require(selected["source"] == graph["selected_source"] == "fixed_seed_expansion"
            and graph["chain_context_sha256"] == self.context["sha256"]
            and graph["full_input_point_count"] == self.adapter.input_point_count
            and graph["supported_base_point_count"] == len(self.adapter.points), "Fresh selected reader identity differs")
        scope = dict(cohort=row["cohort"], case_id=row["case_id"], process_res=row["process_res"],
            base_snapshot_id=row["base_snapshot_id"], base_path=self.binding["base_path"],
            context_sha256=self.context["sha256"], context_path=self.binding["context_path"],
            derived_frames_sha256=self.binding["evidence_sha256"], native_segments_sha256=canonical_hash(row["native_segments"]),
            voxel_size_m=graph["voxel_size"], origin=[0., 0., 0.], selected_candidate=graph["selected_candidate"],
            support_set_sha256=selected["support_set_sha256"], actual_points_sha256=selected["actual_points_sha256"],
            actual_point_count=selected["actual_point_count"], unique_input_count=graph["unique_count"],
            full_curve_sample_count=graph["full_curve_sample_count"], supported_curve_sample_count=graph["supported_curve_sample_count"])
        key = canonical_hash(scope)
        if key in self.failures:
            raise ValueError("Fresh recovery already failed: " + self.failures[key])
        if key in self.cache:
            self.counts["fresh_seed_cache_hits"] += 1
            return self.cache[key]
        try:
            result = self._recover(row, scope, key)
            self.cache[key] = result
            return result
        except Exception as exc:
            self.failures[key] = repr(exc)
            raise

    def _recover(self, row, scope, key):
        size = scope["voxel_size_m"]
        samples = sample_segments(np.asarray(row["native_segments"], float).reshape(-1, 2, 3), size / 2, MAXIMUM_CURVE_SAMPLES)
        mask = chain_support_mask(samples, self.context)
        require(len(samples) == scope["full_curve_sample_count"] and int(mask.sum()) == scope["supported_curve_sample_count"],
            "Fresh native curve sampling differs from reader")
        unique = np.unique(np.concatenate((self.adapter.points, samples[mask])), axis=0)
        require(len(unique) == scope["unique_input_count"], "Fresh unique reader input count differs")
        self.counts["fresh_seed_grouping_calls"] += 1
        matches = [g for g in support_groups(unique, self.context) if g["support_set_sha256"] == scope["support_set_sha256"]]
        require(len(matches) == 1, "Exactly one fresh selected support group required")
        group = matches[0]
        seed_ids = np.asarray(group["indices"], int)
        seed_mask = np.zeros(len(unique), bool)
        seed_mask[seed_ids] = True
        packed = np.packbits(seed_mask, bitorder="little")
        require(hashlib.sha256(packed.tobytes()).hexdigest() == scope["support_set_sha256"], "Fresh seed mask differs")
        local = dict(self.context, association=dict(self.context["association"],
            assignments=group["assignments"], chain_count=len(group["assignments"])))
        pool = np.flatnonzero(chain_support_mask(unique, local))
        local_seeds = np.searchsorted(pool, seed_ids)
        require(np.all(local_seeds < len(pool)) and np.array_equal(pool[local_seeds], seed_ids), "Fresh seeds outside local pool")
        self.counts["fresh_expansion_replays"] += 1
        expansion = foreground_support.fixed_seed_expansion(unique[pool], local_seeds, size, np.zeros(3))
        require(expansion["state"] == "complete" and expansion["reason"] is None, "Fresh fixed seed expansion unavailable")
        actual_ids = pool[expansion["indices"]]
        seeds, actual = unique[seed_ids], unique[actual_ids]
        require(len(actual) == scope["actual_point_count"] and canonical_hash(actual) == scope["actual_points_sha256"]
            and np.isin(seed_ids, actual_ids).all(), "Fresh actual coordinates differ from selected readout")
        folder = self.folder / "recovered-seeds" / key
        folder.mkdir(parents=True, exist_ok=False)
        artifacts = {}
        for name, array in (("seed-points", seeds), ("actual-points", actual), ("packed-seed-mask", packed)):
            path = folder / (name + ".npy")
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            artifacts[name] = dict(path=g2.relative(path), file_sha256=digest(path))
        receipt = dict(scope=scope, scope_sha256=key, source_binding=self.binding, artifacts=artifacts,
            unique_input_sha256=canonical_hash(unique), selected_assignments=group["assignments"],
            selected_assignments_sha256=canonical_hash(group["assignments"]), local_pool_count=len(pool),
            seed_count=len(seeds), actual_point_count=len(actual), seed_points_sha256=canonical_hash(seeds),
            actual_points_sha256=canonical_hash(actual), support_set_sha256=scope["support_set_sha256"],
            verified_actual_count_and_hash=True, recovered_from_new_context=True, profiler_enabled=False, gt_read=False)
        path = folder / "receipt.json"
        write(path, receipt)
        reference = dict(receipt_path=g2.relative(path), receipt_sha256=digest(path), scope_sha256=key,
            **{k: receipt[k] for k in ("seed_count", "actual_point_count", "seed_points_sha256", "actual_points_sha256", "support_set_sha256")})
        return seeds, actual, local, reference


def prepare_snapshot(run, plan, snapshot, *, counts=None):
    """Create twelve fresh quantized rows and in-memory kwargs for unified core.

    A failed snapshot/row stays explicit; no old graph substitutes for it.
    The caller owns unified dispatch and the final complete normal record.
    """
    counts = Counter() if counts is None else counts
    started, stages, errors, inputs, rows = time.perf_counter(), {}, {}, {}, []
    folder = Path(run) / (snapshot["case_id"] + "-" + str(snapshot["process_res"]))
    folder.mkdir(parents=True, exist_ok=False)
    reference = [r for r in plan["reference_rows"] if same_snapshot(r, snapshot)]
    require(len(reference) == 12, "Twelve original geometry slots required")
    binding = {k: copy.deepcopy(snapshot[k]) for k in ("cohort", "case_id", "process_res", "base_path", "base_snapshot_id",
        "camera_span_m", "native_path", "native_result_sha256", "context_builder", "chain_policy", "execution_policy")}
    binding["context_policy_source"] = snapshot.get("context_policy_source")
    binding.update(original_raw_path=snapshot["raw_path"], rods_path=snapshot["rods_path"],
        original_raw_sha256=plan["direct_input_hashes"][snapshot["raw_path"]],
        rods_sha256=plan["direct_input_hashes"][snapshot["rods_path"]],
        family_artifacts=[dict(path=f["path"], sha256=f["result_sha256"]) for f in snapshot["families"]])
    native, context, adapter, recovery = {}, None, None, None
    stage, before = "load_new_evidence", time.perf_counter()
    try:
        bound = BoundInputs(plan["direct_input_hashes"], counts)
        raw, rods, result = [bound.load(snapshot[k]) for k in ("raw_path", "rods_path", "native_path")]
        require(raw["gt_read_during_inference"] is False and rods["gt_read"] is False
            and result["state"] == "complete" and result["error"] is None, "Completed no-GT native snapshot required")
        frames = copy.deepcopy(raw["frames"])
        require(len(frames) == 5 and {f["frame_index"] for f in snapshot["families"]} == set(range(5)), "Complete frame inventory required")
        for record in snapshot["families"]:
            family = bound.load(record["path"])
            require(family["family_source_accounting_complete"], "Full hybrid family accounting required")
            frame = frames[record["frame_index"]]
            require(frame["view_id"] == record["view_id"], "Hybrid frame order differs")
            frame.update(pool=family["pool"], pool_sha256=canonical_hash(family["pool"]),
                full_pool_count=len(family["pool"]["candidates"]), retained_pool_count=min(8, len(family["pool"]["candidates"])))
        require(canonical_hash(frames) == result["evidence_sha256"]
            and canonical_hash(rods["cameras"]) == result["camera_sha256"], "Fresh fullpool/cameras differ from native inputs")
        binding.update(evidence_sha256=canonical_hash(frames), camera_sha256=canonical_hash(rods["cameras"]),
            raw_path=g2.relative(folder / "derived-frames.json"), context_path=g2.relative(folder / "context.json"))
        write(folder / "derived-frames.json", dict(frames=frames, original_raw_path=snapshot["raw_path"],
            original_raw_sha256=binding["original_raw_sha256"], native_result_sha256=binding["native_result_sha256"], gt_read=False))
        binding["derived_frames_file_sha256"] = digest(folder / "derived-frames.json")
        for arm in g2.ARMS[:-1]:
            old = [r for r in reference if r["variant"] == arm]
            require(len(old) == 2 and all(r["base_snapshot_id"] == binding["base_snapshot_id"] for r in old)
                and all(canonical_hash(r["native_segments"]) == canonical_hash(old[0]["native_segments"]) for r in old),
                "Original base/control geometry differs between scales")
            value = result["arms"][arm] if arm in ("baseline", "cylinder_support") else dict(
                state=old[0]["native_source_state"], segments=old[0]["native_segments"])
            native[arm] = dict(state=value["state"], segments=np.asarray(value["segments"], float).reshape(-1, 2, 3),
                native_state="complete" if arm in ("baseline", "cylinder_support") else old[0]["native_state"],
                reused=arm not in ("baseline", "cylinder_support"))
        stages[stage] = time.perf_counter() - before
        stage, before = "context", time.perf_counter()
        counts["context_build_calls"] += 1
        if snapshot["cohort"] == "guard":
            context = safe_pruned.build_context(frames, rods["cameras"], snapshot["anchors"],
                policy=snapshot["chain_policy"], execution_policy=snapshot["execution_policy"])
        else:
            context = stroke.build_context(frames, rods["cameras"], snapshot["anchors"], policy=snapshot["chain_policy"])
        context["raw_frames"] = frames
        binding["context_sha256"] = context["sha256"]
        write(folder / "context.json", dict(sha256=context["sha256"], association=context["association"],
            context_builder=binding["context_builder"], source_binding=binding, gt_read=False))
        binding["context_file_sha256"] = digest(folder / "context.json")
        stages[stage] = time.perf_counter() - before
        stage, before = "boundary", time.perf_counter()
        try:
            counts["boundary_refinement_calls"] += 1
            refinement = g2.method.refine_boundary(native["baseline"]["segments"], context)
            native["baseline_boundary"] = dict(state=refinement["state"], segments=refinement["segments"],
                native_state="complete", reused=False)
            write(folder / "refinement.json", dict(refinement=refinement, policy=g2.method.POLICY,
                original_native_segments=native["baseline"]["segments"], context_sha256=context["sha256"], gt_read=False))
        except Exception as exc:
            errors["baseline_boundary"] = repr(exc)
        stages[stage] = time.perf_counter() - before
        write(folder / "native-inputs.json", dict(arms=native, source_binding=binding, gt_read=False))
        stage, before = "base_and_reader", time.perf_counter()
        bound.load(g2.relative(ROOT / snapshot["base_path"] / "manifest.json"))
        for path, sha in snapshot["base_array_hashes"].items():
            require(digest(ROOT / path) == sha, "Original base array changed: " + path)
            counts["base_array_hash_checks"] += 1
        counts["base_snapshot_loads"] += 1
        base = g2.point.compose(ROOT / snapshot["base_path"])
        require(base["base_snapshot_id"] == binding["base_snapshot_id"], "Original composed base differs")
        for key, array in (("points_sha256", "points"), ("point_ids_sha256", "point_ids")):
            if key in snapshot:
                require(g2.upstream.array_hash(base[array]) == snapshot[key], "Original base content hash differs")
        counts["reader_initialization_calls"] += 1
        adapter = g2.BracketedOccupancyReadout(base["points"], context)
        recovery = FreshSeeds(folder, binding, context, adapter, counts)
        stages[stage] = time.perf_counter() - before
    except Exception as exc:
        errors["snapshot"] = repr(exc)
        errors["stage"] = stage
        stages[stage] = time.perf_counter() - before
    for old in reference:
        row = {k: copy.deepcopy(old[k]) for k in ("cohort", "case_id", "process_res", "variant", "fraction", "kind") if k in old}
        row.update(track="hybrid_common", cached_readout=False, base_snapshot_id=binding["base_snapshot_id"],
            context_sha256=binding.get("context_sha256"), native_input_reused=old["variant"] in ("base", "depth_tls_single_span", "depth_ransac_single_span"),
            pre_admission_graph=None, error=None, admission_error=None, seed_recovery=None)
        arm, before = row["variant"], time.perf_counter()
        try:
            require("snapshot" not in errors, "Snapshot preparation failed: " + str(errors.get("snapshot")))
            require(arm not in errors and arm in native, "Native/boundary input unavailable: " + str(errors.get(arm)))
            row.update(native_segments=native[arm]["segments"], native_state=native[arm]["native_state"],
                native_source_state=native[arm]["state"])
            counts["common_readout_calls"] += 1
            pre = compact(adapter(np.asarray(row["native_segments"], float).reshape(-1, 2, 3),
                dict(voxel_size=binding["camera_span_m"] * row["fraction"], origin=[0., 0., 0.])))
            row["reader_elapsed_seconds"] = time.perf_counter() - before
            row["pre_admission_graph"] = copy.deepcopy(pre)
            row["pre_admission_sha256"] = canonical_hash(pre)
            before = time.perf_counter()
            counts["quantized_admission_calls"] += 1
            graph = admission.admit_graph(pre, context)
            row["graph"], row["quantized_graph_sha256"] = graph, canonical_hash(graph)
            row["admission_elapsed_seconds"] = time.perf_counter() - before
            before = time.perf_counter()
            route = unified.route(graph, pre)
            seeds, actual, local = None, None, None
            if route != "passthrough":
                seeds, actual, local, row["seed_recovery"] = recovery.recover(row, pre if route == "rejected_seed" else graph)
            row["unified_route"] = route
            row["unified_input_binding"] = unified.input_binding(graph, pre, seeds, actual, local)
            inputs[row_key(row)] = dict(binding=row["unified_input_binding"], pre_admission_graph=pre,
                seed_points=seeds, actual_points=actual, local_context=local)
            row["fresh_input_elapsed_seconds"] = time.perf_counter() - before
        except Exception as exc:
            row.update(error=repr(exc), graph=dict(state="error", reason=repr(exc), segments=[]))
            row.setdefault("native_segments", [])
            row.setdefault("native_state", "error")
            row.setdefault("native_source_state", "unavailable")
            counts["failed_prepared_rows"] += 1
        rows.append(row)
    write(folder / "input-preparation.json", dict(source_binding=binding, stage_elapsed_seconds=stages,
        errors=errors, counts=dict(counts), rows=len(rows), successful_inputs=len(inputs),
        elapsed_seconds=time.perf_counter() - started, gt_read=False, profiler_enabled=False))
    return dict(rows=rows, inputs=inputs, source_binding=binding, stage_elapsed_seconds=stages,
        errors=errors, elapsed_seconds=time.perf_counter() - started)
