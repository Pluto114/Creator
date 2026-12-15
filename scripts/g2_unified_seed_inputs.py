"""Read bound original inputs for unified seed refinement; never load final graphs."""

import copy
from collections import Counter

import g2_selected_seed_replay as replay
import run_g2_quantized_band_admission as prior
import run_g2_seed_anchored_axis as base
from creator_eval import unified_seed_axis as method
from creator_eval.rod_fixture_finite import canonical_hash

ROOT, read, digest, require = prior.ROOT, prior.read, prior.digest, prior.require
normal_guard = prior.normal_guard
QUANTIZED_RUN = "g2-quantized-band-admission-dev-20261101-001"
LIVE_INPUT_RUN = "g2-live-seed-axis-dev-20261105-002"
RECOVERY_RUN = "g2-rejected-seed-axis-dev-20261105-001"


def source_dir(name):
    return ROOT / ".runtime/experiments" / name


def seed_scope(row, graph, binding):
    selected = graph["selected_readout"]
    return dict(cohort=row["cohort"], case_id=row["case_id"], process_res=row["process_res"],
        base_snapshot_id=row["base_snapshot_id"], base_path=binding["base_path"],
        context_sha256=binding["context_sha256"], context_path=binding["context_path"],
        native_segments_sha256=canonical_hash(row["native_segments"]), voxel_size_m=graph["voxel_size"],
        origin=[0., 0., 0.], selected_source=selected["source"], selected_candidate=graph["selected_candidate"],
        support_set_sha256=selected["support_set_sha256"], actual_points_sha256=selected["actual_points_sha256"],
        actual_point_count=selected["actual_point_count"], unique_input_count=graph["unique_count"],
        full_curve_sample_count=graph["full_curve_sample_count"], supported_curve_sample_count=graph["supported_curve_sample_count"])


def inventory(plan):
    counts = Counter(method.route(r["graph"], r["pre_admission_graph"]) for r in plan["rows"])
    for cohort in prior.CASES:
        prior.validate_rows([r for r in plan["rows"] if r["cohort"] == cohort], cohort)
    return dict(rows=len(plan["rows"]), routes=dict(counts), references=len(plan["references"]),
        unique_receipts=len({r["reference"]["receipt_path"] for r in plan["references"]}))


def load_plan():
    """Load only quantized normals, source plans and direct saved input receipts."""
    source = source_dir(QUANTIZED_RUN)
    quantized, data, manifest = [read(source / n) for n in ("plan.json", "normal.json", "manifest.json")]
    require(data["gt_read"] is False and quantized["gt_read"] is False
        and manifest["state"] == "normal_complete"
        and manifest["normal_sha256"] == digest(source / "normal.json")
        and manifest["plan_sha256"] == data["plan_sha256"] == digest(source / "plan.json"),
        "Complete original quantized input required")
    live_path, recovered_path = source_dir(LIVE_INPUT_RUN), source_dir(RECOVERY_RUN)
    live, recovered, recovered_manifest = read(live_path / "plan.json"), read(recovered_path / "plan.json"), read(recovered_path / "manifest.json")
    require(live["gt_read"] is False and recovered["gt_read"] is False
        and recovered_manifest["state"] == "normal_complete"
        and recovered_manifest["plan_sha256"] == digest(recovered_path / "plan.json"), "Completed saved-input sources required")
    paths = {source / n for n in ("plan.json", "normal.json", "manifest.json")}
    paths.update((live_path / "plan.json", recovered_path / "plan.json", recovered_path / "manifest.json"))
    cohorts = copy.deepcopy(quantized["cohorts"])
    routes = {prior.row_key(r): method.route(r["graph"], r["pre_admission_graph"]) for r in data["rows"]}
    for row in data["rows"]:
        require(canonical_hash(row["pre_admission_graph"]) == row["pre_admission_sha256"], "Pregraph identity differs")
    for cohort, metadata in cohorts.items():
        for binding in metadata["bindings"]:
            active = [r for r in data["rows"] if r["cohort"] == cohort and replay.same_snapshot(r, binding)
                and routes[prior.row_key(r)] != "passthrough"]
            if not active:
                continue
            original_path = source_dir(replay.BASE_PLAN_RUN[cohort]) / "plan.json"
            original = read(original_path)
            paths.add(original_path)
            original_binding = next(b for b in original["bindings"] if replay.same_snapshot(b, binding))
            require(all(original_binding[k] == binding[k] for k in ("raw_path", "rods_path")), "Original base raw inputs differ")
            for name in ("base_path", "base_snapshot_id"):
                binding[name] = original_binding[name]
            require(all(r["base_snapshot_id"] == binding["base_snapshot_id"] for r in active), "Base snapshot differs")
            for name, sha in binding["input_hashes"].items():
                require(digest(ROOT / name) == sha, "Original context input differs: " + name)
                paths.add(ROOT / name)
            base_path = ROOT / binding["base_path"]
            base_manifest = read(base_path / "manifest.json")
            require(base_manifest["content_id"] == binding["base_snapshot_id"], "Base manifest differs")
            paths.add(base_path / "manifest.json")
            for item in base_manifest["arrays"].values():
                path = base_path / item["file"]
                require(path.parent == base_path and digest(path) == item["sha256"], "Base array differs")
                paths.add(path)
    live_refs = {prior.row_key(r): r["reference"] for r in live["recovered_refs"]}
    references = []
    for row in data["rows"]:
        branch = routes[prior.row_key(row)]
        if branch == "passthrough":
            continue
        binding = next(b for b in cohorts[row["cohort"]]["bindings"] if replay.same_snapshot(row, b))
        graph = row["pre_admission_graph"] if branch == "rejected_seed" else row["graph"]
        scope = seed_scope(row, graph, binding)
        scope_sha = canonical_hash(scope)
        if branch == "admitted_seed":
            reference = copy.deepcopy(live_refs[prior.row_key(row)])
            receipt_path = ROOT / reference["receipt_path"]
            require(digest(receipt_path) == reference["receipt_sha256"], "Saved live input receipt differs")
        else:
            receipt_path = recovered_path / "recovered-seeds" / scope_sha / "receipt.json"
            receipt = read(receipt_path)
            reference = dict(scope_sha256=scope_sha, receipt_path=prior.g2.relative(receipt_path),
                receipt_sha256=digest(receipt_path), **{k: receipt[k] for k in
                    ("seed_points_sha256", "seed_count", "actual_point_count", "support_set_sha256", "actual_points_sha256")})
        receipt = read(receipt_path)
        require(receipt["scope"] == scope and receipt["scope_sha256"] == reference["scope_sha256"] == scope_sha
            and receipt["gt_read"] is False and receipt["verified_actual_count_and_hash"] is True,
            "Saved recovery is detached from original selected input")
        paths.add(receipt_path)
        for artifact in receipt["artifacts"].values():
            path = ROOT / artifact["path"]
            require(digest(path) == artifact["file_sha256"], "Saved seed/actual artifact differs")
            paths.add(path)
        references.append(dict(row_key=list(prior.row_key(row)), cohort=row["cohort"], route=branch, reference=reference))
    identities = dict(quantized=dict(run_id=QUANTIZED_RUN, plan_sha256=manifest["plan_sha256"], normal_sha256=manifest["normal_sha256"]),
        live_inputs=dict(run_id=LIVE_INPUT_RUN, plan_sha256=digest(live_path / "plan.json")),
        rejected_inputs=dict(run_id=RECOVERY_RUN, plan_sha256=recovered_manifest["plan_sha256"],
            normal_sha256=recovered_manifest["normal_sha256"], reference_normal_opened=False))
    plan = dict(rows=data["rows"], cohorts=cohorts, references=references, source_identities=identities,
        direct_input_hashes={prior.g2.relative(p): digest(p) for p in sorted(paths)},
        saved_candidate_graph_reads=0, original_expansion_replays=0, gt_read=False)
    require(inventory(plan) == dict(rows=96, routes=dict(passthrough=55, rejected_seed=12, admitted_seed=29),
        references=41, unique_receipts=20), "Fixed original 96-row input inventory differs")
    return plan


class UnifiedSeedInputs:
    """Restore original inputs only; no candidate generation and no filesystem writes."""

    def __init__(self, plan, counts=None):
        self.plan = plan
        self.counts = Counter() if counts is None else counts
        self.rows = {prior.row_key(r): r for r in plan["rows"]}
        self.references = {tuple(r["row_key"]): r["reference"] for r in plan["references"]}
        self.contexts, self.failures = {}, {}

    def recover_one(self, row):
        key = prior.row_key(row)
        require(key in self.rows and canonical_hash(row) == canonical_hash(self.rows[key]), "Original normal row required")
        pre, graph = row["pre_admission_graph"], row["graph"]
        branch = method.route(graph, pre)
        self.counts["input_recovery_calls"] += 1
        seeds, actual, local, reference = None, None, None, None
        if branch != "passthrough":
            snapshot_key = (row["cohort"], row["case_id"], row["process_res"])
            if snapshot_key in self.failures:
                raise ValueError("Previous snapshot restore failed: " + self.failures[snapshot_key])
            if snapshot_key not in self.contexts:
                binding = next(b for b in self.plan["cohorts"][row["cohort"]]["bindings"] if replay.same_snapshot(row, b))
                try:
                    # recover_saved never uses this run path for writing.
                    self.contexts[snapshot_key] = base.OriginalLocalContext(source_dir(RECOVERY_RUN), binding, self.counts)
                except Exception as exc:
                    self.failures[snapshot_key] = repr(exc)
                    raise
            reference = self.references[key]
            parent = dict(row, graph=pre) if branch == "rejected_seed" else row
            seeds, actual, local, _ = self.contexts[snapshot_key].recover_saved(parent, reference)
        else:
            self.counts["passthrough_input_calls"] += 1
        return dict(route=branch, pre_admission_graph=pre, seed_points=seeds, actual_points=actual,
            local_context=local, binding=method.input_binding(graph, pre, seeds, actual, local),
            seed_recovery=copy.deepcopy(reference), gt_read=False)
