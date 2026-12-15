# Image-pool fit provenance: fixed normal-only replay

Run `g2-pool-fit-provenance-dev-20261105-001` records actual pre-OLS support separately from final rematched support. It makes no row-deletion, identity-selection, finite-reconstruction or geometry-policy change. It is a 40-frame-slot normal experiment, not the original 50-configuration photo pipeline or a 96-row quality experiment.

## Fixed inventory and calculation

Two frozen method plans supply eight original raw snapshots: legacy Chair/Aframe and guard Basket/Truss, each at 504/756, with five original frames each. The original full method is taken from the compatible-legacy/all-assignment plans and must hash to each raw artifact's declared method hash. Its `image_hypotheses` settings and every frame's `refit_support_validated=True` are frozen explicitly. No cap8 truncation is applied to the complete pool comparison.

All 40 slots are retained. Identical observation/config/flag content gives 20 unique inputs, so the new function executes exactly 20 times with `require_refit_support=True`, and 20 duplicate slots reuse those complete outputs. Each unique result is validated once, also with explicit `True`. The old enumeration function is never rerun: original saved pools are the controls. All 40 complete pool dictionaries, candidate ordering, coefficients, row matches, sampling and deduplication fields must match exactly, without tolerance or field stripping. Expected retained candidates are 3028 unique and 6056 across slots.

The new replay does execute image-line OLS. Its count is derived from each sampling receipt as `hypotheses_before_deduplication + insufficient_refit_support + insufficient_refit_y_span`. Validation additionally recomputes one OLS for each retained candidate, expected 3028 total. Zero model inference and zero finite 3D reconstruction do not mean zero new arithmetic fitting.

Freeze captures the two method plans, eight raw artifacts, config/protocol and eight directly used source/test files. Normal verifies this compact source inventory once; it does not scan or hash the whole repository. Normal installs the existing GT/evaluation guard, retains failures, and writes a complete immutable manifest. No images, new DA3/model inference, camera calibration, association search, native/common rebuilding, downstream96 batch, scoring, or profiler is used. Automatic retry and post-result tuning are disabled. The root's nine focused core contracts and scoped Ruff passed before runner review; no redundant unit rerun is part of this batch.

## Meaning and limits of receipts

Sidecars are newly reconstructed by deterministic replay. Only after complete old-pool equality may they be described as reconstructed historical fit lineage in this numeric runtime. They are not original historical receipt files, proof of physical identity, or proof that the pool contains every image explanation. The validator checks retained-candidate arithmetic and sampled-pair claims; the separate complete-pool comparison establishes this batch's unchanged consumer inputs.

Every unique result is saved at `unique-inputs/<input_sha256>/pool-provenance.json`; each normal frame record points to it. A separate read-only Chair diagnostic may consume that artifact after full pool equality. The batch itself performs no finite projection or row-deletion analysis.

Run each once after `scripts/Enter-CreatorEnvironment.ps1`, only after explicit root GO:

```powershell
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_pool_fit_provenance.py freeze
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_pool_fit_provenance.py normal
```
