# Rejected seed axis: frozen development protocol

Run `g2-rejected-seed-axis-dev-20261105-001` is one immutable 96-row CPU stage experiment. It is not the original 50-photo end-to-end pipeline, a new object evaluation, or an independent test. No new DA3/model inference, annotations, calibration, native fitting, context search, physical DeepSeek calls, or threshold tuning are authorized by this run.

## Fixed inputs and eligibility

The exact plan, normal and evaluation identities are declared in `configs/g2_rejected_seed_axis_dev_v1.json`. Current output is the completed `g2-live-seed-axis-dev-20261105-002` normal. The rejected graph and its original `pre_admission_graph` come directly from the completed `g2-quantized-band-admission-dev-20261101-001` normal. Original base snapshots are augmented from the cohort's original base plan; raw/rods/context bindings remain those in the quantized plan, which must match the current live plan. Only direct bound files and selected receipts are checked; no recursive ancestor replay is performed.

Eligibility uses graph state alone: complete but empty quantized graph, admission status `abstained`, and complete nonempty original graph whose selected source is `fixed_seed_expansion`. Inventory before freeze found 12 eligible rows and 84 bypass rows. All 96 are retained, including errors. Case, resolution, arm, fraction, physical scores, and GT are never selection rules. Every ineligible full current normal row remains exactly unchanged.

## Normal stage

Freeze and normal use the existing truth/evaluation audit guard. Freeze copies source, core tests, config, protocol and cached normal inventories, and hashes direct raw, context, base and source inputs. The normal stage may run once after seven core counterexamples and scoped lint/import checks pass. It reconstructs the already selected seed membership and historical actual-point expansion, verifying mask, actual point hash/count, assignment, context, native input and base identity. Replay and local reconstruction caches are separate, to prevent the shared old helper cache formats from colliding.

Each eligible row binds the original unadmitted graph, empty quantized rejection, seed/actual arrays and local RGB context. The core first reproduces the original rejection, then fits from original seed points, clips by the original RGB context, applies unchanged quantized admission, and only after acceptance bridges short internal holes within original occupied components. No admission threshold changes. Failures remain error rows; rejected proposals remain empty with a receipt. Unaffected live outputs are not rebuilt. Execution counters distinguish original expansion replay, historical TLS, original selected-assignment reconstruction, seed-axis fitting, RGB clipping, parent/candidate admission and bridging.

## Evaluation and gates

Evaluation starts once and only after a complete immutable normal manifest contains all 96 rows. Exact current geometry/native scores are cached; changed common geometry uses the existing `score_geometry` and predeclared GT manifest hashes. Native scores are reused only after native hash equality. Compare all 96 against current live and quantized controls; compare the legacy 48 against original 2026-10-18 cached controls after checking normal geometry identity.

A route fails if it gives no current recovery gain, has an execution/scoring error, or adds false length, guarded-gap false length, or a clean-recall loss relative to current or quantized controls. Stable promotion additionally remains blocked for any original historical clean-recall loss, false-length increase, or guarded-gap increase. Report old deficits separately from new regressions. Preserve every failure and stop; do not change thresholds, remove cases, overwrite this run, or rerun it after scores. The output is a development result only.

Commands, each once in order after `scripts/Enter-CreatorEnvironment.ps1`:

```powershell
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_rejected_seed_axis.py freeze
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_rejected_seed_axis.py normal
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_rejected_seed_axis.py evaluate
```
