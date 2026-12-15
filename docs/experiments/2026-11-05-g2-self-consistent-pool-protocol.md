# Self-consistent retained pools: fixed normal-input experiment

Run `g2-self-consistent-pool-dev-20261105-001` uses `orthogonal-fixed-support-pool-1` with `maximum_iterations=32`. The only new pool entry is `rod_self_consistent_pool.refine_pool(source_pool, observations, image_config, maximum_iterations=32)`. It operates on the original saved retained pool. It does not enumerate a new hypothesis inventory, replay historical RNG/OLS, expand cap8, or change a downstream acceptance rule.

This is a normal-input development experiment with 40 frame slots and 16 native arm slots. It is not the original 50-configuration photo pipeline, a downstream 96-row experiment, an independent object test, or quality acceptance. No result from this run is already claimed in this protocol.

## Frozen inputs and complete inventory

The preceding provenance run is `g2-pool-fit-provenance-dev-20261105-001`, with plan SHA256 `f732202cda4a7592bc7d392a38c2c2a9e2b3ae02ef9d7f39a534d6eb24d14dd3` and normal SHA256 `5fb243c7c9a878e308911279dee06af8ef5c8670771b03d20d739b7eb9b521a1`. It supplies the verified normal input/provenance inventory. Actual `source_pool` values come directly from the original raw saved pools; the previous sidecars do not replace those pools with newly enumerated candidates.

The two original method plans remain `g2-compatible-legacy-regression-20261030-002` and `g2-all-assignment-identity-dev-20261029-001`, with their exact hashes in the config. Both retain original method SHA256 `b33ce471de3fbe6b7387d78494c7675108a68793fa9d68711a5eb6a1f4c3072e`. The unchanged image configuration is minimum rows 52, minimum Y span 150, inlier distance 1.2 px, trials 1024, seed 19092027, deduplication separation 1 px, and maximum models 8. The trials/seed remain input identity fields; this stage does not rerun their enumeration.

The inventory is eight raw snapshots: legacy Chair/Aframe and guard Basket/Truss, each at 504/756 with five frames. All 40 frame slots must be represented. Exact complete normal input identity permits 20 unique refinement calls and 20 complete-input reuses. The source inventory has 3028 unique retained candidates and 6056 across slots. These are input counts, not a requirement that normalized outputs retain the same number of distinct resolved groups.

The latest native controls come directly from `g2-unified-seed-axis-dev-20261105-001/normal.json`, SHA256 `c954f04f4fe6386978b7f04db08091710fc16bb085ed02ecd9cf1480a5879efb`. Both scales must agree on each native control. Guard controls additionally match the original saved rods method geometry and state before this run can freeze.

The runner saves all 40 full pool results and their source/reuse identities before beginning any native reconstruction. A failure is recorded for its slot; it does not remove that slot or stop the rest of the fixed batch. Complete-pool records retain candidates outside cap8 even though native consumers remain conditional on cap8.

## Normalization and unresolved cases

Only explanations retained in the original pool may be normalized. A cycle, iteration-cap stop, support shrinkage or degenerate fit preserves the original fallback and sets normalization completeness to false. Such a fallback is not relabelled as a resolved new explanation. A per-view exception is an explicit error, not a successful empty pool.

This experiment does not recover trials discarded by the old RANSAC ranking/deduplication. The new `source_sampling` field carries historical sampling metadata only; it does not assert new RNG draws. New TLS calls are reported from each unique result's declared `counts`, separately from zero historical OLS replay and zero new image-pool enumeration.

Resolved entries may merge their provenance only when their original observation-pair sets are exactly equal. Similar coefficients, shared rows, close geometry, or partial overlap do not establish that equality. Receipts remain conditional on the original retained candidates and finite cap8 inventory; they do not establish physical uniqueness or completeness of every image explanation.

`maximum_iterations=32` and all rules are frozen before the normal run. If Chair has no legal improvement, the result stays negative or unresolved. There is no increased budget, adjusted rule, automatic retry or best-of-multiple-run selection after inspecting that outcome.

## Native reconstruction boundary

Every snapshot first checks every one of its frame results. If any view has `normalization_complete=false` or an error, that snapshot's native arms are explicitly blocked. The remaining snapshots and the full 40-slot record still finish. Blocked arms must not be presented as successful empty geometry or as unchanged cached outcomes.

For a complete snapshot, compare each complete cap8 candidate record with the directly bound original input. Count-only or geometry-only equality is insufficient. Only a change in that complete finite consumer input permits new native reconstruction. If cap8 is unchanged, reuse the original native output with its exact direct source binding, and report it as cached rather than newly computed.

There are 16 native arm slots over eight snapshots. Changed complete legacy inputs use the original sequence **all-assignment → cylinder → all-finite → compatible selector**, with at most eight legacy arm bundles rebuilt. Changed complete guard inputs use **`reconstruct_fixture_narrow` with its original native gates**, with at most eight original-method finite results rebuilt. Guard native reconstruction must not be replaced by the historical expanded-selector path. These are maximum new calculation counts, not promises that all arms will change or be admissible.

Derived frame full/retained counts reflect the new pool. Native receipts explicitly identify the normalized supplied-pool cap8 scope and new image-pool method version. The old finite method SHA identifies unchanged downstream parameters only; it does not identify the new complete image generator.

The native stage reports new, cached, blocked and failed outcomes separately with direct source identity. It does not run common readout, context construction, boundary patching or downstream96. No GT, scores, model inference or profiler is used. Numeric normalization and permitted native geometry calculations are new arithmetic; zero model calls does not mean zero computation.

## Execution and stop conditions

Freeze captures this config/protocol, the directly required source inventory and original input identities; it does not recursively scan ancestors or modify a frozen source/result. Normal verifies those bindings and uses the existing GT/evaluation read guard. The normal record and terminal manifest retain all failures, pool provenance, native arm states, reuse sources and actual calculation counts.

Both commands run once, only after explicit root GO and after loading the existing environment. No batch run or test is performed by authoring this protocol.

```powershell
. .\scripts\Enter-CreatorEnvironment.ps1
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_self_consistent_pool.py freeze
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_self_consistent_pool.py normal
```

Input/source mismatch stops execution as a failure. A normalization failure blocks the affected native snapshot while preserving the full pool batch. An unchanged or unsuccessful Chair outcome does not authorize tuning or an extra run. Any later algorithm change needs a new protocol, method identity and run directory.

The target structural gain gate is specifically Chair01 at 504, baseline: its directly bound original state must be nonaccepted and its newly complete native result must be accepted. An already accepted control, another resolution, a cached result, or a blocked snapshot cannot trigger this gate. Even a passed structural gate only permits later review, not an automatic common/96 run.
