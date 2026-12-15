# Unified seed-axis dispatcher: immutable reproduction

Run `g2-unified-seed-axis-dev-20261105-001` joins the validated live and rejected-seed routes without changing their geometry. It is one 96-row CPU reproduction from saved normal inputs, not a quality improvement experiment, the original 50-photo pipeline, or an independent test.

The config fixes source and reference identities. Inputs are the complete quantized normal and original pre-admission graphs. The live plan provides 29 original saved seed receipts. For 12 rejected inputs, the helper constructs the original selected-input scope and reads the corresponding receipt directly from the previous recovery run. No final reference normal graph is read during preparation or normal. The remaining 55 rows supply no arrays. All 41 selected-input rows use 20 unique receipts across four restored snapshots. Original expansion replay, model inference, candidate cache reuse and score calls are zero.

`g2_unified_seed_inputs.load_plan`, `inventory` and `UnifiedSeedInputs.recover_one` are shared with offline preparation. They validate direct raw/camera/context/base/receipt/array identities and reconstruct original local assignments from saved seed and actual arrays. They do not write recovery artifacts, enumerate new associations, or reconstruct finite candidates. Freeze and normal install the existing GT/evaluation audit guard. Direct source validation is nonrecursive.

The new dispatcher is called 96 times: 29 admitted seeds, 12 rejected seeds and 55 passthrough inputs. Nonrejected rows retain the existing live entry, including its passthrough receipts; rejected rows use the validated rejected-seed entry. The dispatcher returns its child's entire graph unchanged. Per-row failures remain in the complete normal inventory. Core function calls are measured using the same scoped Python call profiler as the previous live reproduction; input reconstruction counters remain separate.

The final core passed nine focused contract cases, including the repaired passthrough pre/post binding: preserved fields and the discarded selected-readout source/hash must match, in addition to original geometry/admission metadata. Scoped Ruff passed. The old broad test inventory is not rerun by this experiment.

Only after all 96 outputs and their immutable manifest exist may comparison open the reference normal. Every complete graph and every native-field hash must equal the reference, with no receipt stripping or geometry-only approximation. A mismatch blocks score inheritance and leaves comparison errors visible. When all match, existing common/native scores are copied from the predeclared reference evaluation, yielding zero fresh scores. The inherited quality limits remain unchanged, including four historical Chair504 clean-recall deficits and incomplete Aframe coverage.

The final source snapshot must include the shared input helper, new dispatcher/tests and offline host integration before formal GO. Run each command once after `scripts/Enter-CreatorEnvironment.ps1`; do not overwrite or retry this run:

For the explicitly requested G3 check, normal also serializes three jobs using already recovered inputs under `.runtime/jobs/g3-unified-axis-20261105-001`: `rejected` and `cancel` use legacy/Aframe504/base/.005, and `admitted` uses legacy/Aframe756/base/.005. The document ID is `g3-unified-validation-20261105`. These fixed display/test examples call only `offline_axis_job.prepare`; they do not run an additional algorithm, select inference cases, affect any normal output, or participate in comparison. Export receipts/errors are recorded separately.

```powershell
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_unified_seed_axis.py freeze
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_unified_seed_axis.py normal
& .\backends\da3\.venv\Scripts\python.exe scripts\run_g2_unified_seed_axis.py compare
```
