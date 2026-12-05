# Decisions and verification history

This is the compact history. [Status](../STATUS.md) holds current work and limits;
[the code map](research_framework.md) describes implemented responsibilities.
Original session logs and complete proposals remain in
[the snapshot before cleanup](https://github.com/jaworekk85/EdgeAI/tree/1d958ab).

## Approved milestones

| Date | Milestone | Commit | Verification at that boundary |
| --- | --- | --- | --- |
| 2026-10-10 | Phase 0: package skeleton and architecture only | [e8d9812](https://github.com/jaworekk85/EdgeAI/commit/e8d9812) | Syntax/imports, packaging and ignore rules; no implementation tests |
| 2026-10-11 | Phase 1: core contracts and scientific invariants | [a68189e](https://github.com/jaworekk85/EdgeAI/commit/a68189e) | 84 passed, 2 Windows symlink skips |
| 2026-10-11/12 | Phase 2: CPU reference and profiling | [d40f9df](https://github.com/jaworekk85/EdgeAI/commit/d40f9df) | 112 passed, 2 skips; core-only 99 passed, 15 skips |
| 2026-10-12 | Phase 3A: offline telemetry and sustained CPU | [a0e7546](https://github.com/jaworekk85/EdgeAI/commit/a0e7546) | 159 passed, 2 skips; core-only 143 passed, 18 skips |
| 2026-10-13 | Phase 4: CPU compression tooling | [f09fe64](https://github.com/jaworekk85/EdgeAI/commit/f09fe64) | 188 passed, 2 skips; core-only 152 passed, 38 skips |
| 2026-10-14 | Authorized INT8 quality diagnosis | [1d958ab](https://github.com/jaworekk85/EdgeAI/commit/1d958ab) | 191 passed, 2 skips, including 3 independent numerical diagnostic checks |

Core-only verification blocks optional inference/export/image/memory/plot/hardware
imports; skips reflect optional fixtures and opt-in public runs. Full boundary
checks included the relevant prepared public smoke. These counts describe their
Git revisions, not a promise about other environments.

## Decisions that still matter

**Core (Phase 1).** Use standard-library dataclasses, strict serialization and
explicit constructors. Reject unknown/nonfinite metadata. Capture Git commit and
dirty state, runtime versions and host observations automatically. Keep private
routing, measured/estimated energy, comparison guards and exclusive writes in code.
Write incomplete first and complete last; API immutability is not filesystem
write protection. No license was selected.

**CPU reference (Phase 2).** Use MobileNetV3 Small/Large, explicit ImageNet V1
weights and twenty seeded Imagenette validation images. Labels remain ImageNet-1K
indices, not a ten-class remapping. Prepare assets separately; run each config in
a fresh CPU worker with explicit settings. The first four-run CLI took 16.795 s,
including startup/reports/storage but excluding downloads/export. This validates
plumbing, not research accuracy or hardware efficiency.

FP32 export parity requires identical top-1 and `rtol=1e-4, atol=5e-5`. The initial
`atol=1e-5` rejected a near-zero 1.78e-5 discrepancy; the change was explicit.
Observed maximum absolute errors were Small 4.63e-5, Large 1.83e-5.
The pinned Python 3.10 Windows CPU stack and setup are in
[CPU usage](cpu_reference.md). ONNX IR 1.0 incompatibility was resolved with 0.1.12.

**Deferred hardware (3A/3B).** The user approved the split on 2026-10-12 while
waiting for a device. The specification was amended: independently reviewed CPU
parts of 4–6 can proceed before 3B. Replay always uses synthetic power/clocks;
sustained CPU latency drift carries no thermal attribution. Short two-second
public checks validate sustained stopping/counting, not minute-scale thermals.
See the [roadmap](cpu_hardware_roadmap.md) and [device gate](hardware_setup.md).

**Compression (Phase 4).** Preserve canonical checkpoint identity and add derived
artifact hashes, calibration provenance and hashed CPU kernel evidence. INT8 uses
separate training calibration; INT4 covers classifier MatMul weights only.
Channel/2:4/unstructured pruning use dense masks with unchanged shapes/biases.
FP16 tensor dtype does not prove native CPU half arithmetic. ORT preprocessing
uses its file-path API after a ModelProto call exposed external-initializer errors;
failed preparations were retained. The first eight-run compression CLI took
23.046 s. Usage/limitations are maintained in [compression guidance](phase_4_usage.md).

**INT8 diagnosis.** Architecture and targeted controls were recorded before each
diagnostic extension. No scales were refitted and no training/search was performed.
Activation QDQ alone reproduced the quality collapse; coarse shared activation
steps lose small channel signals at the first depthwise input. See
[the retained evidence and reproduction](int8_diagnosis.md). No corrected recipe
was selected.

## Original proposals

These are fixed historical documents; current commands are in the usage guides.

- [Phase 0 architecture](https://github.com/jaworekk85/EdgeAI/blob/e8d9812/docs/research_framework.md).
- [Phase 2 proposal](https://github.com/jaworekk85/EdgeAI/blob/1d958ab/docs/phase_2_plan.md).
- [Phase 3A proposal](https://github.com/jaworekk85/EdgeAI/blob/1d958ab/docs/phase_3a_plan.md).
- [Phase 4 proposal](https://github.com/jaworekk85/EdgeAI/blob/1d958ab/docs/phase_4_plan.md).
- [INT8 diagnostic plan](https://github.com/jaworekk85/EdgeAI/blob/1d958ab/docs/int8_diagnostic_plan.md).
- [Full session log through the diagnosis](https://github.com/jaworekk85/EdgeAI/blob/1d958ab/STATUS.md).

## 2026-10-15 — maintenance

The user requested code and Markdown cleanup before further phase work. The plan
was recorded in status before implementation: reuse worker/config/baseline and
prepared-matrix validation; simplify diagnostic aggregation; consolidate completed
plans and session history; keep one current status page and a documentation index.
No recipe, schema, hardware gate or phase authorization changed.

Verification: 191 passed, 2 Windows symlink skips in 113.73 s, including public
ordinary/sustained/compression smoke. Fresh diagnostic evidence is in ignored
`artifacts/compression_diagnostics/20261014T232246821113Z_b26ef67848/`:
predictions/settings match the retained diagnosis exactly and all tensor/channel
statistics agree within `1e-12`. Source/output hashes, old schema-2/3 reads,
corrupt-baseline refusal, lint and documentation links were verified.

The user subsequently requested a clear capabilities/experiments guide. Added
[a Polish overview](mozliwosci_i_eksperymenty.md) distinguishing implemented CPU
tools, small extensions, planned phases 5/6 and the device-dependent 3B gate.
Experiment ideas describe questions, comparisons and measurements only; no
research runs or new functionality were added.
Checked the guide against current status/configs/usage, local links and Git whitespace.

## 2026-10-15 — mixed INT8 recovery

The user authorized recovery followed by phases 5/6 with phase reviews. A bounded
plan fixed linear-only INT8, 100 train calibration images, 200 new validation
images excluding the historical twenty, and a maximum 2-point quality drop.
The mixed recipe achieved 132/200 versus FP32 133/200 (drop 0.5 points), with a
5.37 MB file versus 10.46 MB. Broad INT8 remained at 7/200. No label-based tuning,
training or layer sweep was performed. One fixed timing repeat followed regression.

Added explicit recipe scope and shared manifest exclusion; missing historical
fields decode to defaults. A larger-subset FP32 export tolerance failure required
an explicitly justified 2e-4 absolute tolerance in the quality config; default
5e-5 and exact top-1 parity remain. Failed work was retained. Full regression:
194 passed, 2 Windows symlink skips, 83.90 s; actual old schema-2/3/4 records read.
See [the recovery report](int8_diagnosis.md) for reproducible commands, raw evidence,
coverage/kernel limits and the predeclared gate. Stop before Phase 5 review.

## 2026-12-04 — laboratory and application direction

The user requested that EdgeAI remain a general laboratory while gaining practical
application tracks and theoretical/research questions suitable for publications.
Recorded candidate UAV inspection/mapping, PV-powered smart-camera/parking, and
sensor-IoT tracks; FPGA/Verilog and MCU/TinyML are additional hardware directions.
Jetson Orin Nano Super remains the first hardware target with the existing 3B gate.

Updated specification identity and navigation, added the
[Polish direction and architecture proposal](kierunki_i_zastosowania.md), and
kept implemented CPU capabilities separate from proposed apps and hardware.
Candidate directories, interfaces, metrics and milestones are design context;
no application, controller, FPGA/MCU backend or research run was added. The mixed
INT8 recovery review and phase reviews remain pending. Hardware budget, board,
first application and acceptance thresholds remain open.

Documentation verification covers local Markdown links, consistency of scope and
implementation claims, and Git whitespace. Runtime tests were not rerun for this
documentation-only change; the last full regression remains 194 passed and
2 Windows symlink skips on 2026-10-15.

## 2026-12-05 — CPU compression closure

The user approved [the bounded closure scope](phase_4_closure_plan.md), retaining
mask-based pruning and deferring Jetson Phase 3B without a date. The laboratory
sequence remains compression → review → Phase 5 → review → Phase 6 → review.

Added `QualityPolicy`/`QualityAssessment`, matching-runtime FP32/data/lineage guards,
and optional policy in the compression matrix. Completed runs feed a separate
immutable assessment with policy, Git provenance, source hashes and raw comparison
metrics. The reader rechecks source identities, copied kernel profiles and quality
decisions. Reports route private data under `private/results/`; failed-quality
variants are retained. Historical configs, preparations and run schemas are not
rewritten. Presentation changes do not invalidate existing structured assessments.

Predeclared `configs/compression/closure_cpu.yaml`: seven fixed recipes and two
FP32 controls, 200 pilot images treated as development data, 100 disjoint training
calibration images and a maximum 2-percentage-point accuracy drop. Preparation:
`artifacts/compression/20261205T173513563857Z_7f58fa022c/prepared.json`.
The measurement/storage stage took 93.698 s. Both FP32 controls achieved 66.5%;
FP16 and mixed INT8 achieved 66%, classifier weight-only INT4 65% (all pass).
Broad INT8 achieved 4%, 25% unstructured masking 33%, 10% channel masking and 2:4
masking 0% (all fail). No search, training, implicit downloads, graph compaction
or hardware-energy measurements were added. CPU FP16 remained much slower; dense
pruning masks did not reduce artifact size or nominal graph dimensions.

Final verified summary:
`results/compression_closure/20261205T174509448117Z_7255766d01/report.md`, with
hashed `assessment.json` and nine preserved source runs. A fresh summary corrected
the table heading to include FP16 floating buffers in target/candidate elements;
the initial summary and all inference runs remain intact. This is a pipeline
pilot on previously used images, not independent final accuracy evidence.

Final regression: **221 passed, 2 Windows symlink skips**, 155.97 s, including
27 assessment tests and ordinary/sustained/compression public smoke. A first
attempt correctly rejected historical kernel evidence from a different host;
fresh local preparation of the same legacy matrix restored its smoke without
weakening the guard. Legacy preparation used for final smoke:
`artifacts/compression/20261205T173832784641Z_e95e69e816/prepared.json`.
Actual schema-2/3/4 historical records remained readable. Lint, local Markdown
links and Git whitespace passed. Stop for Phase 4 milestone review; Phases 5/6
and application tracks remain unimplemented.

## 2026-12-05 — transition to Phase 5 architecture review

After the CPU compression result review and dataset clarification, the user
requested continuation to Phases 5 and 6. Recorded the CPU compression milestone
as accepted for continuation and prepared [the Phase 5 architecture](phase_5_plan.md).
The proposal covers static and confidence-threshold controllers, separate offline
oracle analysis, saved-image streaming, two residency strategies, full lifecycle
costs and schema-5 records for multi-model execution. Phase 6 has a scope preview
and retains its own review gate after Phase 5.

This planning session changes documentation only; controller code, record schemas
and runtime results remain unchanged. Architecture review precedes implementation
under the roadmap's per-phase review requirement. Documentation links and Git
whitespace checked; runtime tests were not repeated for this proposal. Last full
regression remains 221 passed and 2 Windows symlink skips.

## 2026-12-05 — Phase 5 CPU implementation

The user approved the Phase 5 architecture. Implemented label-free live controller
objects, stable full-class softmax confidence, static and current-input threshold
policies, ordered content-checked saved-image replay and all/one model residency.
Raw stages charge input preparation, selection, load/release, conversion, warm-up,
every scout/fallback inference, synchronized completion, materialization and feedback.
Cleanup attempts every touched runtime even after a failure.

Schema 5 extends `RunRecord` with the full catalog and adaptive stages. Summaries,
quality, residency and model/end-to-end timing are checked against raw execution;
active/cold energy remains estimated with explicit windows and configured watts.
The catalog anchor is not reported as the whole policy's model/nominal work.
Baseline attribution separates controller and residency/runtime changes, default
comparisons guard data/catalog/device/settings, and private routing covers every
catalog entry. Schemas 1–4 remain readable without rewriting historical runs.
The initial catalog deliberately accepts original FP32 only at common resolution,
backend and batch 1. No compressed adaptive execution or live camera is claimed.

Separate offline oracle documents reference hashed completed static runs and are
reverified against raw observations. Pointwise label-aware time estimates omit
counterfactual stateful switching and never enter live-policy comparisons as
measured performance. Oracle code is isolated in `reporting/adaptive.py`.

The fixed six-run CPU smoke reused the original 20-image development fixture,
threshold 0.8 and warm-up 5 per load. Small quality was 70%; large and threshold
quality were 85%. Each threshold run executed 20 small and 9 large inferences.
Resident threshold mean end-to-end time was 11.516 ms/input; one-resident replay
was 79.005 ms/input with 18 active reloads. These descriptive observations validate
cost accounting, not an efficiency/generalization claim. Offline oracle quality
was 85% in both modes. Initial development runs and final regression runs were
retained; no original measurements were overwritten and no assets downloaded.

Retained final live groups:
`results/adaptive_cpu/20261205T183705780836Z_4204a81088/report.md` and
`results/adaptive_cpu/20261205T183724780693Z_0958faea61/report.md`.
Corresponding oracle directories end in `20261205T183720621551Z_4a71ff5f87` and
`20261205T183742138050Z_a6476cd526`.

Full regression including ordinary/sustained/compression/adaptive public smoke:
**242 passed, 2 Windows symlink skips**, 253.13 s. Two additional generated real
PyTorch/ORT cascade tests passed in 7.02 s, for **244 distinct passed tests** overall.
Twenty analytic/controller/store/stream/oracle tests plus the prepared adaptive
smoke cover the new phase; the two backend integrations extend those checks.
Actual historical schema-2/3/4 records remained readable. Lint, local Markdown
links and Git whitespace passed. See [Phase 5 usage](phase_5_usage.md).
Stop for Phase 5 milestone review; Phase 6, Jetson and applications remain pending.

## 2026-12-05 — Phase 5 accepted; Phase 6 architecture proposal

The user accepted Phase 5 and requested continuation. Prepared the
[Phase 6 CPU image/signal architecture](phase_6_plan.md): composable brightness,
Gaussian blur/noise before normalization, deterministic logical-time schedules,
input fingerprints, confidence/entropy/input-statistic hooks and disagreement
only for actually executed models. Proposed schema 6 preserves older run formats
and records resolved per-frame conditions and charged signal work.

The proposed bounded check uses three fixed input profiles and three existing
policies, for nine all-resident FP32 CPU runs on the reused 20-image fixture.
No transform, schema or runtime implementation was made in this planning session;
no new runs were launched. Architecture review is pending. Documentation links
and whitespace checked; runtime tests were not repeated for documentation-only
changes. Last full regression remains 242 passed and 2 Windows symlink skips,
plus the two real-backend cascade integration tests.

## 2026-12-05 — Phase 6 CPU image/signal implementation

The user approved the Phase 6 architecture. Implemented float RGB brightness,
separable Gaussian blur and local PCG64 Gaussian noise before normalization;
logical-time step schedules and deterministic per-input hashed seeds; typed
fingerprints, pixel mean/std, confidence/entropy and actually executed-model
disagreement. Live controller hooks remain label-free. Transforms/statistics/hash
checks and signal work are charged, with no hidden model passes.

Schema 6 extends the same `RunRecord` with per-frame observations/signals. It
revalidates resolved schedules/seeds, diagnostics and their cost/availability.
Explicit source replay checks tensor bytes and statistics; ordinary reads need
no assets. Comparisons guard actual ordered input identities and input conditions;
robustness reports explicitly expose workload mismatches. Public/private reports
cannot be mixed even by the mismatch override. Existing schemas 1–5 remain readable.

The nine-run fixed matrix used the same 20 development images, FP32 ONNX Runtime,
all-resident mode, threshold 0.8 and warm-up 5. Clean quality (small/large/threshold)
was 70/85/85%; the static composite gave 55/45/55%; scheduled changes gave
60/75/75%. Threshold executed 29/36/34 model calls across 20 inputs respectively.
These are synthetic pipeline observations on reused data, not a robustness or
efficiency guarantee. No assets were downloaded, parameters searched or models trained.

Final report: `results/conditions_cpu/20261205T215840873448Z_e0c0ab22af/report.md`.
All 180 inputs were replay-verified, policy input observations matched within each
profile, and scheduled identity frames matched clean inputs. The no-condition
preprocessor matched all 20 pre-change byte hashes retained in
`artifacts/conditions_compat/20261205T213931989202Z_573be82f2f/legacy_batches.json`.
Initial development runs and final regression runs were preserved.

Full regression including ordinary/sustained/compression/adaptive/condition public
smoke: **271 passed, 2 Windows symlink skips**, 390.91 s. The stricter actual-input
comparison and private-report guard were additionally verified by **47 passed,
2 skips** in the condition/comparison/store subset. Actual old schema-2/3/4/5
records and the prior compression assessment verified. Lint, documentation links
and Git whitespace passed. See [Phase 6 usage](phase_6_usage.md).

Stop for Phase 6 CPU milestone review. Jetson Phase 3B, compressed adaptive
catalogs, backend activation taps, hardware resource/thermal pressure and application
tracks remain separately scoped work.
