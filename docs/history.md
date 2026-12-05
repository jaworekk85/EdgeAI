# Decisions and verification history

[Status](../STATUS.md) holds current acceptance and limits. Usage guides hold
commands; this file records milestone evidence and decisions worth retaining.

## Accepted milestones

| Date | Milestone | Source | Verification at the boundary |
| --- | --- | --- | --- |
| 2026-10-10 | Phase 0: skeleton/architecture | [e8d9812](https://github.com/jaworekk85/EdgeAI/commit/e8d9812) | Syntax/imports/packaging |
| 2026-10-11 | Phase 1: core invariants | [a68189e](https://github.com/jaworekk85/EdgeAI/commit/a68189e) | 84 passed, 2 skips |
| 2026-10-11/12 | Phase 2: CPU reference | [d40f9df](https://github.com/jaworekk85/EdgeAI/commit/d40f9df) | 112 passed, 2 skips |
| 2026-10-12 | Phase 3A: sustained CPU/offline telemetry | [a0e7546](https://github.com/jaworekk85/EdgeAI/commit/a0e7546) | 159 passed, 2 skips |
| 2026-10-13 | Phase 4: compression tools | [f09fe64](https://github.com/jaworekk85/EdgeAI/commit/f09fe64) | 188 passed, 2 skips |
| 2026-10-14 | INT8 diagnosis | [1d958ab](https://github.com/jaworekk85/EdgeAI/commit/1d958ab) | 191 passed, 2 skips |
| 2026-10-15 | Shared orchestration/documentation cleanup | [1c7f6c9](https://github.com/jaworekk85/EdgeAI/commit/1c7f6c9) | 191 passed, 2 skips |
| 2026-10-15 | Mixed INT8 recovery | [a9a786b](https://github.com/jaworekk85/EdgeAI/commit/a9a786b) | 194 passed, 2 skips |
| 2026-12-04 | General laboratory and application tracks | [d65f3bd](https://github.com/jaworekk85/EdgeAI/commit/d65f3bd) | Documentation checks |
| 2026-12-05 | CPU compression closure and Phases 5/6 | [Implementation snapshot](https://github.com/jaworekk85/EdgeAI/commit/53242a6f6aff349d22e5ad40f1be763b02469ef5) | 271 passed, 2 skips; follow-up guards 47 passed, 2 skips |

The user reviewed and accepted each CPU milestone, including Phase 6 on
2026-12-05. Phase 3B remains deferred without a date. Counts describe the named
versions/environment; Windows skips concern symlink creation. Final regression
included ordinary, sustained, compression, adaptive and condition public smoke.

## Decisions retained

- Keep small typed objects, lazy optional dependencies and a CPU/mock path. Result
  provenance, immutable writes, private routing, comparison guards and estimated
  versus measured energy remain enforced in code; see the [specification](../EDGE_AI_AGENT_RESEARCH_SPEC.md).
- The reference uses pretrained MobileNetV3 Small/Large and seeded Imagenette
  images with ImageNet-1K labels. Assets are prepared separately; each measured
  configuration runs in an isolated CPU worker. Pilots validate plumbing, not
  deployment quality or hardware efficiency.
- Default FP32 export parity is identical top-1 with `rtol=1e-4, atol=5e-5`.
  The 200-image recovery config explicitly uses `atol=2e-4` with recorded numerical
  justification; historical preparations/results were preserved.
- Compression keeps canonical checkpoint identity, derived hashes, disjoint train
  calibration and hashed observed kernel evidence. INT4 is classifier weight-only;
  pruning retains dense shapes/biases and has no sparse CPU kernels. Evidence from
  another host/runtime is rejected; local re-preparation restored the legacy smoke.
- Adaptive schema 5 records the whole catalog and actual lifecycle/scout costs.
  `config.model` is an anchor. Oracle costs are separate counterfactual estimates.
- Condition schema 6 records logical source time, resolved seeds, input hashes and
  charged diagnostics. Disagreement requires both executed models. Normal reads
  need no assets; explicit replay verifies input bytes/statistics. Schemas 1–5
  remain readable. Private/public data cannot share a report via mismatch override.
- UAV, parking/PV, IoT and FPGA/MCU remain separately scoped candidates in the
  [direction plan](kierunki_i_zastosowania.md). No license has been selected.

## Retained pilot evidence

All paths below refer to ignored local outputs; reproduce them with the usage
guides. They are reused development fixtures, not independent final evaluations.

**Compression.** The 200-image gate allowed a 2-point accuracy drop, with 100
disjoint train calibration images. FP32 was 66.5%, FP16/mixed INT8 66%, classifier
INT4 65% (pass). Broad INT8 was 4%; unstructured/channel/2:4 masks were 33/0/0%
(fail). Earlier activation-QDQ controls explain broad INT8 collapse in
[the diagnosis](int8_diagnosis.md). Summary:
`results/compression_closure/20261205T174509448117Z_7255766d01/report.md`.

**Adaptive.** On 20 images, small/large/threshold quality was 70/85/85%. Threshold
executed 20 small + 9 large passes. Mean end-to-end time was 11.516 ms/input with
resident models versus 79.005 ms with 18 active reloads. These are descriptive CPU
observations. Reports:
`results/adaptive_cpu/20261205T183705780836Z_4204a81088/report.md` and
`results/adaptive_cpu/20261205T183724780693Z_0958faea61/report.md`.

**Conditions.** The nine-run FP32 matrix used the same 20 images, threshold 0.8
and warm-up 5. Quality for small/large/threshold was:

| Input profile | Small | Large | Threshold |
| --- | ---: | ---: | ---: |
| Clean | 70% | 85% | 85% |
| Static brightness/blur/noise | 55% | 45% | 55% |
| Scheduled | 60% | 75% | 75% |

All 180 inputs replay-verified; observations matched across policies. The legacy
no-condition preprocessor matched 20 pre-change byte hashes. Final full regression:
271 passed, 2 skips in 390.91 s; follow-up guards: 47 passed, 2 skips.
Report: `results/conditions_cpu/20261205T215840873448Z_e0c0ab22af/report.md`.

## Archived design records

Complete earlier proposals/session logs remain in the
[October snapshot](https://github.com/jaworekk85/EdgeAI/tree/1d958ab/docs).
Completed compression-closure and Phase 5/6 plans, plus the full pre-cleanup
history, remain in the [implementation snapshot](https://github.com/jaworekk85/EdgeAI/tree/53242a6f6aff349d22e5ad40f1be763b02469ef5/docs).
Current instructions live in the usage guides; completed plans are not active work.
