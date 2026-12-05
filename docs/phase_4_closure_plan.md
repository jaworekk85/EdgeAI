# CPU compression closure — approved scope

Proposed and approved by the user on 2026-12-05. The user requested completion of CPU
compression, followed by Phases 5 and 6. Phase 3B remains deferred indefinitely
until a Jetson is available. These are laboratory milestones, independent of
selecting a UAV or parking/PV application.

## Existing capabilities and remaining gap

FP16 conversion, calibrated INT8 (broad and mixed linear scope), weight-only INT4,
and unstructured/channel/2:4 masks already exist. Mixed INT8 retained pilot
quality; broad INT8 and the original pruning recipes did not. Successful artifact
preparation therefore cannot mean that a variant is suitable for use.

The proposed closure is a reusable, explicit quality assessment of these existing
methods and a reproducible CPU validation. It does not promise that every method
will preserve quality or improve speed. Training-based recovery and physical
channel removal would be additional implementation scopes; mask-based pruning
remains an explicit limitation of this milestone.

## Proposed architecture

- Add small typed quality-policy and assessment objects in
  `src/edge_ai/compression/quality.py`. The initial metric is classification
  accuracy, with an explicit maximum drop in percentage points relative to FP32.
  The objects consume validated results and do not load or transform models.
- Extend `compression/reference.py` with an optional assessment policy. Preserve
  existing configurations, preparation identities and historical run schemas.
  Compare each variant only with its matching-runtime FP32 baseline on identical
  evaluation data and measurement settings. Missing or incompatible evidence is
  an error, not a passing assessment.
- Emit the assessment and its policy, baseline/run identities, hashes and dataset
  identity in a fresh immutable report directory. Preserve all failed-quality
  variants and their raw results. Distinguish a quality pass from an observed
  size/latency benefit; neither implies measured energy savings.
- Include quality drop, pass/fail, artifact bytes, CPU latency, memory, compression
  coverage and kernel support in the summary. Dense pruning masks must remain
  visibly labeled as unchanged graph shapes with no sparse acceleration.

## Bounded validation and acceptance

1. Retain the completed INT8 recovery as pilot evidence; its result still needs
   review. Do not describe the broad INT8 recipe as recovered.
2. Before any new quality run, declare the exact matrix, dataset roles and policy
   in configuration. Reuse verified local assets without implicit downloads.
   Cover FP16, mixed/broad INT8, weight-only INT4 and the three pruning methods.
   Use matching-runtime FP32 controls. No parameter sweep or long training.
3. Use a fixed 2-percentage-point drop limit for this pipeline pilot. A failing
   variant is a valid negative result and cannot be advertised as quality-retaining.
   If existing pilot images inform recipe selection, explicitly treat them as
   development data; any final generalization claim needs an independent set.
4. Verify policy boundaries, invalid comparisons, evidence identity, immutable
   output, legacy compatibility and truthful pruning/kernel labels. Run the
   existing CPU regression and applicable prepared-asset smoke checks.
5. Update usage, known limitations and `STATUS.md`; stop for review. Closure means
   usable, tested compression tooling with explicit assessment, not guaranteed
   useful compression for every architecture or a physically compact pruned model.

The implementation uses `configs/compression/closure_cpu.yaml`: 25% unstructured
masking, 10% channel masking and fixed 2:4; FP16, broad/mixed INT8 and weight-only
INT4 complete the seven recipes, with two matching-runtime FP32 controls. The
verified local reference has 200 development images and 100 disjoint training
calibration images. Final validation evidence is recorded in `STATUS.md`.

## Following milestones

After Phase 4 review, propose Phase 5: controller contract, static/threshold/offline
oracle baselines, streaming replay, CPU load/switch timing and model-residency
accounting. Energy costs remain explicitly estimated without a measured source.

After Phase 5 review, propose Phase 6: seeded brightness/blur/noise transforms,
time-varying schedules and confidence/disagreement/statistics signals. Both phases
remain CPU/mock-capable and require their own reviews. Jetson validation remains
pending throughout; no application, FPGA or MCU work is added by this sequence.
