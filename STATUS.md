# Current status

Updated 2026-12-05. **The approved Phase 6 CPU image/signal scope is implemented
and verified: 271 tests passed, 2 Windows symlink skips. Stop for milestone review.
Phase 3B remains deferred until a Jetson is available, without a target date.**
[Documentation](docs/README.md) · [Code map](docs/research_framework.md) ·
[History](docs/history.md) · [Polish capabilities guide](docs/mozliwosci_i_eksperymenty.md).

## Direction and current review

- The user approved the [CPU compression closure scope](docs/phase_4_closure_plan.md)
  on 2026-12-05: explicit quality gates and truthful CPU reports, retaining
  mask-based pruning. Physical channel removal and training-based recovery remain
  separate scopes. The user subsequently reviewed the results and requested the
  next phases; the CPU compression milestone is accepted for continuation.
- The user approved the [Phase 5 CPU architecture](docs/phase_5_plan.md): live static/threshold
  controllers, isolated offline oracle analysis, saved-image streaming, two model
  residency modes, full switching-cost accounting and a schema-5 extension of
  `RunRecord`. The user accepted this milestone and requested continuation. See
  [commands, scopes and limitations](docs/phase_5_usage.md).
- The user approved the [Phase 6 architecture](docs/phase_6_plan.md): seeded pixel
  transforms, logical-time schedules, adequacy signals and schema-6 provenance.
  The CPU implementation is verified and awaits milestone acceptance. See
  [condition replay usage](docs/phase_6_usage.md). No application or hardware scope
  was added by this implementation.
- Agreed laboratory sequence: CPU compression closure → review → Phase 5 adaptive
  compute → review → Phase 6 changing conditions → review. Hardware validation is
  independent and pending. Phase 6 CPU review is the current boundary.
- UAV, parking/PV and sensor-IoT remain candidate applications for the general
  laboratory. The [direction proposal](docs/kierunki_i_zastosowania.md) records
  their roles; no application, FPGA/MCU work or hardware purchase was started.

## Implemented

- Typed metadata/configs, provenance, immutable/private results and guarded reports.
- PyTorch/ORT CPU inference, classification quality, timing, RSS and sustained profiling.
- Offline tegrastats parsing/replay; power remains synthetic.
- FP16, broad INT8, mixed linear INT8, classifier weight-only INT4 and pruning masks.
- INT8 diagnosis and shared CPU orchestration.
- Optional typed compression quality policy, matching-runtime FP32 assessment,
  immutable summary with hashed source evidence, private routing and read-time
  decision verification. Historical matrices and run schemas remain supported.
- Static/current-input threshold controllers, immutable ordered replay, all/one
  residency, full load/release/warm-up/scout traces and schema-5 records. Live
  controller context/feedback exclude true labels. Offline oracle documents retain
  hashed static sources and explicitly counterfactual costs.
- Seeded brightness/Gaussian blur/noise, static and logical-time schedules,
  normalized input fingerprints, input statistics and charged confidence/entropy/
  executed-model disagreement. Schema 6 validates resolved conditions and signals;
  explicit replay checks input bytes. Historical schemas 1–5 remain readable.

## Latest verified milestone: Phase 6 CPU — 2026-12-05

Fixed [nine-run matrix](configs/experiments/conditions_cpu.yaml): three policies,
three input profiles, existing **20 development images**, ONNX Runtime FP32,
all-resident mode, threshold **0.8**, warm-up **5 per load**. No downloads or tuning.

| Input profile | Static small | Static large | Threshold |
| --- | ---: | ---: | ---: |
| Clean | 70% | 85% | 85% |
| Static brightness + blur + noise | 55% | 45% | 55% |
| Scheduled changes | 60% | 75% | 75% |

- [Final robustness report](results/conditions_cpu/20261205T215840873448Z_e0c0ab22af/report.md)
  retains all nine source runs, raw stages and visible workload mismatches.
  Threshold used 29/36/34 inference calls on 20 inputs for clean/static/scheduled
  profiles, with no free diagnostic model passes. These are pilot observations,
  not generalization or calibrated adequacy claims.
- All policy inputs matched within each profile. The runner explicitly replayed
  all 180 saved inputs and verified fingerprints/statistics. Scheduled identity
  frames matched clean input bytes. Original no-condition preprocessing matched
  all 20 pre-change byte hashes retained under
  `artifacts/conditions_compat/20261205T213931989202Z_573be82f2f/legacy_batches.json`.

## Accepted preceding milestones

- Phase 5: six CPU policy/residency runs; 20 small + 9 large calls in threshold
  mode. Observed mean end-to-end cost was 11.516 ms/input with resident models
  versus 79.005 ms with 18 active reloads. Reports and isolated oracle evidence
  remain linked in [history](docs/history.md) and [usage](docs/phase_5_usage.md).
- CPU compression closure: on 200 pilot images, FP32 66.5%, FP16/mixed INT8 66%,
  classifier weight-only INT4 65% passed the 2-point drop limit. Broad INT8 and
  pruning masks failed. [Assessment](results/compression_closure/20261205T174509448117Z_7255766d01/report.md)
  and [earlier diagnosis](docs/int8_diagnosis.md) remain preserved; no pruning
  recovery or physical channel removal was claimed.

## Verification and limits

- Full regression with ordinary/sustained/compression/adaptive/condition public
  smoke: **271 passed, 2 Windows symlink skips**, 390.91 s. Follow-up condition,
  comparison and storage guards: **47 passed, 2 skips** after strengthening actual
  input-identity/private-report checks. Lint and local links passed. Actual
  historical schemas 2/3/4/5 remained readable; the old compression assessment verified.
- A first regression attempt correctly rejected old compression kernel evidence
  from another host. Re-preparing the legacy matrix locally made its smoke pass;
  historical preparations/results were preserved. Actual schema-2/3/4 records read.
- No measured energy, TensorRT compatibility, sparse acceleration or Jetson
  performance is established. Phase 3B retains its [acceptance gate](docs/hardware_setup.md).
- Pilot quality is task/data-specific. Broad INT8 and the fixed pruning recipes
  remain unsuitable under this pilot policy. INT4 has partial weight coverage;
  FP16 tensor dtype does not establish native half arithmetic.
- Adaptive/conditioned catalogs support original FP32 at one common resolution/
  backend and batch 1. Replay is unpaced saved images; transformations are
  synthetic. Live cameras, activation taps, hardware pressure and compressed
  adaptive catalogs remain extensions. No hardware memory/energy guarantee exists.
- Next: review the Phase 6 CPU milestone. Further application/hardware/research
  work needs its own concrete scope. Distribution license remains undecided.
