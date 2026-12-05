# Phase 5 CPU adaptive compute — approved architecture

Proposed and approved by the user on 2026-12-05 after the CPU compression closure.
The CPU scope is implemented; see [usage and validation](phase_5_usage.md).
The user accepted the Phase 5 milestone and requested Phase 6. Its
[architecture proposal](phase_6_plan.md) retains a separate review before
implementation. Jetson work remains deferred without a date.

## Scope and behavior

Run an ordered stream of saved classification images through an explicitly
configured catalog of model variants. Begin with the existing FP32 MobileNetV3
Small/Large assets and common resolution, batch size and backend. Keep the
interfaces usable with CPU and mock runtimes; no hardware library is mandatory.
Variant identity already includes model, precision and resolution, so actions
select a catalog entry rather than introduce independent mutable model settings.

Provide these baselines:

- Static: always select the configured variant; validate both small and large.
- Confidence threshold: run the small model on the current input, then use its
  maximum softmax probability to decide whether to run the large model too.
  Charge both inferences, conversions and any switching to this frame. A threshold
  is configuration, not an accuracy guarantee or calibrated error probability.
- Offline oracle: use labeled, hashed per-input observations from the static
  baselines to choose the cheaper correct variant, falling back to the cheaper
  variant if neither is correct. Its costs are explicit counterfactual estimates,
  not measured performance of a live controller. It is an analysis reference,
  not a claimed global optimum including state-dependent switching costs.

Live controller context and feedback exclude ground-truth labels. Labels go to
quality evaluation after the decision. Oracle label access is isolated to the
offline analysis path. No training, RL, threshold search or application logic.

## Proposed modules and typed objects

| Module | Responsibility |
| --- | --- |
| `controllers/base.py` | Small `Context`, `Action`, `Feedback` objects and `Controller.select(context) / update(feedback)` protocol |
| `controllers/spec.py` | Serializable variant/artifact catalog, controller settings and residency policy; optional adaptive configuration |
| `controllers/baselines.py` | Static and threshold controllers; offline oracle analysis is isolated in `reporting/adaptive.py` |
| `datasets/stream.py` | Bounded, deterministic ordered replay of an existing manifest, with stable input IDs |
| `profiling/adaptive.py` | Serial execution, model lifecycle, synchronization and raw timing/residency events |
| `records/adaptive.py` | Typed per-input stage traces and validation against catalog, decisions and derived metrics |
| `reporting/adaptive.py` | Policy summaries, per-variant nominal counts/coverage and full-cost comparisons |
| `scripts/run_adaptive_cpu.py` | Explicit config and verified prepared assets; no implicit download or export |

These are direct modules/functions using existing runtime adapters. Do not add a
registry, runtime factory or mandatory dependency. Heavy CPU libraries remain lazy.
The saved-image stream is unpaced replay; it does not claim camera support,
real-time capture, network latency or dropped-frame behavior.

## Switching and accounting

Support two explicit residency modes: keep all variants loaded, or retain only
one loaded variant and release/reload on a change. Record loaded variant IDs and
sampled process RSS; artifact bytes are not a claim about resident model memory.

Record startup/load, warm-up, controller selection, preprocessing, release/load on
switch, repeated warm-up, each inference, synchronization and output conversion.
Initial startup is reported separately from the active stream window. Repeated
warm-up and reloads during that window count toward end-to-end time and energy.
Steady model-only latency excludes warm-up and keeps every actual inference stage.
Controller overhead and the small-model scout are never treated as free.

Report active end-to-end cost and cold-start-inclusive elapsed time with distinct
windows. Synthetic watts may estimate their energy over those same windows; no
measured energy or Jetson efficiency claims. Back-to-back resident selections are
distinct from measured model loading. Tests use controllable clocks to check
accounting analytically, including a small → large → small cascade.

## Result and compatibility design

Extend the existing `RunRecord` with schema 5 and optional typed adaptive metadata;
do not create a competing top-level run format. Schema 5 describes the complete
catalog and actual execution stages, not just the final selected model. Any
legacy `config.model` anchor must be explicitly identified as an anchor; adaptive
reports must list every variant actually used and its nominal parameters/FLOPs.
Do not present the anchor's counts as the work of a multi-model cascade.

Keep the existing standard outputs, add an adaptive trace under `traces/`, and
validate summaries against the raw stages. Preserve configuration, device/runtime
versions, seed, manifest order, artifact hashes and controller/residency settings.
Add controller attribution to baseline differences; distinguish a controller
change from a change in residency/runtime strategy. Refuse incompatible dataset,
ordering, backend, resolution, power or execution settings by default. Offline
oracle estimates cannot silently enter measured-policy comparisons.

Schemas 1–4 remain readable without rewriting any files. Public/private routing,
exclusive run reservation, failed-run retention, kernel-evidence checks and
measured/estimated energy rules apply to every catalog entry. Refuse inconsistent
IDs, unknown selected variants, missing costs, label leakage and summaries that
disagree with raw traces before marking a run complete.

## Validation and finish gate

1. Generated CPU/mock tests: controller decisions, current-input confidence,
   confidence numerics, no live label access, oracle isolation, stream
   determinism, lifecycle cleanup and complete switching-cost accounting.
2. Record/store/report tests: schema-5 consistency, legacy reads, private lineage
   in any catalog entry, immutability, mismatched comparison refusal and estimates
   never labeled as measured energy.
3. Bounded public smoke using existing verified 20-image reference assets, both
   FP32 models and ONNX Runtime. Predeclare threshold 0.8 and warm-up 5 per load.
   Run static-small, static-large and threshold under both residency modes; use
   their observations for the offline oracle. No parameter tuning or downloads.
   These are pipeline checks, not research or deployment results.
4. Run relevant existing regression, lint and documentation checks. Save new runs,
   update `STATUS.md` and usage, then stop for Phase 5 milestone review.

## Phase 6 preview — not part of this implementation

After Phase 5 review, propose seeded brightness, blur and noise transforms on
image pixels before normalization; fixed and time-varying schedules; confidence,
small/large disagreement and simple input-statistic signals. Record all parameters
and seeds. Additional model passes used by signals count in the execution trace.
Signal availability cannot depend on an unexecuted large model. Synthetic
temperature/resource scenarios stay separate from observed `DeviceProfile`.
This next phase needs its own architecture and acceptance review; weather effects,
live cameras and application prototypes are separately scoped additions.
