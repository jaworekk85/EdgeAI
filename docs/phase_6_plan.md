# Phase 6 CPU changing conditions — approved architecture

Proposed and approved by the user on 2026-12-05 after Phase 5 acceptance.
The CPU image/signal scope is implemented; see [usage and validation](phase_6_usage.md).
Phase 6 milestone acceptance is pending. This document retains the agreed scope.

## Scope and reproducible input semantics

Add composable brightness, Gaussian blur and Gaussian noise to the existing
saved-image replay. Apply them to cropped RGB float pixels in [0, 1], before
normalization, in the configured order. Return fresh arrays and preserve original
image files. Brightness uses a nonnegative multiplier; blur sigma is in pixels;
noise sigma is in normalized pixel units. Validate finite parameters and supported
keys, clip results to [0, 1], and define zero blur/noise and brightness 1 as identity.
Implement float-array Gaussian blur without an intermediate 8-bit conversion.
NumPy/Pillow remain lazy optional dependencies already present in the CPU stack.

Reuse `Workload.conditions` and existing `Condition` metadata. Strict execution
validation accepts only supported transform kinds and parameter dictionaries;
historical metadata with arbitrary kinds remains readable in old records.

- Static conditions use their configured base parameters on every input.
- Time-varying schedules use **logical source time**, index / configured frame
  rate, rather than elapsed inference time. Require an explicit positive frame
  rate when a schedule is present. Entries are step changes, with base parameters
  before the first entry and the latest applicable values afterward. Repeated
  manifest passes continue logical time instead of silently restarting it.
- Derive local random seeds from the run seed, condition seed/position, source
  digest and occurrence index with a stable hash; never use Python's randomized
  `hash()` or mutate global RNG state. Record the derivation and NumPy version.
  Identical source/seed/schedule/settings must produce the same input for every
  model/policy. Cross-version bitwise equality is not assumed.

## Modules and integration

| Area | Proposed change |
| --- | --- |
| `datasets/preprocessing.py` | Separate RGB crop loading from normalization; keep the existing no-condition wrapper bit-for-bit compatible |
| `conditions/schedule.py` | Strict parameter resolution at logical time and deterministic seed derivation |
| `conditions/transforms.py` | Ordered non-mutating pixel transforms, with lazy NumPy use |
| `conditions/observations.py` | Small immutable resolved-condition, input-fingerprint and adequacy-signal objects |
| `conditions/signals.py` | Confidence/entropy, input statistics and executed-model disagreement |
| `datasets/stream.py` | An observed/conditioned stream item carrying a batch, evaluation label and input metadata; preserve the Phase 5 tuple-source path |
| `profiling/adaptive.py`, `records/adaptive.py` | Charge transform/signal work, retain resolved per-input metadata and validate signal availability/cost |
| `records/schema.py`, `store.py`, `reporting/` | Schema-6 support, condition attribution, compatibility guards and explicit robustness comparisons |
| `scripts/run_conditions_cpu.py` | Bounded fixed CPU validation from verified existing assets, with no implicit downloads |

Do not introduce a registry or another top-level run format. The existing
FP32/common-resolution/common-backend/batch-1 adaptive catalog remains the initial
execution scope. Static policies provide non-adaptive baselines through the same
conditioned input path. Legacy single-model and Phase 5 entry points keep their
current semantics.

## Adequacy signals and timing

Provide per-model maximum softmax confidence and entropy in nats, transformed-input
pixel mean/std, and small/large top-1 disagreement when both models were actually
executed on that input. Missing outputs produce an explicit unavailable value and
reason. Do not silently run a large model for a diagnostic, reuse its earlier
frame output, or use labels to calculate a live signal. Input/activation statistics
start with portable input statistics; backend activation taps are an extension.

Expose these observations through optional controller hooks without changing the
static/threshold policy rules. Signals diagnose behavior; they are not proofs that
a prediction is correct. Fitting a new detector or threshold is outside this scope.

Charge image transforms/input statistics inside input preparation and model-output
diagnostics in an explicit timed signal stage. Every scout/fallback inference,
reload and warm-up remains charged as in Phase 5. Capture normalized input hashes
and resolved parameters so the small and large models share one transformed input.
Offline cross-model diagnostics, if produced from separate runs, must be labeled
as offline and joined only on matching input fingerprints.

## Record, comparison and provenance rules

Extend the single `RunRecord` with schema 6 and typed per-frame condition/signal
metadata. Keep schemas 1–5 readable, with no rewrites. Preserve existing source
hashes/config/device/runtime provenance; additionally record transform order,
logical time, resolved parameters, derived seed, input fingerprint and signal
availability. A clean schema-6 control also records its input fingerprint/signals.

Validate schedule resolution, input order and available diagnostics against the
configuration and raw outputs. Recompute confidence, entropy and disagreement
from stored scores; reject a disagreement value without both charged executions.
Provide explicit replay verification against local source assets for input hashes
and pixel statistics. Ordinary reads must still work when those assets are absent.

Default comparisons reject differing conditions, source-time settings and signal
configurations. Robustness reports may deliberately compare clean and transformed
runs only with an explicit mismatch override and visible condition descriptions.
Add condition-change baseline attribution; do not call a workload change a model
or runtime improvement. Retain all raw traces, standard outputs, private routing,
exclusive run reservation and the measured/estimated energy distinction.

## Fixed validation and acceptance

Proposed pipeline check: existing 20-image development fixture, two FP32 models,
ONNX Runtime, all-resident mode, threshold 0.8, warm-up 5 per load. Three policies
(static small, static large, threshold) for each of three input profiles: nine
isolated live runs, with no training, parameter search or new datasets.

| Input profile | Parameters |
| --- | --- |
| Clean | No transforms; fingerprints and signals enabled |
| Static composite | Brightness factor 0.5 → Gaussian blur sigma 1 px → Gaussian noise sigma 0.03; seed 7 |
| Scheduled composite | Logical 1 frame/s; start with identity, dim at 5 s, add blur at 10 s, add noise at 15 s, using the same fixed strengths/order/seed |

Acceptance checks:

1. Analytic/tiny-array tests for identity, bounds, known brightness/blur behavior,
   non-mutation, composition order, seeded noise, RNG isolation and schedule edges.
2. Verify identical transformed input fingerprints across policies and replay;
   changing machine speed must not change schedules or random draws.
3. Check entropy/confidence numerics, unavailable disagreement, absence of label
   access, and full charging of transforms/signals and all additional model passes.
4. Reject tampered resolved parameters, unavailable-model diagnostics, invalid
   comparisons, public/private leaks and overwriting. Read real historical records.
5. Run relevant regression plus the fixed public smoke, retain reports and update
   `STATUS.md`. Report descriptive per-condition quality/cost; do not require or
   claim that every perturbation lowers accuracy. Stop for Phase 6 review.

These are reproducible pipeline checks on reused images, not weather realism,
deployment robustness or independent final accuracy evidence. Live cameras,
weather synthesis, activation taps, compressed adaptive catalogs, new learned
controllers and hardware thermal/resource pressure remain separate scopes.
Any future synthetic resource/temperature scenario must stay outside the observed
`DeviceProfile`. Jetson validation still requires Phase 3B and measured hardware.
