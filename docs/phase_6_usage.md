# CPU image conditions and adequacy signals

Phase 6 adds reproducible pixel transforms, logical-time schedules and portable
diagnostics to the existing CPU/mock adaptive runner. It uses the same optional
NumPy/Pillow/reporting stack, with no mandatory hardware dependencies. The initial
execution scope remains original FP32 variants at common resolution/backend and
batch 1. No learned detector, compressed adaptive catalog or camera adapter is added.

## Run the fixed validation

Use the [separately prepared CPU reference](cpu_reference.md), then:

```sh
python scripts/run_conditions_cpu.py --prepared artifacts/reference/9029ef52961e20ad/prepared.json
```

The [configuration](../configs/experiments/conditions_cpu.yaml) fixes ONNX Runtime,
two existing FP32 models, threshold 0.8, warm-up 5 per load and all-resident mode.
It runs three policies (static-small, static-large, threshold) for each profile:

| Profile | Conditions |
| --- | --- |
| Clean | Identity input path, with fingerprints/statistics/signals enabled |
| Static | Brightness factor 0.5, Gaussian blur sigma 1 pixel, Gaussian noise sigma 0.03 |
| Scheduled | Start with identity; dim at logical 5 s, add blur at 10 s and noise at 15 s, with the same strengths |

All profiles reuse the original 20-image development fixture, run seed 7 and
condition seeds 7. Nine isolated workers create fresh schema-6 results. The script
checks identical observations across policies, deliberately enables mismatch
reporting for the robustness comparison, and explicitly replays every saved input.
No assets are downloaded, parameters searched or models trained.

## Pixel and schedule semantics

Images follow the original RGB resize/center-crop path. Effects apply to cropped
HWC float32 RGB values in [0, 1], in list order, before normalization to NCHW.
Original JPEGs remain unchanged. The no-condition wrapper retained byte-for-byte
equality on all 20 reference inputs against a pre-change snapshot.

Supported executable conditions are `brightness` with exactly `factor`, and
`gaussian_blur` / `gaussian_noise` with exactly `sigma`. Values must be finite and
nonnegative. CPU blur sigma is bounded to 64 pixels. Identity is brightness 1 or
blur/noise 0. Each operation clips to [0, 1] and returns fresh data. Blur is
separable Gaussian convolution with radius ceil(3 * sigma), reflected padding,
float accumulation and no intermediate 8-bit conversion. Noise uses a local
PCG64 generator with sigma expressed in the normalized [0, 1] pixel scale; it does
not change global RNG state.

`Condition.schedule` entries are step changes at source times. A schedule requires
an explicit positive `Workload.frame_rate`; logical time is occurrence index / rate.
The default 1 frame/s is a **virtual timeline**, not paced execution or a camera
frame-rate claim. Base values apply before the first change. Repeated manifest
passes continue that timeline. Inference speed, reload duration and machine load
cannot move a frame to another condition regime.

The local 128-bit seed is the first 16 SHA-256 bytes, interpreted big-endian, of
canonical JSON `[run_seed, condition_seed, condition_position, source_sha256,
occurrence_index]`. NumPy version and the implementation ID are recorded. Input
fingerprints hash a canonical NCHW/float32 little-endian shape header and bytes.
Cross-version bitwise equality is not assumed. Legacy arbitrary condition metadata
remains readable; unsupported kinds/keys are rejected when executing this pipeline.

## Diagnostics and complete costs

Each frame retains resolved conditions/seeds, logical time, normalized input hash,
NumPy version and transformed RGB population mean/std across pixels and channels.
These statistics are exposed in label-free controller context.

After the selected model passes, a charged `signals` stage computes full-class
maximum softmax confidence and entropy in nats for each executed variant. Small/
large top-1 disagreement is available only if both actually ran on that input;
otherwise it is null with `small_not_executed`, `large_not_executed` or both as the
reason. No diagnostic silently invokes a model. Feedback exposes these signals
without the true evaluation label. The existing policy rules remain unchanged.

Transforms/statistics/hash checks count in input preparation; model-input checks
count in preparation; diagnostics count in the signal stage. Every scout,
fallback, reload and repeated warm-up retains Phase 5 accounting. End-to-end and
active/cold energy scopes include this work. Energy still uses assumed constant
watts and remains **estimated**, never measured hardware savings.

## Read and verify

Schema 6 extends the same `RunRecord`/standard outputs, including raw adaptive
stages. Readers re-resolve schedules/seeds, recompute output diagnostics and reject
missing signal costs or disagreement without both model passes. Source files are
not required for ordinary reads. To additionally reconstruct input bytes/stats:

```python
from pathlib import Path
from edge_ai.records.store import ResultStore
from edge_ai.records.conditions import verify_condition_inputs

workspace = Path.cwd()
run = Path("<printed-run-path>")
record = ResultStore(workspace).read(run)
print(record.adaptive.frames[0].observation)
print(record.adaptive.frames[0].signals)
verified_inputs = verify_condition_inputs(workspace, run)
```

Default comparisons reject differing conditions, source-time settings, observation
mode and ordered input-observation fingerprints, as well as existing device/data/
runtime mismatches. Explicit robustness comparisons use `allow_mismatch=True`,
print differences and retain them in reports. Baseline attribution distinguishes
condition changes from model, controller and residency/runtime changes.
Mixed public/private reports are refused even with a mismatch override.

Schemas 1–5 remain readable without rewriting their records/traces. Private input
paths and catalog artifacts retain whole-run routing under `private/results/`.
Existing Phase 5 tuple sources and schema-5 records keep their previous behavior;
observed replay explicitly uses `StreamItem` and `observe_conditions=True`.

## Validation and interpretation

```sh
python -m pytest tests -q --conditions-prepared artifacts/reference/9029ef52961e20ad/prepared.json
python -m ruff check src tests scripts
```

The suite covers analytic transforms, identity/non-mutation, seeded noise/global
RNG isolation, schedule boundaries and repeated passes, actual input fingerprints,
label-free hooks, timed diagnostics, corrupt metadata, replay verification and
asset-independent reads. The prepared smoke validates all nine live runs and
checks that scheduled identity frames match clean inputs.

This is a fixed pipeline pilot on reused images. Brightness/blur/noise are
synthetic appearance changes, not validated weather or deployment conditions.
Confidence/entropy/disagreement are diagnostic signals, not guarantees of correct
predictions. Input statistics are supported; backend activation taps, hardware
thermal/resource pressure and application-specific field validation remain separate.
