# CPU image conditions and adequacy signals

Phase 6 adds reproducible pixel transforms, logical schedules and diagnostics to
[adaptive replay](phase_5_usage.md). It uses the existing optional NumPy/Pillow
stack. Execution remains FP32, common backend/resolution and batch 1.

## Run

```sh
python scripts/run_conditions_cpu.py --prepared artifacts/reference/9029ef52961e20ad/prepared.json
```

Use your separately prepared reference path. The [suite config](../configs/experiments/conditions_cpu.yaml)
fixes ONNX Runtime, two models, all-resident mode, threshold 0.8 and warm-up 5.
Three policies (static-small, static-large, threshold) run on each input profile:

| Profile | Conditions |
| --- | --- |
| Clean | Identity input with observations enabled |
| Static | Brightness factor 0.5, Gaussian blur sigma 1 pixel, noise sigma 0.03 |
| Scheduled | Start with identity; dim at logical 5 s, add blur at 10 s and noise at 15 s |

Nine isolated runs reuse 20 development images and seeds 7. The runner checks
policy input equality, exposes workload mismatches in the robustness report and
replays all saved inputs. It downloads, trains and tunes nothing.

## Transform semantics

Effects apply in list order to cropped float32 RGB pixels in [0, 1], before NCHW
normalization. Source files remain unchanged. Supported executable kinds are:

| Kind | Sole parameter | Behavior |
| --- | --- | --- |
| `brightness` | `factor`, finite and nonnegative | Multiply and clip to [0, 1] |
| `gaussian_blur` | `sigma`, 0–64 pixels | Separable Gaussian, radius ceil(3 * sigma), reflected padding, float accumulation |
| `gaussian_noise` | `sigma`, finite and nonnegative | Local PCG64 Gaussian noise in normalized pixel units, then clipping |

Brightness 1 and blur/noise 0 are identities. Arrays are copied; blur has no
intermediate 8-bit conversion. The no-condition wrapper retained byte equality
on all 20 reference inputs against a pre-change snapshot.

Schedules are step changes. Base parameters apply before the first entry.
Scheduled execution requires positive `Workload.frame_rate`; logical time is
occurrence index / rate and continues across manifest passes. The default 1 frame/s
is a virtual timeline, not paced capture. Processing speed cannot change conditions.

Seeds are the first 16 SHA-256 bytes, big-endian, of canonical JSON
`[run_seed, condition_seed, condition_position, source_sha256, occurrence_index]`.
Global RNG state is untouched. Records retain NumPy version and implementation ID;
normalized input fingerprints hash a NCHW/float32 little-endian header and bytes.
Cross-version bitwise equality is not assumed. Legacy arbitrary condition metadata
remains readable; execution rejects unsupported kinds/keys.

## Signals, costs and verification

Each frame retains resolved conditions/seeds, logical time, input hash and RGB
population mean/std. Controller context receives input statistics without labels.
A timed `signals` stage computes full-class maximum softmax confidence and entropy
in nats for executed models. Small/Large disagreement exists only when both ran;
otherwise it is null with an explicit unavailable reason. Feedback receives these
signals without true labels. No diagnostic silently invokes a model.

Transforms/statistics/hash checks count in preparation; diagnostics count in their
signal stage. Scouts, fallback, reload and warm-up keep Phase 5 accounting. Energy
is estimated from assumed watts. These signals do not guarantee correctness.

Schema 6 extends the same `RunRecord` with per-frame observations/signals. Readers
re-resolve schedules/seeds and recompute diagnostics, rejecting missing costs or
unexecuted-model signals. Ordinary reads need no source assets; explicit replay
also verifies reconstructed input bytes and statistics:

```python
from pathlib import Path
from edge_ai.records.store import ResultStore
from edge_ai.records.conditions import verify_condition_inputs

workspace = Path.cwd()
run = Path("<printed-run-path>")
record = ResultStore(workspace).read(run)
verified_inputs = verify_condition_inputs(workspace, run)
```

Default comparisons reject differing conditions, source-time settings, observation
mode and ordered input observations, plus existing device/data/runtime mismatches.
Robustness comparisons use explicit `allow_mismatch=True` and visible differences.
Mixed public/private reports remain forbidden. Condition changes are attributed
separately from model/controller/runtime changes. Private lineage routes the whole
run under `private/results/`. Schemas 1–5 remain readable without rewrites.

See [tests](../tests/README.md) and [history](history.md) for validation/evidence.
This synthetic-image pilot is not field robustness validation. Live cameras,
activation taps, compressed adaptive catalogs and hardware pressure remain separate.
