# CPU adaptive replay

Phase 5 provides live static and confidence-threshold policies, ordered saved-image
replay, model residency/lifecycle accounting and separate offline oracle analysis.
It uses the existing optional CPU/reporting dependencies; no Jetson, camera,
training or downloads are required. The initial catalog accepts original **FP32**
variants with one common CPU/mock backend, resolution, task and batch size 1.
Compressed catalogs and varying input resolutions are not supported in this step.

## Run the fixed public smoke

Use the [existing prepared CPU reference](cpu_reference.md), then:

```sh
python scripts/run_adaptive_cpu.py run --prepared artifacts/reference/9029ef52961e20ad/prepared.json
```

The [suite configuration](../configs/experiments/adaptive_cpu.yaml) fixes ONNX
Runtime, confidence threshold 0.8 and warm-up 5 per load. It uses the original
20-image development fixture and MobileNetV3 Small/Large FP32. Six isolated workers
run static-small, static-large and threshold policies under `all` and `one`
residency. Use the actual preparation path printed in your environment. The
suite accepts a separate config via `--config` and the matching prepared-reference
configuration via `--reference-config`; assets are verified before workers start.

`all` loads and warms the complete catalog at startup. `one` initially loads the
static choice or scout, then releases/reloads on a change. Merely switching the
selected ID among resident models does not fabricate a model-loading cost.

Threshold selection runs the small model on the **current** image. A maximum
softmax probability below the threshold triggers a large-model inference too.
Both passes and their costs are retained. The larger model is not guaranteed to
be correct. Controller context/feedback contain no ground-truth label; evaluation
labels remain in the result trace for subsequent quality/oracle analysis.

## Timing, memory and energy semantics

- `traces/adaptive.json` records startup, every frame and shutdown. Raw stages
  include input reading/preprocessing, selection, load/release, native conversion,
  warm-up, inference with completion synchronization, output materialization and
  controller feedback. Each stage records resident model IDs.
- The primary model trace sums all measured inference stages **per input**.
  Model start is the first actual inference start. It is an aggregate of compute
  durations, not a claim that switching gaps are model computation. Raw individual
  inference intervals remain in the adaptive trace.
- End-to-end frame timing includes controller/scout, conversions, switching and
  repeated warm-up. Warm-up is excluded from steady model timing, including on
  reload, and its complete count/cost is retained separately. Framework gaps are
  included in the active power window and window throughput.
- The cold window includes startup through active-stream completion. Final release
  and result serialization are outside it; shutdown remains an explicit trace.
  Record validation checks that total run duration also covers shutdown. Idle
  power is a separately assumed unloaded baseline sampled before startup.
- RSS is sampled for the process, including libraries, inputs and runtime state.
  Catalog file bytes sum per-binding artifact sizes; they are not resident memory
  or a per-model allocator measurement. Counts/FLOPs and counting exclusions are
  listed for every catalog variant. The legacy `config.model` is only an anchor.
- Active/cold traces use configured constant mock watts. Their energies are
  **estimates**. Schema fields named `inference_count` count served inputs here;
  `adaptive.summary()` separately reports actual backend inference calls, including
  scouts. No measured energy, hardware speedup or calibrated confidence is claimed.

Trace validation, serialization and report generation occur after measurement.
Per-output score extraction/confidence work is part of the charged execution.

## Outputs and verification

Six fresh schema-5 run directories retain standard config/device/metrics, timing,
power, memory and report outputs plus adaptive stages. Summaries are recomputed
from raw paths, scores, manifest order and lifecycle events. Controllers and
residency changes are attributed separately in baseline differences. Default
comparisons refuse mixed catalogs, residency, backend, resolution, data, power,
device/runtime observations and timing provenance. Explicit `allow_mismatch=True`
prints differences. Schemas 1–4 remain readable without rewriting historical files.
Private data or any private catalog artifact requires the whole run under
`private/results/`; the CPU adapters support explicit private artifact access.

Each residency group also gets a separate `Offline oracle: <path>`. This document
has `kind: offline_oracle_analysis`, hashed static-source identities, label-aware
choices, quality and **estimated counterfactual time**. It chooses the cheapest
observed static frame among correct outputs, or the cheaper frame if both fail.
It omits counterfactual stateful switching and is not a global optimum or a live
measurement. It never silently enters a measured-policy Pareto comparison.

```python
from pathlib import Path
from edge_ai.records.store import ResultStore
from edge_ai.reporting.adaptive import read_oracle_report

workspace = Path.cwd()
record = ResultStore(workspace).read(Path("<printed-live-run-path>"))
print(record.adaptive.summary())
analysis = read_oracle_report(workspace, Path("<printed-oracle-path>"))
```

`profile_adaptive` accepts explicit runtime instances, a label-bearing batch source
used only by execution/evaluation, provenance/device observations and an optional
clock/memory sampler. Mock tests inject synthetic clocks, scores and memory data;
these fixtures are not empirical measurements. Original PyTorch and ORT backends
also have generated real-CPU cascade tests.

## Acceptance evidence and remaining work

The fixed 20-image check produced 70% small-model quality and 85% large/threshold
quality. In the retained regression run, threshold replay invoked the small model
20 times and the large model 9 times. Keeping both resident required no active
loads; one-resident replay required 18 active reloads and had substantially larger
observed end-to-end time. These reused pilot images and descriptive CPU timings
validate the pipeline, not generalization, an optimized policy or a speedup.

Run the offline suite or opt in to the prepared public matrix with:

```sh
python -m pytest tests -q --adaptive-prepared artifacts/reference/9029ef52961e20ad/prepared.json
python -m ruff check src tests scripts
```

The user accepted the Phase 5 milestone. The [Phase 6 architecture](phase_6_plan.md)
is approved and its [CPU scope](phase_6_usage.md) is implemented. Jetson validation,
live video/cameras and application
prototypes remain separate.
