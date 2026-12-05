# CPU adaptive replay

Phase 5 provides static and confidence-threshold policies, saved-image replay,
model residency/lifecycle accounting and separate offline oracle analysis.
The current catalog accepts original **FP32** variants at one common CPU/mock
backend, resolution and batch size 1. Use the existing [CPU setup](cpu_reference.md).

## Run

With separately verified reference assets:

```sh
python scripts/run_adaptive_cpu.py run --prepared artifacts/reference/9029ef52961e20ad/prepared.json
```

Use your printed preparation path. The [suite config](../configs/experiments/adaptive_cpu.yaml)
fixes ONNX Runtime, threshold 0.8 and warm-up 5 per load. Six isolated workers run
static-small, static-large and threshold policies under two residency modes:

- `all`: load/warm the catalog at startup and keep it resident.
- `one`: retain one loaded variant; release/reload and warm up on a change.

The threshold policy runs Small on the current image, then also runs Large if
maximum softmax probability is below the threshold. Both passes are charged.
Confidence is not a calibrated error probability; Large is not always correct.
Controller context/feedback exclude true labels.

Use `--config` for another suite and `--reference-config` for its matching prepared
reference. The script downloads, exports and trains nothing. Replay is unpaced;
it does not implement a camera or real-time scheduling.

## Costs and records

Schema-5 `RunRecord` output includes standard files and `traces/adaptive.json`.
Raw stages retain preparation, selection, load/release, conversion, warm-up,
inference with synchronization, materialization, feedback and resident IDs.

Model timing sums every inference stage per input, excluding warm-up. End-to-end
timing includes scouts, conversions, controller work, reloads and repeated warm-up.
Cold elapsed covers startup through active completion; shutdown is traced
separately. Full run duration also covers shutdown. Energy uses assumed constant
watts and remains estimated. Energy fields count served inputs; the adaptive
summary separately counts backend calls.

RSS describes the process, including libraries/inputs/runtime. File bytes sum
catalog artifact sizes, not resident memory. Reports list nominal counts for each
variant; legacy `config.model` is an anchor, not the whole executed policy.

Default comparisons guard catalog, input order/data, backend, resolution, device,
residency, power and timing provenance. Explicit mismatch overrides print
variations. Controller and residency changes have separate baseline attribution.
Private catalog/data lineage routes the whole result under `private/results/`.
Schemas 1–4 remain readable without rewriting them.

## Offline oracle and inspection

Each residency group prints a separate `Offline oracle: <path>`. The document
references hashed completed static runs. It chooses the cheaper observed frame
among correct variants, or the cheaper frame if neither is correct. Its costs
are counterfactual estimates omitting stateful switching, not live performance
or a global optimum. It does not enter measured-policy comparisons silently.

```python
from pathlib import Path
from edge_ai.records.store import ResultStore
from edge_ai.reporting.adaptive import read_oracle_report

workspace = Path.cwd()
record = ResultStore(workspace).read(Path("<printed-live-run-path>"))
print(record.adaptive.summary())
analysis = read_oracle_report(workspace, Path("<printed-oracle-path>"))
```

`profile_adaptive` accepts explicit runtime instances and injectable clock/memory
sampling for mock tests. Generated PyTorch/ORT cascades and the opt-in prepared
smoke are described in [test instructions](../tests/README.md).
[Phase 6](phase_6_usage.md) adds image conditions and diagnostics to this runner.
