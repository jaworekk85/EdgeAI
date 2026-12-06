# Code map and execution flow

This describes the current implementation. The
[specification](../EDGE_AI_AGENT_RESEARCH_SPEC.md) is authoritative; see
[status](../STATUS.md) for open work and [history](history.md) for design decisions.

## Where to change things

Paths below are relative to `src/edge_ai/`.

| Area | Files / responsibility |
| --- | --- |
| Configuration | `config.py`, `utils/serialization.py`: typed YAML/JSON, strict validation |
| Models and data | `models/`, `datasets/`: model identity/loading, image manifests and preprocessing |
| Export | `export/onnx.py`: exclusive ONNX export and FP32 output parity |
| Compression | `compression/recipe.py`, `spec.py`, `accounting.py`: recipes, evidence and nominal counts; `quantization.py`, `pruning.py`: transforms; `verification.py`: artifact/profile checks |
| Compression assessment | `compression/quality.py`: explicit quality-drop policy, matching FP32 evidence, immutable summary and read-time verification; optional policy in the compression matrix |
| CPU entry points | `reference.py`: original preparation, shared experiment construction, isolated workers and baseline attribution; `compression/reference.py`: compression preparation and shared prepared-matrix validation |
| Execution | `runtimes/`: small backend protocol, mock, PyTorch and ORT adapters |
| Measurement | `profiling/`: warm-up, timing scopes, RSS, sustained summaries; `power/`: synthetic sources, trace integration and replay |
| Device observations | `devices/`: host identity and offline tegrastats parser |
| Quality and output | `evaluation/`, `reporting/`: classification metrics, guarded comparisons, tables and plots; `records/`: schemas and immutable storage |
| Adaptive execution | `controllers/base.py`, `spec.py`, `baselines.py`; `datasets/stream.py`; `profiling/adaptive.py`; `records/adaptive.py`: CPU/mock policies, ordered replay and schema-5 traces; `reporting/adaptive.py`: live summaries and isolated oracle analysis |
| Image conditions | `conditions/schedule.py`, `transforms.py`, `observations.py`, `signals.py`: strict seeded transforms, logical time and adequacy signals; `records/conditions.py`: schema-6 checks and explicit asset replay |

Outside the library: `scripts/diagnose_int8.py` contains the bounded numerical
diagnosis, `configs/` the YAML inputs, and `tests/` invariant checks and CPU fixtures.
Weights/data/prepared artifacts live in ignored `artifacts/` and `data/`.
Generated public runs use `results/`; private inputs/adapters/results use `private/`.

## Ordinary and compression runs

```text
config + verified prepared assets
  -> resolve ExperimentConfig for each model/runtime
  -> fresh worker process captures provenance and host
  -> runtime load -> warm-up -> idle baseline -> timed inference
  -> quality + validated RunRecord
  -> baseline attribution -> prepare group reports
  -> exclusive ResultStore write -> complete.json last
```

Preparation/download/export is separate from measurement. Both CPU CLIs share
`reference_experiment`, `run_worker` and `with_baseline`; they differ in model
selection and comparison grouping. Compression benchmarking and diagnosis share
`load_compression_prepared`, which verifies source identity, config, manifest,
recipe coverage, lineage and kernel evidence before executing work.

Runtime implementations expose load, native batch preparation, representative-batch
binding, warm-up, synchronization, inference and release. Optional libraries are
imported inside the relevant operations. Training, hardware collection and model
selection do not belong inside the profiling loop.

## Contracts to preserve

- Typed metadata belongs to its subsystem. Prefer explicit functions/dataclasses
  to registries, inheritance layers or generic pipeline frameworks.
- Canonical pretrained checkpoint identity is separate from derived deployment
  artifact hashes. A runtime/precision change must retain its correct attribution.
- Record schemas 1–7 remain readable; 2 adds real CPU provenance, 3 sustained runs,
  4 transformed-model evidence, 5 multi-model adaptive stages, 6 resolved conditions
  and charged diagnostics; 7 adds generic classification manifests and checked logits,
  with power/energy unavailable. Never rewrite old
  runs or append reports to them.
- Device observations are captured, never inferred from requested settings.
  Unknown values remain unavailable with reasons.
- No measured energy without measured power. Replay and CPU mock watts always
  produce estimates. Detailed timing/energy semantics live in the
  [profiling protocol](profiling_protocol.md).
- Public paths are confined; private lineage cannot enter public output. Validate
  before reserving output and preserve incomplete runs on failure.

Current APIs and commands are in the [documentation index](README.md).

## Proposed application and hardware architecture

The [2026-12-04 direction proposal](kierunki_i_zastosowania.md) keeps this shared
core and adds separately scoped application tracks for UAV, PV cameras and IoT.
[Application directories](../applications/README.md) hold a camera/PV data importer
and a UAV task placeholder. `camera_pv/pklot.py` prepares and verifies chronological
PKLot crops; `fetch_sample.py` separately downloads a pinned, bounded smoke sample.
`official_data.py` downloads/resumes the official archive, catalogs source anomalies
and extracts selected complete days. App dataset manifest 2 preserves missing
occupancy explicitly; 3 adds polygon-masked crops. These are separate from
core RunRecord schemas 1–7.
`model.py`, `train.py` and `benchmark.py` provide two fixed widths of a depthwise CNN,
validation-only checkpoint selection and frozen CPU/ONNX evaluation. `improvement.py`
freezes the protocol, audits validation errors, fits a validation-only decision threshold
and assesses matched fresh-day runs without modifying inference records. `quality.py`
adds separate checkpoint/threshold days, a fixed parameter budget, masked ROI and
training-only INT8 scale calibration. Generic
`datasets/classification.py` and `records/classification.py` keep schema 7 independent
of applications; schema 7 supports FP32 and evidenced ONNX INT8. Compression accepts
generic or legacy manifests, checks disjoint inputs and preserves kernel evidence.
The existing CPU profiler also supports timing/RSS without power.
Energy simulation and hardware integrations are not implemented.
`hardware/fpga/<design>/` / `hardware/mcu/<design>/` remain proposed locations
for HDL and firmware. Device-specific runtime,
export and power adapters would remain in the corresponding core subsystems,
with lazy imports and CPU/mock verification. Application APIs and UIs would
consume domain events separately from immutable scientific run records.

Jetson remains the first hardware target under the existing Phase 3B gate.
Each application or additional device needs a reviewed architecture and bounded
milestone before implementation; this proposal creates no new runtime API.
