# Configuration

The directories `devices`, `models`, `workloads`, `compression`, `conditions` and
`experiments` contain or reserve typed YAML fragments. `experiments/core_mock.yaml`
is a core contract fixture; it does not run a reference or research experiment.

Load it with `edge_ai.config.load_config(path, workspace=repository_path)`.
References are workspace-relative YAML paths in the following positions:
`model`, `workload`, `device`, `protocol`, `model.compression` and elements of
`workload.conditions`. Inline mappings are also accepted. References resolve
before explicit recursive overrides are applied; overrides must contain resolved
values, not further references. Unknown fields, duplicate YAML keys, unsafe YAML
tags, invalid quantities and paths outside `configs/` or `private/` are rejected.

The complete resolved experiment config is stored with every run. Hardware
observations are captured automatically; a device config describes requested
settings and is not a handwritten `DeviceProfile`. Private configuration belongs
only in the ignored private tree. Loading any private fragment or private local
source requires `workload.privacy: private`.

`experiments/reference_cpu.yaml` is a separate typed suite configuration loaded
by `edge_ai.reference.load_reference_config`. It selects two model architectures,
two runtimes, the public manifest selection and CPU/profiling/power settings.
`prepare` resolves assets; `run` expands the suite to four fully resolved
`ExperimentConfig` records. See `docs/cpu_reference.md` for commands. Do not feed
the suite config to the single-run `load_config` API.

`compression/closure_cpu.yaml` is a compression matrix, loaded by
`edge_ai.compression.reference.load_matrix`. Its optional `quality_policy` fixes
the top-1 drop limit in percentage points and declares the evaluation-data role.
It uses `experiments/reference_quality.yaml` and seven fixed recipes; see
[compression assessment](../docs/phase_4_usage.md#explicit-quality-assessment).

`experiments/adaptive_cpu.yaml` is the small `AdaptiveSuite` configuration loaded
by `scripts/run_adaptive_cpu.py`, not a single-run `ExperimentConfig`. The script
resolves its two-model catalog from verified existing reference assets and stores
the complete adaptive policy/catalog in each schema-5 config. See
[Phase 5 usage](../docs/phase_5_usage.md).

`experiments/conditions_cpu.yaml` is the `ConditionSuite` configuration loaded by
`scripts/run_conditions_cpu.py`. It fixes the three input profiles, logical frame
rate, seeds and three policies. Execution uses strict supported condition keys;
historical `Condition` metadata remains readable. See [Phase 6 usage](../docs/phase_6_usage.md).
