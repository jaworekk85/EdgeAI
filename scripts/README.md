# Entry points

The shared CPU reference CLI is `python -m edge_ai.reference`; Phase 3A adds
sustained overrides documented in [3A usage](../docs/phase_3a_usage.md).
CPU compression uses `python -m edge_ai.compression.reference`; see
[Phase 4 usage](../docs/phase_4_usage.md) for separate prepare/run commands.
`run_adaptive_cpu.py run --prepared <reference-prepared.json>` runs the fixed
Phase 5 CPU policy/residency matrix from verified local assets; see
[adaptive replay](../docs/phase_5_usage.md) for schema-5 traces and offline oracle analysis.
`run_conditions_cpu.py --prepared <reference-prepared.json>` runs the fixed nine-case
Phase 6 image-condition matrix, with schema-6 fingerprints and charged diagnostics;
see [condition replay](../docs/phase_6_usage.md).
`diagnose_int8.py` reproduces the bounded numerical controls described in
[INT8 diagnosis](../docs/int8_diagnosis.md); it creates fresh ignored evidence.
The `on_device` directory is reserved for Phase 3B Jetson entry points. These should
call library interfaces rather than duplicate profiling or result-storage logic.
