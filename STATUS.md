# Current status

Updated 2026-12-05. **The user accepted the CPU compression closure and CPU scopes
of Phases 5 and 6. No milestone review remains pending for that scope.**
[Documentation](docs/README.md) · [Code map](docs/research_framework.md) ·
[History and evidence](docs/history.md).

## Available

- PyTorch/ONNX Runtime classification, timing, RSS, sustained CPU runs and reports.
- FP16, broad/mixed INT8, classifier weight-only INT4 and pruning masks, with
  explicit quality assessment and artifact/kernel provenance.
- Static/threshold controllers, ordered replay, resident/reloaded models and
  charged scout, switching and warm-up costs; separate offline oracle analysis.
- Seeded brightness, blur and noise, logical-time schedules, input fingerprints
  and charged confidence/entropy/input-statistic/disagreement signals.
- Immutable/private result storage and backward-compatible record schemas 1–6.

## Verification

Last full regression: **271 passed, 2 Windows symlink skips**, including prepared
ordinary/sustained/compression/adaptive/condition smoke. Follow-up input-identity,
comparison and privacy checks: **47 passed, 2 skips**. Existing schema-2/3/4/5
records and compression evidence remained readable. Lint and documentation links
passed. Pilot protocols and local evidence paths are in [history](docs/history.md).

## Limits and next work

- Adaptive/conditioned execution currently uses original FP32 variants at one
  common backend/resolution and batch 1. Input is unpaced saved-image replay.
- Pruning retains dense shapes; broad INT8 and the fixed pruning recipes failed
  the pilot quality gate. FP16 can be slower on CPU; INT4 has partial coverage.
- Energy is estimated. **Phase 3B is deferred without a date until a Jetson is
  available.** TensorRT, measured power/thermals and hardware efficiency remain
  unverified; see the [hardware gate](docs/hardware_setup.md).
- UAV, parking/PV, IoT, FPGA and MCU are candidate tracks, not implemented apps.
  Select a task and bounded scope before further implementation or research runs;
  see [directions](docs/kierunki_i_zastosowania.md).
- Compressed adaptive catalogs, live cameras, activation taps and hardware pressure
  need separate extensions. Distribution license remains undecided.
