# Current status

Updated 2026-12-06. **The user accepted the CPU compression closure and CPU scopes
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
- Immutable/private result storage and backward-compatible record schemas 1–7;
  schema 7 supports generic FP32/evidenced ONNX INT8 classification, energy unavailable.

## Verification

Last prepared core regression: **271 passed, 2 Windows symlink skips**, including prepared
ordinary/sustained/compression/adaptive/condition smoke. Follow-up input-identity,
comparison and privacy checks: **47 passed, 2 skips**. Existing schema-2/3/4/5
records and compression evidence remained readable. Lint and documentation links
passed. Pilot protocols and local evidence paths are in [history](docs/history.md).

2026-12-06 default regression including applications: **326 passed, 7 skips**
(five opt-in prepared smokes and two Windows symlink tests). Follow-up prepared
ordinary/sustained/compression smoke: **3 passed**; existing schemas 2–6 read successfully.
Follow-up generic INT8/ROI/budget/provenance pipeline: **2 passed**; prepared legacy
compression matrix: **1 passed** (8 runs). Stored schemas 2–7 remained readable.
Lint and documentation checks passed.

## Limits and next work

- [Camera/PV](applications/camera_pv/README.md): masked ROI, 18 training days,
  3 checkpoint days and 3 separate threshold days; one 12,546-parameter CNN,
  cap 20,000, seed 7, epoch 7 selected. Fresh matched test: 2 sunny days / 1154 labels.
  Old box pipeline: 95.93% argmax accuracy; new FP32 and INT8: 99.83%, zero INT8
  accuracy drop. Frozen thresholds: 0 false-free / 167 (FP32) or 170 (INT8) free
  predictions, free recall 83.92% / 85.43%. Empirical ≤1% target met on these days.
  INT8 ONNX 43,097 B vs 68,390 B, but CPU slower: 0.630 vs 0.367 ms/crop.
  No measured energy/MCU efficiency; one camera, two sunny days, correlated frames.
  Protocol/weights/thresholds frozen before fresh inference; old-vs-new combines
  data/ROI/checkpoint changes. Classifier/INT8 milestone awaits review.
  Reference-map alignment after camera movement is documented, **not implemented**.
  Battery/PV simulation, live operation and adaptation remain future work.
  [UAV](applications/uav/README.md) awaits task selection.
- Adaptive/conditioned execution currently uses original FP32 variants at one
  common backend/resolution and batch 1. Input is unpaced saved-image replay.
- Pruning retains dense shapes; broad INT8 and the fixed pruning recipes failed
  the pilot quality gate. FP16 can be slower on CPU; INT4 has partial coverage.
- Energy is estimated. **Phase 3B is deferred without a date until a Jetson is
  available.** TensorRT, measured power/thermals and hardware efficiency remain
  unverified; see the [hardware gate](docs/hardware_setup.md).
- Camera/PV is the selected first application track. UAV, IoT, FPGA and MCU remain
  candidates; see [directions](docs/kierunki_i_zastosowania.md).
- Compressed adaptive catalogs, live cameras, activation taps and hardware pressure
  need separate extensions. Distribution license remains undecided.
