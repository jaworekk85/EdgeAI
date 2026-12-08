# Current status

Updated 2026-12-08. **The user accepted the CPU compression closure and CPU scopes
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

2026-12-08 last full regression including applications: **488 passed, 8 skips**
(five opt-in prepared smokes, two Windows symlink tests and one opt-in browser test).
Installed Edge headless annotation export/resume test: **1 passed**. Follow-up prepared
ordinary/sustained/compression smoke: **3 passed**; existing schemas 2–6 read successfully.
Follow-up generic INT8/ROI/budget/provenance pipeline: **2 passed**; prepared legacy
compression matrix: **1 passed** (8 runs). Stored schemas 2–7 remained readable.
Lint and documentation checks passed.
Transfer batch regression: 459 passed / 8 skipped; repository lint passed.
Alignment follow-up: **18 focused tests passed**; frozen protocol/code/source,
result completion and all 15 reference-map identities verified.
Detector follow-up: **14 focused tests passed**; official COCO constructor parity
checked on the detected-van frame, same local checkpoint/thresholds/boxes/scores.
Energy follow-up: **22 focused tests passed**; frozen inputs/code and all 12
scenario ledgers, 120,972 battery trace rows, causal deliveries and plot hashes verified.
Follow-up: **10 tests passed** for PV units/complete UTC years, SOC scheduling,
cost scaling, ordered/private immutable studies and metadata-only new-view selection.

## Limits and next work

2026-12-08 user authorized commits/push and one mixed-precision follow-up.
Previous accepted work committed/pushed as `6b5a284`. Follow-up complete:
[plan](applications/camera_pv/mixed_precision_plan.json), protocol
`artifacts/camera_pv_mixed_precision_protocol/20261208T135631215731Z_8d7541ed07`.
Protect getitem/hardswish/getitem_9 (preceding TRAIN-only ranking): all upstream
Conv weights/operations remain FP32 (6 Conv, 2240 matrix elements); remaining
910920 elements use S8S8/per-channel MinMax QDQ. Same 1056 TRAIN scale images,
32 VAL probes; no retraining. ONNX 1171937 B; observed 24 QLinearConv + 1 QGemm
per probe. Separate calibration found no common cut; CNR01/07 fail even individually.
Same 25365 retrospective inputs: UFPR04 98.31%, UFPR05 95.45%, PUCPR 92.31%,
CNR pooled 98.43%. Better than QAT on CNR/PUCPR/UFPR04, worse on UFPR05;
still worse than FP32. New paired CPU mean FP32/mixed 0.691/2.086 ms, median
0.654/2.035 ms (768 observations/model); old QAT timing is not paired with this run.
Review: `artifacts/camera_pv_mixed_precision_review/20261208T140003593628Z_1eeb6473c8/report.md`.
Calibration diagnosis: `artifacts/camera_pv_mixed_calibration_diagnostic/20261208T135930885927Z_2420fe275d/report.json`.
Five focused tests, full regression 488 passed / 8 skipped; prefix/source/role and
completion guards verified. Candidate not promoted; FP32 remains the reference.
Stop for review after this single candidate; no MCU compilation or energy claim.

2026-12-08 quantization-loss diagnosis complete after user review of QAT.
[Plan](applications/camera_pv/quantization_diagnostic_plan.json),
protocol `artifacts/camera_pv_quantization_diagnostic_protocol/20261208T125127941138Z_98d5cf2f80`.
176 TRAIN/32 VAL probes; 101 isolated activation grids and 53 constant groups,
ranked only on TRAIN. Full VAL (4895 rows): FP32 99.82%, PTQ 71.11%, QAT 97.04%,
stored-weight/bias rounding only 97.00%, activation rounding only 48.09%.
Most sensitive activation sites: getitem (first Conv output before HardSwish),
hardswish (first depthwise input), then getitem_9. Isolated rounding at these
sites in otherwise FP32 graphs gives VAL accuracy 51.44%, 54.22%, 91.73%.
First two grid steps 2.2393/1.1490; zero clamping on selected TRAIN/VAL probes.
This isolates severe precision loss without out-of-range clipping there; effects
interact and are not additive. Controls are not deployment candidates.
Report: `artifacts/camera_pv_quantization_diagnostic/20261208T125151017782Z_b419e44c85/report.md`.
Six focused tests, full regression 483 passed / 8 skipped. No threshold-calibration
or test arrays, scale fitting or retraining. User reviewed the diagnosis and
authorized the mixed-precision candidate recorded above. MCU support and
all-integer alternatives need separate validation. Parking-specific adaptation remains future design context,
not an experiment or data-collection authorization.

2026-12-08 MobileNet fixed-grid QAT complete; **not accepted as a replacement**.
[Plan](applications/camera_pv/qat_resume_plan.json); protocol:
`artifacts/camera_pv_qat_resume_protocol/20261208T012252628444Z_5485e1a10b`.
Six TRAIN epochs (2 + 4; AdamW moments restarted and float masters reconstructed
from saved epoch2 integers), selected epoch6 by unchanged worst-camera ONNX VAL
rule: BA 63.51% -> 96.83%. Original grids/operators unchanged. Export guard allows
one final output step with equal probe decisions; epoch4 exceeded it and was
ineligible. Selected epoch6 optimized/unfused logits match on all 32 fixed VAL probes.
Checkpoint reproduces ONNX byte-for-byte; 148563 INT8 matrix elements and 7698
INT32 biases changed. Separate calibration found no feasible common threshold;
CNR01/02/07/09 fail even individually. On the same 25365 retrospective inputs,
argmax accuracy PTQ -> QAT -> FP32: CNR 73.21% -> 95.51% -> 99.67%, UFPR05
64.87% -> 96.82% -> 99.36%, PUCPR 78.44% -> 90.11% -> 97.67%.
ONNX 1175412 B; 29 QLinearConv + 1 QGemm per probe, remaining floating operations.
Paired one-core CPU means: FP32 1.550 ms, QAT 5.041 ms (768 observations/model).
Review: `artifacts/camera_pv_qat_review/20261208T021742440659Z_b4e515c482/report.md`.
Audit: `artifacts/camera_pv_qat_audit/20261208T021103367458Z_9d9c7647a4/report.json`.
Seven focused tests and full regression **477 passed / 8 skipped**; lint passed.
FP32 remains the reference; no MCU compilation, measured energy, fresh test claim
or promotion. User reviewed this QAT result; subsequent diagnosis is recorded above.

MobileNet CPU INT8 complete 2026-12-08; candidate rejected for quality. One generic
QDQ S8S8/per-channel Conv/Gemm/MatMul MinMax recipe, 1056 TRAIN-only scale inputs;
separate original calibration bank found no feasible free threshold on any camera.
Plan: [mobilenet_int8_plan.json](applications/camera_pv/mobilenet_int8_plan.json).
Protocol: `artifacts/camera_pv_mobilenet_int8_protocol/20261207T230022450953Z_edd0a59a31`.
ONNX shrank 3,982,828 -> 1,175,412 B; all 913,160 eligible matrix-weight elements
are stored quantized. Runtime probe observed 29 QLinearConv + 1 QGemm per input;
23 other Conv and nonquantized operations remain floating point at runtime.
On 25,365 identical retrospective inputs: CNR argmax accuracy 99.67% -> 73.21%,
UFPR05 99.36% -> 64.87%; overall FP32/INT8 argmax agreement 73.34%.
CPU inference, one pinned logical core/thread, 768 observations per model:
mean FP32 1.714 ms / INT8 5.317 ms, medians 1.328 / 4.639 ms; no energy inference.
Report: `artifacts/camera_pv_mobilenet_int8_assessment/20261207T231053927242Z_488e027ae1/report.md`.
Validation-only diagnostic: 32 probes, FP32 100%, INT8 78.125%; disabling all ORT
graph optimizations removes integer kernels but produces identical INT8 logits
(max difference zero). This recipe's quantization loss is present independently
of integer execution; no specific sensitive layer has been isolated.
Diagnostic: `artifacts/camera_pv_int8_cpu_diagnostic/20261207T230946218437Z_6114d98657/report.json`.
Source/completion/kernel hashes, exact PNG tensors, calibration-only threshold
selection and test pairing checked; regression 470/8 and lint passed. FP32 remains
the candidate. Follow-up QAT is recorded above. This PTQ trial did not include
retraining, MCU/RAM/energy verification, fresh generalization or promotion.

MobileNet hardware/motion/energy checks complete 2026-12-07. Model-only INT8
storage 948,944 B/live tensors 82,944 B remain estimates; no compiled MCU model,
board measurement or full-pipeline fit claim. Frame RGB888 at 1280x720 is 2.76 MB;
existing CPU OpenCV/ORB requires porting and a separate buffer/scratch budget.
Protocol: `artifacts/camera_pv_deployment_checks_protocol/20261207T222154150786Z_11181c0da7`.
Motion: reused 15 frozen UFPR05 development pairs, unchanged RGB96 model/threshold
and registration limits; 89/90 small motions accepted, 0/60 bad controls accepted.
At -12/+8px, paired accuracy 82.67% -> 97.33%, full coverage. Rejections are unknown;
these are image-plane diagnostics, not physical-parallax or independent quality tests.
Report: `artifacts/camera_pv_mobilenet_motion/20261207T222220226357Z_96ad844a40/report.md`.
Estimated energy: 144 complete-node cases, 1/5/15-minute cycles, darkest cached
Krakow PVGIS-2023 week (Jan20-27, 1.5855 Wh/Wp) and a separate zero-PV stress week.
At hypothetical 0.05 J/ROI, 3 Wh/1 Wp and base node costs: 5-minute demand 0.292
Wh/day, all 2016 weak-week cycles completed, battery 2.4 -> 1.611 Wh; 1-minute
demand 0.98 Wh/day gives 95.83 h off. Zero-PV 5-minute case gives 12.64 h off.
Whole-node costs x5 cause outages even at 5 minutes. No CPU-time/parameter-count
conversion to joules or annual-autonomy claim; cold, aging and urban shading unknown.
Report: `artifacts/camera_pv_mobilenet_energy_estimates/20261207T222408758090Z_9dd49b34b0/report.md`.
The protocol declares the prior XML-parser hash difference and binds current code;
pinned labels/geometry revalidated. Prior results preserved. Regression: 466/8,
lint passed. Stop for review; next proposed step is INT8/target-runtime validation.

Transfer batch complete 2026-12-07: MobileNetV3-Small on the existing bank,
MobileNet continuation with additional public data, then a 30,914-parameter CNN
from scratch on the same expanded pool. [Plan](applications/camera_pv/transfer_plan.json).
Native RGB96/ImageNet normalization throughout; earlier RGB64 is a different input
protocol. MobileNet uses pretrained ImageNet features and has 928,162 parameters.
Expansion: 14,361 prior + 24,000 CNR training targets, 48,000 epoch entries,
23,539 calibration and unchanged 4,895 validation targets. ACPDS author URLs all
returned HTTP403; CNR-EXT adds one parking site/nine cameras, ODbL 1.0, official
disjoint days 15 train / 3 calibration / 5 test. Selected epochs: 7/8, 4/8 and 13/17.

Common assessment (all three frozen models/decisions before test decoding):
`artifacts/camera_pv_transfer_assessment/20261207T214800745627Z_ebb0fd9d3b/report.md`.
Its bound protocol/model/source refs retain all provenance and preparation errata.
Each model evaluated on the same 25,365 ordered RGB96 input hashes: 9,765 UFPR,
3,600 fresh PUCPR and 12,000 CNR. Frozen code, completion and pairing checks pass.

Expanded MobileNet test false-free risk / free recall: UFPR04 0% / 97.47%,
UFPR05 0.11% / 92.86%, PUCPR 1.70% / 63.47%; CNR pooled 0.02% / 92.36%
(all nine CNR cameras meet the internal empirical gate). Before expansion:
UFPR05 2.16% risk, CNR pooled 17.50% risk. CNR argmax accuracy 89.57% -> 99.67%;
intermediate CNN 98.17%, but no feasible calibration threshold across all cameras
(CNR01/07 cannot individually satisfy the gate either). Retain failed outcomes.

The expanded MobileNet is the strongest candidate, not an automatic replacement.
PUCPR remains outside train/validation/calibration; earlier days informed development.
Newly evaluated PUCPR dates 2012-09-14, 2012-10-17 and 2012-11-09 join the nine
older dates: future fresh-day studies must exclude all twelve. CNR test is new
days of its added training site. Additional optimization/calibration and pretraining
confound causal claims about dataset size or architecture alone.
The subsequent CPU INT8 result is above; held-out-site robustness still needs
work. No pruning, MCU compilation, measured energy or firmware in this
batch. Estimated MobileNet RGB96 INT8 weights/biases 948,944 B and FX live tensors
82,944 B exclude runtime/camera/radio costs; [hardware notes](applications/camera_pv/hardware_estimate.md).
Regression: **459 passed, 8 skipped**, repository lint passed. Stop for review.

Normalized CNN repair complete 2026-12-07. One 115,074-parameter
RGB64 candidate: bias-free Conv/BatchNorm/ReLU, fan-in Kaiming initialization and
AdamW with decay on weight matrices only. Same prior source pool/ordered epoch
bank, augmentation and checkpoint/calibration rules. Before full fit, a frozen
64-TRAIN-crop gate must reach 100% accuracy and CE<=0.1 in eval mode on two checks
(max 200 steps). Discard gate weights/BN state; reset seed 7 for the full fit.
[Plan](applications/camera_pv/normalized_plan.json); protocol:
`artifacts/camera_pv_normalized_protocol/20261207T181627408869Z_8515aba5e7`.
Train-only gate passed at step 40 (64/64, eval CE 0.0081). Full fit reset verified
against fresh seed-7 weights and zero BatchNorm counters. Nine epochs completed;
epoch 3 selected. Training:
`artifacts/camera_pv_normalized_training/20261207T181645769684Z_d2af25f621`.
Calibration froze threshold 0.973913044852927 before test decoding. Decision:
`artifacts/camera_pv_larger_decision/20261207T182018809182Z_5d3ec289c1`.
Test risk / free recall: UFPR04 0/1387 (0%) / 97.33%; UFPR05 32/1847 (1.73%) /
94.58%; PUCPR 17/2422 (0.70%) / 96.47%. UFPR05 still fails internal <=1% gate;
baseline remains reference. PUCPR baseline on these same new days: 0.41% risk /
98.52% free recall. Report:
`artifacts/camera_pv_larger_assessment/20261207T182208996250Z_4957d8f317/report.md`.
Fresh PUCPR Sep13/Oct13/Nov10 2012 were evaluated in this earlier batch. The current
exclusion set at the top now includes twelve inspected dates. Same known PUCPR view.
Normalization/initialization/optimizer changed together; no isolated causal claim.
ONNX 478,395 B, seven Conv nodes, BatchNorm folded; 32 Torch/ONNX comparisons passed.
Validation: **445 passed, 8 skipped**, Ruff, frozen source/code/model/completion
hashes, identical paired inputs, calibration recomputation and chronology checked.
MobileNetV3-Small pretrained features + simple binary head would have 928,162
parameters (local torchvision); the later transfer batch above supersedes this initial estimate.
Stop for review before INT8/pruning or another fit; no automatic replacement.

Larger CNN batch complete 2026-12-07; one FP32 candidate rejected before test. Architecture:
depthwise-separable channels 64/128/256/256, 113,922 parameters, RGB64 and larger
31-pixel local receptive field. Prior targeted source pool/ordered epoch bank,
augmentation, optimizer, day roles and checkpoint/calibration rules preserved.
Frozen plan: [larger_plan.json](applications/camera_pv/larger_plan.json).
Protocol: `artifacts/camera_pv_larger_protocol/20261207T173301100370Z_8ebff562cc`.
Training: `artifacts/camera_pv_larger_training/20261207T173354940675Z_c9751bc5df`.
Early stop after 7 epochs, epoch 1 selected; train loss ~0.69, validation balanced
accuracy 50% on both views, all 4,895 validation predictions free with p ~0.517.
Checkpoint finite; all parameter elements changed from seed-7 initialization.
Calibration: no feasible threshold on 4,892 samples; no operating policy adopted.
Decision: `artifacts/camera_pv_larger_decision/20261207T173638998956Z_f11447d10d`.
Fresh PUCPR dates Sep13/Oct13/Nov10 2012 exclude all six earlier evaluation days;
36 raw frames prepared, pixels/XML labels uninspected because candidate already
fails validation/calibration. No retrospective or fresh test inference performed.
Review: `artifacts/camera_pv_larger_review/20261207T173813197342Z_ce2a277332/report.md`.
Validation: **27 focused tests passed**, Ruff, completion/source/model hashes,
same ordered source bank/validation inputs and finite/updated checkpoint checked.
Read-only learning audit complete: 64 training-only crops, balanced camera/class;
forward/backward only, all parameter hashes unchanged, no optimizer or new fit.
Larger selected checkpoint has near-constant features/scores and 190/256 final
channels zero on this batch. Initial first-conv task gradient is ~16x weaker than
small initialization; convolution weight RMS shrank during epoch 1. Coupled Adam
L2=1e-4 exceeds task-gradient RMS in several large-model early layers on this batch.
Signal attenuation plus regularization is a plausible mechanism, not isolated
causal proof. Depth/width/initialization and selected checkpoint epochs differ;
epoch-7 state was not saved. Report:
`artifacts/camera_pv_learning_audit/20261207T180917736608Z_d9b600c7e3/report.md`.
Two diagnostic tests passed for dead/live gradient paths and unchanged parameters;
Ruff and artifact hashes checked. Failure does not show larger models cannot help.
Next proposal: a reviewed normalization/initialization revision with training-only
learnability check before a full fit. Stop for review; no second fit, INT8/pruning/
hardware phase or baseline replacement.

Hardware/model sizing requested 2026-12-07: preliminary application-only proposal
in [hardware estimate](applications/camera_pv/hardware_estimate.md), comparing
ESP32-S3, Grove Vision AI V2 and STM32N657. Suggested next budget: 100–300k parameters,
INT8, 64–96 px, with independent MAC/RAM/end-to-end energy checks. Static counts
only; no new model, MCU port, purchase or measured energy. Existing camera/OpenCV
alignment and sleep-power assumptions need target verification. Await review.
Follow-up sizing: actual CNN shapes confirm 12,224 weights + 322 biases (13,512 B
at INT8/INT32) and 44 KiB peak adjacent INT8 tensors, excluding kernel/runtime
scratch. Full-frame alignment copies already exceed the S3 budget with scratch;
optimized 3–6 MiB pipeline remains a proposal. ESP32/PV prototype BOM budget
250–450 PLN excluding gateway/labor/installation; pricing anchors and assumptions
are in the estimate. No new training or firmware.

Confidence diagnostics complete (2026-12-07): `confidence_audit.py` inspected frozen
baseline/targeted logits, with no inference, temperature fit or new operating policy.
On UFPR05, 20/26 baseline versus 6/30 targeted frozen-policy false-free errors have
softmax >=0.999. Diagnostic targeted cutoff 0.99 gives false-free risk / free recall:
UFPR04 0.08% / 90.74%, UFPR05 0.80% / 64.41%, PUCPR 0.47% / 90.36%.
These are post-test descriptions, not an independently validated replacement policy.
Next proposal: calibration-only conservative policy selection and fresh-day confirmation;
probability calibration alone cannot repair ranking errors. Internal 1% goal is not
a service standard; worst slots, recurrence, unknown share and update latency matter.
Report/plots: `artifacts/camera_pv_confidence/20261207T153104310692Z_0b52ae8832/report.md`.
Validation: **4 focused tests passed**, Ruff and immutable artifact hashes checked.
Stop for review; no further training or threshold fitting started.

Targeted-data batch complete (2026-12-07), awaiting review. Audited baseline
train/validation coverage, added training-day examples and fitted one seed-7 model;
original masked RGB64 ROI, mild augmentation and 12,546 parameters preserved.
Audit: `artifacts/camera_pv_coverage/20261207T133254716492Z_d7c75c3f20`.
Slots 38–40 have 340 occupied train examples, only 54 Sunny early/late; slot 40
has 11 argmax train false-free errors, slot 39 has 7 conservative validation errors.
Added 186 ROIs from 86 train-day frames. Unique pool 14,361; epoch bank 16,685,
20% focused mass, balanced group/class boosts, all sources kept, extra-repeat cap 8.
Protocol: `artifacts/camera_pv_targeted_protocol/20261207T134815152144Z_38f683504b`;
sources: `artifacts/camera_pv_targeted_sources/20261207T134819462845Z_accfb42fd5`.
Trial: `artifacts/camera_pv_targeted_trials/20261207T134815152144Z_38f683504b`.
Epoch 28 of 30 selected; separate calibration froze threshold 0.7307161264867749.
Test: 9,765 retrospective UFPR labels and 3,600 new PUCPR-day labels (Sep12/Oct15/
Nov11 2012), excluding previously evaluated PUCPR dates. Raw bytes prepared early,
no fresh label/pixel decoding before completed model/threshold. No relabeling.
Argmax accuracy baseline -> targeted: UFPR04 98.28 -> 99.25%, UFPR05 97.34 -> 98.30%,
new PUCPR 97.94 -> 96.53%. Frozen-threshold risk: UFPR04 0.93 -> 1.05%, UFPR05
1.67 -> 1.61%, PUCPR 0.48 -> 1.60%. UFPR05 free recall improves 79.62 -> 95.52%,
but all three candidate groups fail the <=1% operating gate. Resolves 12 old
false-free cases, adds 18 new (45 total vs 39). Local learning improves, transfer
degrades; baseline remains reference, no model replacement or post-test retuning.
Report: `artifacts/camera_pv_targeted_assessment/20261207T140111908972Z_8c20b0e018/report.md`.
CPU requests flush-denormal mode during fit, resets before export/calibration/test;
support/affinity recorded. Data and sampling change together; no isolated cause,
timing/energy, hardware or INT8 claim. Validation: **433 passed, 8 skipped**, Ruff,
sampler reconstruction/bounds, source/model hashes, exact pairs/ordered original
bank, metrics and protocol/source/train/decision/result chronology verified.
Stop after the authorized candidate; no further training started.

Photometry/context batch complete (2026-12-07), awaiting review. A: stronger
brightness/contrast/gamma/soft shadows with existing ROI; B: same photometry plus
20%-per-side contour context. Two sequential fits from seed 7, same 12,546-parameter
RGB64 CNN and source roles. Both select epoch 13, stop after 19. Calibration-only
thresholds: A 0.8685961670558658, B 0.6569184773586927. Both met calibration constraints
and froze before any new test inference or PUCPR image/XML parsing.
Report: `artifacts/camera_pv_roi_assessment/20261207T015202396844Z_b7c15d44c8/report.md`.
Protocol: `artifacts/camera_pv_roi_protocol/20261207T012534535971Z_176c0b8c52`;
trials: `artifacts/camera_pv_roi_trials/20261207T012534535971Z_176c0b8c52`.
PUCPR dates chosen from metadata: 2012-09-11 / 2012-10-14 / 2012-11-20, 12 frames/day.
Evaluated 9,765 retrospective UFPR targets and 3,590 previously uninspected PUCPR
targets; 27/10 unlabeled excluded explicitly, no geometry exclusions or relabeling.
Frozen-threshold risk (UFPR04 / UFPR05 / PUCPR): baseline 0.93/1.67/0.47%,
A 1.36/2.59/0.66%, B 3.59/2.78/3.88%. Both new trials fail the <=1% gate on both
UFPR cameras; baseline and A pass PUCPR, B fails. Baseline PUCPR argmax accuracy
98.61%, free recall at threshold 96.89% (8/1720 false-free). No improvement from
these two recipes at their preregistered operating points; baseline remains reference.
Of the old 39 false-free cases, A resolves 0 and adds 27 new; B resolves 2 and adds
67 new. Proposed follow-up: inspect train/validation coverage of difficult rear
views/lighting before targeted data/sampling changes and a separate evaluation.
No additional fit, post-test threshold change, hardware, INT8 or deployment started.
Validation: **429 passed, 8 skipped**; eleven new focused tests, Ruff/lazy imports,
completion/input/model hashes, source matching, recomputed metrics and full
protocol -> A -> B -> fresh-data -> assessment chronology verified. Both ONNX
exports match Torch top-1 on 32 samples (maximum error <1.7e-6).
Operational note: A slowed on hybrid CPU; own process bound to physical performance
cores 0/2/4/6 late in A and from B startup, still four Torch threads. Both training
artifacts bind `runtime_affinity.json`; no global OS settings or training recipe
changed. No timing/energy claim. Stop after the authorized two trials.

CNN repair batch complete (2026-12-07), awaiting review; four authorized steps:
1. Audit: 20 failures/controls, all reconstructed input hashes match; no relabeling
   or preprocessing change. `artifacts/camera_pv_retraining_audit/20261207T002803079117Z_1e160f38f7`.
2. 996 frames, all 40 UFPR05 / 28 UFPR04 slots. Source XML uses both `point` and
   `Point`; reader corrected before fitting. Immutable revision preserves all
   original frames/roles/labels. Initial cache failure produced no weights and
   remains at `artifacts/camera_pv_multiview/20261207T004046069012Z_5e06014b74`.
3. Whole-day train/checkpoint/calibration/test split frozen: 17/18 train days
   (UFPR05/04), 3/3/6 other days per camera. Labeled crops: 14,175/4,895/4,892/9,765.
   UFPR05 test is retrospective; six UFPR04 dates were previously uninspected.
   Data: `artifacts/camera_pv_multiview_data/20261207T004415014952Z_a55edae051`.
4. One unchanged 12,546-parameter CNN, seed 7; epoch 14 of 20 selected by worst-camera
   validation balanced accuracy. Separate calibration froze global threshold
   0.9850422934009412 before test. Matched argmax accuracy: UFPR04 60.52 -> 98.28%,
   UFPR05 81.49 -> 97.34%. At frozen threshold: UFPR04 false-free 13/1396 (0.93%),
   free recall 97.05%; UFPR05 26/1554 (1.67%), recall 79.62%.
   Thus only UFPR04 passed the <=1% / >=50 predictions / >=50% recall test gate.
   UFPR05 April 15 accounts for 17/26 false-free errors; no post-test retuning.
Report: `artifacts/camera_pv_multiview_assessment/20261207T005617998038Z_f37501fd91/report.md`.
Weights: `artifacts/camera_pv_multiview/20261207T004443421185Z_49c705dc9a`;
decision: `artifacts/camera_pv_multiview_decision/20261207T005459486525Z_17c1ad8c68`.
Protocol: `applications/camera_pv/multiview_plan.json`. Same physical parking,
correlated daytime frames; no night, independent parking, timing, energy or new
INT8 evidence. Old energy simulations still charge five crops per cycle.
Validation: **418 passed, 8 skipped**; Ruff, lazy imports and local Markdown links
passed. Completion/input/code/model hashes, freeze chronology and all 9,765 matched
input fingerprints verified. ONNX/PyTorch: 32 samples, top-1 equal, max error 2.15e-6.
Stop for review; no second model/threshold attempt, detector or hardware work started.

Concrete error audit authorized and complete (2026-12-07): all 39 false-free cases
(26 UFPR05 / 13 UFPR04), 16 threshold-correct controls, 3 descriptive sequences.
All 55 audit inputs match their recorded tensor hashes. Assistant visual review:
38 visibly occupied cases; 1 suspected source-label issue (UFPR05 slot 37,
April 12 17:25, apparently empty after the white car leaves). No relabeling or
recomputed quality. UFPR05 slots 38–40 account for 21/26 errors; all UFPR04 errors
come from slot 28. Tight ground ROI clips vehicle body, and lighting/background
vary; causal effects remain untested. Proposed next step: bounded context-margin
comparison on train/validation with the same CNN, separately registered evaluation.
No new inference, threshold fitting or training. These test cases are now explored.
Review: `artifacts/camera_pv_error_review/20261207T010837591921Z_0842bcd15a/report.md`.
All-case sheets: `artifacts/camera_pv_error_audit/20261207T010258065439Z_87793fc7d4`.
Diagnostic exporter: `applications/camera_pv/error_audit.py`; Ruff and evidence
hash/link checks passed. Stop after the authorized visual audit.

Camera/PV follow-up batch authorized 2026-12-07: execute four studies in order,
recording each outcome without another approval between these four steps.
1. Krakow PVGIS SARAH3 2023 hourly profile and four annual battery/panel scenarios
   complete: `artifacts/camera_pv_profile/20261207T000426994516Z_2d2ff3a20a/report.md`.
   Raw request/response and normalized W/Wp preserved; modeled PV, no measured energy.
2. Cost sensitivity complete (all load components jointly x0.5/1/2/5):
   `artifacts/camera_pv_sensitivity/20261207T000449136314Z_5e84f4ed17/report.md`.
3. Fixed 5/10/15-minute and current-SOC-only rule comparison complete:
   `artifacts/camera_pv_schedules/20261207T000710551297Z_9726150f93/report.md`.
   January PV crossed with the old Brazilian replay; not shared weather/location.
   Full-year energy-only extension, unchanged policies:
   `artifacts/camera_pv_schedules_annual/20261207T001056661231Z_b2366a64e9/report.md`.
   The registered January week had no outages, so no adaptive outage advantage is
   claimed for that week; annual energy was checked separately without annual image labels.
4. Frozen CNN spatial/view generalization complete, no training/threshold fit:
   `artifacts/camera_pv_generalization/20261207T001145305270Z_5643a795f9/report.md`.
   Argmax accuracy: known 5 slots 100% (200 crops), new 35 slots 77.84% (1399 labeled),
   UFPR04 view 42.11% (672). Conservative operating point: 96/82.06/46.43%;
   new-slot false-free risk 153/391, UFPR04 free recall 2.45%. Deployment quality
   does not transfer from the original five slots. Same-view frames were already
   used by the earlier test; UFPR04 is another view of the same physical parking.
Batch complete, awaiting review. Summary/figure and all evidence links:
`artifacts/camera_pv_followup_summary/20261207T001352841676Z_57cb25b62c/report.md`.
That earlier batch did not include retraining, purchases or field deployment.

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
  Small-motion CPU alignment pilot implemented: masked static ORB features, bounded
  similarity/RANSAC, quality gates, rectified ROI and unknown for failed/invisible
  targets. Frozen 15-train-day pilot: 89/90 nominal accepted, 60/60 bad controls
  rejected; matched mean contour error 11.08 -> 0.37 px. FP32 argmax on 445 common
  crops: 95.73% uncorrected -> 98.20% corrected (clean 98.88%); coverage 445/450.
  Cached alignment median 109 ms, p95 158 ms on accepted nominal frames; host CPU,
  no energy evidence. Synthetic image motion/XML geometry, not physical camera
  translation/parallax validation or a new independent CNN test. User accepted this CPU pilot.
  Visible-obstruction annotation pilot: 60 wider contexts / 12 training days, local
  offline review/export/import with hashes and provenance. Assistant visual review:
  33 occupied, 26 empty without visible obstruction, 1 unknown, 0 definite obstruction.
  Labels are provisional; **not training-ready**, no new classifier or fit guarantee.
  Expanded XML scan: 600 slot annotations / 15 training frames, 268 source-empty;
  visually reviewed 120 cases / 37 slot IDs. Provisional: 110 without visible blockage,
  10 unknown, 0 confirmed obstruction. Six illustrated cases with notes are ready
  for discussion; no bulk labeling task assigned to the user and no new training.
  Temporal inspection: 39 contexts / 34 unique frames for five ambiguous cases and
  one control. Four ambiguous cases show target use with the suspicious neighbor
  present; one remains unknown. Assistant visual findings are provisional, not
  clearance/comfort measurements; earlier labels preserved, no confirmed blockage.
  User reviewed temporal findings and accepted the application plan: alignment first,
  then one pretrained-detector feasibility pilot, then battery/PV simulation.
  Detector pilot complete, shelved by user: one frozen SSDLite320/MobileNetV3 COCO_V1,
  6 cases / 5 full frames, no training or threshold tuning. Only 1 vehicle detected;
  assistant inspection finds 1/5 neighbors of interest detected, not formal recall.
  Its box overlaps the unresolved slot by 30.83%; physical clearance stays unknown.
  Other neighbors are missed, so no false-blockage accuracy can be inferred.
  3,440,060 parameters / 14,069,355 B weights; median CPU call 207 ms, p95 226 ms;
  sampled whole-process RSS peak 352 MiB. No energy or mAP evidence. This variant
  is inadequate for these cases; no claim about other models/scales. Detector/comfort
  work deferred; evidence retained, no further detector or training experiment.
  Fixed-schedule battery/PV baseline implemented and accepted for follow-up: pure typed energy
  accounting, reserve/restart gates, losses/spill/off draw; causal predictions/TTL,
  no truth interpolation. Frozen 12 hypothetical scenarios / 7 days, 539 real frames
  and 2695 crops on 5 training days; no night perception evidence. At illustrative
  2 J/cycle + 5 mW sleep, three zero-generation days cause 16–18 h off with 1 Wh;
  3 Wh survives the week but still depletes under weak PV, not proof of autonomy.
  Every energy quantity estimated; balance residual below 4e-9 J. Stable source ROI;
  alignment cost charged but failures not replayed. A bounded SOC-only scheduling
  comparison is now complete (batch above); live operation and hardware/cold-battery/
  radio validation remain future work. Stop for follow-up review.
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
