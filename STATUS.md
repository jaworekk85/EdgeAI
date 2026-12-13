# Current status

Updated 2026-12-13. **The user accepted the CPU compression closure and CPU scopes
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

2026-12-13 pre-commit verification: **40 focused application tests passed**,
three upstream pycocotools warnings; repository Ruff and whitespace checks passed.

2026-12-12 YOLO INT8/INT16 comparison: **14 focused tests passed**, one upstream
pycocotools warning; repository Ruff and whitespace checks passed. Serialized
weighted-layer dtypes checked; source/input hashes and completed quality artifacts
verified. Emulator UART confirms model loading separately from browser completion.

2026-12-12 mixed CARPK transfer implementation: **32 focused tests passed**,
including location holdout, rejected-mask/tile spill exclusion and human-box
matching without pseudo-mask truth. Three upstream warnings; repository Ruff passed.

2026-12-12 CARPK pilot: **22 focused tests passed**, including3 new HTTP-range/
ZIP path/partial-read checks; one upstream warning. Ruff/whitespace passed.
Teacher worker exited0; all36 mask hashes/screens and acquisition bindings audited.

2026-12-12 box-to-mask control: **19 focused tests passed**, including3 new parser/
mask-screen tests; one upstream pycocotools warning. Ruff passed. Teacher worker
exited0; all36 saved masks/IoUs/screens and input/weight/code hashes rechecked.

2026-12-12 broader augmentation/slot-proxy regression: **677 passed, 8 skipped**;
three upstream pycocotools/NumPy deprecation warnings. Repository Ruff passed.

2026-12-11 after the three segmentation steps: **670 passed, 8 skipped**, one
upstream pycocotools/NumPy deprecation warning; model workers and tests exited0.

2026-12-11 pre-commit full regression: **650 passed, 8 skipped**; repository Ruff
and whitespace checks passed. No training or additional model experiment started.

Last prepared core regression: **271 passed, 2 Windows symlink skips**, including prepared
ordinary/sustained/compression/adaptive/condition smoke. Follow-up input-identity,
comparison and privacy checks: **47 passed, 2 skips**. Existing schema-2/3/4/5
records and compression evidence remained readable. Lint and documentation links
passed. Pilot protocols and local evidence paths are in [history](docs/history.md).

2026-12-10 last full regression including applications: **551 passed, 8 skips**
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

2026-12-13 **camera/PV work paused at the user's request, awaiting parking photos**.
No training or emulator run is pending. Next input: several photos from one fixed
view, with differing occupancy; parking/driving regions and ground dimensions to
be established from that view. It may differ from the eventual camera position;
the final installation needs its own calibration and validation.
Current segmentation detects vehicles; metric free-gap extraction, ground footprint
estimation and vehicle fit/access assessment are NOT implemented. Those require
a separately reviewed geometry prototype, not another classifier fine-tune.
Integer inference and full-node validation below remain possible later work,
not an active run or confirmation of field readiness.

2026-12-12 **YOLO INT8/INT16 comparison complete, awaiting review**.
[Plan](applications/camera_pv/yolo_precision_plan.json),
[comparison and evidence](artifacts/camera_pv_yolo_precision_review/20261212T221246761078Z_fa48917c19/report.md).
Same64 TRAIN calibration tiles/54 VAL; separate raw heads avoid shared coordinate/
probability scale collapsing INT8 scores. FP32 DFL/sigmoid/NMS/mask postprocessing
remains outside the integer graph. INT16 VAL mask F1 matches FP32 94.00%; INT8
89.46%->90.91% after one3-epoch frozen-grid QAT, selected only on VAL.
Reused descriptive GF2: INT16 TP327/329,FP20; INT8-QAT TP325/329,FP28.
PKLot: false-free0/164 vs0/161; found free164/189 vs161/189, unknown49 unchanged.
Production binaries without test vectors: INT16 6,075,536 B, INT8 3,118,880 B.
ESP32-S3 emulator8MiB PSRAM/flash: both load with flash-resident weights and default
internal arena0; PSRAM allocation delta2.68/1.37MiB, internal free~203KiB.
INT8 also loads with copied weights; INT16 copy mode fails allocation. Prior64KiB
internal arena failed for both; attempts retained. These probes perform NO inference.
INT16 is the quality candidate, without QAT. Integer execution/output parity,
full camera/radio RAM, latency and measured energy/PV remain unverified. No automatic
deployment/second training run; next proposed boundary is compiled INT16 inference
with flash-resident weights and output comparison, subject to user review.

Earlier **mixed CARPK transfer complete, accepted for precision comparison**; one fit authorized.
[Transfer plan](applications/camera_pv/carpk_transfer_plan.json):24 TRAIN frames,
GF1/NTU only;6 internal TEST GF2 frames/2 sequences held out before pixel decoding.
Official TEST remains untouched. Password used only through hidden process input.
Acquisition: `artifacts/camera_pv_carpk_transfer_data/20261212T184349382990Z_cf3177a06c`.
Teacher:947 masks,784 pass fixed stricter quality/component screens;
`artifacts/camera_pv_carpk_transfer_masks/20261212T184702072783Z_736ea11e1d`.
Entire tiles crossing rejected annotation boxes/mask spill are excluded. At most
one empty negative per frame; unusable contours exclude entire tiles.154 prepared
tiles inspected on13 montages; assistant excluded6 for canopy ambiguity/unlabelled
visible car (42,70,72,73,74,94). Assistant visual review is not independent human
mask truth or a quantitative quality certificate. No GF2 pseudo-masks generated.
Reviewed protocol: `artifacts/camera_pv_carpk_transfer_reviewed/20261212T185141845585Z_77e6795871`.
Training complete:576 original+148 CARPK TRAIN,54 unchanged original VAL; same2,876,848
parameters/320px,3 CPU epochs at2e-5, original weights eligible, VAL-only selection.
Result: `results/camera_pv_parking_augmented/20261212T185141845585Z_77e6795871`.
Epoch3 selected only on VAL: baseline re-evaluation0.70301->0.70572. GF2 independent
human-box matching,6 frames/329 appearances: TP309->327,FN20->2,FP51->20;
recall93.92%->99.39%,precision85.83%->94.24%. No pseudo-mask TEST truth.
Previous18 PKLot frames, descriptive fixed-policy regression: false-free0/162->0/164,
found free162/189->164/189,false-occupied5->3;49/808 unknown,200 unlabeled unchanged.
No TEST tuning/relabeling; all20 GF2 FP/2 FN and3 PKLot false-occupied inspected.
947 teacher masks/screens, raw test masks/matching,1008 slot rows and hashes replayed;
finite weights, same parameter count and288 changed parameter tensors confirmed.
[Final review and examples](artifacts/camera_pv_carpk_transfer_review/20261212T190104173074Z_a0b12de43e/report.md).
Assessment: `artifacts/camera_pv_carpk_transfer_assessment/20261212T185927117537Z_8144b59241`.
Small correlated single-location box test; no night/physical-gap/board/PV proof.
No automatic promotion or second fit. Source snapshots preserve executed code.

Earlier CARPK pilot reviewed/accepted:6 TRAIN images,18 cars,17 SAM masks pass screen;
[pilot evidence](artifacts/camera_pv_carpk_mask_review/20261212T182750021777Z_60a34ca85d/report.md).
MetaPKLot TRAIN control: SAM meanIoU0.84852 vs GrabCut0.40869; screening still passes
some poor masks, so teacher confidence does not certify label quality;
[control evidence](artifacts/camera_pv_box_mask_review/20261212T012454930819Z_2e3cf635d8/report.md).

2026-12-11/12 broader segmentation/annotated-slot proxy **complete, awaiting review**.
[Plan](applications/camera_pv/parking_augmented_plan.json): same80-class YOLO11n-seg,
2,876,848 parameters/320px,96 TRAIN frames->576 tiles,54 VAL tiles,6 sealed epochs.
TRAIN-only photometry and polygon-aware geometry; epoch6 selected only on VAL,
mask mAP50-95 baseline0.65727->0.70189. More data/augmentation/epochs are a combined
intervention, not an ablation. No automatic second fit or deployment.
Fresh18 TEST frames/9 camera-days exclude all earlier segmentation roles/pilot days;
12 Sunny/6 Cloudy, no Rainy/night/new-camera test. Paired refined masks,1405 targets:
TP1321->1349,FN84->56,FP204->178; recall94.02%->96.01%,precision86.62%->88.34%.
Original XML predefined-slot proxy, same baseline-VAL-only overlap0.10 for both:
false-free0/160->0/162; found free160/189->162/189; false-occupied7->5.
49/808 labeled observations unknown (22 truly free retained in denominator).
200/1008 observations lack occupancy labels,197 in two PUCPR2012-10-30 frames;
excluded explicitly, never assumed free. Zero errors in this small correlated
sample is not proof of <1% field risk. UFPR05 has only10 labeled free examples.
All5 false-occupied examples inspected: neighboring silhouettes overlap image-plane
slots in four; extra mask near tree/shadow in one. No TEST threshold tuning/relabeling.
Hashes/raw masks/all slot decisions and metrics rechecked; same ordered test inputs,
disjoint roles, finite changed weights and unchanged parameter count confirmed.
[Final review and examples](artifacts/camera_pv_parking_augmented_review/20261211T232548597641Z_188579be5b/report.md).
Data: `artifacts/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4`;
training: `results/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4`;
assessment: `artifacts/camera_pv_parking_augmented_assessment/20261211T232140114952Z_dc84de45a1`.
First raw preparation preserved incomplete after original archive directory typo;
second maps physical2012-09-16 folder to capture date2012-10-16. No new download.
Physical unmarked-gap fit/access needs measured calibration and separate truth;
this YOLO model's INT8/operator support, board memory/time/energy/PV remain unverified.

2026-12-11 user authorized segmentation steps1/2/3 in order; bounded architecture:
[refinement plan](applications/camera_pv/segmentation_refinement_plan.json).
Step1 complete:9 original VAL full frames, three fixed policies, choose by F1 with
<=1pp recall loss; selected whole-mask cross-tile suppression. Frozen selection:
`artifacts/camera_pv_segmentation_refinement_selection/20261211T221021304095Z_88c777acff`.
Reused18 TEST descriptive confirmation: TP1055->1057,FP196->141,FN99->97,
precision84.33%->88.23%, recall91.42%->91.59%. Pixel recall91.02%->89.51%; instance
suppression can discard useful silhouette pixels, so conservative evidence-map code
retains the union of ALL raw masks separately from instance representatives.
Step2 complete CPU reference: provisional monitoring envelopes/canopy unknown masks
drawn on first VAL views, not legal boundary/ground-footprint calibration. Evidence
states are outside/unknown/vehicle-evidence/unconfirmed, never certified free space.
Of1154 TEST instances:951 in visible monitored scope,189 unknown,14 outside;
conditional precision92.26%, recall95.27% do not replace full-population metrics.
`artifacts/camera_pv_segmentation_refinement_review/20261211T221058909907Z_4def5fbb06`.
16 focused tests passed. Step3 complete:216 original TRAIN tiles+34 hard replays,
54 unchanged VAL tiles, two epochs at5e-5, same model/input; original weights eligible.
Prepared: `artifacts/camera_pv_segmentation_hardening/20261211T221825402068Z_56dfdbaae7`.
VAL mask mAP50-95 baseline0.65238/new0.65769; second epoch selected. Fresh TEST dates
were frozen before mining and globally exclude prior TRAIN/VAL/TEST,36-frame and pilot
dates. Some weather strata are exhausted; actual TEST has8 Sunny/6 Cloudy/4 Rainy
frames, including Sunny substituted for UFPR04 Rainy. Four raw JPEGs copied from
verified cached archive, no new bulk/network download. Two initial metadata-only
preparations failed for exhausted strata; no weights were fitted in those attempts.
New18-frame/692-instance paired assessment:
`artifacts/camera_pv_segmentation_hardening_assessment/20261211T222144698567Z_a0499bd174`.
Previous model/legacy policy: TP647,FP128,FN45; precision83.48%,recall93.50%.
Previous model/refined policy: TP646,FP105,FN46; precision86.02%,recall93.35%.
New model/refined policy: TP656,FP112,FN36; precision85.42%,recall94.80%.
Thus combined changes reduce128->112 FP and45->36 FN, but added fitting alone
increases105->112 FP relative to the already refined old model; not a universal win.
New-model conditional known scope:580 targets,567 TP,71 FP,13 FN;87 unknown,
25 outside. Precision88.87%,recall97.76% are conditional; known-scope TP/full original
population567/692=81.94%, not97.76% availability. All-population detection metrics
remain above and are evaluated before unknown/outside filtering.
Final audit verifies identical ordered inputs, unexposed days, recomputed mask metrics
and concrete four-state maps retaining all raw occupied evidence:
`artifacts/camera_pv_segmentation_three_steps_review/20261211T222458935390Z_96132a8ebe`.
All three authorized scopes complete, model workers exited; full regression670/8 passed.
No additional fit, default promotion or physical MCU/PV claim; stop for review.

2026-12-11 user authorized read-only diagnosis after segmentation fine-tuning.
Completed: `artifacts/camera_pv_segmentation_diagnosis/20261211T214935068791Z_45b43cc6e5`.
All18 candidate TEST frames, saved masks only; no new inference/training/threshold fit.
All196 unmatched predictions categorized by frozen geometric predicates:
8 extra predictions with maskIoU>=0.5;54 overlapping an already matched car with
>=50% prediction pixels inside its truth mask (not necessarily a small fragment);
90 other nonzero overlaps failing the0.5 instance criterion;44 with zero overlap.
122/196 groups have some raw member touching an internal tile seam; this is an
association, not proof that seam effects caused the error. Five FP groups contain
raw members individually matching different truth cars atIoU>=0.5, providing direct
evidence that the existing grouping sometimes joins neighboring cars.
FP by camera: PUCPR72,UFPR04100,UFPR0524. Category median confidence0.535–0.595;
17 FP scores>=0.8, so a higher confidence cut cannot be assumed to fix them safely.
All99 missed instances:48 have some prediction at0.1<=maskIoU<0.5,51 have none
atIoU>=0.1. Assistant reviewed multi-camera sheets: boundary fragments/combined cars,
lamp/pole/foliage detections, and missed cars substantially obscured by trees.
Some zero-overlap examples show actual car fragments at the annotation-region edge;
the44 zero-overlap instances must NOT be called44 visually confirmed non-cars.
No relabeling or revised quality metrics. Occluded truth remains in original scores.
11 focused diagnosis/quality tests and Ruff passed. First diagnostic output retained
at `artifacts/camera_pv_segmentation_diagnosis/20261211T214744964398Z_029f801d1f`;
final version adds cross-car grouping checks and per-camera example selection.
Proposed order: (1) VAL-only whole-car/seam-aware grouping, preserve separation of
neighboring cars, keep the same CNN; (2) explicitly calibrated legal parking areas,
with shadows/trees/road outside them excluded by task definition and fully occluded
ground treated as unknown; (3) if still needed, targeted TRAIN hard negatives and
small/dark/partly occluded positives, followed by new untouched dates. Reused TEST is
now explored; do not choose filters/cuts here and report them as independent gains.
PV limits persist: postprocessing adds CPU work, but these first proposals do not
increase CNN parameters or number of forward calls. No measured energy claim.
Scope complete, no active worker; stop for review before implementation/new fit.

2026-12-11 user authorized one bounded parking-mask fine-tune.
[Architecture/recipe](applications/camera_pv/segmentation_finetune_plan.json): same
YOLO11n-seg80-class head, car labels at COCO index2,320px,3 CPU epochs, AdamW1e-4,
no mosaic/scale/translation, mild brightness/saturation and1deg rotation. Whole-day
train/VAL/TEST roles per camera/weather exclude prior36 evaluation and five pilot
camera/dates.36 TRAIN frames->216 metadata-selected tiles,9 VAL frames->54 tiles,
18 TEST originals remain undecoded during training. Tiles lie wholly inside complete
annotation regions.17 degenerate tiny contour fragments were logged, not silently counted
as trainable polygons. Failed first preparation lacked enough frames on a chosen date;
preserved with no weights; revision filters available dates by>=2 local originals.
Frozen protocol: `artifacts/camera_pv_segmentation_finetune/20261211T210956884604Z_bec859c59c`.
Training: `results/camera_pv_segmentation_finetune/20261211T210956884604Z_bec859c59c`.
Mutable library logs/caches and last/best files are separate under ignored
`artifacts/camera_pv_segmentation_work/20261211T210956884604Z_bec859c59c`.
Each completed epoch has sealed vendor resume weights plus full FP32 model/optimizer/
EMA/RNG state; epoch-boundary resume restores these, without a bit-identical replay claim.
Manual pause via `esp32_checkpoints.request_pause(study)`; no automatic timer.
29 focused training/quality/segmentation tests and Ruff passed. All three epochs
sealed; selected epoch3 by VAL mask mAP50-95:0.58281->0.63908->0.65258.
Training exited0. A pre-inference audit found two proposed TEST images share a
UFPR05 date(2013-04-12) with VAL under another weather folder. No TRAIN/VAL or
TRAIN/TEST collision. The paired assessment removes these two and substitutes
metadata-selected images from another fully excluded date before any TEST inference;
original preparation remains unchanged. Regression test covers this correction.
Paired18-frame assessment complete (1154 vehicle instances), baseline/candidate use
identical corrected TEST frames and fixed0.35 confidence/merging:
`artifacts/camera_pv_segmentation_finetune_assessment/20261211T211400860492Z_fde4bdb7ab`.
Tiled maskIoU>=0.5 TP499->1055, FP34->196, FN655->99; recall43.24%->91.42%,
precision93.62%->84.33%. By camera recall: UFPR0468.27%->86.40%,
UFPR0586.67%->97.58%, PUCPR18.08%->92.61%. Candidate precision by camera:
75.31%,87.03%,89.11%. This is a recall/false-detection tradeoff, not universal improvement.
Full-frame320 recall stays5.2%; tiled training does not make shrinking the entire
scene to320 adequate. No threshold/merging retuning after seeing TEST.
Read-only review recomputes all72 frame/variant metric sets and checks7364 mask hashes,
same ordered source images, source/model/protocol hashes and selected checkpoint:
`artifacts/camera_pv_segmentation_finetune_review/20261211T211634800908Z_92d2f8865a/report.md`.
Assistant inspected paired examples for all three views: much better distant PUCPR
coverage, residual fragments/duplicates and false regions visible. Independent state
check: architecture/state shapes unchanged,2876848 parameters/80 classes, all finite,
560 state tensors changed from source. All workers exited0. Stage complete; stop
for review. Proposed next step is inspect unmatched predictions and grouping before
further fitting; candidate is not automatically promoted to a deployment baseline.
No second fit, quantization, automatic promotion or physical MCU/PV claim.

2026-12-11 user resumed MetaPKLot quality assessment. Selection/evaluation complete:
`artifacts/camera_pv_segmentation_quality_protocol/20261211T201706367222Z_c14343c829`;
`results/camera_pv_segmentation_quality/20261211T201743360553Z_163aa17497`.
36 evaluation-only frames, three cameras x three weather groups x two dates x two
time-quantiles, excludes all five earlier YOLO-pilot camera/dates. Local originals
matched by upstream paths and dimensions, byte hashes frozen; no new images downloaded.
COCO polygon rasterization, mandatory annotationsRectangle clipping, fixed YOLO11n-seg
weights/confidence0.35 and320 input, unchanged cross-tile grouping with group-mask union.
2344 annotated vehicle instances. Descending-score one-to-one maskIoU>=0.5:
full-frame TP130/FP7/FN2214 (precision94.89%, recall5.55%);
tiled TP858/FP74/FN1486 (precision92.06%, recall36.60%). Tiled recall/precision:
UFPR04 178/294=60.54%/84.36%, UFPR05 508/710=71.55%/93.04%,
PUCPR172/1340=12.84%/98.29%. These are object/mask metrics, not free-gap accuracy.
Fixed-mask-box and pixel-union metrics also retained; small selected known-environment
diagnostic, not official cross-dataset benchmark or physical clearance validation.
25 focused tests passed; Ruff passed. Optional pycocotools emits a NumPy deprecation
warning, without test failure. Each frame has independently sealed raw masks/overlays/
metrics, with cooperative pause between frames; completed study cannot resume.
No training, threshold tuning, compression, MCU port or PV-energy claim. Low recall
precludes treating absence of masks as available parking. Read-only audit complete:
2767 raw mask hashes and all72 frame/variant metric sets recomputed exactly;
`artifacts/camera_pv_segmentation_quality_review/20261211T202001688193Z_810156252d/report.md`.
Assistant visually reviewed six annotated examples across views/weather: source
polygons align with cars; many small/distant PUCPR cars lack predicted masks, with
occlusions also present. Scale/view sensitivity is plausible, not a causal isolation.
Stage complete, all workers exited. Proposed next step is a bounded fine-tuning trial
on separate parking-mask training dates, preserving these results and a separate
evaluation split; no fit or automatic promotion authorized by this completed scope.

2026-12-11 MetaPKLot quality assessment authorized, then explicitly paused by user
before laptop hibernation. No model evaluation, fine-tuning or active worker.
Proposed scope: [plan](applications/camera_pv/metapklot_plan.json),36 evaluation-only
frames across three cameras/three weather groups, fixed earlier YOLO/model thresholds.
Acquisition complete, all three upstream Git blob hashes and byte counts verified:
`artifacts/camera_pv_metapklot_annotations/20261211T171021091958Z_90c9d7e610`.
Archives contain PUCPR4156 images/376513 car instances, UFPR042754/118826,
UFPR053399/158135. Installed optional pycocotools2.0.11 without dependency upgrades.
New acquisition/selection helper `metapklot.py` is work in progress, no evaluation
protocol/selection has been frozen and no metrics are available. Inspection exited0.
Resume: normalize actual upstream `PKLot/<camera>/...` paths (current selector
expects `<camera>/...`), validate actual category IDs (sample category_id1), index
existing public original JPEGs under both data/ and artifacts/, then freeze a small
metadata-only selection excluding all five prior segmentation-pilot camera/dates.
Respect mandatory annotationsRectangle (PUCPR example excludes top140px), rasterize
with COCO rules, unit-test clipping/matching/grouping/provenance, run fixed full/tiled
comparison and review measured errors before considering training. First inspection
hit the initial200MiB JSON limit; raised to300MiB after observing pinned PUCPR JSON
size263862394B. All archives preserved; no result directory was created or overwritten.
Historical pause superseded by the user's resume; completion is recorded above.

2026-12-11 user authorized a second, tiled vehicle-segmentation approach for unmarked
parking, with PV-powered embedded operation an explicit requirement.
[Frozen architecture](applications/camera_pv/segmentation_plan.json): one pretrained
YOLO11n-seg, Ultralytics8.3.221, same five explored UFPR05 training-day frames from the
old detector pilot. Full-frame320 versus28 sequential overlapping320px tiles per frame.
No new fit, threshold search, ground calibration, gap-size decision or hardware change.
Completed: `results/camera_pv_segmentation/20261211T162036170906Z_098c42c5e8`.
Full/tiled mask-group counts7/35,8/53,4/6,8/38,9/52 are descriptive, NOT vehicle recall;
duplicate fragments remain. Visual review finds many additional correctly outlined
cars, but missed dark/distant cars and small false masks; unmasked pixels are not
certified free ground. All raw masks retained, union never discards grouped fragments.
Read-only review verifies145 source-call hashes,642 binary masks, all unions/grouping,
frozen code/model/source identities and result completion:
`artifacts/camera_pv_segmentation_review/20261211T162251227607Z_a16fba89da/report.md`.
18 new focused tests passed (32 with the existing detector tests); Ruff passed.
Checks include complete tile coverage, seam/coordinate behavior,
duplicate constraints, lossless masks, immutable/provenance checks and lazy imports.
CPU tiled calls total0.967–1.079s/frame (excludes decode/merge/output); process RSS
peak353955840B is host-only.2876848 parameters; hypothetical INT8 nonbias/INT32 bias
2903176B, all-INT16 parameters5753696B. Largest observed single feature tensor409600
elements is NOT peak live RAM. Fused Conv2d/Linear nominal count1191265600MAC/tile,
33355436800MAC/28-tile frame, excluding mask matmul/NMS and other processing.
No quantized model/operator coverage, MCU memory/latency/energy or PV autonomy proof.
Optional Ultralytics dependencies installed without changing existing Torch/NumPy/
headless OpenCV; its opencv-python distribution-name requirement is satisfied here
functionally by existing opencv-python-headless, not by an additional GUI install.
Current classifier preserved. Scope complete, worker exited; stop for review.
Follow-up discussion: numerical segmentation quality is still unmeasured; five
visual examples cannot decide whether fine-tuning is needed. A proposed follow-up
would first label a separate evaluation sample and measure missed/false vehicles
and mask accuracy, with embedded INT8/memory/compute feasibility as a required gate.
2026-12-11 user deferred that decision and requested commits/push only; no new run.

2026-12-10 user authorized the proposed position-correction fix and test.
[Architecture](applications/camera_pv/landmark_alignment_plan.json): VAL-selected
railing/sign/curb regions, distributed forward/backward local point tracking,
robust bounded transform and explicit failure/coverage. Calibrate only on original
VAL, freeze final method before reused TEST. Known-motion and occlusion controls
must pass before current INT16 classifier/contrast comparison. No CNN learning,
per-TEST clean references, threshold fitting or hardware/energy claims.
33 focused landmark/alignment/support tests passed; lazy imports and exhaustive
map/reference transform direction tested. Initial VAL trial failed across exposure
changes; its immutable evidence remains `artifacts/camera_pv_landmark_calibration/20261210T222752902772Z_18fa964054`.
VAL-only revision replaces CLAHE by local mean/std normalization and reduces coarse
tracking context to avoid neighboring cars. Final calibration passed20/20 cross-VAL
cases, relative vertex-error p95=0.18875px, all synthetic reference controls and parking
replacement/negative controls. `artifacts/camera_pv_landmark_calibration/20261210T223009210267Z_e1a347c13a`.
Earlier incomplete preparations from implementation errors are preserved, not accepted evidence.
Frozen trial completed: `artifacts/camera_pv_landmark_trial/20261210T223700067080Z_f7c9a1f8ad`.
Frozen TEST geometry:98/120 frame conditions accepted (clean22/24, both shifts22/24,
rotation+1deg19/24, rotation-1deg13/24). Relative synthetic vertex-error p95=0.28505px;
this is not absolute field pose truth.22 rejections remain explicit unknowns:
13 static-appearance mismatches,4 insufficient regions,3 localized support,2 too few tracks.
Classifier comparison complete with unchanged current INT16 graph/cut: original,
contrast only, geometry only, combined; all/common targets and full recall retained.
All36000 prediction rows and15 baseline numerical controls verified. Alignment alone
and alignment+contrast have zero false-free in these accepted cases. On the exact
common targets: shift(-4,+4)3->0 false-free over2200 observations; rotation+1deg6->0
over1900. Benefit is not solely from rejecting bad frames. Do not ignore availability:
unknown counts per2400 are200(clean/either shift),500(rotation+1deg),1100(rotation-1deg).
Full-population free found after alignment185,185,185,165,118 of199 respectively;
this candidate is not an unconditional replacement for fixed geometry.
Read-only provenance/cache/paired-metric audit, table and exact model-input/point-map figures:
`artifacts/camera_pv_landmark_review/20261210T230004878595Z_edb9b141d1`.
388 parent application/vendor source bindings checked during and after execution.
Host median alignment time58.77ms includes RGB565 expansion/digest bookkeeping;
not MCU latency/RAM or energy. No hardware port, training or promotion performed.
Explicit accepted VAL bridge maps the noon tracking reference into the first-VAL
coordinate system used by fixed ROI metadata; no TEST geometry calibrates it.
Manual pause/checkpoints retained for future trials; completed runs cannot resume.
Scope complete and worker exited. Stop for review; remaining issue is rejection/coverage,
especially rotation-1deg, rather than total failure to estimate position.

2026-12-10 user authorized brightness-preserving contrast correction, immediate
quality test and CPU time/additional-memory accounting. [Architecture](applications/camera_pv/esp32_contrast_preserve_plan.json):
one input-derived mean-preserving bounded RGB565 LUT, fused into ROI expansion;
same399 VAL/2400 reused TEST, model/cut and prior nomination floors.16 VAL frame
controls compare all100 fused ROI inputs against a full-frame reference. Cost
separates setup/100-ROI preparation timing and traced host allocations from MCU
RAM/time/energy, which remain unmeasured. No retraining or automatic promotion.
33 focused brightness/contrast/checkpoint tests passed; lint passed. Completed:
`artifacts/camera_pv_esp32_contrast_preserve/20261210T213624133472Z_7f6796303f`.
RGB565 identity was verified exhaustively over65536 codes; random dark/neutral/bright
samples preserve sampled mean within0.5 after quantization (or explicitly use identity).
Manual pause/resume: `esp32_contrast_preserve pause/resume --study <study>`.
All1600 VAL fused/reference ROI code comparisons passed. Host median matched
setup+100-ROI preparation overhead3.842ms; retained lookup payload128 bytes.
Traced setup peak257647 bytes and fused ROI peak152777 bytes are partial host
Python/NumPy allocation measurements, not MCU RAM/energy. Coupled setup+100-ROI
allocation check: peak257583 bytes vs baseline max157724, largest matched additional
peak105014 bytes. NumPy payload tracking probe passed; native/Pillow/OS allocations,
float input tensors/model/forward and already-held source frame are excluded.
Frozen VAL verdict: not nominated (only clean free-recall floor fails:177->175/178,
drop1.124pp vs1pp ceiling). Darker free found174/178 vs137/178 in prior fixed-pivot
trial; false-free3->1. Low-contrast false-free10->1 at178/178 recall.
Completed known TEST: low contrast28/227->0/197 false-free, free found199->197/199;
darker3/201->0/198 with198/199 free found unchanged; clean0/195 unchanged;
brighter0/196->0/197 with196->197/199 free found. All2400 targets classified per case.
Better descriptive TEST results do not relax the frozen VAL floor or supply new
independent/field evidence. Keep as a review candidate, no automatic adoption/training.
All11196 paired rows,112 frame diagnostics, model/binary/grid/cut/cache identities,
1600 fused/reference ROI controls verified. Maximum sampled mean error0.49324 byte;
reviewed the earlier dark counterexample: new input restores the correct free decision.
Audit, raw combined memory traces and exact before/fixed/new VAL image:
`artifacts/camera_pv_esp32_contrast_preserve_review/20261210T214956230041Z_c248d59013`.
Scope complete; no worker remains. Stop for review before further experiments/integration.

2026-12-10 user accepted one contrast-preprocessing candidate and evaluation,
without further training. [Bounded architecture](applications/camera_pv/esp32_contrast_plan.json):
RGB565-acquired frame, valid-pixel luminance histogram over the fixed VAL parking
envelope, shared bounded RGB contrast LUT before masking/bilinear96; original
selected INT16 graph/cut. Four light conditions on399 VAL, frozen verdict, then
the same2400 known TEST targets for diagnosis only. No parameter search, threshold
fitting, replacement data, firmware integration or automatic promotion.
25 focused contrast/checkpoint/recovery/lazy-import tests passed; lint passed. Completed study:
`artifacts/camera_pv_esp32_contrast/20261210T204958526631Z_6aa3613451`.
Manual pause/checkpoints retained (`esp32_contrast pause/resume --study <study>`).
VAL verdict frozen: NOT nominated. Low-contrast false-free10->0 at unchanged178/178
free recall, but darker free found178->137 and clean177->173 fail the preregistered
quality floors. Brighter unchanged.40/41 darker free misses are in05:55/18:03 frames.
Known TEST: low contrast28/227->1/198 false-free(12.335%->0.505%), free found199->197/199;
darker3/201->0/197, free found198->197/199; clean0/195 unchanged; brighter0/196->1/197,
free found196/199 unchanged. Model/binary/grids/cut identical; no training or promotion.
VAL failure still stands despite useful TEST improvement; full-time correction is not accepted.
11196 paired rows,112 frame diagnostics,24 numerical probes and all model/cache/input
bindings verified;7997 new inferences +3199 verified baseline-input cache hits.
Closure audit and visually reviewed exact VAL model inputs:
`artifacts/camera_pv_esp32_contrast_review/20261210T210847602256Z_af94c130bd`.
CPU filter timings are not MCU time/energy/memory evidence; reused synthetic TEST
is not independent field validation. Scope complete; stop for review. A possible next
trial would preserve scene brightness during contrast enhancement, not add weights;
this direction is a proposal only, not authorization for another run.

<!-- esp32-recovery-progress -->
All three authorized robustness steps complete. Training: `artifacts/camera_pv_esp32_recovery/20261210T185448755008Z_f57fbe8cc3`; reserved-day confirmation and fixed-reference camera correction: `artifacts/camera_pv_esp32_recovery_followup/20261210T200601533653Z_4320098f4c`. Results require review; no automatic promotion. Stop here.
<!-- /esp32-recovery-progress -->

2026-12-10 user authorized three NEW steps consecutively: inspect errors/confidence,
one harder-augmentation INT16 continuation, then present-model camera correction.
[Architecture and bounded recipe](applications/camera_pv/esp32_recovery_plan.json).
This explicitly authorizes proceeding through all three, recording each boundary;
the former network/full-queue stress step remains outside this sequence.
Step1 complete: exact clean/stressed inputs visually reviewed and input hashes
reproduced for six highest-confidence false-free examples. Cars remain visible;
low-contrast errors include8/67 scores>=0.99, maximum0.999670. These are uncalibrated
softmax scores, not evidence that confidence thresholding alone fixes the problem.
`artifacts/camera_pv_esp32_error_review/20261210T182939205086Z_7c4c571f8b`.
No TEST example was added to training. Step2 uses original2398 TRAIN identities
(1199 local/1199 clean replay), original399 VAL and unchanged INT16 grids/cut.
One two-epoch recipe, epoch0 eligible, selection on preregistered stressed VAL
with clean-quality floors. A corrected-native TRAIN gradient probe passed; a
disposable model with nonempty AdamW state proved exact partial-gradient restore
and identical next optimizer step, without changing its source model:
`artifacts/camera_pv_esp32_recovery_checkpoint_probe/20261210T184533939354Z_0abb023549`.
36 focused recovery/alignment/pause tests passed. User clarified that "przycinanie" meant darkening:
TRAIN augmentation has dx=dy=0 (no crop/translation); light, contrast and +/-1deg
rotation remain. Revised frozen study:
`artifacts/camera_pv_esp32_recovery/20261210T185448755008Z_f57fbe8cc3`.
Completed both epochs; epoch2 selected on VAL, with epoch0/1 also eligible.
All19200 paired retrospective TEST predictions completed, original fixed cut.
False-free fraction among reported-free: clean0.505%->0% (free recall98.995%->97.990%),
darker7.907%->1.493%, low contrast25.283%->12.335%, rotation+1deg7.177%->3.046%.
Contrast remains above the original1% ceiling; no automatic promotion.
Sequential continuation queue completed (manual pause support retained):
`artifacts/camera_pv_esp32_recovery_queue/20261210T190230218711Z_bc163ca35a`.
Followup completed: `artifacts/camera_pv_esp32_recovery_followup/20261210T200601533653Z_4320098f4c`.
Reserved2012-11-07 day has394/400 unlabeled targets; only6 labeled occupied remain,
zero labeled free, so it cannot confirm risk/recall independently. No replacement sampling.
Fixed-VAL reference alignment rejected all120 frame/condition pairs for insufficient
matches; all corrected predictions are unknown (0% coverage). VAL synthetic controls
also fail one rotation via localized features. No successful camera correction shown.
All three authorized steps are closed; stop for review before new experiments.
Read-only closure/count/hash/INT16/paired-identity audit:
`artifacts/camera_pv_esp32_recovery_review/20261210T204202880699Z_8ca969af55`.
VAL-only disposable exporter preflight passed on a new training checkpoint:
53/53 matrices remain INT16 and source graph hash stayed unchanged.
`artifacts/camera_pv_esp32_recovery_export_probe/20261210T190409296848Z_6ccd9df7a0`.
This verifies file conversion, not native MCU execution of the new weights.
The reserved four-frame holdout has now been decoded only after frozen selection.
Earlier preparation `20261210T184719875728Z_67a723bbef` was never started and
`20261210T185218255146Z_cb74ba3ee0` stopped after399 baseline VAL predictions
because bank rows lacked weather metadata. Corrected raw-metadata binding has a
regression test; both old runs are preserved and superseded, do not resume them.

2026-12-10 user authorized point2: light/motion stress on the same2400 PUCPR
targets and both fixed640/1280 preparations. [Plan](applications/camera_pv/esp32_conditions_plan.json).
Completed study: `artifacts/camera_pv_esp32_conditions/20261210T105108551886Z_f53f212dd6`.
Clean control plus brightness0.7/1.3, contrast0.7, shifts(+4,-4)/(-4,+4) pixels
and rotations+/-1 degree, in original1280 coordinates. Fixed VAL geometry/model/cut;
no alignment correction, fitting or deployment. Invalid-source border support gives
unknown; report coverage and free recall against all original targets. Same reused
days and synthetic image-plane transforms are diagnostic, not new independent/field evidence.
16 baseline input/logit probes passed before work.12 focused tests passed, including
partial-batch pause/resume without repeated examples, corrupt/overlapping checkpoint
refusal, concurrent-worker exclusion, session-scoped pause and immutable completion.
All16 cases completed2400 targets each:38400 evaluated rows,33600 stress inferences
plus16 numerical controls,4800 clean rows reused only after verified identity.
No unknown/border exclusions in this chosen small-motion sample.1280 false-free:
clean1/198(0.51%), darker17/215(7.91%), lower contrast67/265(25.28%), shift(-4,+4)
7/203(3.45%), rotation+1 degree15/209(7.18%).640 lower contrast34/232(14.66%):
larger resolution does not uniformly improve robustness. Both have zero false-free
for shift(+4,-4), so direction matters; no camera correction was evaluated.
These are fractions among reported-free targets, not error rates among all2400.
Same limited reused images; no field/generalization guarantee or automatic promotion.
Independent model/grid/cut/count/paired-identity/cache-origin/completion audit passed:
`artifacts/camera_pv_esp32_conditions_review/20261210T114250792876Z_b375320a2f`.
User chose manual pause only; no timer was installed and this run finished without
pausing. Its worker exited and results are sealed; do not resume this completed study.
The tested pause/resume CLI remains available for future studies, with live controls
outside immutable results and partial-batch flush on a cooperative pause.
Point2 scope complete; stop for review. Point3(network/full-queue/reset stress)
remains pending. Lighting/contrast and fixed-ROI motion sensitivity remain unresolved
for unattended occupancy-status reporting.

2026-12-10 user accepted follow-up1 confirmation: unchanged current640 and
bilinear1280 on unused PUCPR days, plus a bounded native1280 MCU feasibility probe.
[Architecture and limits](applications/camera_pv/esp32_validation_plan.json).
Frozen metadata-only selection:2012-10-05 Cloudy,10-09 Sunny,10-23 Rainy;8 frames
per day in08:00-16:00, all unused weekdays.24 frames/2400 paired targets, no
duplicate/date overlap or exclusions. Fresh CPU study completed in42.7 minutes:
`artifacts/camera_pv_esp32_fresh/20261210T025304030930Z_f22ea3b54d`.
Current640: false-free2/197(1.02%), free recall195/199(97.99%).1280:
false-free1/198(0.51%), recall197/199(98.99%); fixed-cut accuracy99.75% vs99.875%
(argmax99.75% vs99.833%).Cloudy remains1/83(1.20%) in both: original<=1% weather
gate fails;1280 passes Sunny/Rainy, current640 only Sunny.199 free/2201 occupied;
one day per weather is limited correlated same-site confirmation. No promotion,
refit/training or new-site/future-date claim. CPU priority change logged within run;
host timings are not performance comparisons or MCU timing.
Native port matches Pillow on nine synthetic size/identity/downsampling cases.
Native1280 replay completed:16/16 input CRC/output pairs match, self-test ESP_OK,
two JPEGs75059/147985 B delivered with byte-identical503 retry. PSRAM peak4704280 B
(4.49MiB), min free3684328 B; internal8-bit min free94871 B, min largest block31744 B.
Two drained-cycle PSRAM observations equal; internal free differs by8 B.
`artifacts/camera_pv_esp32_candidate/20261210T030523156049Z_58c7c4994f`.
The virtual sensor's1MiB part buffer prevents claiming actual1280 capture here;
native replay explicitly bypasses sensor capture. Test firmware7588208 B includes
3686400 B artificial image fixtures and uses a larger test app partition; durable
1280 queue/production flash layout, physical sensor/board/RF/time/energy remain unverified.
Independent model/cut/paired-count/overlap/completion audit:
`artifacts/camera_pv_esp32_validation_review/20261210T031022282941Z_c6d7c7a650`.
34 focused tests passed; source result hashes and all pooled counts verified.
Earlier-plan item2(camera motion/lighting) and item3(harder delivery failures)
remain pending; no item4. This accepted follow-up1 scope is complete; stop for review.

2026-12-10 user authorized next milestone: compare current640/nearest against640/bilinear
and1280/bilinear, unchanged model/cut, CPU-only, no training or deployment.
[Bounded plan](applications/camera_pv/esp32_preprocessing_plan.json).
CPU comparison completed in31 minutes:
`artifacts/camera_pv_esp32_preprocessing/20261210T015016852352Z_c58c42203f`.
399 VAL targets per variant preceded all TEST predictions; unchanged threshold,
VAL-only100-slot calibration, no additional exclusions. Existing6017-target baseline
reused after exact spread-out input/logit probes. On reused TEST, current640:
accuracy98.80%, false-free8/1705(0.47%), free recall95.61%; bilinear640:
98.49%,2/1650(0.12%),92.85%; bilinear1280:99.65%,4/1759(0.23%),98.87%.
Predeclared VAL ranking retained current640 (0 false-free, recall98.31%);1280 had
1 false-free/177 predicted free and recall98.88%. Do not replace the VAL nominee
using TEST:1280 is a promising descriptive result requiring independent data.
16 focused tests and new-module lint passed; completion hashes and all six pooled
confusion matrices independently verified. No training, threshold refit or deployment.
1280 MCU implementation/RAM were outside this first comparison; see follow-up above.
Physical1280 acquisition and energy remain unverified.
This accepted milestone is complete; stop for user review.

2026-12-09 user authorized steps1,2,3 consecutively: full existing TEST replay of
deployed preprocessing, durable/deduplicated native delivery, then200-cycle emulator
soak. [Bounded architecture](applications/camera_pv/esp32_followup_plan.json).
Stage1 completed:6017/6017 targets,72 source frames, fixed100-slot VAL calibration,
no new exclusions. Accuracy99.52% ->98.80%; fixed-cut false-free6/1751(0.34%) ->
8/1705(0.47%); free recall98.31% ->95.61%. All weather groups still meet the frozen
empirical rule. Same model/grids/cut; no training or refit. Resolution, sampling and
fixed calibration changed together, not a causal isolation of each component.
Study `artifacts/camera_pv_esp32_pipeline_quality/20261209T212534344788Z_62f86d7a08`.
2026-12-10 stage2 completed:6 captures durably accepted/acknowledged,6 unique SQLite
records after3 injected503 responses,1 committed-but-lost reply and2 native resets
(after enqueue / after receipt before deletion). NVS IDs and SPIFFS pending records
survived both resets;2 duplicate receipts, no duplicate records or missing accepted
images. All input/output probes exact. Peak pending2 records/71905 B; PSRAM peak
2959008 B, minimum free5429600 B; internal8-bit minimum free74691 B after repair.
Study `artifacts/camera_pv_esp32_delivery/20261210T002458780567Z_66ae1c449e`.
Stage3 completed:200 captures over two repeating scenes,200 unique SQLite records,
all accepted/acknowledged, no input/output drift. Ten-capture server outage,
33 HTTP503 responses,1 lost reply,2 duplicate acknowledgements and2 native resets.
Maximum pending11 records/382910 B. Predeclared heap gate passed after20 warmup
cycles: internal free range136 B, end mean free increased22.4 B; PSRAM range0 B.
PSRAM peak2959008 B, minimum free5429600 B; internal8-bit minimum free74599 B.
No physical/RF/energy claim, hard-power-loss guarantee, TLS or queue-saturation proof.
Full regression551 passed/8 skipped;11 focused calibration/receiver/native-lifecycle
checks passed, lint passed. All three accepted steps complete; stop for review.
First stage3 attempt stopped at capture77:77 accepted images delivered, then a short
flash write before accepting the next image. Default SPIFFS GC reclaims at most10
4KiB blocks per write, less than one48476 B image once erased blocks are exhausted.
Failure preserved at `artifacts/camera_pv_esp32_soak/20261210T000802066334Z_b987341e23`.
Repair: unbuffered2048 B writes; blank detection scans the entire partition before
allowing first-use format. Six-cycle recovery and full200-cycle repeat passed,
same model/data/gates. Repeat `artifacts/camera_pv_esp32_soak/20261210T003130288194Z_76f97fdb18`.
Reusable prepared-project CLI produces byte-identical tested firmware sources;
completed-study build refusal verified before loading optional SDK tools.
Independent quality-count/source/library/template audit and queue/heap plot:
`artifacts/camera_pv_esp32_followup_review/20261210T011152459835Z_756e53a62a`.
User-requested Pylance exclusions saved in ignored local `.vscode/settings.json`;
source/test directories remain enabled. No purchase, deployment or new training.

2026-12-09 user accepted numerical diagnosis and authorized integrated camera,
MCU preprocessing and radio test, including occasional image delivery for later
local adaptation. [Architecture and bounded plan](applications/camera_pv/esp32_system_plan.json).
Completed; stop for review. Two original public parking frames resized640x360
and fed to virtual OV2640. Native RGB565 acquisition, calibrated ROI96 nearest
sampling/polygon mask/normalization, unchanged INT16 model and fixed cut.
Both frame/input CRCs and output pairs exactly match the corrected CPU reference;
embedded self-test passes. Native Wi-Fi/IP/HTTP delivered statuses and software
JPEGs23341/48476 B to loopback gateway. Injected503 retried with identical bytes.
PSRAM peak2959148 B(2.82MiB), minimum free5429460 B; internal8-bit heap peak235268 B,
minimum free77119 B. Firmware3964640 B. Cycle-end heap free equal across two cycles.
Local SQLite collection and hashed image/metadata index created; labelsNULL,
predictions separate, no training or threshold fit. No new accuracy assessment:
this bounded640x360 nearest-neighbor pipeline differs from training preprocessing.
Study `artifacts/camera_pv_esp32_system/20261209T210227011099Z_3c0ebcae4c`.
Earlier build/harness/runtime failures preserved separately. Driver enable starts
streaming: fixtures must precede enable; each cycle re-enables after stop. Literal
IP destinations require omitting relay DNS-host allowlist; loopback bind, token,
local origin and port8070 restrictions retained. No vendor/kernel changes.
Physical sensor/OV3660/pins/RF/power, camera registration, TLS, durable offline
queue/reset recovery and sleep/PV remain unverified. Only one HTTP503 retry in RAM,
not an outage/long-run test. Future adaptation should collect reviewed labels and
train on a computer/gateway; no on-device training implemented.
Verification:10 focused tests, full suite540 passed/8 skipped; lint, whitespace and
93 local documentation file links passed. Original model-only, aligned and both
failed integration completion manifests revalidated; accepted study sealed with
raw UART, receipts, images, database, firmware and source snapshots.

2026-12-09 user authorized diagnosis of the ESP32-S3 numerical discrepancy.
[Plan](applications/camera_pv/esp32_numeric_plan.json): completed; stop for review.
Cause isolated to CPU reference:40-bit biases rounded in float32 before promotion,
whereas export promotes before rounding. First divergence node_Conv_455/getitem_27,
channel26: bias-15372348 versus exported-15372349; all27 LUT tables identical.
[Corrected reference](applications/camera_pv/esp32_reference.py) promotes bias copies
before rounding; original graph, learned parameters, grids and threshold unchanged.
All32 original native outputs now match CPU exactly, without changing tolerance.
Repeated native ESP-IDF5.5.2/ESP-DL3.3.14 program in ESP-EMU1.4.0 passes all32 outputs,
argmax/fixed-cut decisions and embedded self-test. Only two bytes of embedded
expected-test output metadata changed; all network/input bytes unchanged.
Retrospective CPU replay VAL399/TEST6017 changes no argmax or fixed-cut decisions;
TEST remains99.52% accuracy,6/1751 false-free(0.34%), Rainy4/579(0.69%). No training,
threshold refit or new independent-test claim; native parity covers32 VAL probes.
PSRAM peak2239148 B, minimum free6149460 B; internal8-bit heap peak144364 B,
minimum free227679 B. Corrected diagnostic firmware4979584 B includes1769472 B
probe inputs. Camera, MCU preprocessing/registration and radio remain excluded;
physical-board memory fit, time and energy remain unverified. Next proposed scope:
bounded virtual-camera/crop/normalization/local-gateway integration and combined
heap ledger, with physical sensor/RF/power explicitly deferred to hardware.
Review `artifacts/camera_pv_esp32_numeric_review/20261209T195311984803Z_ce196e1175`.
Repeat `artifacts/camera_pv_esp32_aligned/20261209T192604328112Z_c677ac4db5`.
Original failed32-probe study remains immutable:
`artifacts/camera_pv_esp32_emulator/20261209T171940294321Z_2c11ebc70c` (17 mismatches,
maximum202 codes; initial missing-ROM harness fault and setup failures retained).
Tools remain isolated; main environment unchanged. No purchase/deployment launched.
Wide-bias regression:2 new tests passed; full suite530 passed/8 skipped, lint and
87 local documentation file links passed. All five diagnosis/replay/review
completion manifests revalidated without modifying original completed studies.

2026-12-09 user authorized one short full-INT16 fine-tune and asked about hardware
transfer. [Plan](applications/camera_pv/esp32_int16_qat_plan.json). Completed:
same native source, fixed repaired grids and high-precision vendor CPU reference;
exactly2 epochs, original2398 TRAIN only, lr5e-6 and seeded existing augmentation.
TRAIN-only backward probe passed without a weight update; fixed master ranges
enforced after each update. Source epoch0 included in VAL-only selection. Selected
full VAL logits survived serialization exactly; separate CAL1799 cut0.6714705667356973
completed before retrospective paired6017 TEST comparison. Six focused tests and
full regression525/8 passed; lint passed.
Protocol `artifacts/camera_pv_esp32_int16_qat_protocol/20261209T114628431486Z_981d53c788`.
Run `artifacts/camera_pv_esp32_int16_qat/20261209T114641365936Z_2fbb49390e`:
VAL accuracy98.50% ->99.25% ->99.50%; source6 false-free decisions ->3 ->2.
Epoch2 selected; zero range projections required in either epoch. TEST argmax
accuracy99.52% versus99.14% before QAT. Threshold policy6/1751 false-free (0.34%),
free recall98.31%; Cloudy1/812 (0.12%), Rainy4/579 (0.69%), Sunny1/360 (0.28%).
All three weather groups meet the frozen empirical rule on this reused dataset.
Native binary2075232 B, all53 weighted matrices INT16. Independent audit confirms
fixed grids/ranges at all checkpoints, source preservation, selection/VAL/CAL/pairing
and pooled/weather/day metrics. All53 serialized bias vectors match ordered rounded
masters exactly, all53 weight-code multisets match; no clipping in106 parameter
tensors. Weight layout and board arithmetic are not independently validated.
Review `artifacts/camera_pv_esp32_int16_qat_review/20261209T122106885019Z_38dfb126eb`.
Initial attempt stopped before any completed epoch: a combined previous-predictions
document was loaded before fitting, though only its VAL part was used. Preserved
aborted run and exact code/plan snapshots; restart uses a separately bound VAL-only
view, with previous TEST predictions deferred until after the completed CAL decision.
Incident `artifacts/camera_pv_esp32_int16_qat_incident/20261209T114551479305Z_d70b8c4890`.
No new data, independent fresh-test claim, TEST-driven selection, firmware/board-fit/
energy claim or automatic promotion. Trial closed; stop for review. Proposed next
phase: native firmware build and memory/embedded-probe checks, then numerical and
whole-node energy measurements on the physical board. No further work launched.

2026-12-09 user authorized one full-INT16 trial. [Plan](applications/camera_pv/esp32_int16_plan.json).
Completed: same true-master float source and512 original TRAIN inputs, all53
weighted operations INT16, native range guard, pinned vendor high-precision INT16
CPU reference. No new training or recipe search. VAL399 accuracy98.50%; separate
CAL1799 cut0.9332485355665554 frozen before retrospective same6017 TEST comparison.
TEST argmax accuracy99.14% versus published CPU source99.48%. Threshold policy:
14/1735 false-free indications (0.81%), free recall96.96%; Cloudy4/802 (0.50%),
Sunny1/356 (0.28%), Rainy9/577 (1.56%). Rainy fails the frozen <=1% rule;
no deployment promotion or automatic threshold refitting on TEST.
Native binary2075232 B, all53 weighted matrices INT16 verified from actual file.
Serialized VAL logits exact, parameters/source unchanged, repaired biases exact;
independent cut/role/paired pooled-weather-day metrics audit passed.
Protocol `artifacts/camera_pv_esp32_int16_protocol/20261209T112200110598Z_463ca9de8b`;
study `artifacts/camera_pv_esp32_int16/20261209T112212016052Z_c0e387c598`;
review `artifacts/camera_pv_esp32_int16_review/20261209T113716424271Z_30cded547f`.
Full regression519/8 and lint passed. Both precision and vendor simulation reference
changed; no isolated cause of previous failures established. Hardware RAM/firmware/
energy remain unverified. The subsequent bounded fine-tune is recorded above;
this earlier untrained variant remains the native baseline.

2026-12-09 user authorized proceeding with the bias-range correction and paired
quality check. [Plan](applications/camera_pv/esp32_bias_repair_plan.json).
Completed: restore the prior initial native graph (before failed QAT), enlarge
only overflowing activation roots by the smallest parameter-derived power-of-two
factor, and refresh coupled bias products. Weights/widths/policies/offsets unchanged;
no new scale fitting or label-driven choice. Same VAL/CAL/retrospective TEST roles;
one optional short3-epoch QAT only if the existing VAL trigger fires. Six focused
range/shared-consumer/idempotence/invalid-input tests passed. No hardware/energy claim.
Protocol `artifacts/camera_pv_esp32_bias_protocol/20261209T104149068637Z_29e55c343b`;
run `artifacts/camera_pv_esp32_bias_repair/20261209T104200973370Z_14320a8f4e`.
Exactly one activation root enlarged by2048, with its coupled bias product;5 alias
configurations changed, all weights/policies/widths unchanged. Binary bias exponent
-49 -> -38; all16 decoded binary biases now equal the actual master values exactly.
Initial VAL accuracy46.12% (BA51.30%): correction alone does not recover quality;
the authorized3-epoch QAT triggered. VAL accuracies59.40/57.89/62.66%; epoch3
selected. No feasible CAL cut. Same6017 retrospective TEST accuracy61.99%, compared
with72.01% for the previous native attempt and99.48% for the published CPU source.
The representation bug is fixed, but this recipe worsens quality and is rejected.
Review: `artifacts/camera_pv_esp32_bias_review/20261209T110717769812Z_f669a5f8d0/`.
Parameter-only guard reproduced exactly, every bias remains representable through QAT,
fixed repaired grids/selection/CAL/pairing verified; all16 selected binary biases
equal the actual masters. Full regression514/8 and lint passed. Original preserved.
The subsequent full-INT16 check is recorded above; the mixed recipe remains rejected.

2026-12-09 user authorized one ESP32-native INT8/INT16 conversion and quality check,
with one short fine-tune if required. [Plan](applications/camera_pv/esp32_native_plan.json).
Restore actual local master weights; same six Conv ancestors and their intermediate
operations use INT16, remainder INT8 with native symmetric per-tensor power-of-two grids.
512 original TRAIN inputs fit scales; local VAL selects initial or up to3 short
QAT epochs if BA drops by more than0.5pp. Only afterward fit a separate CAL cut and
reuse the old coverage TEST retrospectively. Two CPU threads; no source overwrite,
extra recipe, fresh-test claim, hardware fit, firmware compilation or energy measurement.
Completed, rejected for deployment. Protocol
`artifacts/camera_pv_esp32_native_protocol/20261209T100200576212Z_9f35bb64b6`;
study `artifacts/camera_pv_esp32_native/20261209T100217992254Z_fe9bc1452b`.
Native binary1102960 B, exactly6 weighted INT16/47 INT8 confirmed from binary.
Initial VAL accuracy47.37% (BA52.32%); QAT epochs1/2/3 accuracy55.64/68.17/69.42%.
Epoch3 selected by local VAL only; source VAL accuracy99.75%, float-master control99.00%.
Grids stayed fixed and serialized selection reproduced VAL exactly. No feasible
CAL cut; same6017 retrospective TEST inputs give native72.01% versus source99.48%.
No usable native operating policy, no promotion, firmware build, hardware fit or energy claim.
Concrete range diagnostic: `node_conv2d_3` has16 bias values in[-1.138,1.359],
but its native40-bit bias scale2^-49 permits only about +/-0.0009766; all16 clip,
also after QAT. A deterministic input-range correction is proposed, not applied.
This trial also changed the remaining INT8 grids; it does not isolate FP32->INT16.
Review: `artifacts/camera_pv_esp32_native_review/20261209T102339068592Z_c8d45bc3bc/`;
diagnostic: `artifacts/camera_pv_esp32_native_diagnostic/20261209T101540135404Z_56214de50f/`.
Original source/true-checkpoint roundtrip, roles/pairing, cut/selection metrics,
fixed grids, native matrix types and248 vendor source files independently verified.
Two new master/prefix tests passed; full508/8 and lint passed. Stop here for review.

2026-12-08 user authorized an ESP32-S3 compatibility/import/export check of the
current locally adapted model. Completed [diagnostic](applications/camera_pv/esp32_compatibility.py):
`artifacts/camera_pv_esp32_compatibility/20261208T215909571983Z_c36d422409/`.
ESP-PPQ1.3.12 and dependencies isolated under ignored artifacts; main venv unchanged.
Exact412-node QDQ graph parses, but both CPU tracing and debug-only export fail at
`classifier.bias_DequantizeLinear` (no backend implementation). No deployable .espdl;
native firmware build not attempted, ESP-IDF/compiler unavailable locally.
Six protected FP32 Conv also lack ESP-DL float kernels. All184 scale tensors are
non-power-of-two;94 are per-channel,89 zero-point tensors nonzero. S3 ESP-DL uses
per-tensor symmetric power-of-two grids: existing quality results cannot transfer
unchanged to a newly quantized export. No new quantization, fitting or data evaluation.
Source bytes unchanged. Static unfused graph tensor estimate4121256 B plus1070572 B
initializers, not MCU peak/fit evidence; runtime/scratch/camera/radio excluded.
Three focused precision/shared-branch/dynamic-shape tests and lint passed.
ESP32-S3 remains an unverified candidate, not an approved production target.
Proposed next scope: one native-grid INT8/INT16 export and quality check before
purchase; not launched. Stop here for review; no hardware/energy measurement.

2026-12-08 user accepted the local adaptation result and authorized the proposed
broader occupied-condition check. Evaluation-only [plan](applications/camera_pv/local_coverage_plan.json);
completed, protocol `artifacts/camera_pv_local_coverage_protocol/20261208T204904030732Z_57988fe568`.
Two models/three policies frozen from the local trial; no training or refitting.
Metadata-only first two fresh weekdays/weather after Oct12: Rainy Oct25/26,
Sunny Oct29/30, Cloudy Oct31/Nov08. Twelve uniform frames/day in10:00-16:00;
72 frames,6017 labeled targets;1183 unlabeled exclusions,1180 of them on Oct30.
That day has only20 occupied labels/no free examples: day-level risk/recall is
unassessable. Five other days have both classes; no replacement/resampling.
All three weather groups meet fixed class coverage (at least200/class,20% occupied).
Parent global cut:0/810 false-free,45.63% free recall; parent local5/1598,89.75%;
adapted local7/1754 (0.3991%),98.42%. Adapted risk/recall passes all weather groups
and five assessable days. Argmax accuracy98.21% ->99.48%. Daytime weekdays only;
72 correlated frames do not establish all-hours/field readiness or a risk guarantee.
All22 historical dates/exact inputs excluded, all28 dates now inspected. Immutable
model/cut identities, metadata selection and all group metrics independently rechecked.
Report: `artifacts/camera_pv_local_coverage/20261208T205121470813Z_4427952952/`;
audit: `artifacts/camera_pv_local_coverage_review/20261208T205230009159Z_cc1fabb405/`.
Four focused tests, full503/8 and lint passed. No training/hardware work added;
stop after this completed check for review.

2026-12-08 one authorized local PUCPR adaptation trial completed and reviewed.
[Plan](applications/camera_pv/local_adaptation_plan.json), protocol
`artifacts/camera_pv_local_protocol/20261208T191445356054Z_887ceea6a5`.
1199 target TRAIN crops +1199 original-TRAIN replay; VAL399, CAL1799, TEST3600.
Chronological whole-day roles: TRAIN Sep15/17/18, VAL Sep19, CAL Sep20/21/28,
TEST Sep29/Oct11/12. Excluded12 old dates; all22 dates are now inspected.
Three CPU epochs, selected2 by local VAL; FP32 prefix/grids unchanged, ONNX1171937 B.
Same fresh TEST: original global cut free recall44.54%, threshold-only local88.42%,
adapted+local98.77%. False-free counts0/1265,0/2511,2/2807 respectively (last0.0713%).
Argmax accuracy95.11% ->99.06%; no observed loss on old UFPR VAL (not selection).
Only36 full test frames/3days;759/760 occupied crops belong to the rainy day.
Sunny/cloudy test dates are almost entirely empty: occupied-condition coverage
remains insufficient. This is a seen-site result, no global promotion/field claim.
Review: `artifacts/camera_pv_local_review/20261208T191813373256Z_cad46831c0/review.json`;
assessment: `artifacts/camera_pv_local_assessment/20261208T191721439605Z_014d8dd0cc/`.
Pre-optimizer repair retained exact frozen data and old source snapshots; immutable
ONNX SHA proves identical warm start. Six focused tests, full499/8 and lint passed.
The accepted follow-up is the frozen-policy coverage check above.

2026-12-08 user authorized launching mixed QAT on CPU while another task uses GPU.
Completed: [plan](applications/camera_pv/mixed_qat_plan.json), protocol
`artifacts/camera_pv_mixed_qat_protocol/20261208T143207820656Z_70bf34064a`.
One 3-epoch trial, 2 CPU threads with below-normal priority and affinity4/6;
no CUDA model allocation. Host snapshot: 10.8 GiB available RAM / 31.7 GiB total;
GPU independently busy. CPU/RAM/power/cooling remain shared; no isolation claim.
Keep the FP32 prefix and all grids frozen; learn only INT8/bias master copies.
Full master/optimizer/RNG state before every export; actual ONNX VAL selection,
then separate calibration/test. Initial gate failed before any optimizer step:
untouched mixed source optimized/unfused logits differ by 0.665272, same decisions.
Exact unsuccessful source/protocol snapshots retained in
`artifacts/camera_pv_mixed_qat_initial_diagnostic/20261208T142744099569Z_448a8c21c2`.
Corrected export proof: every code agrees with actual masters by independent
NumPy arithmetic; graph, grids and FP32 prefix stay unchanged; round-trip exact.
Backend rounding retained as diagnostic, not export fidelity/quality acceptance.
Strict-resource-JSON correction also preceded any optimizer step; exact prior
sources retained in `artifacts/camera_pv_mixed_qat_preflight_fix/20261208T143158429114Z_4dd22e995a`.
Five focused tests passed for frozen prefix/grids, real learning/master export,
tamper detection, seeded augmentation and CPU limits.
Three continuous epochs completed; selected epoch3. Worst/mean-camera VAL BA
94.57/95.58% -> 99.37/99.57%. Prefix/scales remain bit-identical; published
checkpoint reproduces ONNX byte-for-byte. 919722 trainable master parameters;
928162 inherited whole-architecture parameters include the frozen prefix/BN
source accounting and must not be replaced by the trainable-only count.
Separate calibration now passes all 11 cameras at cut 0.99514157515593.
Retrospective test, same 25365 inputs: UFPR04 99.30%, UFPR05 99.01%, PUCPR 97.31%,
CNR pooled 99.09%. Risk/recall at frozen cut pass CNR01-09 and UFPR04/05; PUCPR
fails: false-free 1.27%, free recall 42.81%. Pooled CNR risk 0.071%, recall 85.16%.
ONNX 1171937 B; 2240 FP32 / 910920 INT8 matrix elements, 24 QLinearConv + 1 QGemm/probe.
New paired one-core CPU means FP32/mixed-QAT 0.595/1.942 ms; medians 0.549/1.787 ms,
768 observations/model, affinity4/6 before timing pins one core. Other GPU task
continued; no claim of isolated host resources or savings on MCU.
Review: `artifacts/camera_pv_mixed_qat_review/20261208T145340150282Z_2c4ba53c9e/report.md`.
Full regression 493 passed / 8 skipped; lint passed. No automatic promotion or
fresh generalization claim; stop for review before further training/hardware work.
Parking-map guidance: reference-frame slot polygons/IDs are separate from
time-stamped free/occupied labels; existing alignment handles bounded small image
motions only. No annotation UI or field-data collection added in this scope.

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
User reviewed this single candidate and authorized the mixed QAT recorded above;
no MCU compilation or energy claim.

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
