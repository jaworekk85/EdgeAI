# CPU/mock tests

From the repository after installing `.[dev]`:

```sh
python -m pytest -q
python -m ruff check src tests scripts applications
```

Default tests use generated temporary fixtures and need no hardware. Optional
CPU/export/image/memory/plot fixtures skip when their dependencies are absent.
Discovery includes `tests/` and application tests. Run `python -m pytest tests -q`
for the core alone; [camera/PV](../applications/camera_pv/README.md) tests use
temporary images/XML and fake downloads, never the network or downloaded sample.
Prepared public smoke is opt-in and downloads nothing:

| Option | Preparation | Coverage |
| --- | --- | --- |
| `--reference-prepared <path>` | CPU reference | Four-worker ordinary and two-second sustained matrices |
| `--compression-prepared <path>` | Legacy compression matrix | Eight runs, transforms, quality and kernel evidence |
| `--adaptive-prepared <path>` | CPU reference | Six policy/residency runs and two offline oracle analyses |
| `--conditions-prepared <path>` | CPU reference | Nine condition/policy runs and input replay verification |

Options can be combined. Prepare assets separately using the
[CPU](../docs/cpu_reference.md), [compression](../docs/phase_4_usage.md),
[adaptive](../docs/phase_5_usage.md) and [condition](../docs/phase_6_usage.md) guides.
A skipped public smoke is not evidence that its pipeline passed. Kernel evidence
is host/runtime-bound; regenerate compression preparation after moving machines.

Coverage includes strict configuration/schema validation, energy provenance,
exclusive/failed writes, private routing, comparable settings and baseline
attribution; CPU profiling/export/quality; compression/calibration evidence;
analytic fake-clock cascades and cleanup; seeded transforms/schedules; input
fingerprints and charged, label-free diagnostics. Historical record formats are
checked without rewriting them.
Generic classification checks letterbox/input identity, schema-7 logits/quality,
unavailable energy and privacy guards. Camera/PV tests also cover binary error
denominators, frozen training/export, validation-only threshold constraints and a
matched fresh-day evaluation, including data leakage/checkpoint guards, polygon
mask pixels, a parameter cap and generic INT8 calibration/kernel lineage; no network.
Visible-obstruction tests cover unmasked context pixels, train-day sampling,
pending/unknown/provisional labels, review identity/privacy and HTML escaping.
Expanded scans check XML slots outside the original subset, preserved target pixels,
balanced frame caps and separately bound provisional shortlists.
Temporal inspection checks actual gaps, same-day bounds, occupancy-change selection,
unmodified context pixels, source hashes, private routing and preserved pilot labels.
Alignment checks transformation direction with changed parking content, rejected
blank/unrelated/large/localized matches, missing target pixels, frozen code/source
identities and privacy. In-memory classification preprocessing matches file inputs;
conditional accuracy cannot hide unknown coverage. OpenCV tests skip if not installed.
Detector tests cover continuous polygon/box overlap (including concave contours),
class/score/coordinate guards, bounded acquisition with publisher hash checks,
train-only frozen sources/code, deduplicated full frames, privacy, immutable outputs
and unavailable quality/energy. Downloads are faked; heavy imports remain lazy.
Transfer tests cover native RGB96 input hashes, preserved pretrained features,
official CNR day boundaries, label-blind day/camera quotas, clipped border patches,
unsafe archive paths, and three-stage model/threshold lineage before common testing.
Deployment checks verify identical transfer preprocessing, frozen-score unknowns,
paired target identities, explicit coverage, complete-node event costs at 1/5/15
minutes, reserve depletion and conservation with no measured-energy claim.
MobileNet INT8 checks enforce TRAIN-only scale quotas, exact normalized PNG tensors,
model-bound calibration thresholds and identical ordered FP32/INT8 evaluation inputs.
Energy tests use analytic cutoff/restart, saturation/loss and empty-battery cases;
check fixed-cycle costs and conservation, causal source ages/TTL, missing labels,
unknown coverage, frozen model/decision/source lineage and private immutable outputs.
These are estimated scenarios and synthetic fixtures, not measured hardware energy.
Follow-up tests check hourly W/Wp units without double derating, UTC year completeness,
metadata-only new-view sampling, SOC thresholds, global cost multipliers and required
stage order with immutable/private outputs. Public data acquisition is separate from tests.
Multiview repair tests enforce disjoint metadata-only day splits, blocked prior test
dates, role-only image/XML loading, mask fingerprints and unlabeled exclusion;
worst-camera checkpoint selection and a shared threshold must satisfy each camera.
Test loading is blocked on mismatched decision/model/data identities or changed code.
Both official contour tag spellings (`point`/`Point`) preserve identical masks;
reader revisions preserve frozen sources/roles and route private artifacts correctly.
Photometry/context checks cover seeded per-image factors, unchanged black masks,
spatial shadows and known brightness magnitude; zero-margin input identity,
retained body outside the old polygon, clipping, explicit unknown/invalid-geometry
coverage and the completed-A gate before B. Labels and source targets must match.
Targeted-sampling tests preserve every source, balance extra group/class quotas,
cap repeats and fall back when priority diversity is insufficient. Duplicate
source targets, missing class support and non-training roles are rejected.
Larger-CNN checks bind parameter/receptive-field budgets, ordered source/pixel
identity and the prior epoch bank; new transfer frames reject prior bytes/roles.
Learning diagnostics check dead/live gradient paths and unchanged model state.
Normalized-CNN checks cover BatchNorm folding, complete/disjoint decay groups and
the train-only gate's repeated eval-mode success plus rejection of impossible labels.
The optional installed-browser export/resume test uses `EDGEAI_BROWSER` (executable
path) with `pytest applications/camera_pv/tests/test_usability.py -k browser`.
It uses a temporary browser profile and no downloaded dependencies.

Generated measured-schema fixtures are test data, not physical measurements.
Directory-symlink tests skip when Windows denies creation. Future device tests
use the `jetson` marker. Boundary verification counts are in
[history](../docs/history.md); current acceptance is in [status](../STATUS.md).

Fixed-grid QAT tests cover learned float masters, unchanged quantization grids,
bit-identical initial integer codes, batch lifting, source/forward parity and
validation isolation. Recovery guards allow one output grid step with equal probe
decisions and reject changed source grids/constants. Only TRAIN inputs may fit weights; the exported ONNX model
selects the checkpoint before separate calibration and retrospective evaluation.

Quantization diagnosis checks isolated activation/constant rounding against
independent arithmetic, signed zero points, output aliases and repeated node names,
shared-constant refusal, probe role/pixel identity and TRAIN-only ranking.

Mixed-precision checks run actual static quantization of a small Conv graph,
verify a protected FP32 prefix and INT8 remaining weights, reject modified prefix
constants/boundaries, prevent source/output overwrite and enforce TRAIN scale roles.

Mixed QAT checks that only integer master copies learn, all FP32/grid buffers stay
fixed, actual checkpoints reproduce exports, tampered codes are rejected by an
independent NumPy reference, augmentation is seeded and CPU limits/strict resource
metadata work in a separate process. Backend rounding is diagnostic only.

Local adaptation checks chronological whole-day roles, excluded historical dates,
unique balanced original-TRAIN replay, cross-role pixel quarantine and sealed TEST
gates. Local cuts bind source/model/data identities and recomputed CAL scores.
Warm-start regression restores actual masters into an already trained graph and
checks immutable ONNX bytes despite the interpreter's mutable code-buffer baseline.

Coverage follow-up checks label-blind chronological weekday/daytime sampling,
fixed weather/day budgets, refusal of insufficient groups, actual class coverage
and rejection of changed models, decision cuts or acceptance rules.

ESP32 compatibility diagnostics check actual QDQ/prefix precision and scale facts,
shared-branch tensor lifetimes and refusal to quantify unresolved dynamic shapes.
Raw graph estimates never report a compiled MCU peak or hardware-fit confirmation.

Native ESP32 migration checks byte-identical warm-start restoration from actual
trained masters, a bit-identical float prefix and full ancestor selection for INT16.
Calibration/optional QAT runs separately with the pinned vendor tools; CPU simulation
and a generated model file do not establish firmware or on-board numerical parity.

Bias-range guard checks the smallest sufficient power-of-two enlargement, signed
bounds, invalid inputs, shared activation consumers, coupled bias products, unchanged
parameters/policies and idempotence. The native file's repaired bias values are also
independently decoded and compared with the actual trained masters in the study review.

Full-INT16 checks reject an empty graph, an INT8 weight/activation in the final head,
and FP32 operations mislabeled as native INT16. Native and vendor high-precision
INT16 references are distinguished; the study checks every binary matrix type,
serialized VAL parity and unchanged parameters without additional training.

INT16 fine-tuning checks inward float32 rounding at the native40-bit bias limit,
projection after optimizer updates, refusal of nonfinite masters/invalid symmetric
grids, and an isolated399-row VAL-only source view. Source epoch0 remains eligible;
native ranges and grids stay fixed, with CAL/retrospective TEST evaluated after selection.

Native emulator checks cover signed half-up input rounding, NCHW-to-NHWC channel
order and refusal of input clipping/nonfinite values. UART validation recomputes
integer errors and decisions, requires ordered complete probes, physical emulated
PSRAM and consistent heap ledgers. Equal decisions cannot hide a failed numerical
criterion; false firmware pass flags and incomplete traces are rejected. Emulated
heap statistics never claim physical board fit, MCU timing or measured energy.

Native reference regression covers signed40-bit bias codes above the exact
float32 half-unit addition range: promote copies before half-up rounding, while
preserving masters, INT16 tensors, existing double tensors and absent optional bias.

Integrated ESP32 smoke checks RGB565 byte/channel order, calibrated crop sampling,
normalized-black masking, complete JPEG receipt and browser UART escapes. A recorded
native two-frame trace verifies input CRCs, output codes, status/image association,
HTTP503 retry and heap accounting; corrupt camera/model/receipt/retry/heap evidence
is rejected. Browser emulation stays opt-in/manual with isolated ESP-IDF/ESP-EMU tools.

Follow-up checks freeze first-VAL calibration without using labels/TEST geometry;
the receiver rejects partial images and conflicting IDs, commits before replying
and deduplicates a resend after reopening SQLite. A recorded native flash-queue
trace verifies both reboot boundaries, persistent pending IDs and complete receipts;
missing records or false success are rejected.
Completed native delivery studies also reject rebuilding before SDK import.
The manual200-cycle repeated-scene soak exposed a large-write SPIFFS GC limit;
unbuffered2048-byte writes passed the repeated6/200 checks. This is native emulator
evidence, not a physical power-loss, endurance or energy guarantee.

CPU image-preparation comparison checks first-VAL geometry against the deployed
baseline, rejects TEST calibration even for an already-known slot, masks before
bilinear interpolation and preserves fixed INT16 normalization. Candidate ranking
uses the original VAL gate, then false-free risk, recall and frozen variant order.

Fresh confirmation checks recursive prior-day exclusion and metadata-only weekday/
weather selection. Integer MCU resize arithmetic matches Pillow11.3 across nine
random masked/identity/downsampling shapes. Candidate checks reject wrong native
input/output codes, ESP_OK/self-test confusion, incomplete completion and falsely
claimed capture; completed/outside-workspace builds fail before importing SDK tools.
Manual1280 replay passed16 input CRC/output pairs and two JPEG/network receipts;
actual sensor capture, persistent1280 delivery and physical energy are excluded.

Resumable light/motion checks cover cooperative partial-batch flush and restart
without recomputation, preservation of sealed files and ignored unsealed writes,
hash/protocol/overlap refusal, exclusive OS worker leases, stale-lock preservation
and session-scoped pause requests. Completed studies cannot acquire a new worker.
Synthetic lighting clips/rounds correctly; motion retains invalid-border support.
Unknown free slots stay in the full-population recall denominator.

Tiled segmentation checks full image coverage, exact mask reprojection, internal
seam flags, cross-tile duplicate constraints and lossless raw-mask unions. Tests
also cover immutable protocol/source hashes, lazy optional imports and refusal
to interpret missing detections as usable parking ground.
