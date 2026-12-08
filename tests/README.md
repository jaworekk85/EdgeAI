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
