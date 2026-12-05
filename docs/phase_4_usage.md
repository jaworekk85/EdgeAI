# CPU compression

Use the existing [CPU setup](cpu_reference.md) and separately prepared assets.
These are transform/measurement tools, not guaranteed deployment recipes. Quality
and CPU cost must be checked for each task. Jetson validation remains Phase 3B.

## Prepare and run

The default [legacy matrix](../configs/compression/reference_cpu.yaml) uses
MobileNetV3 Small, six recipes and matching PyTorch/ORT FP32 controls:

```sh
python -m edge_ai.compression.reference prepare --reference-prepared artifacts/reference/9029ef52961e20ad/prepared.json
python -m edge_ai.compression.reference run --prepared artifacts/compression/<printed-id>/prepared.json
```

Use the actual printed paths. Preparation verifies assets, transforms and execution
outside benchmark timing. Eight isolated workers save quality, latency, memory,
nominal counts and estimated energy. Comparisons stay within each runtime.
New recipes/settings require a new matching preparation; existing or failed
directories are never overwritten. There is no search, tuning or training.

## Methods and limits

| Method | Implemented scope | Interpretation |
| --- | --- | --- |
| FP16 | PyTorch floating state tensors/buffers and inputs | Verified dtype/storage; native CPU arithmetic unverified, possibly slower |
| INT8 | Signed per-channel QDQ, MinMax train calibration; `all` Conv/Gemm/MatMul or `linear` Gemm/MatMul with Conv FP32 | Partial coverage; observed CPU integer operators. Broad recipe failed pilot quality |
| INT4 | Symmetric blockwise MatMulNBits weights; compatible Gemm normalized first | Classifier weight-only, FP32 activations/Conv; block size power of two >=16 |
| Unstructured | Stable magnitude masks per eligible tensor | Dense graph/shapes retained, no sparse acceleration |
| Channel | Low-norm output-channel weight masks; bias retained | No physical channel removal or dense FLOP/parameter reduction |
| 2:4 | Two masked entries per reduction-axis group of four | Ineligible layers skipped; dense CPU execution |

Pruning records before/after zeros, affected/eligible entries and skipped tensors.
Masks round down per tensor; transformations adding no zeros fail. Sparsity refers
to targeted weights, not all parameters. FP16 scope includes buffers, so its
converted element count is not a parameter count. Fixed pruning recipes failed
the pilot quality gate; recovery/graph compaction are separate work.

## Explicit quality assessment

The [closure matrix](../configs/compression/closure_cpu.yaml) adds mixed INT8 to the
legacy recipes. It uses 100 disjoint training calibration images, 200 development
images and a maximum 2-percentage-point accuracy drop. Pruning strengths are fixed
at 25% unstructured and 10% channel masking, plus 2:4.

Prepare the quality reference using the [exclusion procedure](int8_diagnosis.md#reproduce),
then:

```sh
python -m edge_ai.compression.reference prepare --config configs/compression/closure_cpu.yaml --reference-config configs/experiments/reference_quality.yaml --reference-prepared artifacts/reference/ec224752df73e653/prepared.json
python -m edge_ai.compression.reference run --config configs/compression/closure_cpu.yaml --prepared artifacts/compression/<printed-id>/prepared.json
```

Optional `quality_policy` fields are `metric: top1_accuracy`, `max_drop_pp` (0–100)
and `evaluation_role` (`development` or `held_out`). A drop equal to the limit
passes. The role declares the user's protocol; it cannot detect prior human use.
Missing policy preserves legacy behavior; adding/changing it requires matching
preparation. Reused pilot images remain development evidence.

Nine runs are followed by `Quality assessment: <path>`, a separate immutable
document with `assessment.json`, `report.md` and hashed completion markers.
It is not another inference run. Source identities, policy, Git/data/artifact
provenance and comparison metrics are retained. The API requires matching FP32
lineage, data, settings and runtime versions. Missing/incompatible evidence is an
error; a failing quality gate preserves the measured variant as a negative result.
A quality pass alone establishes no speed or energy benefit.

```python
from pathlib import Path
from edge_ai.compression.quality import read_quality_report

data = read_quality_report(Path.cwd(), Path("<printed-assessment-path>"))
```

## Provenance and reproduction

Calibration paths/content hashes are disjoint from evaluation. Source checkpoint
identity is retained separately from derived artifact hashes. Quantized execution
is checked on the actual artifact, with hashed raw profiles, host/runtime identity
and operator counts. Profiles record execution events, not unique layer counts.
After moving machines, re-prepare compression rather than reusing old host evidence.

Schema-4 runs retain `compression.json` and copied kernel evidence alongside
standard outputs. Private lineage cannot enter public results. Unknown kernel
precision stays unknown; CPU artifacts do not establish TensorRT/sparse support.
FP32 preprocessing and INT4 Gemm normalization have separate numerical parity
checks before lossy conversion. External ONNX tensor references are rejected.

See [tests](../tests/README.md), [INT8 diagnosis](int8_diagnosis.md) and
[history](history.md) for reproduction, numerical decisions and pilot outcomes.
