# CPU/mock tests

Run `python -m pytest tests -q` and `python -m ruff check src tests scripts` from the repository
after installing `.[dev]`. Tests need no Jetson or accelerator libraries. Default
tests use generated fixtures in temporary directories; the opt-in public smoke
uses separately prepared pretrained assets and writes new ignored result directories.

Coverage includes strict config/schema validation, energy provenance, analytic
trace integration and bounded windows, concurrent directory reservation, failed
writes, private output routing, comparison mismatch refusal/visible overrides,
baseline attribution, mock determinism/lifecycle, automatic CPU/Git metadata and
imports with optional dependencies explicitly blocked. Symlink confinement tests
skip when the operating system denies creation of directory symlinks.

Measured-schema fixtures are generated test data, not physical sensor readings.
Phase 1 checks declared warm-up exclusion and mock call accounting. Phase 2 adds
fake-clock profiling/cleanup tests, offline PyTorch/ONNX fixtures, schema-v1/v2
compatibility, deterministic checked manifests, full-class label mapping and
report/group validation. Phase 5 adds controller contracts; Phase 6 covers
deterministic image perturbations and diagnostics. Hardware tests
will use the `jetson` marker and skip on unsupported hosts.

For the actual public pretrained smoke, prepare assets separately, then run:

```sh
python -m pytest tests -q --reference-prepared <prepared.json path>
```

This opt-in test checks the full four-worker CLI, immutable standard outputs and
the approximately two-minute budget. It downloads nothing; without the option it
skips explicitly. Real adapter fixtures skip when the optional CPU/export extras
are absent. Phase 2 acceptance requires running both the offline suite and this
prepared public smoke; a skip alone is not evidence of pipeline completion.

Phase 3A extends the opt-in smoke with a two-second sustained matrix using the same
assets and both CPU backends. It checks schema 3, actual counts, complete passes,
stop reason, estimated energy and reports. Parser/replay fixtures are hand-written
format examples, not hardware data. Fake-clock tests exercise duration/cap stops
and cleanup; sustained record validation recomputes summaries from raw traces.

Phase 4 adds independent mask/axis/tie checks, generated FP16/INT8/INT4 CPU
transforms, calibration isolation, actual operator profile evidence, immutable
compression records, private-lineage routing and compression-only attribution.
`--compression-prepared <prepared.json>` enables the separately prepared public
eight-run matrix; it creates fresh ignored results and performs no downloads.

CPU compression closure adds policy-boundary and incompatible-evidence checks,
immutable assessment reports, public/private routing, source-hash validation and
recomputed decisions. These tests use explicitly generated record descriptors
without requiring optional runtime imports. The separately configured nine-run
closure validation and its report are described in
[compression usage](../docs/phase_4_usage.md#explicit-quality-assessment).

Phase 5 adds analytic fake-clock cascades, stable confidence numerics, label-free
controller interfaces, ordered/private/content-checked streams, both residency
strategies, cleanup failures, raw-stage/summary consistency, schema-5 storage and
separate oracle source/decision verification. Generated real PyTorch and ORT
cascades exercise the same runner. `--adaptive-prepared <reference-prepared.json>`
enables six isolated public FP32 policy runs plus two separate oracle analyses,
using the fixed 20-image reference without downloads. See
[Phase 5 usage](../docs/phase_5_usage.md) for scopes and limitations.

Phase 6 adds transform arithmetic/non-mutation, local RNG isolation, logical-time
schedule edges and repeated passes, actual source/batch fingerprints, label-free
signal hooks, schema-6 tampering and explicit asset replay. Ordinary reads remain
asset-independent. `--conditions-prepared <reference-prepared.json>` opts into the
nine-run FP32 clean/static/scheduled smoke and verifies policy input equality.
The runner deliberately reports workload mismatches for the robustness comparison.
See [Phase 6 usage](../docs/phase_6_usage.md).
