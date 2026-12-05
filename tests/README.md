# CPU/mock tests

From the repository after installing `.[dev]`:

```sh
python -m pytest tests -q
python -m ruff check src tests scripts
```

Default tests use generated temporary fixtures and need no hardware. Optional
CPU/export/image/memory/plot fixtures skip when their dependencies are absent.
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

Generated measured-schema fixtures are test data, not physical measurements.
Directory-symlink tests skip when Windows denies creation. Future device tests
use the `jetson` marker. Boundary verification counts are in
[history](../docs/history.md); current acceptance is in [status](../STATUS.md).
