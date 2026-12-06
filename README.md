# EdgeAI

General laboratory for developing and studying resource-efficient AI on embedded
hardware. Shared tools support practical prototypes and reproducible research.
Develop on a laptop with CPU/mock backends; **NVIDIA Jetson Orin Nano Super remains
the first hardware target**.

Application directions include UAV inspection/mapping, PV-powered smart cameras
and parking occupancy, and sensor-based IoT. FPGA/Verilog and microcontroller
experiments are additional hardware directions. Camera/PV has a PKLot importer
and a small FP32/INT8 CPU occupancy classifier with masked ROI; camera alignment,
live applications, firmware and HDL are future work.

**Po co jest repo i co dalej:** [laboratorium EdgeAI i kierunki zastosowań](docs/kierunki_i_zastosowania.md)
— po polsku, z rolą Jetsona, planem FPGA/IoT i pytaniami pod publikacje.

CPU inference, compression tools, adaptive FP32 replay with switching-cost traces,
seeded image conditions, adequacy signals and immutable reports are implemented.
The user accepted these CPU milestones. Jetson support is pending. See
[current status](STATUS.md) for scope/limits and the [documentation index](docs/README.md)
for task guides.

## Local setup

Python 3.10 or newer; the core uses the standard library and PyYAML.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on Linux/macOS, then:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests scripts applications
```

Model execution needs the optional dependencies documented in
[CPU setup and reference commands](docs/cpu_reference.md).
Core imports do not load inference, hardware or YAML libraries.

## Find your way

- [Laboratorium EdgeAI i kierunki zastosowań — po polsku](docs/kierunki_i_zastosowania.md).
- [Możliwości repo i pomysły eksperymentów — po polsku](docs/mozliwosci_i_eksperymenty.md).
- [Zastosowania: kamera + PV i UAV](applications/README.md) — importer parkingu i dalsze etapy.
- [Code map and execution flow](docs/research_framework.md).
- [Documentation by task](docs/README.md), including compression and diagnostics.
- [Development decisions and verification history](docs/history.md).
- [Authoritative specification](EDGE_AI_AGENT_RESEARCH_SPEC.md): scope, invariants
  and phase review rules. Read before substantial changes.

Generated data, weights, artifacts and public results are ignored. Partner data,
configs and results belong in ignored `private/`. CPU mock power produces
estimated energy only; CPU timings do not predict Jetson performance.
The small public reference validates the pipeline, not research conclusions.

Development version: `0.0.0`. No distribution license has been selected.
