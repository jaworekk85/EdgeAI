# CPU and hardware roadmap

The user accepted the CPU compression closure and CPU scopes of Phases 5 and 6
on 2026-12-05. Current acceptance and limits live in [status](../STATUS.md);
protocols and evidence live in [history](history.md).

| Stage | CPU scope available | Hardware or additional scope still pending |
| --- | --- | --- |
| 3A | Offline tegrastats parsing/replay and sustained CPU profiling | Live device observations and sensors |
| 4 | FP16/INT8, partial weight-only INT4, pruning masks, provenance and quality gates | TensorRT compatibility, native arithmetic and sparse-kernel validation |
| 5 | Static/threshold replay, offline oracle, residency and switching-cost traces | Jetson time/energy/memory validation; compressed adaptive catalogs |
| 6 | Seeded image transforms, logical schedules, input fingerprints and adequacy signals | Activation taps, hardware pressure and field validation |
| 3B | Deferred until hardware is available, without a target date | Device profile, live power/thermal capture, TensorRT and on-device commands |

The approved Phase 3 split allows CPU work before hardware arrives. CPU acceptance
never establishes Jetson performance. Phase 3B requires its own architecture review
and the [hardware acceptance gate](hardware_setup.md); later milestones also retain
the specification's review requirements.

Simulated temperature/resource budgets belong to explicit scenarios, not observed
`DeviceProfile` fields. Synthetic/replayed power yields estimated energy. Device
execution, compression support, switching costs and quality must be rechecked on
the actual stack before making hardware-efficiency claims.

Applications and FPGA/MCU work are independent, separately scoped tracks. A static
CPU prototype need not wait for hardware. The [direction plan](kierunki_i_zastosowania.md)
records candidates; it does not authorize experiments, purchases or integrations.
