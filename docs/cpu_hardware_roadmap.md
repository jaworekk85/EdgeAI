# CPU development while Jetson validation is pending

The user approved splitting Phase 3 on 2026-10-12 while waiting for hardware.
Phase 3B is a separate hardware gate, not a prerequisite
for developing the CPU/mock portions of Phases 4–6. Each phase still needs its
own architecture proposal, user review and status update.

| Stage | Work possible without Jetson | Pending device work |
| --- | --- | --- |
| 3A | Offline telemetry parser/replay, sustained CPU profiling, honest records/reports and hardware acceptance plan | No Jetson execution claimed |
| 4 | Compression transforms/metadata, calibration provenance, quality checks, nominal counts and real CPU benchmarking where supported | TensorRT FP16/INT8/INT4 and sparsity execution/support must be checked for the actual device/runtime; no speedup inferred from sparsity alone |
| 5 | Static/oracle/threshold controllers, CPU streaming, CPU model residency/load/switch measurements, explicitly assumed resource/cost scenarios | Actual Jetson switching time/energy, shared-memory behavior and device budgets |
| 6 | Seeded image perturbations, time-varying schedules, confidence/disagreement hooks and synthetic resource-pressure schedules | Device thermal/power observations and validation of adaptations under actual hardware pressure |
| 3B | Perform after the device is available; bring the previously reviewed CPU features to hardware | Jetson profile, live telemetry, TensorRT, sustained thermal/power measurements, on-device entry points and repeatability checks |

The recommended order is **3A → review → 4 (CPU) → review → 5 (CPU) → review →
6 (CPU) → review**, with **3B when hardware is available**. The device can arrive
at any point; 3B does not need to wait for Phase 6. On 2026-10-13 the user accepted
3A and authorized [Phase 4 CPU work](phase_4_usage.md). The subsequent INT8 recovery
and continuation toward 5–6 were authorized with phase reviews, as recorded in
[status](../STATUS.md). Current milestone reviews are tracked there; the sequence
does not bypass architecture reviews or authorize new research experiments.

On 2026-12-05 the user approved [CPU compression closure](phase_4_closure_plan.md)
before Phase 5: reusable quality assessment and bounded validation of the existing
methods, with mask-based pruning explicitly retained. Phase 3B has no target date
while hardware is unavailable. The user subsequently reviewed the closure and
requested Phases 5/6 and approved the [Phase 5 architecture](phase_5_plan.md).
The [CPU implementation](phase_5_usage.md) was verified and accepted. The
[Phase 6 architecture](phase_6_plan.md) was approved; the CPU image/signal scope
is implemented and awaits milestone review. Synthetic resource-pressure scenarios
and backend activation taps remain extensions beyond that image scope.
FP32 CPU replay does not validate Jetson
switching energy, hardware residency costs or compressed adaptive catalogs.

CPU timings describe the CPU host. Image quality tests can be reused but must be
rechecked after backend/precision/export changes. Simulated temperature, memory
budgets or costs belong to explicit scenario inputs, not the automatically
observed `DeviceProfile`. Historical telemetry remains separate from new runs.
Synthetic/replayed watts produce estimated energy only. A credible Jetson
performance/thermal model would need calibration data; none is available yet.

Completion means separately recording **CPU implementation accepted** and
**Jetson validation pending/passed** for each relevant stage. Hardware efficiency,
TensorRT kernel execution and full Phase 3 completion require the real device.

## Application and additional hardware directions

On 2026-12-04 the user retained the general laboratory and added application
directions for UAV, PV cameras and sensor-IoT, with complementary FPGA/MCU work.
See the [proposed milestones and platform roles](kierunki_i_zastosowania.md).
A static application baseline on CPU can be scoped before Phases 5/6; an
application does not have to wait for every framework feature. FPGA simulation
and sensor replay can also have independent milestones. Jetson remains the first
hardware target and still requires the unchanged 3B acceptance gate. No application
milestone or hardware extension was implemented or accepted by this direction update.
