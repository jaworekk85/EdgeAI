# Scope and boundaries

EdgeAI is a general laboratory for resource-efficient AI, combining reusable
measurement tools, application prototypes and reproducible research. Jetson
remains the first hardware target; FPGA and microcontroller work are candidate
extensions. Application directions include benign UAV vision, PV-powered smart
cameras and sensor-based IoT; see the [direction proposal](kierunki_i_zastosowania.md).
General workloads include perception, inspection,
mapping, obstacle perception, model monitoring, reliability, adaptive inference
and hardware benchmarking.

Do not implement or optimize selection/tracking of people for targeting, weapon
guidance, attack optimization or harmful autonomous decision pipelines. Public
code, configs and documentation must remain general and publication-friendly.

Partner data, configs, adapters and derived results belong entirely in ignored
`private/` or a separately maintained private package. Public code must run without
either. Do not embed partner names, platform details, power budgets or private data
paths in public assets. Reproducible core scientific results use public data.

Measurements and estimates must remain distinguishable. Never claim measured
energy savings from synthetic power, overwrite prior runs or treat a reference
pipeline smoke run as a research result.
