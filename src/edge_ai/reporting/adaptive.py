"""Full-cost live policy reports and separately labeled counterfactual oracle analysis."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from edge_ai.compression.verification import write_json
from edge_ai.records.store import ResultStore, new_run_id
from edge_ai.reporting.comparison import comparison_rows
from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import Provenance, capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def render_adaptive_reports(records, *, allow_mismatch=False) -> dict[str, bytes]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if any(record.adaptive is None for record in records):
        raise ValueError("adaptive reports require homogeneous live schema-5 records")
    rows = comparison_rows(records, allow_mismatch=allow_mismatch)
    lines = [
        "# CPU adaptive replay", "",
        "Ordered unpaced image replay. CPU observations; energy is estimated. "
        "Confidence is a selection signal, not an accuracy guarantee.", "",
        "config.model is the catalog anchor, not the complete executed model. "
        "Model time sums all inference stages per input, including a scout. "
        "End-to-end time includes selection, conversion, reload and repeated warm-up. "
        "Cold elapsed includes startup through active completion; shutdown is separate.", "",
        "| Policy | Quality | Model ms/input | End-to-end ms/input | Cold s | Peak RSS bytes | "
        "Active loads | Active energy estimate J |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    csv_rows = []
    for row in rows:
        summary = row["adaptive_summary"]
        values = dict(
            policy=row["variant"], quality=row["quality"],
            model_ms_per_input=row["latency"]["mean_s"] * 1000,
            end_to_end_ms_per_input=row["end_to_end_latency"]["mean_s"] * 1000,
            cold_elapsed_s=summary["cold_elapsed_s"],
            peak_rss_bytes=row["memory"]["peak_ram_bytes"],
            active_loads=summary["active_loads"], energy_estimate_j=row["energy_estimate_j"],
            cold_energy_estimate_j=summary["cold_energy_estimate_j"],
        )
        csv_rows.append(values)
        lines.append(
            f"| {values['policy']} | {values['quality']:.4f} | "
            f"{values['model_ms_per_input']:.3f} | {values['end_to_end_ms_per_input']:.3f} | "
            f"{values['cold_elapsed_s']:.3f} | {values['peak_rss_bytes']} | "
            f"{values['active_loads']} | {values['energy_estimate_j']:.5f} |"
        )
    if any(record.config.observe_conditions for record in records):
        lines.extend(["", "## Conditions and adequacy signals", "",
                      "Transforms act before normalization. Time is logical source time; "
                      "signals describe executed outputs and are not correctness guarantees.", ""])
        for record in records:
            frames = record.adaptive.frames
            available = [f.signals.disagreement for f in frames
                         if f.signals and f.signals.disagreement is not None]
            lines.append(
                f"- {record.config.adaptive.name}: conditions="
                f"{json.dumps(to_dict(record.config.workload.conditions), sort_keys=True)}; "
                f"logical_fps={record.config.workload.frame_rate}; "
                f"disagreement available on {len(available)}/{len(frames)} inputs, "
                f"disagreeing={sum(available)}."
            )
    lines.extend(["", "## Catalog nominal metrics", "",
                  "Model file bytes describe catalog storage; RSS describes the process. "
                  "No per-model RAM allocation or native precision is inferred.", ""])
    for binding in records[0].config.adaptive.catalog:
        model, compression = binding.model, binding.model.compression
        lines.append(
            f"- {model.id}: parameters={compression.parameters}, FLOPs={compression.flops}; "
            f"method={compression.counting_method}; precision={model.precision}; "
            f"{compression.sparsity_label()}; kernel_support={compression.kernel_support}."
        )
    lines.extend(["", "Settings mismatch: " + json.dumps(rows[0]["settings_mismatch"]), ""])
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)

    def plot(key, label):
        figure = Figure(figsize=(6, 4))
        axis = figure.subplots()
        for row in rows:
            x = row["end_to_end_latency"]["mean_s"] * 1000 if key == "latency" else (
                row["per_inference_estimate_j"]
            )
            axis.scatter([x], [row["quality"]], label=row["variant"])
        axis.set(xlabel=label, ylabel="Top-1 accuracy")
        axis.legend(fontsize=7)
        figure.tight_layout()
        destination = io.BytesIO()
        FigureCanvasAgg(figure).print_png(destination)
        return destination.getvalue()

    return {
        "report.md": "\n".join(lines).encode(),
        "report.csv": output.getvalue().encode(),
        "comparison.json": json.dumps(to_dict({
            "run_ids": [record.run_id for record in records], "rows": rows,
            "kind": "live_adaptive_cpu",
        }), indent=2, allow_nan=False).encode(),
        "plots/quality_vs_latency.png": plot("latency", "Mean end-to-end ms/input"),
        "plots/quality_vs_energy.png": plot("energy", "Estimated active J/input"),
    }


def offline_oracle(small, large) -> dict:
    """Pointwise label-aware analysis; costs omit counterfactual stateful switching."""
    comparison_rows([small, large])
    if any(record.adaptive is None or record.config.adaptive.policy != "static"
           for record in (small, large)):
        raise ValueError("oracle requires two live static source records")
    spec = small.config.adaptive
    if small.config.adaptive.static_id != spec.small_id or (
        large.config.adaptive.static_id != spec.large_id
    ):
        raise ValueError("oracle requires matching small and large static sources")
    choices, total = [], 0.0
    correct = 0
    for a, b in zip(small.adaptive.frames, large.adaptive.frames):
        if (a.index, a.sample_sha256, a.label) != (b.index, b.sample_sha256, b.label):
            raise ValueError("oracle sources differ in stream order or labels")
        candidates = [frame for frame in (a, b) if frame.output.prediction == frame.label]
        selected = min(candidates or [a, b], key=lambda f: f.end_s - f.start_s)
        cost = selected.end_s - selected.start_s
        total += cost
        correct += selected.output.prediction == selected.label
        choices.append(dict(index=a.index, sample_sha256=a.sample_sha256,
                            variant_id=selected.final_variant, estimated_s=cost))
    return dict(
        kind="offline_oracle", measured=False, quality=correct / len(choices),
        total_time_estimate_s=total, choices=choices,
        source_run_ids=[small.run_id, large.run_id],
        cost_method="pointwise observed static frame costs; counterfactual switching omitted",
        limitation="label-aware offline analysis, not a live policy or global switching optimum",
    )


def write_oracle_report(workspace: Path, small_path: Path, large_path: Path) -> Path:
    store = ResultStore(workspace)
    paths = [path.resolve(strict=True) for path in (small_path, large_path)]
    records = [store.read(path) for path in paths]
    if len({(r.config.experiment, r.config.workload.privacy) for r in records}) != 1:
        raise ValueError("oracle sources need matching experiment and privacy")
    analysis = offline_oracle(*records)
    config = records[0].config
    root = store._root(config.workload.privacy)
    parent = root / config.experiment
    if not parent.resolve().is_relative_to(root):
        raise ValueError("oracle report escapes result root")
    path = parent / new_run_id(analysis)
    path.mkdir(exist_ok=False)
    write_json(path / "incomplete.json", {"status": "incomplete"})
    write_json(path / "oracle.json", dict(
        schema_version=1, analysis=analysis, provenance=to_dict(capture_provenance(workspace)),
        sources=[dict(path=p.relative_to(store.workspace).as_posix(),
                      metrics_sha256=sha256_file(p / "metrics.json"),
                      trace_sha256=sha256_file(p / "traces/adaptive.json")) for p in paths],
    ))
    write_json(path / "complete.json", dict(
        status="complete", kind="offline_oracle_analysis", sha256=sha256_file(path / "oracle.json"),
    ))
    return path


def read_oracle_report(workspace: Path, path: Path) -> dict:
    store = ResultStore(workspace)
    path = path.resolve(strict=True)
    private = path.is_relative_to(store._root("private"))
    if not path.is_relative_to(store._root("private" if private else "public")):
        raise ValueError("oracle report is outside result store")
    marker = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if marker != dict(status="complete", kind="offline_oracle_analysis",
                      sha256=sha256_file(path / "oracle.json")):
        raise ValueError("incomplete or altered oracle report")
    data = json.loads((path / "oracle.json").read_text(encoding="utf-8"))
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported oracle schema")
    from_dict(Provenance, data["provenance"])
    records = []
    for source in data["sources"]:
        metrics = workspace_file(workspace, source["path"] + "/metrics.json", private=private)
        trace = workspace_file(workspace, source["path"] + "/traces/adaptive.json", private=private)
        record = store.read(metrics.parent)
        if source["metrics_sha256"] != sha256_file(metrics) or (
            source["trace_sha256"] != sha256_file(trace)
            or record.config.workload.privacy != ("private" if private else "public")
            or record.config.experiment != path.parent.name
        ):
            raise ValueError("oracle source identity or privacy changed")
        records.append(record)
    if len(records) != 2 or offline_oracle(*records) != data["analysis"]:
        raise ValueError("oracle analysis differs from its source observations")
    return data
