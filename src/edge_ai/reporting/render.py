"""Headless, provenance-aware reports prepared before immutable storage."""

from __future__ import annotations

import csv
import io
import json
import math

from edge_ai.records.schema import RunRecord
from edge_ai.reporting.comparison import comparison_rows
from edge_ai.utils.serialization import to_dict


def pareto_indices(costs: list[float], qualities: list[float]) -> list[int]:
    if len(costs) != len(qualities) or not all(math.isfinite(x) for x in costs + qualities):
        raise ValueError("Pareto coordinates must be equal-length finite arrays")
    return [
        index
        for index, (cost, quality) in enumerate(zip(costs, qualities))
        if not any(
            other_cost <= cost
            and other_quality >= quality
            and (other_cost < cost or other_quality > quality)
            for other_cost, other_quality in zip(costs, qualities)
        )
    ]


def render_reports(records: list[RunRecord], *, allow_mismatch: bool = False) -> dict[str, bytes]:
    if any(record.adaptive is not None for record in records):
        from edge_ai.reporting.adaptive import render_adaptive_reports

        return render_adaptive_reports(records, allow_mismatch=allow_mismatch)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = comparison_rows(records, allow_mismatch=allow_mismatch)
    mismatch = rows[0]["settings_mismatch"]
    mismatch_text = json.dumps(mismatch, sort_keys=True) if mismatch else "none"
    columns = [
        "variant",
        "runtime",
        "quality",
        "latency_mean_ms",
        "latency_p95_ms",
        "ram_peak_bytes",
        "memory_method",
        "power_w",
        "power_measured",
        "energy_j",
        "energy_estimate_j",
        "per_inference_j",
        "per_inference_estimate_j",
        "above_idle_j",
        "above_idle_estimate_j",
        "energy_method",
        "parameters",
        "flops",
        "counting_method",
        "counting_exclusions",
        "sparsity_pattern",
        "kernel_support",
        "sparsity_label",
        "settings_mismatch",
        "sustained_target_s",
        "sustained_actual_s",
        "sustained_stop_reason",
        "inference_count",
        "completed_passes",
        "end_to_end_latency_change_fraction",
        "precision",
        "compression_method",
        "model_file_bytes",
        "kernel_support_method",
        "precision_scope",
        "target_elements",
        "total_weight_elements",
        "zeros_after",
        "masked_elements",
        "calibration_manifest_sha256",
    ]
    flat_rows = []
    for record, row in zip(records, rows):
        flat = {key: row.get(key) for key in columns}
        flat.update(
            {
                "runtime": record.config.model.runtime,
                "latency_mean_ms": row["latency"]["mean_s"] * 1000,
                "latency_p95_ms": row["latency"]["p95_s"] * 1000,
                "ram_peak_bytes": row["memory"]["peak_ram_bytes"],
                "memory_method": row["memory"]["method"],
                "counting_exclusions": ", ".join(row["counting_exclusions"]),
                "settings_mismatch": mismatch_text,
            }
        )
        flat.update({
            "sustained_target_s": record.sustained.target_duration_s if record.sustained else None,
            "sustained_actual_s": record.sustained.actual_duration_s if record.sustained else None,
            "sustained_stop_reason": record.sustained.stop_reason if record.sustained else None,
            "inference_count": len(record.timings.durations_s),
            "completed_passes": record.sustained.completed_passes if record.sustained else None,
            "end_to_end_latency_change_fraction": (
                record.sustained.latency_change_fraction if record.sustained else None
            ),
        })
        compression = record.config.model.compression
        details = compression.details
        flat.update({
            "kernel_support_method": compression.kernel_support_method,
            "precision_scope": details.precision_scope if details else "FP32 baseline",
            "target_elements": details.target_elements if details else None,
            "total_weight_elements": details.total_weight_elements if details else None,
            "zeros_after": details.zeros_after if details else None,
            "masked_elements": details.masked_elements if details else None,
            "calibration_manifest_sha256": (
                details.calibration_manifest.digest()
                if details and details.calibration_manifest else None
            ),
        })
        flat_rows.append(flat)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(flat_rows)
    title = "Pipeline validation; synthetic power/energy estimates are not device measurements"
    generic = any(record.schema_version == 7 for record in records)
    if generic:
        title = "CPU classification baseline; power/energy unavailable"
    summary_columns = [
        "Variant",
        "Runtime",
        "Top-1",
        "Latency mean / p95 (ms)",
        "Sampled peak RSS (MiB)",
        "Power (W)",
        "Energy / inference (J)",
        "Parameters",
        "Partial FLOPs",
        "Sparsity / kernels",
    ]
    markdown = [
        f"# {title}",
        "",
        f"Settings mismatch: {mismatch_text}",
        "",
        "| " + " | ".join(summary_columns) + " |",
        "| " + " | ".join(["---"] * len(summary_columns)) + " |",
    ]

    def display(value, *, digits: int = 4):
        return "unavailable" if value is None else f"{value:.{digits}g}"

    for row in flat_rows:
        average = row["per_inference_j"]
        energy_label = "measured"
        if average is None:
            average, energy_label = row["per_inference_estimate_j"], "estimate"
        power_label = "measured" if row["power_measured"] else "estimate"
        if average is None:
            energy_label = "unavailable"
        if row["power_w"] is None:
            power_label = "unavailable"
        values = [
            row["variant"],
            row["runtime"],
            display(row["quality"]),
            f"{display(row['latency_mean_ms'])} / {display(row['latency_p95_ms'])}",
            display(row["ram_peak_bytes"] / 2**20 if row["ram_peak_bytes"] is not None else None),
            f"{display(row['power_w'])} ({power_label})",
            f"{display(average)} ({energy_label})",
            display(row["parameters"], digits=8),
            display(row["flops"], digits=8),
            row["sparsity_label"],
        ]
        markdown.append("| " + " | ".join(str(value).replace("|", "/") for value in values) + " |")
    markdown.extend(
        [
            "",
            "Full metrics and provenance fields are in report.csv and metrics.json.",
            "RSS includes libraries, inputs and runtime; sampling can miss short peaks.",
            "",
        ]
    )
    for row in flat_rows:
        markdown.append(
            f"- {row['variant']}: {row['counting_method']}; excluded: "
            f"{row['counting_exclusions']}. Memory: {row['memory_method']}. "
            f"Energy method: {row['energy_method']}."
        )
    if any(record.config.model.compression.details is not None for record in records):
        markdown.extend([
            "", "## Compression coverage", "",
            "Dense masked weights retain nominal parameters/FLOPs and dense storage/execution.",
            "INT4 is weight-only and partial; observed quantized operators do not imply all layers",
            "use low precision. CPU results do not establish Jetson speed or energy savings.", "",
            "| Variant | Artifact (MiB) | Target / candidate elements | Scope | "
            "CPU events / declaration |",
            "| --- | --- | --- | --- | --- |",
        ])
        sparsity_notes = []
        for record, row in zip(records, flat_rows):
            details = record.config.model.compression.details
            if details is None:
                continue
            size = record.memory.model_file_bytes
            evidence = details.kernel_evidence
            support = (
                json.dumps(evidence.operator_counts, sort_keys=True) if evidence else
                record.config.model.compression.kernel_support_method
            )
            markdown.append(
                f"| {row['variant']} | {display(size / 2**20 if size is not None else None)} | "
                f"{details.target_elements} / {details.total_weight_elements} | "
                f"{details.precision_scope} | {support} |"
            )
            if details.zeros_after is not None:
                sparsity_notes.extend([
                    "", f"{row['variant']}: {details.zeros_after} actual zeros / "
                    f"{details.target_elements} target weight entries; "
                    f"{details.masked_elements} masked entries. Bias retained.", "",
                ])
        markdown.extend(sparsity_notes)
        markdown.extend([
            "", "Compression lineage and raw profile identities are in compression.json.", "",
        ])
    if any(record.sustained is not None for record in records):
        markdown.extend([
            "", "## Sustained CPU profiling", "",
            "Quality repeats the same verified subset; repeated inputs are not independent data.",
            "Latency change describes end-to-end CPU timings; thermal cause is unknown.", "",
        ])
        for record in records:
            summary = record.sustained
            if summary is None:
                continue
            markdown.extend([
                f"- {record.config.model.id}: target {summary.target_duration_s:g} s; "
                f"actual {summary.actual_duration_s:.4g} s; {summary.inference_count} inferences "
                f"in {summary.completed_passes} complete passes; stop: {summary.stop_reason}; "
                f"first-to-last end-to-end mean change {summary.latency_change_fraction:+.2%}.",
                "",
                "| Window offset (s) | Inferences | End-to-end mean / p95 (ms) |",
                "| --- | --- | --- |",
            ])
            for window in summary.windows:
                markdown.append(
                    f"| {window.start_offset_s:.4g}–{window.end_offset_s:.4g} | "
                    f"{window.inference_count} | {window.mean_s * 1000:.4g} / "
                    f"{window.p95_s * 1000:.4g} |"
                )
            markdown.append("")
    reports = {
        "report.csv": output.getvalue().encode(),
        "report.md": ("\n".join(markdown) + "\n").encode(),
        "comparison.json": json.dumps(
            {
                "rows": to_dict(rows),
                "run_ids": [record.run_id for record in records],
                "settings_mismatch": mismatch,
                "purpose": "cpu_classification_baseline" if generic else "pipeline_validation",
            },
            indent=2,
        ).encode(),
    }
    for kind in ("latency", "energy"):
        figure = Figure(figsize=(9, 6))
        canvas = FigureCanvasAgg(figure)
        axis = figure.add_subplot(111)
        points = []
        for record, row in zip(records, rows):
            if kind == "latency":
                cost, label = row["latency"]["mean_s"] * 1000, "measured latency (ms)"
                if not row["latency"]["measured"]:
                    label = "synthetic latency (ms)"
            else:
                cost = row["per_inference_j"]
                label = "measured energy (J / inference)"
                if cost is None:
                    cost = row["per_inference_estimate_j"]
                    label = "synthetic energy estimate (J / inference)"
            if cost is None or row["quality"] is None:
                continue
            points.append((cost, row["quality"], label))
            axis.scatter(
                cost, row["quality"], label=f"{row['variant']} / {record.config.model.runtime}"
            )
        if points:
            # Separate measured/estimated coordinates into independent fronts.
            for provenance in sorted({point[2] for point in points}):
                subset = [(x, y) for x, y, label in points if label == provenance]
                front = pareto_indices([x for x, _ in subset], [y for _, y in subset])
                ordered = sorted(subset[index] for index in front)
                axis.plot([x for x, _ in ordered], [y for _, y in ordered], linestyle="--")
            axis.set_xlabel(" / ".join(sorted({point[2] for point in points})))
            axis.legend()
        else:
            axis.text(
                0.5, 0.5, "No compatible available metrics", ha="center", transform=axis.transAxes
            )
        axis.set_ylabel(
            "top-1 accuracy (full classifier output)"
            if any(r.schema_version == 7 for r in records)
            else "top-1 accuracy (full ImageNet-1K output)"
        )
        axis.set_ylim(0, 1.05)
        axis.set_title(title if generic else (
            "Pipeline validation — SYNTHETIC ENERGY, no measured energy savings"
        ))
        if mismatch:
            figure.text(0.02, 0.01, "Settings mismatch: " + mismatch_text, fontsize=6, wrap=True)
        figure.tight_layout(rect=(0, 0.15 if mismatch else 0, 1, 1))
        png = io.BytesIO()
        canvas.print_png(
            png, metadata={"Description": title + "; Settings mismatch: " + mismatch_text}
        )
        reports[f"plots/quality_vs_{kind}.png"] = png.getvalue()
        figure.clear()
    return reports
