"""Explicit compression quality gates and immutable, verifiable CPU summaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from edge_ai.compression.verification import observed_quantized_operators, write_json
from edge_ai.records.schema import RunRecord
from edge_ai.records.store import ResultStore, new_run_id
from edge_ai.reporting.comparison import baseline_changes, comparison_rows
from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import Provenance, capture_provenance
from edge_ai.utils.serialization import from_dict, positive, safe_name, to_dict, validate_types


@dataclass(frozen=True)
class QualityPolicy:
    max_drop_pp: float
    metric: Literal["top1_accuracy"] = "top1_accuracy"
    evaluation_role: Literal["development", "held_out"] = "development"

    def __post_init__(self) -> None:
        validate_types(self)
        positive(self.max_drop_pp, "maximum quality drop", zero=True)
        if self.max_drop_pp > 100:
            raise ValueError("maximum quality drop must be at most 100 percentage points")


@dataclass(frozen=True)
class QualityAssessment:
    baseline_id: str
    run_id: str
    policy: QualityPolicy
    baseline_quality: float
    quality: float

    def __post_init__(self) -> None:
        validate_types(self)
        for value in (self.baseline_id, self.run_id):
            safe_name(value, "assessment run id")
        if self.baseline_id == self.run_id:
            raise ValueError("assessment requires distinct baseline and variant")
        for value in (self.baseline_quality, self.quality):
            positive(value, "accuracy", zero=True)
            if value > 1:
                raise ValueError("accuracy must be in [0, 1]")

    @property
    def drop_pp(self) -> float:
        # Compare decimal accuracy values without 0.8 - 0.78 exceeding 2 pp
        # through binary subtraction. No tolerance can turn a real failure into a pass.
        return float((Decimal(str(self.baseline_quality)) - Decimal(str(self.quality))) * 100)

    @property
    def passed(self) -> bool:
        return (Decimal(str(self.baseline_quality)) - Decimal(str(self.quality))) * 100 <= (
            Decimal(str(self.policy.max_drop_pp))
        )


def assess_quality(
    baseline: RunRecord, variant: RunRecord, policy: QualityPolicy,
) -> QualityAssessment:
    """Require matching FP32 lineage, data and settings; no mismatch override."""
    from_dict(QualityPolicy, to_dict(policy))
    comparison_rows([baseline, variant])
    base_model, model = baseline.config.model, variant.config.model
    details = model.compression.details
    if (
        baseline.schema_version not in (2, 3)
        or base_model.precision != "fp32"
        or base_model.compression.method != "none"
        or baseline.config.baseline_id is not None
        or variant.schema_version != 4
        or details is None
    ):
        raise ValueError("assessment requires an original FP32 baseline and derived CPU run")
    if (
        variant.config.baseline_id != baseline.run_id
        or set(variant.config.changed_components) != {"compression"}
        or baseline_changes(baseline, variant) != {"compression"}
        or details.source_artifact != baseline.config.artifact
    ):
        raise ValueError("quality assessment baseline lineage differs")
    if (
        baseline.dataset_manifest is None
        or baseline.dataset_manifest != variant.dataset_manifest
        or baseline.config.seed != variant.config.seed
        or baseline.config.workload != variant.config.workload
        or baseline.config.power != variant.config.power
        or baseline.provenance.runtime_versions != variant.provenance.runtime_versions
    ):
        raise ValueError("assessment requires identical data, seed, power and runtime versions")
    if any(record.quality_metric != policy.metric or record.quality is None for record in (
        baseline, variant,
    )):
        raise ValueError("missing or incompatible quality metric")
    if any(record.memory.model_file_bytes is None for record in (baseline, variant)):
        raise ValueError("quality assessment requires artifact size observations")
    return QualityAssessment(
        baseline.run_id, variant.run_id, policy, baseline.quality, variant.quality,
    )


def assess_compression(records: list[RunRecord], policy: QualityPolicy) -> list[dict]:
    """Assess all derived runs against exactly one baseline per runtime."""
    if len({record.run_id for record in records}) != len(records):
        raise ValueError("quality assessment contains duplicate run ids")
    baselines = {}
    for record in records:
        record.validate()
        if record.config.model.compression.details is None:
            runtime = record.config.model.runtime
            if runtime in baselines:
                raise ValueError("quality assessment requires one baseline per runtime")
            baselines[runtime] = record
    rows, used = [], set()
    for record in records:
        model = record.config.model
        if model.compression.details is None:
            continue
        baseline = baselines.get(model.runtime)
        if baseline is None:
            raise ValueError("missing matching-runtime FP32 baseline")
        assessment = assess_quality(baseline, record, policy)
        base_row, row = comparison_rows([baseline, record])
        row.update(
            runtime=model.runtime,
            assessment=to_dict(assessment),
            quality_drop_pp=assessment.drop_pp,
            quality_passed=assessment.passed,
            file_bytes_saved=base_row["model_file_bytes"] - row["model_file_bytes"],
            model_mean_s_saved=base_row["latency"]["mean_s"] - row["latency"]["mean_s"],
            cpu_latency_observation_only=True,
            evaluation_role=policy.evaluation_role,
        )
        rows.append(row)
        used.add(model.runtime)
    if not rows or used != set(baselines):
        raise ValueError("quality assessment requires variants for every baseline")
    return to_dict(rows)


def _stored_inputs(store: ResultStore, paths: list[Path]) -> tuple[list[RunRecord], list[dict]]:
    records, identities = [], []
    for path in paths:
        path = path.resolve(strict=True)
        private_path = path.is_relative_to(store._root("private"))
        for name in ("metrics.json", "complete.json"):
            workspace_file(
                store.workspace, (path / name).relative_to(store.workspace).as_posix(),
                private=private_path,
            )
        record = store.read(path)
        if record.config.artifact is None or record.dataset_manifest is None:
            raise ValueError("quality assessment requires stored CPU artifact and dataset evidence")
        private = record.config.workload.privacy == "private"
        # Do not let manually altered public records introduce private lineage.
        sources = [record.config.workload.source_id, record.config.artifact.path]
        sources.extend(item["path"] for item in record.dataset_manifest["samples"])
        details = record.config.model.compression.details
        if details is not None:
            sources.append(details.source_artifact.path)
            if details.calibration_manifest is not None:
                sources.extend(s.path for s in details.calibration_manifest.samples)
            if details.kernel_evidence is not None:
                sources.append(details.kernel_evidence.profile_path)
        if not private and any(
            (store.workspace / source).resolve().is_relative_to(
                (store.workspace / "private").resolve()
            ) for source in sources
        ):
            raise ValueError("public quality assessment contains private source lineage")
        if details is not None and details.kernel_evidence is not None:
            evidence = details.kernel_evidence
            profile_path = workspace_file(
                store.workspace,
                (path / "traces/compression_kernel_profile.json").relative_to(
                    store.workspace
                ).as_posix(),
                private=private,
            )
            profile = profile_path.read_bytes()
            if (
                hashlib.sha256(profile).hexdigest() != evidence.profile_sha256
                or observed_quantized_operators(profile) != evidence.operator_counts
            ):
                raise ValueError("stored kernel profile differs from evidence")
        records.append(record)
        identities.append({
            "path": path.relative_to(store.workspace).as_posix(),
            "run_id": record.run_id,
            "metrics_sha256": sha256_file(path / "metrics.json"),
            "complete_sha256": sha256_file(path / "complete.json"),
            "artifact_sha256": record.config.artifact.sha256,
            "manifest_sha256": record.config.workload.manifest_sha256,
        })
    return records, identities


def _markdown(rows: list[dict], policy: QualityPolicy) -> str:
    lines = [
        "# CPU compression quality assessment", "",
        f"Maximum accuracy drop: {policy.max_drop_pp:g} percentage points. "
        f"Data role: {policy.evaluation_role}.", "",
        "A quality pass applies only to these inputs and this policy. "
        "CPU latency differences are descriptive, not established speedups. "
        "Energy estimates are not measured energy savings.", "",
        "| Variant / runtime | Accuracy | Drop pp | Quality | Bytes (saved) | "
        "Mean / p95 ms | Peak RAM | "
        "Parameters / FLOPs | Target / candidate elements | Kernel support |",
        "| --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        details = row["compression_details"]
        latency = row["latency"]
        support = {True: "yes", False: "no", None: "unknown"}[row["kernel_support"]]
        lines.append(
            f"| {row['variant']} / {row['runtime']} | {row['quality']:.4f} | "
            f"{row['quality_drop_pp']:.4f} | {'PASS' if row['quality_passed'] else 'FAIL'} | "
            f"{row['model_file_bytes']} ({row['file_bytes_saved']:+d}) | "
            f"{latency['mean_s'] * 1000:.3f} / "
            f"{latency['p95_s'] * 1000:.3f} | {row['memory']['peak_ram_bytes']} | "
            f"{row['parameters']} / {row['flops']} | "
            f"{details['target_elements']} / {details['total_weight_elements']} | {support} |"
        )
    lines.extend(["", "## Execution scope", ""])
    for row in rows:
        details = row["compression_details"]
        lines.append(f"- {row['variant']}: {details['precision_scope']}; {row['sparsity_label']}.")
    lines.extend([
        "", "All pruning variants here retain dense shapes and nominal dense counts; "
        "no channels are physically removed and no sparse acceleration is enabled.",
        "Raw comparison metrics, baselines, policy and hashed source identities are in "
        "`assessment.json`. Each source run retains its power/energy provenance.", "",
    ])
    return "\n".join(lines)


def write_quality_report(workspace: Path, paths: list[Path], policy: QualityPolicy) -> Path:
    """Publish a new summary only after every source run completed and validated."""
    store = ResultStore(workspace)
    records, identities = _stored_inputs(store, paths)
    rows = assess_compression(records, policy)
    if len({(r.config.experiment, r.config.workload.privacy) for r in records}) != 1:
        raise ValueError("quality report requires one experiment and privacy classification")
    config = records[0].config
    # Reuse the store's checked public/private routing, including symlink guards.
    parent = store._root(config.workload.privacy) / config.experiment
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(store._root(config.workload.privacy)):
        raise ValueError("quality report parent escapes result root")
    destination = parent / new_run_id(policy)
    destination.mkdir(exist_ok=False)
    write_json(destination / "incomplete.json", {"status": "incomplete"})
    write_json(destination / "assessment.json", {
        "schema_version": 1,
        "policy": to_dict(policy),
        "provenance": to_dict(capture_provenance(store.workspace)),
        "runs": identities,
        "rows": rows,
    })
    with (destination / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_markdown(rows, policy))
    write_json(destination / "complete.json", {
        "status": "complete", "kind": "compression_quality_assessment",
        "assessment_sha256": sha256_file(destination / "assessment.json"),
        "report_sha256": sha256_file(destination / "report.md"),
    })
    return destination


def read_quality_report(workspace: Path, path: Path) -> dict:
    """Recheck hashes and recompute decisions; never trust a persisted PASS flag."""
    store = ResultStore(workspace)
    path = path.resolve(strict=True)
    private = path.is_relative_to(store._root("private"))
    if not path.is_relative_to(store._root("private" if private else "public")):
        raise ValueError("quality report is outside result store")
    marker = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    expected = {
        "status": "complete", "kind": "compression_quality_assessment",
        "assessment_sha256": sha256_file(path / "assessment.json"),
        "report_sha256": sha256_file(path / "report.md"),
    }
    if marker != expected:
        raise ValueError("quality report is incomplete or its hashes differ")
    data = json.loads((path / "assessment.json").read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise ValueError("unsupported assessment schema")
    policy = from_dict(QualityPolicy, data["policy"])
    from_dict(Provenance, data["provenance"])
    paths = [workspace_file(store.workspace, item["path"] + "/metrics.json", private=private).parent
             for item in data["runs"]]
    records, identities = _stored_inputs(store, paths)
    if (
        identities != data["runs"]
        or assess_compression(records, policy) != data["rows"]
        or any(r.config.workload.privacy != ("private" if private else "public") for r in records)
        or len({r.config.experiment for r in records}) != 1
        or records[0].config.experiment != path.parent.name
    ):
        raise ValueError("quality report differs from source evidence or policy")
    # The marker verifies the stored presentation. Renderer changes must not
    # invalidate earlier reports whose structured decisions still verify.
    return data
