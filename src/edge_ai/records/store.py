"""Exclusive result directories and private routing. Existing runs are immutable."""

from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from edge_ai.records.schema import RunRecord
from edge_ai.utils.artifacts import workspace_file
from edge_ai.utils.serialization import from_dict, safe_name, to_dict


def new_run_id(config: object) -> str:
    encoded = json.dumps(to_dict(config), sort_keys=True, allow_nan=False).encode()
    digest = hashlib.sha256(encoded + secrets.token_bytes(16)).hexdigest()[:10]
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{digest}"


def _json(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(to_dict(data), stream, indent=2, allow_nan=False)
        stream.write("\n")


class ResultStore:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve(strict=True)

    def _root(self, privacy: str) -> Path:
        public = (self.workspace / "results").resolve()
        private = (self.workspace / "private").resolve()
        private_results = (self.workspace / "private" / "results").resolve()
        if not all(
            path.is_relative_to(self.workspace)
            for path in (
                public,
                private,
                private_results,
            )
        ):
            raise ValueError("result root escapes workspace")
        if public.is_relative_to(private) or private.is_relative_to(public):
            raise ValueError("public and private result trees must not overlap")
        if not private_results.is_relative_to(private):
            raise ValueError("private result root escapes private/")
        return private_results if privacy == "private" else public

    def write(self, record: RunRecord, *, reports: dict[str, bytes] | None = None) -> Path:
        import yaml

        record.validate()
        reports = reports or {}
        allowed_reports = {
            "report.md",
            "report.csv",
            "comparison.json",
            "plots/quality_vs_latency.png",
            "plots/quality_vs_energy.png",
        }
        if set(reports) - allowed_reports or any(
            type(value) is not bytes for value in reports.values()
        ):
            raise ValueError("unsupported report artifact name or content")
        if sum(len(value) for value in reports.values()) > 50 * 1024 * 1024:
            raise ValueError("report artifacts exceed size limit")
        if record.schema_version in (2, 3, 4, 5, 6, 7) and set(reports) != allowed_reports:
            raise ValueError("schema version 2/3/4/5/6/7 requires complete reports before storage")
        safe_name(record.config.experiment, "experiment")
        root = self._root(record.config.workload.privacy)
        private_root = (self.workspace / "private").resolve()
        sources = [record.config.workload.source_id]
        if record.config.artifact is not None:
            sources.append(record.config.artifact.path)
        if record.dataset_manifest is not None:
            sources.extend(item["path"] for item in record.dataset_manifest["samples"])
            if record.schema_version == 7:
                sources.append(record.dataset_manifest["source_manifest_path"])
        if record.config.adaptive is not None:
            for binding in record.config.adaptive.catalog:
                if binding.artifact is not None:
                    sources.append(binding.artifact.path)
        details = record.config.model.compression.details
        kernel_profile = None
        if details is not None:
            sources.append(details.source_artifact.path)
            if details.calibration_manifest is not None:
                sources.extend(sample.path for sample in details.calibration_manifest.samples)
                if hasattr(details.calibration_manifest, "source_manifest_path"):
                    sources.append(details.calibration_manifest.source_manifest_path)
            if details.kernel_evidence is not None:
                sources.append(details.kernel_evidence.profile_path)
        if record.config.workload.privacy != "private" and any(
            (self.workspace / source).resolve().is_relative_to(private_root) for source in sources
        ):
            raise ValueError("private source cannot be written to public results")
        if details is not None and details.kernel_evidence is not None:
            from edge_ai.compression.verification import observed_quantized_operators

            evidence = details.kernel_evidence
            profile_path = workspace_file(
                self.workspace, evidence.profile_path,
                private=record.config.workload.privacy == "private",
            )
            if profile_path.stat().st_size > 50 * 1024 * 1024:
                raise ValueError("kernel profile exceeds storage size limit")
            kernel_profile = profile_path.read_bytes()
            if hashlib.sha256(kernel_profile).hexdigest() != evidence.profile_sha256 or (
                observed_quantized_operators(kernel_profile) != evidence.operator_counts
            ):
                raise ValueError("kernel profile differs from declared evidence")
        parent = root / record.config.experiment
        parent.mkdir(parents=True, exist_ok=True)
        if not parent.resolve().is_relative_to(root):
            raise ValueError("experiment directory escapes the result root")
        run = parent / record.run_id
        run.mkdir(exist_ok=False)
        _json(
            run / "incomplete.json",
            {"status": "incomplete", "schema_version": record.schema_version},
        )
        # Keep the reservation and incomplete marker on failure; never retry into it.
        (run / "traces").mkdir()
        (run / "plots").mkdir()
        with (run / "config.yaml").open("x", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(to_dict(record.config), stream, sort_keys=True)
        _json(run / "device.json", record.device)
        _json(run / "traces" / "timings.json", record.timings)
        if record.end_to_end_timings is not None:
            _json(run / "traces" / "end_to_end_timings.json", record.end_to_end_timings)
        if record.power_trace is not None:
            _json(run / "traces" / "power.json", record.power_trace)
        if record.idle_power_trace is not None:
            _json(run / "traces" / "idle_power.json", record.idle_power_trace)
        if record.sustained is not None:
            _json(run / "traces" / "sustained.json", record.sustained)
        if record.adaptive is not None:
            _json(run / "traces" / "adaptive.json", record.adaptive)
        if details is not None:
            _json(run / "compression.json", details)
        if kernel_profile is not None:
            with (run / "traces" / "compression_kernel_profile.json").open("xb") as stream:
                stream.write(kernel_profile)
        if record.memory.rss_bytes:
            _json(run / "traces" / "memory.json", record.memory)
        _json(run / "metrics.json", record)
        for relative, content in reports.items():
            with (run / relative).open("xb") as stream:
                stream.write(content)
        _json(
            run / "complete.json", {"status": "complete", "schema_version": record.schema_version}
        )
        # Both markers remain: complete.json supersedes the reservation marker.
        return run

    def read(self, run: Path) -> RunRecord:
        run = run.resolve(strict=True)
        allowed = [self._root("public"), self._root("private")]
        if not any(run.is_relative_to(root) for root in allowed):
            raise ValueError("run is outside this result store")
        if not (run / "complete.json").is_file():
            raise ValueError("incomplete run cannot be read as a completed result")
        with (run / "complete.json").open(encoding="utf-8") as stream:
            marker = json.load(stream)
        if (
            not isinstance(marker, dict)
            or type(marker.get("schema_version")) is not int
            or marker
            not in [{"status": "complete", "schema_version": version}
                    for version in (1, 2, 3, 4, 5, 6, 7)]
        ):
            raise ValueError("invalid completion marker")
        with (run / "metrics.json").open(encoding="utf-8") as stream:
            record = from_dict(RunRecord, json.load(stream))
        if marker["schema_version"] != record.schema_version:
            raise ValueError("completion marker version differs from record")
        if run.name != record.run_id or run.parent.name != record.config.experiment:
            raise ValueError("record identity differs from its directory")
        expected = self._root(record.config.workload.privacy)
        if not run.is_relative_to(expected):
            raise ValueError("stored privacy classification differs from its result tree")
        if record.schema_version == 7 and record.config.workload.privacy != "private":
            sources = [record.config.workload.source_id, record.config.artifact.path]
            sources.extend(item["path"] for item in record.dataset_manifest["samples"])
            details = record.config.model.compression.details
            if details is not None:
                sources.append(details.source_artifact.path)
                sources.append(details.kernel_evidence.profile_path)
                calibration = details.calibration_manifest
                sources.extend(s.path for s in calibration.samples)
                sources.append(calibration.source_manifest_path)
            if any((self.workspace / source).resolve().is_relative_to(
                (self.workspace / "private").resolve()
            ) for source in sources):
                raise ValueError("private classification data/artifact cannot be read as public")
        if record.config.adaptive is not None and record.config.workload.privacy != "private":
            sources = [record.config.workload.source_id]
            sources.extend(item["path"] for item in record.dataset_manifest["samples"])
            sources.extend(b.artifact.path for b in record.config.adaptive.catalog if b.artifact)
            if any((self.workspace / source).resolve().is_relative_to(
                (self.workspace / "private").resolve()
            ) for source in sources):
                raise ValueError("private catalog/data cannot be read as public adaptive results")
        if record.adaptive is not None:
            from edge_ai.records.adaptive import AdaptiveTrace

            stored = from_dict(AdaptiveTrace, json.loads(
                (run / "traces" / "adaptive.json").read_text(encoding="utf-8")
            ))
            if stored != record.adaptive:
                raise ValueError("stored adaptive trace differs from validated record")
        return record
