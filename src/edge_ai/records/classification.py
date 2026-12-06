"""Schema-7 generic CPU classification evidence, independent of applications."""

from dataclasses import dataclass
from math import isclose

from edge_ai.datasets.classification import ClassificationManifest
from edge_ai.utils.artifacts import validate_digest
from edge_ai.utils.serialization import from_dict, validate_types


@dataclass(frozen=True)
class ClassificationTrace:
    logits: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        validate_types(self)
        if not self.logits:
            raise ValueError("classification evidence requires logits")


def validate_classification(record) -> None:
    config = record.config
    manifest = from_dict(ClassificationManifest, record.dataset_manifest)
    if record.classification is None or config.model.runtime not in ("pytorch", "onnxruntime"):
        raise ValueError("schema 7 requires CPU classification evidence")
    if (config.adaptive is not None or config.workload.conditions
            or config.protocol.sustained_duration_s is not None):
        raise ValueError("schema 7 covers ordinary classification only")
    if config.artifact is None or config.execution is None:
        raise ValueError("classification requires artifact and execution provenance")
    validate_digest(config.model.weights_digest)
    compression = config.model.compression
    details = compression.details
    if details is None:
        if config.model.precision != "fp32" or compression.method != "none":
            raise ValueError("transformed classification requires compression details")
    else:
        if (details.recipe.method != "int8" or config.model.precision != "int8"
                or config.model.runtime != "onnxruntime"):
            raise ValueError("schema 7 supports FP32 or evidenced ONNX INT8 only")
        details.validate_evaluation(manifest)
        evidence = details.kernel_evidence
        if (details.source_artifact.checkpoint_sha256 != config.model.weights_digest
                or config.artifact.export_metadata.get("compression_details") is None
                or evidence.artifact_sha256 != config.artifact.sha256
                or evidence.device_name != record.device.name
                or evidence.runtime_version != record.provenance.runtime_versions.get(
                    "onnxruntime"
                )):
            raise ValueError("classification compression lineage/kernel evidence mismatch")
        from edge_ai.utils.serialization import to_dict

        if config.artifact.export_metadata["compression_details"] != to_dict(details):
            raise ValueError("classification artifact compression details differ")
    if (config.workload.preprocessing is not None or config.workload.batch_size != 1
            or config.workload.resolution != manifest.transform.size
            or config.workload.manifest_sha256 != manifest.digest()
            or config.workload.source_id != manifest.source_manifest_path
            or config.workload.split != manifest.split or config.seed != manifest.seed):
        raise ValueError("classification input identity/settings mismatch")
    if config.model.task != "classification" or config.workload.source != "dataset":
        raise ValueError("schema 7 requires a classification dataset")
    if (not record.timings.measured or record.end_to_end_timings is None
            or not record.end_to_end_timings.measured or not record.memory.measured
            or not record.memory.rss_bytes):
        raise ValueError("classification requires measured CPU timing and sampled RSS")
    if any(item is not None for item in (
        config.power, record.power_trace, record.idle_power_trace, record.energy,
    )):
        raise ValueError("schema 7 leaves power/energy unavailable until separately supported")
    logits = record.classification.logits
    if (len(logits) != len(manifest.samples)
            or config.protocol.iterations != len(logits) or config.protocol.repetitions != 1
            or any(len(row) != len(manifest.class_names) for row in logits)):
        raise ValueError("classification trace/input/protocol sizes differ")
    correct = sum(
        max(range(len(row)), key=row.__getitem__) == sample.label
        for row, sample in zip(logits, manifest.samples)
    )
    if (record.quality_metric != "top1_accuracy" or record.quality is None
            or not isclose(record.quality, correct / len(logits), rel_tol=0, abs_tol=1e-12)):
        raise ValueError("classification quality disagrees with logits and labels")
