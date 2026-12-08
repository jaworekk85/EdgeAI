"""Read-only confidence/calibration diagnostics on stored logits; no threshold fitting."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.roi_inputs import require_same_targets
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

CUTS = (0.5, 0.7, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999, 0.99999)


def distribution(values: list[float]) -> dict:
    values = sorted(values)

    def quantile(q):
        pos = (len(values) - 1) * q
        lo = int(pos)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)

    return {
        "count": len(values),
        "min": values[0] if values else None,
        "p10": quantile(0.1) if values else None,
        "median": quantile(0.5) if values else None,
        "p90": quantile(0.9) if values else None,
        "max": values[-1] if values else None,
        "at_least_0_99": sum(v >= 0.99 for v in values),
        "at_least_0_999": sum(v >= 0.999 for v in values),
    }


def calibration(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("nonempty predictions required")
    free_bins, confidence_bins = defaultdict(list), defaultdict(list)
    losses, brier = [], []
    for r in rows:
        p = r["free_score"]
        if (
            not math.isfinite(p)
            or not 0 <= p <= 1
            or type(r["label"]) is not int
            or r["label"] not in (0, 1)
        ):
            raise ValueError("finite binary predictions required")
        margin = r["logits"][0] - r["logits"][1]
        if not math.isfinite(margin):
            raise ValueError("finite binary logits required")
        expected = (
            1 / (1 + math.exp(-margin))
            if margin >= 0
            else math.exp(margin) / (1 + math.exp(margin))
        )
        if abs(p - expected) > 1e-12 or r["argmax"] != (0 if margin >= 0 else 1):
            raise ValueError("stored score/argmax differs from binary logits")
        y = int(r["label"] == 0)
        # Stable softplus cross entropy, even when stored softmax rounds to 0/1.
        losses.append(max(margin, 0) - y * margin + math.log1p(math.exp(-abs(margin))))
        brier.append((p - y) ** 2)
        free_bins[min(9, int(p * 10))].append((p, y))
        confidence = max(p, 1 - p)
        confidence_bins[min(9, int(confidence * 10))].append(
            (confidence, int(r["argmax"] == r["label"]))
        )

    def summarise(bins):
        return [
            {
                "bin": i,
                "count": len(values),
                "mean_score": sum(v[0] for v in values) / len(values),
                "observed_fraction": sum(v[1] for v in values) / len(values),
            }
            for i, values in sorted(bins.items())
        ]

    free, top = summarise(free_bins), summarise(confidence_bins)

    def ece(bins):
        return sum(b["count"] * abs(b["mean_score"] - b["observed_fraction"]) for b in bins) / len(
            rows
        )

    return {
        "count": len(rows),
        "binary_brier": sum(brier) / len(rows),
        "nll": sum(losses) / len(rows),
        "free_class_ece_10": ece(free),
        "top_label_ece_10": ece(top),
        "free_class_reliability": free,
        "top_label_reliability": top,
    }


def threshold_grid(rows: list[dict]) -> list[dict]:
    labels = [r["label"] for r in rows]
    result = []
    for cut in CUTS:
        predictions = [0 if r["free_score"] >= cut else 1 for r in rows]
        metrics = occupancy_metrics(labels, predictions)
        result.append({"threshold": cut, "predicted_free": predictions.count(0), **metrics})
    return result


def confidence_groups(rows: list[dict], threshold: float) -> dict:
    correct = [max(r["free_score"], 1 - r["free_score"]) for r in rows if r["argmax"] == r["label"]]
    wrong = [max(r["free_score"], 1 - r["free_score"]) for r in rows if r["argmax"] != r["label"]]
    return {
        "argmax_correct": distribution(correct),
        "argmax_wrong": distribution(wrong),
        "operating_true_free": distribution(
            [r["free_score"] for r in rows if r["label"] == 0 and r["free_score"] >= threshold]
        ),
        "operating_false_free": distribution(
            [r["free_score"] for r in rows if r["label"] == 1 and r["free_score"] >= threshold]
        ),
    }


def render(output: Path, panels: dict, rows_by_panel: dict, thresholds: dict) -> list[str]:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    cameras = ("UFPR04", "UFPR05", "PUCPR")
    names = ("baseline", "targeted")
    files = []

    def save(figure, name):
        figure.tight_layout()
        for suffix in ("png", "svg"):
            path = output / f"{name}.{suffix}"
            with path.open("xb") as stream:
                figure.savefig(stream, format=suffix, dpi=150)
            files.append(path.name)

    figure = Figure(figsize=(13, 7))
    FigureCanvasAgg(figure)
    for y, name in enumerate(names):
        for x, camera in enumerate(cameras):
            ax = figure.add_subplot(2, 3, y * 3 + x + 1)
            rows = rows_by_panel[name, camera]
            for correct, color, label in (
                (True, "#2477b3", "correct"),
                (False, "#c54b37", "wrong"),
            ):
                values = np.sort(
                    [
                        abs(r["logits"][0] - r["logits"][1])
                        for r in rows
                        if (r["argmax"] == r["label"]) == correct
                    ]
                )
                if len(values):
                    ax.step(
                        values,
                        1 - np.arange(len(values)) / len(values),
                        where="post",
                        color=color,
                        label=f"{label}, n={len(values)}",
                    )
            ticks = (0, math.log(9), math.log(99), math.log(999), math.log(9999), math.log(999999))
            ax.set_xticks(ticks, (".5", ".9", ".99", ".999", ".9999", ".999999"), rotation=35)
            ax.set_xlim(0, 16)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{name}: {camera}")
            ax.set_xlabel("Argmax softmax confidence (logit scale)")
            ax.set_ylabel("Fraction with confidence >= x")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    save(figure, "confidence_distributions")
    figure = Figure(figsize=(13, 4.2))
    FigureCanvasAgg(figure)
    for x, camera in enumerate(cameras):
        ax = figure.add_subplot(1, 3, x + 1)
        for name, color in (("baseline", "#2477b3"), ("targeted", "#26945a")):
            panel = panels[name][camera]
            valid = [
                r
                for r in panel["threshold_grid"]
                if r["error_fraction_among_predicted_free"] is not None
            ]
            ax.plot(
                [r["recall_free"] * 100 for r in valid],
                [r["error_fraction_among_predicted_free"] * 100 for r in valid],
                ".-",
                color=color,
                label=name,
            )
            m = panel["frozen_operating_point"]
            ax.scatter(
                m["recall_free"] * 100,
                m["error_fraction_among_predicted_free"] * 100,
                marker="s",
                color=color,
                s=55,
            )
            at99 = next(r for r in valid if r["threshold"] == 0.99)
            ax.scatter(
                at99["recall_free"] * 100,
                at99["error_fraction_among_predicted_free"] * 100,
                marker="^",
                color=color,
                s=65,
            )
        ax.axhline(1, color="#c54b37", linestyle="--", label="working 1% target")
        ax.set_title(camera)
        ax.set_xlim(0, 101)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("True free recall (%)")
        ax.set_ylabel("Error among indicated free (%)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    figure.suptitle("Diagnostic cuts only; square=frozen threshold, triangle=0.99 (not adopted)")
    save(figure, "risk_recall")
    figure = Figure(figsize=(12, 7))
    FigureCanvasAgg(figure)
    for y, name in enumerate(names):
        for x, camera in enumerate(cameras):
            ax = figure.add_subplot(2, 3, y * 3 + x + 1)
            metrics = panels[name][camera]["calibration"]
            bins = metrics["free_class_reliability"]
            ax.plot((0, 1), (0, 1), "--", color="#888888")
            ax.plot([b["mean_score"] for b in bins], [b["observed_fraction"] for b in bins], "o-")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
            ax.set_title(f"{name}: {camera}; ECE={metrics['free_class_ece_10']:.3f}")
            ax.set_xlabel("Mean softmax score for free")
            ax.set_ylabel("Observed free fraction")
    save(figure, "reliability")
    return files


def run(workspace: Path, assessment_path: Path) -> Path:
    assessment, private = read_document(workspace, assessment_path, "assessment.json")
    protocol_path = Path(assessment["protocol"]["path"])
    if reference(workspace, protocol_path, private=private) != assessment["protocol"]:
        raise ValueError("assessment/protocol identity mismatch")
    protocol, _ = read_document(workspace, protocol_path.parent, "protocol.json")
    old_cal, old_private = read_document(
        workspace, Path(protocol["plan"]["baseline_decision"]), "decision.json"
    )
    decision, decision_private = read_document(
        workspace, Path(assessment["decision"]["path"]).parent, "decision.json"
    )
    private |= old_private or decision_private
    thresholds = {"baseline": old_cal["threshold"], "targeted": decision["threshold"]}
    if any(v is None for v in thresholds.values()):
        raise ValueError("this audit expects existing frozen operating points")
    panels = {name: {} for name in thresholds}
    rows_by_panel = {}
    error_groups = []
    for domain, models in assessment["predictions"].items():
        require_same_targets(models["baseline"], models["targeted"], exact_inputs=True)
        for name, all_rows in models.items():
            for camera in sorted({r["camera"] for r in all_rows}):
                rows = [r for r in all_rows if r["camera"] == camera]
                labels = [r["label"] for r in rows]
                metrics = occupancy_metrics(
                    labels, [0 if r["free_score"] >= thresholds[name] else 1 for r in rows]
                )
                panels[name][camera] = {
                    "domain": domain,
                    "groups": confidence_groups(rows, thresholds[name]),
                    "calibration": calibration(rows),
                    "threshold_grid": threshold_grid(rows),
                    "frozen_threshold": thresholds[name],
                    "frozen_operating_point": metrics,
                }
                rows_by_panel[name, camera] = rows
                groups = defaultdict(list)
                for r in rows:
                    if r["label"] == 1 and r["free_score"] >= thresholds[name]:
                        groups[r["timestamp"][:10], r["slot_id"]].append(r["timestamp"])
                error_groups.extend(
                    {
                        "model": name,
                        "domain": domain,
                        "camera": camera,
                        "day": day,
                        "slot_id": slot,
                        "count": len(times),
                        "first": min(times),
                        "last": max(times),
                    }
                    for (day, slot), times in groups.items()
                )
    calibration_sets = {
        name: {
            camera: calibration([r for r in doc["predictions"] if r["camera"] == camera])
            for camera in sorted({r["camera"] for r in doc["predictions"]})
        }
        for name, doc in (("baseline", old_cal), ("targeted", decision))
    }
    output = reserve(workspace, "camera_pv_confidence", private)
    images = render(output, panels, rows_by_panel, thresholds)
    write_json(
        output / "analysis.json",
        {
            "source": reference(workspace, assessment_path / "assessment.json", private=private),
            "baseline_decision": reference(
                workspace,
                Path(protocol["plan"]["baseline_decision"]) / "decision.json",
                private=private,
            ),
            "targeted_decision": assessment["decision"],
            "panels": panels,
            "calibration_sets": calibration_sets,
            "recurring_false_free": sorted(error_groups, key=lambda r: r["count"], reverse=True),
            "scope": "Stored-logit descriptive diagnostics only. "
            "No inference, probability-temperature fit, "
            "new threshold selection or deployment. Test grid is not an independent evaluation "
            "of a newly adopted cutoff. Softmax scores are not certified correctness "
            "probabilities. "
            "Error spans are observed sample times, not continuous failure durations. "
            "ECE is bin-dependent and global averages can hide bad slots. "
            "Original labels retained.",
            "code": reference(workspace, Path("applications/camera_pv/confidence_audit.py")),
            "provenance": capture_provenance(workspace, runtime_packages=("numpy", "matplotlib")),
        },
    )
    lines = [
        "# Confidence diagnostics",
        "",
        "Read-only analysis of frozen logits. "
        "All cutoff sweeps below are post-test diagnostics, not approved operating thresholds.",
        "",
        "| Model | Camera | Correct/wrong argmax | Median wrong confidence | "
        "False free at frozen cut | False free with score >=0.999 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, cameras in panels.items():
        for camera, panel in cameras.items():
            groups = panel["groups"]
            lines.append(
                f"| {name} | {camera} | {groups['argmax_correct']['count']}/"
                f"{groups['argmax_wrong']['count']} | "
                f"{groups['argmax_wrong']['median']:.6f} | "
                f"{groups['operating_false_free']['count']} | "
                f"{groups['operating_false_free']['at_least_0_999']} |"
            )
    lines.extend(
        (
            "",
            "## Example diagnostic cutoff 0.99 for targeted model",
            "",
            "| Camera | False free/support | Error among indicated free | True free recall |",
            "| --- | ---: | ---: | ---: |",
        )
    )
    for camera, panel in panels["targeted"].items():
        m = next(r for r in panel["threshold_grid"] if r["threshold"] == 0.99)
        lines.append(
            f"| {camera} | {m['false_free_count']}/{m['predicted_free']} | "
            f"{m['error_fraction_among_predicted_free']:.2%} | {m['recall_free']:.2%} |"
        )
    lines.extend(
        (
            "",
            "This example is not an adopted/test-validated new policy. Fit a new policy "
            "on calibration-only data and confirm separately. Scalar temperature scaling preserves "
            "binary ranking/argmax and therefore cannot create a better risk-recall frontier.",
            "",
            "![Confidence distributions](confidence_distributions.png)",
            "",
            "![Risk versus free recall](risk_recall.png)",
            "",
            "![Free-class reliability](reliability.png)",
            "",
        )
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    finish(output, ("analysis.json", "report.md", *images))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assessment",
        type=Path,
        default=Path("artifacts/camera_pv_targeted_assessment/20261207T140111908972Z_8c20b0e018"),
    )
    args = parser.parse_args()
    print(run(Path.cwd(), args.assessment).relative_to(Path.cwd()).as_posix(), flush=True)
