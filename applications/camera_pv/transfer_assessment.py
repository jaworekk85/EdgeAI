"""One common test after all three transfer checkpoints and thresholds are frozen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import grouped_metrics, meets_rule, select_threshold
from applications.camera_pv.roi_study import close
from applications.camera_pv.targeted_study import load_protocol, prepare
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank, pklot_bank
from applications.camera_pv.transfer_expansion import cnr_bank, load_expansion
from applications.camera_pv.transfer_study import load, predictions
from edge_ai.utils.provenance import capture_provenance

STAGES = ("mobilenet_existing", "mobilenet_expanded", "intermediate_expanded")


def require_packet(packet, frames, archive, prior_hashes=()):
    fields = ("camera", "timestamp", "role", "slot_ids")
    if (
        packet["archive"] != archive
        or [tuple(r[k] for k in fields) for r in packet["frames"]]
        != [tuple(r[k] for k in fields) for r in frames]
        or any(f["role"] != "test" for f in packet["frames"])
    ):
        raise ValueError("fresh source packet differs from frozen test selection/archive")
    hashes = [f["image"]["sha256"] for f in packet["frames"]]
    if len(set(hashes)) != len(hashes) or set(hashes).intersection(prior_hashes):
        raise ValueError("fresh source bytes overlap prior evaluation/training sources")


def prepare_raw(workspace, expansion_path):
    """Copy reviewed raw bytes while training; do not parse images or occupancy XML."""
    expansion = load_expansion(workspace, expansion_path)
    parent, _ = load(workspace, Path(expansion["inputs"]["parent"]["path"]).parent)
    output = reserve(workspace, "camera_pv_transfer_raw_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "inputs": {
                **parent["inputs"],
                "expansion": reference(workspace, expansion_path / "expansion.json"),
            },
            "frames": expansion["fresh_frames"],
            "archive": expansion["pklot_archive"],
            "code": [*parent["code"], *expansion["code"]],
            "scope": "Raw extraction only, no image or occupancy XML decoding. "
            "Final assessment additionally requires all three completed models/thresholds.",
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return prepare(workspace, output)


def require_lineage(stages, decisions, parent_ref, trained_refs):
    if tuple(stages) != STAGES or tuple(decisions) != STAGES:
        raise ValueError("all three ordered stages and decisions required before test")
    for name in STAGES:
        trained, decision = stages[name], decisions[name]
        if (
            trained["stage"] != name
            or trained["protocol"] != parent_ref
            or decision["stage"] != name
            or decision["protocol"] != parent_ref
            or decision["trained"] != trained_refs[name]
        ):
            raise ValueError("test model/decision/protocol lineage mismatch")
    if stages[STAGES[1]]["banks"] != stages[STAGES[2]]["banks"]:
        raise ValueError("expanded MobileNet and intermediate CNN must share training inputs")


def freeze(workspace: Path, plan_path: Path):
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    expansion_path = Path(plan["expansion"])
    expansion = load_expansion(workspace, expansion_path)
    parent_path = Path(expansion["inputs"]["parent"]["path"]).parent
    parent, private = load(workspace, parent_path)
    if private:
        raise ValueError("public assessment cannot consume private inputs")
    stages, decisions, trained_refs = {}, {}, {}
    inputs = {
        **parent["inputs"],
        "assessment_plan": plan_ref,
        "expansion": reference(workspace, expansion_path / "expansion.json"),
    }
    review_path = Path(plan["data_review"])
    review, _ = read_document(workspace, review_path, "review.json")
    from applications.camera_pv.multiview import check_refs

    check_refs(workspace, review["inputs"].values(), False)
    inputs["data_review"] = reference(workspace, review_path / "review.json")
    source_path = Path(plan["fresh_sources"])
    packet, _ = read_document(workspace, source_path, "manifest.json")
    raw_protocol, _, _ = load_protocol(workspace, Path(packet["protocol"]["path"]).parent)
    if raw_protocol["inputs"]["expansion"] != inputs["expansion"]:
        raise ValueError("raw source packet belongs to another expansion")
    prior_hashes = set()
    for ref in parent["inputs"].values():
        if ref["path"].endswith("manifest.json"):
            document = json.loads((workspace / ref["path"]).read_text(encoding="utf-8"))
            prior_hashes.update(f["image"]["sha256"] for f in document.get("frames", []))
    require_packet(packet, expansion["fresh_frames"], expansion["pklot_archive"], prior_hashes)
    inputs["fresh_sources"] = reference(workspace, source_path / "manifest.json")
    for name in STAGES:
        training_path, decision_path = map(Path, (plan[name]["training"], plan[name]["decision"]))
        trained, _ = read_document(workspace, training_path, "trained.json")
        decision, _ = read_document(workspace, decision_path, "decision.json")
        if decision["rule"] != parent["threshold_rule"]:
            raise ValueError("calibration rule differs from frozen parent")
        fitted = select_threshold(decision["predictions"], decision["rule"])
        if any(decision[key] != value for key, value in fitted.items()):
            raise ValueError("threshold differs from recorded calibration evidence")
        if any(r["role"] != "calibration" for r in decision["predictions"]):
            raise ValueError("threshold selection crossed a source role")
        stages[name], decisions[name] = trained, decision
        trained_refs[name] = reference(workspace, training_path / "trained.json")
        inputs[name] = trained_refs[name]
        inputs[name + "_decision"] = reference(workspace, decision_path / "decision.json")
        bank_doc, _ = read_document(workspace, Path(trained["banks"]["path"]).parent, "banks.json")
        check_refs(workspace, bank_doc["banks"].values(), False)
        for ref in bank_doc["banks"].values():
            document = json.loads((workspace / ref["path"]).read_text(encoding="utf-8"))
            if any(row["camera"] == "PUCPR" for row in document["rows"]):
                raise ValueError("PUCPR must remain outside training/validation/calibration")
        if name != STAGES[0] and bank_doc.get("expansion") != inputs["expansion"]:
            raise ValueError("expanded training belongs to another data protocol")
        if name != STAGES[0]:
            started, _ = read_document(workspace, training_path, "started.json")
            predecessor = STAGES[STAGES.index(name) - 1]
            if started["warm_start"] != trained_refs[predecessor]:
                raise ValueError("training order differs from reviewed sequence")
    require_lineage(stages, decisions, expansion["inputs"]["parent"], trained_refs)
    output = reserve(workspace, "camera_pv_transfer_assessment_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "inputs": inputs,
            "frames": expansion["fresh_frames"],
            "archive": expansion["pklot_archive"],
            "fresh_days": expansion["fresh_days"],
            "models": plan,
            "threshold_rule": parent["threshold_rule"],
            "code": [
                *parent["code"],
                *expansion["code"],
                reference(workspace, Path(__file__).relative_to(workspace)),
            ],
            "scope": "All models/checkpoints/thresholds completed before test decoding. "
            "Common native RGB96 inputs. UFPR test is retrospective. PUCPR remains "
            "outside all training/validation/calibration banks; its earlier days have "
            "informed development, these three days are fresh. CNR test uses new days "
            "of the added training site; CNR is outside training only for stage1. "
            "This corrects the expansion protocol's overly broad known-sites summary "
            "without changing any source roles. No test tuning or promotion. "
            "FP32 CPU inference, not quantized or measured MCU performance.",
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def assess(workspace, protocol_path, source_path):
    protocol, data, private = load_protocol(workspace, protocol_path)
    if private:
        raise ValueError("private source in public assessment")
    packet, _ = read_document(workspace, source_path, "manifest.json")
    if reference(workspace, source_path / "manifest.json") != protocol["inputs"]["fresh_sources"]:
        raise ValueError("fresh source packet identity changed")
    require_packet(packet, protocol["frames"], protocol["archive"])
    expansion = load_expansion(workspace, Path(protocol["inputs"]["expansion"]["path"]).parent)
    inputs = {
        "protocol": reference(workspace, protocol_path / "protocol.json"),
        "fresh_sources": reference(workspace, source_path / "manifest.json"),
    }
    # All gates and immutable calibration evidence are bound above before decoding.
    banks = {
        "UFPR_retrospective": pklot_bank(workspace, data["frames"], "test", inputs),
        "PUCPR_fresh_days": pklot_bank(workspace, packet["frames"], "test", inputs),
    }
    last, _ = read_document(
        workspace, Path(protocol["inputs"][STAGES[2]]["path"]).parent, "trained.json"
    )
    expanded_banks, _ = read_document(workspace, Path(last["banks"]["path"]).parent, "banks.json")
    forbidden = set()
    for role in ("train", "calibration"):
        bank = load_bank(workspace, Path(expanded_banks["banks"][role]["path"]).parent)
        forbidden.update(r["source_sha256"] for r in bank.rows)
    banks["CNR_fresh_days"] = cnr_bank(
        workspace, expansion, "test", test_unlocked=True, forbidden_hashes=forbidden
    )
    output = reserve(workspace, "camera_pv_transfer_assessment", False)
    summaries, models = {}, {}
    for name in STAGES:
        trained, _ = read_document(
            workspace, Path(protocol["inputs"][name]["path"]).parent, "trained.json"
        )
        decision, _ = read_document(
            workspace, Path(protocol["inputs"][name + "_decision"]["path"]).parent, "decision.json"
        )
        rows = []
        for path in banks.values():
            rows.extend(predictions(workspace, trained["onnx"], load_bank(workspace, path)))
        # A separate prediction file binds every exact common input and soft score.
        write_json(
            output / (name + "_predictions.json"),
            {
                "trained": protocol["inputs"][name],
                "decision": protocol["inputs"][name + "_decision"],
                "rows": rows,
            },
        )
        metrics = grouped_metrics(rows, decision["threshold"])
        for camera, value in metrics.items():
            value["meets_internal_rule"] = value["threshold"] is not None and meets_rule(
                value["threshold"], protocol["threshold_rule"]
            )
        cnr = [{**r, "camera": "CNR_all"} for r in rows if r["camera"].startswith("CNR")]
        metrics.update(grouped_metrics(cnr, decision["threshold"]))
        summaries[name] = metrics
        models[name] = {
            "trained": protocol["inputs"][name],
            "threshold": decision["threshold"],
            "parameters": trained["nominal"]["parameters"],
            "nominal": trained["nominal"],
            "onnx_bytes": (workspace / trained["onnx"]["path"]).stat().st_size,
            "best_epoch": trained["best_epoch"],
        }
        print("Assessed", name, flush=True)
    report = {
        "inputs": inputs,
        "models": models,
        "metrics": summaries,
        "banks": {k: reference(workspace, p / "bank.json") for k, p in banks.items()},
        "fresh_days": protocol["fresh_days"],
        "scope": protocol["scope"],
        "provenance": capture_provenance(
            workspace, runtime_packages=("numpy", "Pillow", "onnxruntime", "torch")
        ),
    }
    write_json(output / "report.json", report)
    lines = [
        "# Transfer learning and intermediate CNN",
        "",
        protocol["scope"],
        "",
        "Thresholds selected on calibration only. Risk = occupied / predicted free; "
        "recall = correctly reported free / truly free. Internal target <=1% risk, "
        ">=50% recall and >=50 predicted-free samples per camera; empirical, not a "
        "deployment guarantee. CNR_all is a pooled descriptive metric only.",
        "",
        "| Stage | Parameters | FP32 ONNX bytes | Selected epoch | Free threshold |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in STAGES:
        model = models[name]
        cut = "none" if model["threshold"] is None else f"{model['threshold']:.8f}"
        lines.append(
            f"| {name} | {model['parameters']} | {model['onnx_bytes']} | "
            f"{model['best_epoch']} | {cut} |"
        )
    lines += [
        "",
        "| Stage | Camera | Argmax accuracy | False free / reported free | Free recall |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name in STAGES:
        for camera, values in summaries[name].items():
            m = values["threshold"]
            accuracy = values["argmax"]["accuracy"]
            if m is None:
                lines.append(f"| {name} | {camera} | {accuracy:.2%} | no feasible threshold | - |")
                continue
            matrix = m["confusion_true_rows_predicted_columns"]
            support = matrix[0][0] + matrix[1][0]
            risk = m["error_fraction_among_predicted_free"]
            risk_text = "undefined" if risk is None else f"{risk:.2%}"
            recall = m["recall_free"]
            recall_text = "undefined" if recall is None else f"{recall:.2%}"
            lines.append(
                f"| {name} | {camera} | {accuracy:.2%} | "
                f"{m['false_free_count']}/{support} ({risk_text}) | {recall_text} |"
            )
    lines += [
        "",
        "CNR introduces rectangular author crops; PKLot retains masked ground "
        "polygons. Prior RGB64 results have different preprocessing and are not an "
        "exact-input architecture comparison. Stage2 also has additional training "
        "and calibration sources; its difference is not a data-only causal effect.",
        "MobileNet uses ImageNet pretraining and parking continuation; the intermediate "
        "CNN starts from scratch. This compares complete training recipes, not the "
        "isolated causal effect of architecture or parameter count.",
        "Dataset: CNRPark-EXT, Amato et al. (2017), ODbL 1.0; "
        "https://cnrpark.it/ ; author archive "
        "https://github.com/fabiocarrara/deep-parking/releases/tag/archive . "
        "The bound data review corrects a documentation-link typo in the original "
        "download source_page fields; archive URLs and SHA256 hashes are unchanged.",
        "",
        "All outcomes retained. No post-test retuning, INT8/pruning or automatic "
        "replacement of the previous reference model.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "prepare-raw", "run"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else prepare_raw(Path.cwd(), args.protocol)
        if args.command == "prepare-raw"
        else assess(Path.cwd(), args.protocol, args.sources)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
