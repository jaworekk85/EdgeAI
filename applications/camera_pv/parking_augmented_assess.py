"""Frozen public-slot availability proxy and paired object/slot evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.parking_decision import choose_threshold, decide, summarize
from applications.camera_pv.pklot import parse_annotation
from applications.camera_pv.segmentation import visible_union
from applications.camera_pv.segmentation_quality import CODE, run
from applications.camera_pv.segmentation_refinements import (
    evaluate_saved,
    monitoring_masks,
    read_raw,
)
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

REFINEMENT = Path(
    "artifacts/camera_pv_segmentation_refinement_selection/20261211T221021304095Z_88c777acff"
)
OLD_QUALITY = Path(
    "artifacts/camera_pv_segmentation_quality_protocol/20261211T201706367222Z_c14343c829"
)


def freeze(w, prepared, weights, role, extra_inputs=()):
    p, _ = read_document(w, prepared, "protocol.json")
    old, _ = read_document(w, OLD_QUALITY, "protocol.json")
    output = reserve(w, "camera_pv_parking_augmented_eval_protocol", False)
    frames = [f for f in p["frames"] if f["role"] == role]
    write_json(
        output / "protocol.json",
        {
            "plan": {**old["plan"], "scope": p["plan"]["limits"]},
            "spec": old["spec"],
            "frames": frames,
            "weights": weights,
            "inputs": [
                reference(w, prepared / "protocol.json"),
                weights,
                *extra_inputs,
                *[f["slot_xml"] for f in frames],
            ],
            "code": [
                reference(w, Path(c))
                for c in (
                    *CODE,
                    "applications/camera_pv/parking_augmented_assess.py",
                    "applications/camera_pv/parking_decision.py",
                )
            ],
            "provenance": capture_provenance(w),
        },
    )
    finish(output, ("protocol.json",))
    return output


def slot_rows(w, study, threshold, maps):
    report, _ = read_document(w, study, "report.json")
    p, _ = read_document(w, Path(report["protocol"]["path"]).parent, "protocol.json")
    rows = []
    for i, f in enumerate(p["frames"]):
        meta = f["metadata"]
        raw = read_raw(w, study, i)
        union = visible_union(raw, (meta["width"], meta["height"]))
        known, unknown, _ = monitoring_masks(meta, maps[f["camera"]])
        slots = parse_annotation(w / f["slot_xml"]["path"], f["camera"], None, allow_unlabeled=True)
        for slot_id, (truth, polygon, _) in slots.items():
            decision = decide(slot_id, polygon, union, known, unknown, threshold)
            rows.append(
                {
                    "frame": i,
                    "image": f["image"],
                    "camera": f["camera"],
                    "day": f["day"],
                    "slot_id": slot_id,
                    "truth": truth,
                    "prediction": decision.prediction,
                    "occupied_fraction": decision.occupied_fraction,
                    "reason": decision.reason,
                }
            )
    return rows


def calibrate(w, prepared):
    p, _ = read_document(w, prepared, "protocol.json")
    refinement, _ = read_document(w, REFINEMENT, "selection.json")
    protocol = freeze(w, prepared, p["weights"], "val")
    study = run(w, protocol)
    if not (study / "complete.json").exists():
        return
    rows = {str(t): slot_rows(w, study, t, refinement["maps"]) for t in (0.02, 0.05, 0.1)}
    choice = choose_threshold([(float(t), summarize(r)) for t, r in rows.items()])
    output = reserve(w, "camera_pv_parking_proxy_calibration", False)
    write_json(
        output / "calibration.json",
        {
            "choice": choice,
            "rows": rows,
            "val_raw": reference(w, study / "report.json"),
            "prepared": reference(w, prepared / "protocol.json"),
            "refinement": reference(w, REFINEMENT / "selection.json"),
            "provenance": capture_provenance(w),
        },
    )
    finish(output, ("calibration.json",))
    print("CALIBRATION", output, choice, flush=True)


def assess(w, prepared, trained, calibration):
    p, _ = read_document(w, prepared, "protocol.json")
    selected, _ = read_document(w, trained, "selection.json")
    cal, _ = read_document(w, calibration, "calibration.json")
    if cal["prepared"] != reference(w, prepared / "protocol.json"):
        raise ValueError("slot operating policy from another data protocol")
    if selected["protocol"] != cal["prepared"]:
        raise ValueError("model selection from another data protocol")
    refinement, _ = read_document(w, REFINEMENT, "selection.json")
    protocols = {
        name: freeze(
            w,
            prepared,
            weights,
            "test",
            (
                reference(w, trained / "selection.json"),
                reference(w, calibration / "calibration.json"),
            ),
        )
        for name, weights in (("baseline", p["weights"]), ("selected", selected["weights"]))
    }
    output = reserve(w, "camera_pv_parking_augmented_assessment", False)
    results = {}
    for name, protocol in protocols.items():
        study = run(w, protocol)
        if not (study / "complete.json").exists():
            return
        rows = slot_rows(w, study, cal["choice"]["threshold"], refinement["maps"])
        groups = defaultdict(list)
        for row in rows:
            groups[row["camera"]].append(row)
        results[name] = {
            "raw": reference(w, study / "report.json"),
            "slots": rows,
            "slot_metrics": summarize(rows),
            "per_camera": {k: summarize(v) for k, v in groups.items()},
            "objects": evaluate_saved(w, study, refinement["selected"], refinement["maps"]),
        }
    write_json(
        output / "report.json",
        {
            "results": results,
            "calibration": reference(w, calibration / "calibration.json"),
            "selection": reference(w, trained / "selection.json"),
            "prepared": reference(w, prepared / "protocol.json"),
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(w),
            "limits": p["plan"]["limits"],
        },
    )
    lines = [
        "# Szersze douczanie i publiczny test stanowisk",
        "",
        "Ta sama sieć320px; większe pokrycie TRAIN,6 epok, silniejsza fotometria i "
        "wspólne przekształcenia obrazu/masek. Model i próg wybrane tylko na VAL.",
        "",
        f"Próg pokrycia stanowiska:{cal['choice']['threshold']}; "
        f"cel kalibracji spełniony:{cal['choice']['calibration_passed']}.",
        "",
        "## Odłożony test — oznaczone stanowiska",
        "",
        "| Model | Błędne wolne / wskazane wolne | Ryzyko | Wykryte wolne / wszystkie wolne "
        "| Nieznane / etykietowane |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        m = result["slot_metrics"]
        risk = f"{m['error_among_predicted_free']:.2%}" if m["predicted_free"] else "brak wskazań"
        lines.append(
            f"| {name} | {m['false_free']}/{m['predicted_free']} | {risk} | "
            f"{m['true_free_found']}/{m['true_free_total']} | {m['unknown']}/{m['labeled']} |"
        )
    lines += [
        "",
        "Nieznane wolne stanowiska pozostają w mianowniku wykrywalności wolnych. "
        "Brakujące etykiety są raportowane osobno, nigdy traktowane jako wolne.",
        "",
        "To ocena zajętości wcześniej oznaczonych stanowisk. Nie potwierdza wymiarów "
        "dowolnej luki, zapasu na drzwi ani możliwości wjazdu. Cel1% jest wewnętrzny, "
        "nie standard produkcyjny. Brak danych nocnych i pomiarów sprzętu/PV.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    finish(output, ("report.json", "report.md"))
    print("ASSESSMENT", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "assess"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--calibration", type=Path)
    a = parser.parse_args()
    w = Path.cwd().resolve()
    calibrate(w, a.prepared) if a.action == "calibrate" else assess(
        w, a.prepared, a.trained, a.calibration
    )
