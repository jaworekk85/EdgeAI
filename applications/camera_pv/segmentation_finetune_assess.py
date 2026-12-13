"""Freeze a validation-selected model before paired held-out whole-frame assessment."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import (
    canonical_image_path,
    local_index,
    quantiles,
    read_annotations,
)
from applications.camera_pv.segmentation_quality import CODE, SOURCE, run
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance


def clean_holdout(w, training):
    """Repair cross-weather VAL-day collisions before any test inference."""
    blocked = {(f["camera"], f["day"]) for f in training["frames"] if f["role"] != "test"}
    previous, _ = read_document(w, Path(training["plan"]["source_quality"]), "protocol.json")
    blocked |= {(f["camera"], f["day"]) for f in previous["frames"]}
    old, _ = read_document(w, Path(previous["plan"]["model_protocol"]), "protocol.json")
    blocked |= {("UFPR05", f["timestamp"][:10]) for f in old["frames"]}
    heldout = [f for f in training["frames"] if f["role"] == "test"]
    keep = [f for f in heldout if (f["camera"], f["day"]) not in blocked]
    removed = [f for f in heldout if (f["camera"], f["day"]) in blocked]
    source, _ = read_document(w, SOURCE, "source.json")
    local = local_index(w)
    for camera, weather in sorted({(f["camera"], f["weather"]) for f in removed}):
        doc = read_annotations(w / next(r["archive"]["path"] for r in source["sources"]
                                       if r["camera"] == camera))
        by_day = defaultdict(list)
        used = blocked | {(f["camera"], f["day"]) for f in heldout}
        for meta in doc["images"]:
            key = canonical_image_path(meta["file_name"])
            _, kind, day, _ = key.split("/")
            if kind == weather and key in local and (camera, day) not in used:
                by_day[day].append(meta)
        day = quantiles(sorted(d for d in by_day if len(by_day[d]) >= 2), 1)[0]
        for meta in quantiles(sorted(by_day[day], key=lambda f: f["file_name"]), 2):
            path = sorted(local[canonical_image_path(meta["file_name"])])[0]
            keep.append({"camera": camera, "weather": weather, "day": day, "role": "test",
                         "metadata": meta,
                         "image": reference(w, path),
                         "annotations": [a for a in doc["annotations"]
                                         if a["image_id"] == meta["id"]]})
    assert len(keep) == 18
    assert not {(f["camera"], f["day"]) for f in keep} & blocked
    return keep, removed


def assess(w, prepared, trained):
    training, _ = read_document(w, prepared, "protocol.json")
    selection, _ = read_document(w, trained, "selection.json")
    if selection["protocol"] != reference(w, prepared/"protocol.json"):
        raise ValueError("training selection/protocol mismatch")
    epoch = selection["best"]["epoch"]
    matches = []
    for path in trained.glob(f"epoch_{epoch:03d}_*/complete.json"):
        doc, _ = read_document(w, path.parent, "metrics.json")
        if doc == selection["best"]:
            matches.append(path.parent)
    if len(matches) != 1:
        raise ValueError("selected epoch must have one sealed checkpoint")
    old, _ = read_document(w, Path(training["plan"]["source_quality"]), "protocol.json")
    heldout, removed = clean_holdout(w, training)
    if len(heldout) != 18:
        raise ValueError("held-out assessment requires18 full frames")
    protocols = {}
    for name, weights in (("baseline", training["weights"]),
                          ("candidate", reference(w, matches[0]/"resume.pt"))):
        path = reserve(w, "camera_pv_segmentation_finetune_assessment_protocol", False)
        write_json(path/"protocol.json", {
            "plan": {**old["plan"], "scope": "18 held-out frames; whole-day split disjoint "
                     "from fine-tuning/validation/prior36 evaluation. Candidate chosen only by "
                     "VAL. Same320px input/confidence0.35/merging. No energy/hardware claims."},
            "spec": old["spec"], "frames": heldout, "weights": weights,
            "inputs": [reference(w, prepared/"protocol.json"),
                       reference(w, trained/"selection.json"), weights],
            "code": [reference(w, Path(p)) for p in (*CODE,
                       "applications/camera_pv/segmentation_finetune_assess.py")],
            "variant": name, "removed_val_overlap_frames": removed,
            "provenance": capture_provenance(w),
        })
        finish(path, ("protocol.json",))
        protocols[name] = path
    output = reserve(w, "camera_pv_segmentation_finetune_assessment", False)
    results = {}
    for name, protocol in protocols.items():
        result = run(w, protocol)
        doc, _ = read_document(w, result, "report.json")
        results[name] = {"report": reference(w, result/"report.json"),
                         "summary": doc["summary"]}
    write_json(output/"report.json", {"results": results,
               "selection": reference(w, trained/"selection.json"),
               "provenance": capture_provenance(w)})
    lines = ["# Douczanie segmentacji — odłożone18 zdjęć", "",
             "Trzy epoki, niezmieniona mała sieć i próg0,35. Model wybrany na VAL.", "",
             "| Wariant | Widok | TP | FP | FN | Precyzja | Wykrywalność |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        for key in ("all", "UFPR04", "UFPR05", "PUCPR"):
            m = result["summary"]["tiled"][key]["mask"]
            lines.append(f"| {name} | {key} | {m['tp']} | {m['fp']} | {m['fn']} | "
                         f"{m['precision']:.1%} | {m['recall']:.1%} |")
    lines += ["", "IoU masek≥0,5, dopasowanie1:1, tylko kompletnie oznaczony obszar. "
              "To nie trafność znajdowania wolnych luk ani pomiar zużycia energii/PV.",
              "Model pozostaje kandydatem do przeglądu, bez automatycznego zastąpienia."]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    finish(output, ("report.json", "report.md"))
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    a = parser.parse_args()
    assess(Path.cwd().resolve(), a.prepared, a.trained)
