"""Bounded before/after inspection of provisional parking-usability cases."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, Selection, parse_annotation
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, validate_types


@dataclass(frozen=True)
class TemporalSpec:
    max_minutes: int = 180
    reference_minutes: int = 30
    neighbor_count: int = 3

    def __post_init__(self):
        validate_types(self)
        if (
            not 1 <= self.reference_minutes <= self.max_minutes <= 360
            or not 1 <= self.neighbor_count <= 8
        ):
            raise ValueError("temporal review requires bounded same-day window and neighbors")


def neighboring_slots(annotations: dict, slot: int, count: int) -> tuple[int, ...]:
    def center(identifier):
        x1, y1, x2, y2 = annotations[identifier][2]
        return (x1 + x2) / 2, (y1 + y2) / 2

    x, y = center(slot)
    return tuple(
        sorted(
            (i for i in annotations if i != slot), key=lambda i: (math.dist((x, y), center(i)), i)
        )[:count]
    )


def select_sequence(rows: list[dict], anchor: str, spec: TemporalSpec) -> list[dict]:
    moment = datetime.fromisoformat(anchor)
    eligible = []
    for row in rows:
        stamp = datetime.fromisoformat(row["timestamp"])
        delta = (stamp - moment).total_seconds() / 60
        if stamp.date() == moment.date() and abs(delta) <= spec.max_minutes:
            eligible.append({**row, "offset_minutes": delta})
    middle = [r for r in eligible if r["timestamp"] == anchor]
    if len(middle) != 1:
        raise ValueError("temporal sequence requires exactly one anchor")
    chosen = {anchor: {**middle[0], "roles": ["anchor"]}}

    def add(row, role):
        key = row["timestamp"]
        if key not in chosen:
            chosen[key] = {**row, "roles": []}
        chosen[key]["roles"].append(role)

    for sign, side in ((-1, "before"), (1, "after")):
        candidates = [r for r in eligible if sign * r["offset_minutes"] > 0]
        if not candidates:
            continue
        add(min(candidates, key=lambda r: abs(r["offset_minutes"])), side)
        add(
            min(candidates, key=lambda r: abs(abs(r["offset_minutes"]) - spec.reference_minutes)),
            "reference_" + side,
        )
        states = middle[0]["neighbors_occupied"]
        changed = [
            r
            for r in candidates
            if any(
                a is not None and b is not None and a != b
                for a, b in zip(states, r["neighbors_occupied"])
            )
        ]
        if changed:
            add(min(changed, key=lambda r: abs(r["offset_minutes"])), "neighbor_change_" + side)
        target = middle[0]["occupied"]
        changed_target = [
            r
            for r in candidates
            if target is not None and r["occupied"] is not None and r["occupied"] != target
        ]
        if changed_target:
            add(
                min(changed_target, key=lambda r: abs(r["offset_minutes"])), "target_change_" + side
            )
    return sorted(chosen.values(), key=lambda r: r["timestamp"])


def prepare(workspace: Path, shortlist: Path, spec: TemporalSpec, *, private_config=False) -> Path:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    workspace = workspace.resolve(strict=True)
    short, private = read_document(workspace, shortlist, "manifest.json")
    private |= private_config
    pilot_ref = short["pilot"]
    if reference(workspace, Path(pilot_ref["path"]), private=private) != pilot_ref:
        raise ValueError("shortlist pilot hash mismatch")
    pilot, pilot_private = read_document(workspace, Path(pilot_ref["path"]).parent, "manifest.json")
    private |= pilot_private
    source_ref = pilot["source_manifest"]
    if reference(workspace, Path(source_ref["path"]), private=private) != source_ref:
        raise ValueError("temporal source manifest hash mismatch")
    source_path = workspace / source_ref["path"]
    marker = json.loads((source_path.parent / "complete.json").read_text(encoding="utf-8"))
    if marker != {"manifest_sha256": source_ref["sha256"]}:
        raise ValueError("temporal source completion mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    selection = from_dict(Selection, source["selection"])
    frames = {}
    for row in source["samples"]:
        if row["split"] == "train":
            previous = frames.setdefault(row["timestamp"], row)
            if (previous["image"], previous["annotation"]) != (row["image"], row["annotation"]):
                raise ValueError("one timestamp must reference one image/XML pair")
    cases = {c["id"]: c for c in pilot["cases"]}
    cache = {}

    def annotation(row):
        identity = from_dict(FileIdentity, row["annotation"])
        key = (identity.path, identity.sha256)
        if key not in cache:
            path = identity.verify(workspace, private=private)
            cache[key] = parse_annotation(
                path,
                selection.camera,
                None,
                allow_unlabeled=selection.unlabeled_policy == "preserve",
            )
        return cache[key]

    output = reserve(workspace, "camera_pv_usability_sequences", private)
    (output / "contexts").mkdir()
    (output / "frames").mkdir()
    (output / "sheets").mkdir()
    results, files, copied = [], [], {}
    font = ImageFont.load_default(size=16)
    for example in short["examples"]:
        case = cases[example["id"]]
        anchor, slot = case["source"]["timestamp"], case["source"]["slot_id"]
        if (
            case["source"]["split"] != "train"
            or anchor not in frames
            or selection.day_splits.get(anchor[:10]) != "train"
            or frames[anchor]["image"] != case["source"]["image"]
            or frames[anchor]["annotation"] != case["source"]["annotation"]
        ):
            raise ValueError("temporal inspection may only use matching training-day anchors")
        annotated = annotation(frames[anchor])
        if (
            annotated[slot][1] != tuple(tuple(p) for p in case["source"]["polygon"])
            or annotated[slot][0] != case["source"]["occupied"]
        ):
            raise ValueError("anchor target geometry/occupancy differs from source annotation")
        neighbors = neighboring_slots(annotated, slot, spec.neighbor_count)
        inventory = []
        for stamp, row in sorted(frames.items()):
            delta = (datetime.fromisoformat(stamp) - datetime.fromisoformat(anchor)).total_seconds()
            if stamp[:10] != anchor[:10] or abs(delta) > spec.max_minutes * 60:
                continue
            spaces = annotation(row)
            inventory.append(
                {
                    "timestamp": stamp,
                    "image": row["image"],
                    "annotation": row["annotation"],
                    "occupied": spaces[slot][0],
                    "polygon": spaces[slot][1],
                    "neighbors_occupied": [spaces[n][0] for n in neighbors],
                    "geometry_matches_anchor": spaces[slot][1] == annotated[slot][1],
                }
            )
        selected = select_sequence(inventory, anchor, spec)
        canvas = Image.new("RGB", (1260, math.ceil(len(selected) / 3) * 330), "#eef0f3")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(selected):
            identity = from_dict(FileIdentity, row["image"])
            image_path = identity.verify(workspace, private=private)
            if identity.path not in copied:
                name = "frames/" + image_path.name
                with (output / name).open("xb") as stream:
                    stream.write(image_path.read_bytes())
                files.append(name)
                copied[identity.path] = reference(workspace, output / name, private=private)
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")
                if tuple(case["image_size"]) != image.size:
                    raise ValueError("frame dimensions changed; explicit registration is required")
                crop = image.crop(case["context_box"])
            name = f"contexts/{case['id']}_{index:02d}.png"
            with (output / name).open("xb") as stream:
                crop.save(stream, format="PNG")
            files.append(name)
            row["context"] = reference(workspace, output / name, private=private)
            row["frame_copy"] = copied[identity.path]
            x0, y0 = case["context_box"][:2]
            points = [(x - x0, y - y0) for x, y in row["polygon"]]
            row["target_in_context"] = points
            ImageDraw.Draw(crop).line([*points, points[0]], fill="#00ffdc", width=2)
            tile = ImageOps.contain(crop, (416, 270))
            x, y = (index % 3) * 420, (index // 3) * 330
            canvas.paste(tile, (x + (420 - tile.width) // 2, y + 56))
            draw.text((x + 4, y + 3), row["timestamp"], font=font, fill="black")
            draw.text(
                (x + 4, y + 24),
                f"{row['offset_minutes']:+.1f} min; PKLot={row['occupied']}",
                font=font,
                fill="black",
            )
        name = f"sheets/{case['id']}.jpg"
        with (output / name).open("xb") as stream:
            canvas.save(stream, format="JPEG", quality=94)
        files.append(name)
        results.append(
            {
                "id": case["id"],
                "initial_review": example,
                "anchor": anchor,
                "slot_id": slot,
                "neighbor_slots": neighbors,
                "neighbor_rule": "nearest bbox centers in image pixels; "
                "selection heuristic only, not verified physical adjacency",
                "context_box": case["context_box"],
                "image_size": case["image_size"],
                "inventory": inventory,
                "frames": selected,
                "sheet": reference(workspace, output / name, private=private),
                "missing_before": not any(r["offset_minutes"] < 0 for r in selected),
                "missing_after": not any(r["offset_minutes"] > 0 for r in selected),
            }
        )
    value = {
        "schema_version": 1,
        "spec": spec,
        "cases": results,
        "shortlist": reference(workspace, shortlist / "manifest.json", private=private),
        "pilot": pilot_ref,
        "source_manifest": source_ref,
        "timestamp_basis": "source-local; timezone unspecified",
        "scope": "provisional visual temporal inspection; no classifier training "
        "or metric clearance",
        "alignment": "same image crop coordinates; no registration estimated; "
        "matching XML geometry "
        "does not prove an unmoving camera",
        "training_ready": False,
        "provenance": capture_provenance(workspace, runtime_packages=("Pillow",)),
    }
    write_json(output / "manifest.json", value)
    render(workspace, output, value, private=private)
    finish(output, ("manifest.json", "sequences.html", *files))
    return output


def render(workspace: Path, output: Path, value: dict, *, private: bool):
    def picture(identity):
        path = (workspace / identity["path"]).resolve(strict=True)
        if reference(workspace, path, private=private) != identity:
            raise ValueError("sequence preview image hash mismatch")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img src="data:{mime};base64,{data}" alt="Sekwencja miejsca">'

    sections = []
    for case in value["cases"]:
        rows = [
            f"<article><h2>{html.escape(case['id'])}</h2>",
            f"<p>Wstępna ocena: {html.escape(case['initial_review']['label'])}</p>",
            picture(case["sheet"]),
            "<details><summary>Klatki i pełne obrazy źródłowe</summary>",
        ]
        for row in case["frames"]:
            frame = (workspace / row["frame_copy"]["path"]).relative_to(output).as_posix()
            rows.extend(
                (
                    f"<h3>{row['timestamp']} ({row['offset_minutes']:+.1f} min)</h3>",
                    f"<p>Rola: {html.escape(', '.join(row['roles']))}; "
                    f"PKLot zajętość: {row['occupied']}; "
                    f"zgodna geometria XML: {row['geometry_matches_anchor']}</p>",
                    picture(row["context"]),
                    f'<p><a href="{html.escape(frame)}">Pełna klatka</a></p>',
                )
            )
        rows.append("</details></article>")
        sections.extend(rows)
    page = """<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>Przegląd klatek przed i po</title>
<style>body{font:17px system-ui;max-width:1300px;margin:25px auto;padding:0 16px}
img{max-width:100%;height:auto}article{border-top:2px solid #ccd4db;padding:15px 0}
h2{font-size:1.15rem}h3{font-size:1rem}p{line-height:1.5}</style>
<h1>Klatki przed i po wybranych sytuacjach</h1>
<p>Turkusowy kontur wskazuje miejsce. PKLot opisuje zajętość, nie fizyczną blokadę.
Podane odstępy czasu są rzeczywiste; brakujące ujęcia nie są interpolowane.
To te same współrzędne wycinka, bez automatycznego dopasowania ruchu kamery.
Obraz nie stanowi pomiaru szerokości ani gwarancji wygody parkowania.</p>"""
    with (output / "sequences.html").open("x", encoding="utf-8") as stream:
        stream.write(page + "\n".join(sections) + "</html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("applications/camera_pv/usability_temporal.json")
    )
    args = parser.parse_args()
    workspace = Path.cwd()
    config_path = (workspace / args.config).resolve(strict=True)
    private_config = config_path.is_relative_to((workspace / "private").resolve())
    config_ref = reference(workspace, config_path, private=private_config)
    spec = from_dict(TemporalSpec, json.loads((workspace / config_ref["path"]).read_text()))
    output = prepare(workspace, args.shortlist, spec, private_config=private_config)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
