"""Context crops and reviewable labels for visible parking-space obstruction.

Dataset preparation only: no inferred clearance, no automatic usability labels.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Literal

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, ParkingSample, Selection, parse_annotation
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, positive, to_dict, validate_types

Label = Literal["occupied", "empty_clear", "empty_obstructed", "unknown", "pending"]
LABELS = ("occupied", "empty_clear", "empty_obstructed", "unknown")
SCOPE = "visible obstruction only; not metric clearance, maneuver feasibility or comfort"


@dataclass(frozen=True)
class PilotSpec:
    seed: int = 7
    max_frames: int = 12
    context_margin: float = 1.0
    all_annotation_slots: bool = False
    source_empty_only: bool = False
    max_cases: int | None = None
    selection_rule: Literal[
        "train only; mixed occupancy; round-robin Rainy/Cloudy/Sunny; seeded order; "
        "at most one frame per day"
    ] = (
        "train only; mixed occupancy; round-robin Rainy/Cloudy/Sunny; seeded order; "
        "at most one frame per day"
    )

    def __post_init__(self):
        validate_types(self)
        positive(self.seed, "seed", zero=True)
        if not 1 <= self.max_frames <= 60 or not 0.25 <= self.context_margin <= 2:
            raise ValueError("pilot is limited to 60 frames and bounded context margin")
        if self.max_cases is not None and not 1 <= self.max_cases <= 500:
            raise ValueError("case budget must lie between 1 and 500")


@dataclass(frozen=True)
class ReviewLabel:
    id: str
    label: Label = "pending"
    note: str = ""

    def __post_init__(self):
        validate_types(self)
        if not self.id or len(self.id) > 100 or len(self.note) > 2000:
            raise ValueError("invalid review id/note length")
        if self.label in ("empty_obstructed", "unknown") and not self.note.strip():
            raise ValueError("obstructed/unknown labels require a visible-evidence note")


@dataclass(frozen=True)
class Review:
    schema_version: Literal[1]
    pilot: FileIdentity
    reviewer: str
    review_kind: Literal["human", "assistant_visual"]
    labels: tuple[ReviewLabel, ...]
    scope: Literal[
        "visible obstruction only; not metric clearance, maneuver feasibility or comfort"
    ] = SCOPE

    def __post_init__(self):
        validate_types(self)
        if (
            not self.reviewer.strip()
            or len(self.reviewer) > 200
            or not self.labels
            or len({r.id for r in self.labels}) != len(self.labels)
        ):
            raise ValueError("review requires identified reviewer and unique cases")


def context_box(box: tuple[int, int, int, int], size: tuple[int, int], margin: float):
    if not math.isfinite(margin) or not 0.25 <= margin <= 2:
        raise ValueError("invalid context margin")
    x1, y1, x2, y2 = box
    width, height = size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("target box lies outside source image")
    dx, dy = math.ceil((x2 - x1) * margin), math.ceil((y2 - y1) * margin)
    requested = (x1 - dx, y1 - dy, x2 + dx, y2 + dy)
    actual = (
        max(0, requested[0]),
        max(0, requested[1]),
        min(width, requested[2]),
        min(height, requested[3]),
    )
    return actual, actual != requested


def select_frames(rows: list[dict], spec: PilotSpec) -> list[list[dict]]:
    frames = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            frames[row["timestamp"]].append(row)
    by_weather = defaultdict(list)
    for timestamp, samples in sorted(frames.items()):
        # Candidate prioritization is not an obstruction label.
        if {s["occupied"] for s in samples} >= {0, 1}:
            weather = Path(samples[0]["image"]["path"]).parts[-3]
            by_weather[weather].append((timestamp, sorted(samples, key=lambda s: s["slot_id"])))
    rng = Random(spec.seed)
    for weather in sorted(by_weather):
        rng.shuffle(by_weather[weather])
    chosen, used = [], set()
    while len(chosen) < spec.max_frames:
        progress = False
        for weather in ("Rainy", "Cloudy", "Sunny"):
            candidates = by_weather[weather]
            while candidates and candidates[-1][0][:10] in used:
                candidates.pop()
            if candidates and len(chosen) < spec.max_frames:
                timestamp, samples = candidates.pop()
                used.add(timestamp[:10])
                chosen.append(samples)
                progress = True
        if not progress:
            break
    if not chosen:
        raise ValueError("no mixed-occupancy training frames available for review")
    return sorted(chosen, key=lambda frame: frame[0]["timestamp"])


def review_slot_choices(workspace: Path, frames, selection, spec: PilotSpec, *, private: bool):
    candidates = []
    annotation_count = 0
    for frame in frames:
        first = from_dict(ParkingSample, frame[0])
        annotation_path = first.annotation.verify(workspace, private=private)
        annotations = parse_annotation(
            annotation_path, selection.camera,
            None if spec.all_annotation_slots else selection.slot_ids,
            allow_unlabeled=selection.unlabeled_policy == "preserve",
        )
        annotation_count += len(annotations)
        candidates.append([slot for slot in sorted(annotations)
                           if not spec.source_empty_only or annotations[slot][0] == 0])
    rng = Random(spec.seed)
    for slots in candidates:
        rng.shuffle(slots)
    budget = spec.max_cases or sum(map(len, candidates))
    selected = [set() for _ in frames]
    # A cap must not silently discard the later days. Visit each frame in turn.
    for column in range(max(map(len, candidates), default=0)):
        for index, slots in enumerate(candidates):
            if column < len(slots) and budget:
                selected[index].add(slots[column])
                budget -= 1
    if not any(selected):
        raise ValueError("no cases satisfy review slot selection")
    return selected, sum(map(len, candidates)), annotation_count


def prepare(workspace: Path, prepared: Path, spec: PilotSpec, *, private_config=False) -> Path:
    from PIL import Image

    workspace = workspace.resolve(strict=True)
    source = (workspace / prepared / "manifest.json").resolve(strict=True)
    private = private_config or source.is_relative_to((workspace / "private").resolve())
    source_ref = reference(workspace, source, private=private)
    marker = json.loads((source.parent / "complete.json").read_text(encoding="utf-8"))
    if marker != {"manifest_sha256": source_ref["sha256"]}:
        raise ValueError("source completion hash mismatch")
    document = json.loads(source.read_text(encoding="utf-8"))
    selection = from_dict(Selection, document["selection"])
    frames = select_frames(document["samples"], spec)
    wanted_slots, available_cases, annotation_count = review_slot_choices(
        workspace, frames, selection, spec, private=private,
    )
    output = reserve(workspace, "camera_pv_usability", private)
    (output / "contexts").mkdir()
    (output / "frames").mkdir()
    (output / "targets").mkdir()
    cases, files = [], []
    for frame, wanted in zip(frames, wanted_slots):
        if not wanted:
            continue
        samples = [from_dict(ParkingSample, row) for row in frame]
        if tuple(s.slot_id for s in samples) != selection.slot_ids:
            raise ValueError("review frame must contain all selected slots exactly once")
        first = samples[0]
        image_path = first.image.verify(workspace, private=private)
        annotation_path = first.annotation.verify(workspace, private=private)
        frame_relative = f"frames/{first.timestamp.replace(':', '-')}{image_path.suffix.lower()}"
        with (output / frame_relative).open("xb") as stream:
            stream.write(image_path.read_bytes())
        files.append(frame_relative)
        frame_ref = reference(workspace, output / frame_relative, private=private)
        annotations = parse_annotation(
            annotation_path,
            selection.camera,
            None if spec.all_annotation_slots else selection.slot_ids,
            allow_unlabeled=selection.unlabeled_policy == "preserve",
        )
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            if spec.all_annotation_slots:
                expanded = []
                for slot in sorted(wanted):
                    occupied, polygon, box = annotations[slot]
                    context_box(box, image.size, spec.context_margin)  # bounds before output
                    target = f"targets/{first.timestamp.replace(':', '-')}_{slot:03d}.png"
                    with (output / target).open("xb") as stream:
                        image.crop(box).save(stream, format="PNG")
                    files.append(target)
                    crop = from_dict(FileIdentity, reference(workspace, output / target,
                                                              private=private))
                    expanded.append(replace(
                        first, slot_id=slot, occupied=occupied, polygon=polygon, box=box, crop=crop,
                        occupancy_unavailable_reason=(
                            "source annotation has no occupancy label" if occupied is None else None
                        ),
                    ))
                samples = expanded
            for sample in samples:
                if sample.slot_id not in wanted:
                    continue
                if (
                    sample.split != "train"
                    or sample.image != first.image
                    or sample.annotation != first.annotation
                    or annotations[sample.slot_id] != (sample.occupied, sample.polygon, sample.box)
                ):
                    raise ValueError("pilot case disagrees with source geometry/occupancy")
                box, clipped = context_box(sample.box, image.size, spec.context_margin)
                identifier = f"{sample.timestamp.replace(':', '-')}_{sample.slot_id:03d}"
                relative = f"contexts/{identifier}.png"
                with (output / relative).open("xb") as stream:
                    image.crop(box).save(stream, format="PNG")
                files.append(relative)
                cases.append(
                    {
                        "id": identifier,
                        "source": sample,
                        "context_box": box,
                        "context_clipped": clipped,
                        "image_size": image.size,
                        "target_in_context": [(x - box[0], y - box[1]) for x, y in sample.polygon],
                        "context": reference(workspace, output / relative, private=private),
                        "frame": frame_ref,
                        "weather": image_path.parts[-3],
                        "label": "pending",
                    }
                )
    manifest = {
        "schema_version": 1,
        "scope": SCOPE,
        "spec": spec,
        "source_manifest": source_ref,
        "privacy": "private" if private else "public",
        "cases": cases,
        "eligible_source_cases": available_cases,
        "annotation_slots_considered": annotation_count,
        "slot_selection_note": "round-robin across selected frames; seeded shuffled XML slot ids; "
        "PKLot empty status only prioritizes review; no automatic usability labels",
        "selection_note": "exploration sample; training days only; not an independent test",
        "labels": {
            "occupied": "vehicle occupies the target space",
            "empty_clear": "target empty, no visible intrusion; not a fit/door-opening guarantee",
            "empty_obstructed": "target otherwise empty, visible physical intrusion; note evidence",
            "unknown": "cannot judge from image, e.g. occlusion or ambiguous roof projection",
        },
        "provenance": capture_provenance(workspace, runtime_packages=("Pillow",)),
    }
    write_json(output / "manifest.json", manifest)
    render_review(workspace, output, private=private)
    finish(output, ("manifest.json", "review.html", *files))
    return output


def render_review(workspace: Path, output: Path, *, private: bool):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    embedded, frames = [], {}
    for case in manifest["cases"]:
        path = workspace_file(workspace, case["context"]["path"], private=private)
        if sha256_file(path) != case["context"]["sha256"]:
            raise ValueError("context pixel hash mismatch")
        box = case["context_box"]
        frame_ref = case["frame"]
        if frame_ref["path"] not in frames:
            frame_path = workspace_file(workspace, frame_ref["path"], private=private)
            if sha256_file(frame_path) != frame_ref["sha256"]:
                raise ValueError("full-frame hash mismatch")
            mime = "image/png" if frame_path.suffix.lower() == ".png" else "image/jpeg"
            frames[frame_ref["path"]] = f"data:{mime};base64," + base64.b64encode(
                frame_path.read_bytes()
            ).decode("ascii")
        embedded.append(
            {
                "id": case["id"],
                "points": case["target_in_context"],
                "width": box[2] - box[0],
                "height": box[3] - box[1],
                "weather": case["weather"],
                "clipped": case["context_clipped"],
                "frame": frame_ref["path"],
                "image_size": case["image_size"],
                "frame_points": case["source"]["polygon"],
                "image": "data:image/png;base64,"
                + base64.b64encode(path.read_bytes()).decode("ascii"),
            }
        )
    payload = {
        "pilot": reference(workspace, output / "manifest.json", private=private),
        "cases": embedded,
        "frames": frames,
        "scope": SCOPE,
    }
    encoded = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    if len(encoded) > 50 * 1024 * 1024:
        raise ValueError("offline review exceeds 50 MiB; use a smaller pilot")
    template = Path(__file__).with_name("usability_review.html").read_text(encoding="utf-8")
    with (output / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__PILOT_DATA__", encoded))


def import_review(workspace: Path, pilot: Path, review_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    manifest, private = read_document(workspace, pilot, "manifest.json")
    review_file = reference(workspace, review_path, private=True)
    review = from_dict(
        Review, json.loads((workspace / review_file["path"]).read_text(encoding="utf-8"))
    )
    private |= (workspace / review_file["path"]).is_relative_to((workspace / "private").resolve())
    expected_ref = reference(workspace, pilot / "manifest.json", private=private)
    if to_dict(review.pilot) != expected_ref:
        raise ValueError("review belongs to another pilot manifest/hash")
    expected = {case["id"] for case in manifest["cases"]}
    if {r.id for r in review.labels} != expected:
        raise ValueError("review must contain exactly the pilot case ids, including pending cases")
    by_id = {r.id: r for r in review.labels}
    conflicts = []
    for case in manifest["cases"]:
        label = by_id[case["id"]].label
        occupied = case["source"]["occupied"]
        if (occupied == 1 and label in ("empty_clear", "empty_obstructed")) or (
            occupied == 0 and label == "occupied"
        ):
            conflicts.append(case["id"])
    counts = dict(Counter(r.label for r in review.labels))
    output = reserve(workspace, "camera_pv_usability_review", private)
    write_json(output / "review.json", review)
    summary = {
        "counts": counts,
        "review_kind": review.review_kind,
        "reviewer": review.reviewer,
        "source_occupancy_conflicts": conflicts,
        "scope": SCOPE,
        "pilot": expected_ref,
        "review_source": review_file,
        "training_ready": False,
        "reason": "annotation feasibility pilot, train days only; requires reviewed labels "
        "and a separate whole-day validation/test protocol before classifier training",
        "provenance": capture_provenance(workspace),
    }
    write_json(output / "summary.json", summary)
    page = os.path.relpath(workspace / pilot / "review.html", output).replace("\\", "/")
    lines = [
        "# Visible-obstruction annotation pilot", "",
        f"Reviewer: {review.reviewer}; kind: **{review.review_kind}**", "", SCOPE, "",
        "Assistant visual labels are provisional and require human review.", "",
        "| Label | Count |", "| --- | ---: |",
        *(f"| {label} | {counts.get(label, 0)} |" for label in (*LABELS, "pending")),
        "", f"Source-occupancy conflicts to inspect: {len(conflicts)}.",
        "", f"[Open the offline annotation form]({page})", "",
        "Training ready: **False**. " + summary["reason"],
        "No classifier was trained or evaluated for visible obstruction.", "",
    ]
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    finish(output, ("review.json", "summary.json", "report.md"))
    return output


def diagnostics(workspace: Path, pilot: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    manifest, private = read_document(workspace, pilot, "manifest.json")
    output = reserve(workspace, "camera_pv_usability_diagnostics", private)
    font = ImageFont.load_default(size=17)
    files = []
    for start in range(0, len(manifest["cases"]), 6):
        canvas = Image.new("RGB", (1260, 660), "#eef0f3")
        draw = ImageDraw.Draw(canvas)
        for offset, case in enumerate(manifest["cases"][start:start + 6]):
            path = workspace_file(workspace, case["context"]["path"], private=private)
            with Image.open(path) as source:
                image = source.convert("RGB")
            overlay = ImageDraw.Draw(image)
            points = [tuple(p) for p in case["target_in_context"]]
            overlay.line([*points, points[0]], fill="#00ffdc", width=2)
            image = ImageOps.contain(image, (416, 290))
            x, y = (offset % 3) * 420, (offset // 3) * 330
            canvas.paste(image, (x + (420 - image.width) // 2, y + 32))
            draw.text((x + 4, y + 3), f"{start + offset + 1}: {case['id']}",
                      font=font, fill="black")
        name = f"sheet_{start // 6 + 1:02d}.jpg"
        with (output / name).open("xb") as stream:
            canvas.save(stream, format="JPEG", quality=94)
        files.append(name)
    write_json(output / "source.json", {
        "pilot": reference(workspace, pilot / "manifest.json", private=private),
        "purpose": "visual inspection sheets only; no generated or inferred labels",
        "provenance": capture_provenance(workspace),
    })
    finish(output, ("source.json", *files))
    return output


def shortlist(workspace: Path, pilot: Path, review_path: Path, ids: list[str]) -> Path:
    """A few illustrated, explicitly provisional cases instead of a labeling assignment."""
    manifest, private = read_document(workspace, pilot, "manifest.json")
    review_ref = reference(workspace, review_path, private=True)
    private |= (workspace / review_ref["path"]).is_relative_to((workspace / "private").resolve())
    review = from_dict(Review, json.loads(
        (workspace / review_ref["path"]).read_text(encoding="utf-8"),
    ))
    pilot_ref = reference(workspace, pilot / "manifest.json", private=private)
    if to_dict(review.pilot) != pilot_ref or review.review_kind != "assistant_visual":
        raise ValueError("shortlist requires matched provisional visual review")
    cases = {c["id"]: c for c in manifest["cases"]}
    labels = {r.id: r for r in review.labels}
    if (not 1 <= len(ids) <= 24 or len(set(ids)) != len(ids)
            or any(i not in cases or i not in labels for i in ids)):
        raise ValueError("shortlist requires 1-24 unique, reviewed pilot cases")
    output = reserve(workspace, "camera_pv_usability_shortlist", private)
    sections = []

    def picture(identity, points, size):
        path = workspace_file(workspace, identity["path"], private=private)
        if sha256_file(path) != identity["sha256"]:
            raise ValueError("shortlist source image hash mismatch")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        coords = " ".join(f"{x},{y}" for x, y in points)
        width, height = size
        return (f'<div class="picture"><img alt="Oceniane miejsce" src="data:{mime};base64,{data}">'
                f'<svg viewBox="0 0 {width} {height}"><polygon points="{coords}"/></svg></div>')

    for index, identifier in enumerate(ids, 1):
        case, label = cases[identifier], labels[identifier]
        box = case["context_box"]
        context = picture(case["context"], case["target_in_context"],
                          (box[2] - box[0], box[3] - box[1]))
        frame = picture(case["frame"], case["source"]["polygon"], case["image_size"])
        sections.append(
            f'<article><h2>{index}. {html.escape(identifier)}</h2>'
            f'<p>Ocena robocza: <b>{html.escape(label.label)}</b></p>'
            f'<p>{html.escape(label.note)}</p>{context}'
            f'<details><summary>Pełna klatka</summary>{frame}</details></article>'
        )
    page = '''<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>Przypadki do rozpatrzenia — widoczna blokada</title>
<style>body{font:17px system-ui;max-width:1050px;margin:25px auto;padding:0 18px;
background:#f3f5f7;color:#16222d}
p{line-height:1.55}h1{font-size:1.65rem}h2{font-size:1.1rem}
article{background:white;padding:18px;margin:25px 0}
.picture{position:relative;max-width:800px}.picture img{width:100%;display:block}
.picture svg{position:absolute;inset:0;width:100%;height:100%}
polygon{fill:none;stroke:#00ffdc;stroke-width:3;vector-effect:non-scaling-stroke}details{margin-top:15px}</style>
<h1>Krótka lista przypadków z otoczeniem</h1>
<p>Turkusowy kontur wskazuje miejsce. To wstępna ocena asystenta z obrazu,
nie zatwierdzone etykiety uczące ani pomiar dostępnej szerokości.
Sam rzut dachu lub maski samochodu na kontur nie dowodzi fizycznej blokady na ziemi.
Przypadek porównawczy „empty_clear” oznacza brak widocznej blokady,
bez gwarancji wygody parkowania.</p>'''
    with (output / "examples.html").open("x", encoding="utf-8") as stream:
        stream.write(page + "\n".join(sections) + "</html>")
    write_json(output / "manifest.json", {
        "scope": SCOPE, "pilot": pilot_ref, "review": review_ref,
        "examples": [to_dict(labels[i]) for i in ids], "training_ready": False,
        "provenance": capture_provenance(workspace),
    })
    finish(output, ("manifest.json", "examples.html"))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument(
        "--config", type=Path, default=Path("applications/camera_pv/usability_pilot.json")
    )
    p = commands.add_parser("import-review")
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p = commands.add_parser("diagnostics")
    p.add_argument("--pilot", type=Path, required=True)
    p = commands.add_parser("shortlist")
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "prepare":
        config_path = (workspace / args.config).resolve(strict=True)
        private_config = config_path.is_relative_to((workspace / "private").resolve())
        config_path = workspace_file(
            workspace, config_path.relative_to(workspace).as_posix(), private=private_config
        )
        spec = from_dict(PilotSpec, json.loads(config_path.read_text(encoding="utf-8")))
        output = prepare(workspace, args.prepared, spec, private_config=private_config)
    elif args.command == "import-review":
        output = import_review(workspace, args.pilot, args.review)
    elif args.command == "diagnostics":
        output = diagnostics(workspace, args.pilot)
    else:
        output = shortlist(workspace, args.pilot, args.review, args.ids)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
