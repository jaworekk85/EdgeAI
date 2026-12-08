import json
import os
import subprocess
import sys

import pytest

from applications.camera_pv import pklot, usability
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.serialization import from_dict


@pytest.fixture
def pilot_source(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    from edge_ai.utils.provenance import Provenance

    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00", {"fixture": "1"})
    for module in (pklot, usability):
        monkeypatch.setattr(module, "capture_provenance", lambda *a, **k: fake)
    root = tmp_path / "data/raw"
    days = {
        "2013-01-01": "train",
        "2013-01-02": "train",
        "2013-01-03": "validation",
        "2013-01-04": "test",
    }
    for index, (day, split) in enumerate(days.items()):
        for minute in (0, 5):
            directory = root / "UFPR05" / ("Rainy" if index == 0 else "Sunny") / day
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{day}_10_{minute:02d}_00.png"
            image = Image.new("RGB", (40, 30), (index * 40, minute * 10, 100))
            image.putpixel((39, 29), (255, 0, 0))
            image.save(path)
            slots = ""
            for slot, x, y, occupied in ((1, 5, 5, 0), (2, 20, 5, 1), (37, 28, 16, 0)):
                slots += f'<space id="{slot}" occupied="{occupied}"><contour>'
                for px, py in ((x, y), (x + 8, y), (x + 8, y + 10), (x, y + 10)):
                    slots += f'<point x="{px}" y="{py}"/>'
                slots += "</contour></space>"
            path.with_suffix(".xml").write_text('<parking id="ufpr05">' + slots + "</parking>")
    prepared = pklot.prepare_subset(
        tmp_path,
        root,
        pklot.Selection("UFPR05", (1, 2), days, 2),
        source_description="generated usability fixture",
    )
    return tmp_path, prepared


def make_pilot(pilot_source):
    workspace, source = pilot_source
    output = usability.prepare(workspace, source, usability.PilotSpec())
    manifest, private = usability.read_document(workspace, output, "manifest.json")
    return workspace, output, manifest, private


def review_value(workspace, pilot, manifest, **kwargs):
    value = {
        "schema_version": 1,
        "pilot": usability.reference(workspace, pilot / "manifest.json", private=True),
        "reviewer": "fixture",
        "review_kind": "human",
        "scope": usability.SCOPE,
        "labels": [{"id": c["id"], "label": "pending", "note": ""} for c in manifest["cases"]],
    }
    value.update(kwargs)
    return value


def test_context_pixels_unmasked_local_coordinates_and_train_only_sampling(pilot_source):
    Image = pytest.importorskip("PIL.Image")
    workspace, pilot, manifest, private = make_pilot(pilot_source)
    assert not private and len(manifest["cases"]) == 4
    assert {c["source"]["split"] for c in manifest["cases"]} == {"train"}
    assert len({c["source"]["timestamp"] for c in manifest["cases"]}) == 2
    assert all(c["label"] == "pending" for c in manifest["cases"])
    for case in manifest["cases"]:
        source = case["source"]
        with Image.open(workspace / source["image"]["path"]) as image:
            with Image.open(workspace / case["context"]["path"]) as crop:
                assert crop.tobytes() == image.crop(case["context_box"]).tobytes()
        x, y = case["context_box"][:2]
        assert case["target_in_context"] == [[px - x, py - y] for px, py in source["polygon"]]
        assert case["frame"]["sha256"] == source["image"]["sha256"]
    a = usability.select_frames(
        json.loads((pilot_source[1] / "manifest.json").read_text())["samples"],
        usability.PilotSpec(),
    )
    b = usability.select_frames(
        json.loads((pilot_source[1] / "manifest.json").read_text())["samples"],
        usability.PilotSpec(),
    )
    assert a == b
    assert usability.context_box((1, 2, 5, 6), (10, 10), 1.0) == ((0, 0, 9, 10), True)
    html = (pilot / "review.html").read_text(encoding="utf-8")
    assert "__PILOT_DATA__" not in html and "data:image/png;base64," in html
    assert "fetch(" not in html and "http://" not in html and "https://" not in html
    assert 'review_kind:"human"' in html


def test_unknown_is_distinct_from_pending_and_requires_evidence():
    with pytest.raises(ValueError, match="evidence note"):
        usability.ReviewLabel("case", "unknown")
    with pytest.raises(ValueError, match="evidence note"):
        usability.ReviewLabel("case", "empty_obstructed")
    assert usability.ReviewLabel("case").label == "pending"
    assert usability.ReviewLabel("case", "empty_clear").label == "empty_clear"
    with pytest.raises(ValueError):
        usability.PilotSpec(context_margin=float("nan"))


def test_import_exclusive_binding_partial_labels_and_provisional_status(pilot_source):
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    value = review_value(workspace, pilot, manifest, review_kind="assistant_visual")
    value["labels"][0].update(label="empty_clear", note="visible ground, provisional")
    path = workspace / "review.json"
    usability.write_json(path, value)
    first = usability.import_review(workspace, pilot, path)
    second = usability.import_review(workspace, pilot, path)
    assert first != second
    summary, _ = usability.read_document(workspace, first, "summary.json")
    assert summary["review_kind"] == "assistant_visual"
    assert not summary["training_ready"]
    assert summary["counts"] == {"empty_clear": 1, "pending": 3}
    value["pilot"]["sha256"] = "0" * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="another pilot"):
        usability.import_review(workspace, pilot, path)
    value["pilot"]["sha256"] = sha256_file(pilot / "manifest.json")
    value["labels"].pop()
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="exactly the pilot"):
        usability.import_review(workspace, pilot, path)


def test_private_config_and_private_review_never_make_public_outputs(pilot_source):
    workspace, source = pilot_source
    output = usability.prepare(workspace, source, usability.PilotSpec(), private_config=True)
    assert output.is_relative_to(workspace / "private/artifacts")
    manifest, _ = usability.read_document(workspace, output, "manifest.json")
    value = review_value(workspace, output, manifest)
    path = workspace / "private/review.json"
    usability.write_json(path, value)
    result = usability.import_review(workspace, output, path)
    assert result.is_relative_to(workspace / "private/artifacts")
    case = manifest["cases"][0]
    (workspace / case["context"]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash/path"):
        usability.import_review(workspace, output, path)


def test_review_rejects_duplicate_ids_and_html_payload_escapes_script(pilot_source):
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    value = review_value(workspace, pilot, manifest)
    value["labels"][1]["id"] = value["labels"][0]["id"]
    with pytest.raises(ValueError, match="unique cases"):
        from_dict(usability.Review, value)
    document = json.loads((pilot / "manifest.json").read_text())
    document["cases"][0]["weather"] = "</script><script>window.injected=true</script>"
    # A separate incomplete export is a test fixture, never mutate completed pilot output.
    output = usability.reserve(workspace, "camera_pv_usability_fixture", False)
    usability.write_json(output / "manifest.json", document)
    usability.render_review(workspace, output, private=False)
    content = (output / "review.html").read_text(encoding="utf-8")
    assert "</script><script>window.injected" not in content
    assert "\\u003c/script>" in content


def test_usability_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.usability; "
                "assert not any(x in sys.modules for x in ('torch','numpy','PIL','onnxruntime'))"
            ),
        ],
        check=True,
    )


def test_expanded_slots_are_read_from_source_xml_without_automatic_labels(pilot_source):
    Image = pytest.importorskip("PIL.Image")
    workspace, source = pilot_source
    output = usability.prepare(workspace, source, usability.PilotSpec(
        all_annotation_slots=True, source_empty_only=True, max_cases=4,
    ))
    manifest, _ = usability.read_document(workspace, output, "manifest.json")
    assert manifest["eligible_source_cases"] == 4
    assert manifest["annotation_slots_considered"] == 6
    assert {c["source"]["slot_id"] for c in manifest["cases"]} == {1, 37}
    assert len({c["source"]["timestamp"] for c in manifest["cases"]}) == 2
    for case in manifest["cases"]:
        assert case["source"]["occupied"] == 0 and case["label"] == "pending"
        with Image.open(workspace / case["source"]["image"]["path"]) as image:
            with Image.open(workspace / case["source"]["crop"]["path"]) as target:
                assert target.tobytes() == image.crop(case["source"]["box"]).tobytes()
    cap = usability.prepare(workspace, source, usability.PilotSpec(
        all_annotation_slots=True, source_empty_only=True, max_cases=2,
    ))
    selected, _ = usability.read_document(workspace, cap, "manifest.json")
    assert len({c["source"]["timestamp"] for c in selected["cases"]}) == 2


def test_shortlist_stays_provisional_and_binds_selected_source_cases(pilot_source):
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    value = review_value(workspace, pilot, manifest, review_kind="assistant_visual")
    value["labels"][0].update(label="unknown", note="Occluded border; no ground-plane evidence.")
    path = workspace / "provisional.json"
    usability.write_json(path, value)
    identifiers = [manifest["cases"][0]["id"], manifest["cases"][1]["id"]]
    result = usability.shortlist(workspace, pilot, path, identifiers)
    stored, _ = usability.read_document(workspace, result, "manifest.json")
    assert not stored["training_ready"] and len(stored["examples"]) == 2
    assert stored["pilot"] == value["pilot"]
    page = (result / "examples.html").read_text(encoding="utf-8")
    assert page.count("<article>") == 2 and "data:image/png;base64," in page
    assert "<polygon points=" in page and "Occluded border" in page
    with pytest.raises(ValueError, match="unique"):
        usability.shortlist(workspace, pilot, path, [identifiers[0]] * 2)
    value["pilot"]["sha256"] = "0" * 64
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="matched provisional"):
        usability.shortlist(workspace, pilot, path, identifiers)


@pytest.mark.skipif(
    not os.environ.get("EDGEAI_BROWSER"), reason="opt-in installed headless browser"
)
def test_offline_review_export_resume_and_validation_in_browser(pilot_source, tmp_path):
    workspace, pilot, _, _ = make_pilot(pilot_source)
    harness = r"""
<script>
(async()=>{
 try{
  const check=(v,m)=>{if(!v)throw Error(m);};
  check(labels.length===4 && labels.every(x=>x.label==="pending"),"initial state");
  changeLabel("empty_clear");$("note").value="fixture context";
  $("note").dispatchEvent(new Event("input"));$("next").click();$("previous").click();
  check($("note").value==="fixture context","note persistence");
  let exported;
  URL.createObjectURL=b=>{exported=b;return "blob:fixture";};
  HTMLAnchorElement.prototype.click=function(){};
  $("reviewer").value="Browser fixture";changeLabel("unknown");
  $("note").value="";$("note").dispatchEvent(new Event("input"));$("save").click();
  check($("message").textContent.includes("uzasadnienie"),"evidence guard");
  $("note").value="occluded";$("note").dispatchEvent(new Event("input"));$("save").click();
  const value=JSON.parse(await exported.text());
  check(value.review_kind==="human" && value.labels[0].label==="unknown","export");
  check(value.pilot.sha256===pilot.pilot.sha256,"manifest binding");
  changeLabel("occupied");
  const load=async data=>{
   const transfer=new DataTransfer();transfer.items.add(new File([JSON.stringify(data)],"r.json"));
   $("load").files=transfer.files;await $("load").onchange();
  };
  await load({...value,pilot:{...value.pilot,sha256:"0".repeat(64)}});
  check(labels[0].label==="occupied","wrong pilot must not load");
  await load(value);check(labels[0].label==="unknown","resume");
  check($("message").textContent.includes("Wczytano"),"resume confirmation");
  document.documentElement.dataset.browserTest="passed";
 }catch(error){document.documentElement.dataset.browserTest="failed:"+error.message;}
})();
</script>"""
    page = tmp_path / "browser-fixture.html"
    page.write_text(
        (pilot / "review.html")
        .read_text(encoding="utf-8")
        .replace(
            "</html>",
            harness + "</html>",
        ),
        encoding="utf-8",
    )
    options = [
        os.environ["EDGEAI_BROWSER"],
        "--headless=new",
        "--no-first-run",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-extensions",
        "--disable-gpu",
        "--no-default-browser-check",
        "--dump-dom",
        "--virtual-time-budget=5000",
        f"--user-data-dir={tmp_path / 'browser-profile'}",
        page.as_uri(),
    ]
    result = subprocess.run(
        options,
        capture_output=True,
        timeout=45,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    dom = result.stdout.decode("utf-8", errors="replace")
    assert 'data-browser-test="passed"' in dom, dom[:2000] + result.stderr.decode(errors="replace")
