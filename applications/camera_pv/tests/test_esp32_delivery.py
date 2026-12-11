"""Receipt persistence and ID conflicts, including repeat after receiver restart."""

import io
import zlib
from pathlib import Path

import pytest

from applications.camera_pv.esp32_delivery import HEADER, MAGIC, Receiver, decode_record
from applications.camera_pv.esp32_delivery_prepare import build
from applications.camera_pv.esp32_delivery_results import inspect_lifecycle


def record(sequence=7, decision=1):
    Image = pytest.importorskip("PIL.Image")
    output = io.BytesIO()
    Image.new("RGB", (640, 360), "red").save(output, format="JPEG")
    jpeg = output.getvalue()
    return (
        HEADER.pack(
            MAGIC, sequence, 640, 360, len(jpeg), 123, -123, decision, zlib.crc32(jpeg), 456
        )
        + jpeg
    )


def test_committed_record_survives_receiver_reopen_and_lost_ack(tmp_path):
    path = tmp_path / "receiver.sqlite3"
    payload = record()
    code, received = Receiver(path).accept("node", 7, payload)
    assert code == 201 and received["payload_crc"] == zlib.crc32(payload)
    # Treat first reply as lost. New receiver sees committed payload and acknowledges it.
    reopened = Receiver(path)
    assert reopened.accept("node", 7, payload)[0] == 200
    assert len(reopened.rows()) == 1
    with pytest.raises(ValueError, match="conflicting"):
        reopened.accept("node", 7, record(decision=0))
    assert len(reopened.rows()) == 1


def test_partial_or_misaddressed_record_never_enters_database(tmp_path):
    receiver = Receiver(tmp_path / "receiver.sqlite3")
    data = record()
    for bad in (data[:20], data[:-1], data[:-10] + b"corrupted!"):
        with pytest.raises((ValueError, OSError)):
            receiver.accept("node", 7, bad)
    with pytest.raises(ValueError, match="identity"):
        receiver.accept("node", 8, data)
    assert not receiver.rows()


def test_native_record_parser_requires_expected_magic_and_jpeg_crc():
    data = record()
    with pytest.raises(ValueError, match="layout"):
        decode_record(b"BADMAGIC" + data[8:])
    assert decode_record(data)["jpeg"]["width"] == 640


def native_trace():
    return (Path(__file__).parent / "fixtures/esp32_delivery_uart.txt").read_text()


def test_native_flash_queue_trace_survives_both_reset_boundaries():
    result = inspect_lifecycle(native_trace(), 6)
    assert result["accepted"] == result["acknowledged"] == 6
    assert result["maximum_pending_records"] == 2
    assert result["boots"] == [(0, 0, 0), (1, 1, 1), (2, 3, 1)]


@pytest.mark.parametrize(
    "before,after",
    [
        ("Q_ACK 3", "MISSING 3"),
        ("Q_BOOT 2 3 1", "Q_BOOT 2 3 0"),
        ("Q_ACCEPT 2", "Q_ACCEPT 1"),
        ("SYS_DONE 6 0", "SYS_DONE 6 1"),
        ("SYS_SELF_TEST 0", "SYS_SELF_TEST -1"),
    ],
)
def test_native_missing_records_or_false_success_are_rejected(before, after):
    with pytest.raises(ValueError):
        inspect_lifecycle(native_trace().replace(before, after, 1), 6)


def test_native_build_refuses_completed_study_before_loading_sdk(tmp_path):
    study = tmp_path / "closed"
    study.mkdir()
    marker = study / "complete.json"
    marker.write_text("immutable marker")
    with pytest.raises(ValueError, match="completed"):
        build(tmp_path, study)
    assert marker.read_text() == "immutable marker"
    assert list(study.iterdir()) == [marker]
