"""CPU setup/ROI preparation timings and separate traced allocation samples."""

from __future__ import annotations

import time
import tracemalloc

from applications.camera_pv.brightness_contrast import (
    build_tables,
    corrected_packed,
    fused_bilinear,
)
from applications.camera_pv.esp32_checkpoints import Journal, process_case
from applications.camera_pv.esp32_preprocessing import bilinear_roi
from edge_ai.utils.artifacts import sha256_file


def traced_peak(function):
    """Extra tracked allocations above live input data; not complete native/OS RSS."""
    if tracemalloc.is_tracing():
        raise RuntimeError("memory probe requires an isolated allocation-trace scope")
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    result = function()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return {
        "current_extra_bytes": max(0, current - before),
        "peak_extra_bytes": max(0, peak - before),
    }


def cost_and_parity(w, out, p, parent, frames, paused, guard):
    import numpy as np

    representatives = list(
        {r["timestamp"]: r for r in reversed(frames.data.validation.rows)}.values()
    )
    representatives.sort(key=lambda r: r["timestamp"])
    conditions = [c for c in parent["conditions"] if c["name"] in p["plan"]["conditions"]]
    entries = [(r, c) for c in conditions for r in representatives]
    if len(representatives) != p["plan"]["cost"]["val_frames"]:
        raise ValueError("unexpected VAL profile frame population")
    geometries = list(frames.data.gs.values())
    if len(geometries) != p["plan"]["cost"]["slots_per_frame"]:
        raise ValueError("unexpected fixed ROI count")
    protocol_sha = sha256_file(out / "protocol.json")
    parity = Journal(
        w, out / "cases/fused_reference_parity", protocol_sha, "fused_reference_parity"
    )

    def control(i):
        row, c = entries[i]
        f = frames.frame(row, "validation", c)
        reference = corrected_packed(f["packed"], f["tables"])
        for g in geometries:
            expected = bilinear_roi(reference, g, frames.data.lut)
            actual = fused_bilinear(f["packed"], g, frames.data.lut, f["tables"])
            if not np.array_equal(expected, actual):
                raise ValueError("fused input differs from straightforward whole-frame correction")
        return {
            "index": i,
            "timestamp": row["timestamp"],
            "condition": c["name"],
            "rois_verified": len(geometries),
            "passed": True,
            "lut_sha256": f["info"]["lut_sha256"],
        }

    if not process_case(parity, len(entries), control, paused, guard):
        return None
    costs = Journal(w, out / "cases/cost_profile", protocol_sha, "cost_profile")

    def profile(i):
        row, c = entries[i]
        f = frames.frame(row, "validation", c)

        def setup():
            return build_tables(f["packed"], f["valid"], frames.envelope, frames.spec)

        def original():
            for g in geometries:
                bilinear_roi(f["packed"], g, frames.data.lut)

        def corrected():
            for g in geometries:
                fused_bilinear(f["packed"], g, frames.data.lut, f["tables"])

        for _ in range(p["plan"]["cost"]["warmup"]):
            setup()
            original()
            corrected()
        timings = []
        for n in range(p["plan"]["cost"]["repetitions"]):
            sample = {
                "repetition": n,
                "order": ["original", "corrected"] if n % 2 == 0 else ["corrected", "original"],
            }
            started = time.perf_counter()
            setup()
            sample["setup_seconds"] = time.perf_counter() - started
            for name in sample["order"]:
                started = time.perf_counter()
                (original if name == "original" else corrected)()
                sample[name + "_seconds"] = time.perf_counter() - started
            timings.append(sample)
        tracking_probe = traced_peak(lambda: np.empty(2**20, dtype=np.uint8))
        return {
            "index": i,
            "timestamp": row["timestamp"],
            "condition": c["name"],
            "gain": f["info"]["gain"],
            "timings": timings,
            "traced_allocations": {
                "setup": traced_peak(setup),
                "original_rois": traced_peak(original),
                "corrected_rois": traced_peak(corrected),
            },
            "numpy_payload_tracking_probe": tracking_probe,
            "numpy_payload_tracked": tracking_probe["peak_extra_bytes"] >= 2**20,
            "retained_lookup_payload_bytes": sum(t.nbytes for t in f["tables"]),
            "baseline_packed_frame_payload_bytes": f["packed"].nbytes,
            "extra_corrected_full_frame_buffers": 0,
            "scope": "Host-only setup and sequential100-ROI integer input preparation. "
            "Acquisition, provenance hashes, parity copies, float input tensors and "
            "neural forward excluded. Traced Python/NumPy allocations can exclude "
            "Pillow/native/OS buffers; not total RSS or MCU RAM.",
        }

    if not process_case(
        costs,
        len(entries),
        profile,
        paused,
        guard,
        1,
        lambda n: print("COST_FRAME", n, "/", len(entries), flush=True),
    ):
        return None
    return {
        "parity": parity.read(),
        "raw_profiles": costs.read(),
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_fit_verified": False,
    }
