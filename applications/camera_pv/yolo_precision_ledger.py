"""Interpret allocation UART evidence separately from browser completion status."""

from __future__ import annotations

import re


def allocation_ledger(uart: str) -> dict:
    modes: dict[str, dict] = {}
    current = None
    memory = []
    for line in uart.splitlines():
        if match := re.fullmatch(r"EDGEAI_MODE param_copy=([01])", line.strip()):
            current = match[1]
            modes[current] = {"loaded": False, "failure": None}
        elif match := re.fullmatch(r"EDGEAI_MODEL_OK ([01]) (\d+) (\d+)", line.strip()):
            mode, inputs, outputs = match.groups()
            if mode != current:
                raise ValueError("model confirmation does not match active mode")
            modes[mode].update(loaded=True, inputs=int(inputs), outputs=int(outputs))
        elif line.startswith("EDGEAI_FAIL"):
            if current is None:
                raise ValueError("allocation failure without active mode")
            modes[current]["failure"] = line
        elif match := re.fullmatch(
            r"EDGEAI_MEMORY (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)", line.strip()
        ):
            stage, caps, total, free, minimum, largest = match.groups()
            memory.append(dict(stage=stage, caps=int(caps), total=int(total), free=int(free),
                               minimum=int(minimum), largest=int(largest)))
    return {
        "modes": modes,
        "memory": memory,
        "both_modes_completed": "EDGEAI_DONE 0 0" in uart
        and all(modes.get(mode, {}).get("loaded") for mode in ("0", "1"))
        and all(item["failure"] is None for item in modes.values()),
        "inference_tested": False,
    }
