"""Validate raw native UART independently of firmware pass flags."""

from __future__ import annotations

import math
import re


def summarize_uart(text: str, protocol: dict) -> dict:
    cases = protocol["cases"]
    expected_count = protocol["plan"]["probe_count"]
    found = re.findall(r"EDGEAI_RESULT (\d+) (-?\d+) (-?\d+) (\d+) ([01]) ([01]) ([01])", text)
    done = re.findall(r"EDGEAI_DONE (\d+) (\d+)", text)
    self_test = re.findall(r"EDGEAI_SELF_TEST (-?\d+)", text)
    physical = re.findall(r"EDGEAI_PSRAM (\d+)", text)
    if len(found) != expected_count or [int(row[0]) for row in found] != list(
        range(expected_count)
    ):
        raise ValueError("native probe results incomplete, duplicated or reordered")
    if (
        len(done) != 1
        or done[0][0] != str(expected_count)
        or len(self_test) != 1
        or "EDGEAI_FAIL" in text
    ):
        raise ValueError("native model self-test or final completion missing")
    if physical != [str(protocol["plan"]["psram_bytes"])]:
        raise ValueError("native physical PSRAM does not match the requested budget")
    cut = protocol["threshold"]
    margin = math.log(cut / (1 - cut))
    maximum = 0
    rows = []
    for raw, expected in zip(found, cases):
        index, free, occupied, reported_error, argmax, decision, passed = map(int, raw)
        if not all(-32768 <= q <= 32767 for q in (free, occupied)):
            raise ValueError("native output is not INT16")
        error = max(abs(q - old) for q, old in zip((free, occupied), expected["expected_codes"]))
        actual_argmax = int(occupied > free)
        actual_decision = int((free - occupied) * 2.0 ** protocol["output_exponent"] >= margin)
        argmax_matches = actual_argmax == expected["argmax"]
        decision_matches = actual_decision == expected["free_decision"]
        valid = (
            error <= protocol["plan"]["maximum_output_code_difference"]
            and argmax_matches
            and decision_matches
        )
        if (
            error != reported_error
            or actual_argmax != argmax
            or actual_decision != decision
            or int(valid) != passed
        ):
            raise ValueError("firmware result flags disagree with independent recomputation")
        maximum = max(maximum, error)
        rows.append(
            {
                "index": index,
                "codes": [free, occupied],
                "error": error,
                "argmax": actual_argmax,
                "free_decision": actual_decision,
                "argmax_matches": argmax_matches,
                "free_decision_matches": decision_matches,
                "passes": valid,
            }
        )
    memory = {}
    for stage, caps, total, free, minimum, largest in re.findall(
        r"EDGEAI_MEMORY (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)", text
    ):
        caps, total, free, minimum, largest = map(int, (caps, total, free, minimum, largest))
        if not 0 <= minimum <= free <= total or not 0 <= largest <= free:
            raise ValueError("invalid emulated heap ledger")
        if stage not in memory:
            memory[stage] = {}
        if str(caps) in memory[stage]:
            raise ValueError("duplicate emulated heap ledger")
        memory[stage][str(caps)] = {
            "total": total,
            "free": free,
            "minimum_free": minimum,
            "largest_free_block": largest,
            "peak_allocated": total - minimum,
        }
    stages = ("before_model", "model_loaded", "after_probes", "after_release")
    if set(memory) != set(stages) or any(set(memory[s]) != {"1024", "2052"} for s in stages):
        raise ValueError("emulated heap ledger is incomplete")
    if memory["after_probes"]["1024"]["total"] > protocol["plan"]["psram_bytes"]:
        raise ValueError("emulated heap exceeds the physical PSRAM budget")
    failures = int(self_test[0] != "0") + sum(not row["passes"] for row in rows)
    if int(done[0][1]) != failures:
        raise ValueError("native final failure count disagrees with independent recomputation")
    return {
        "probe_count": expected_count,
        "maximum_output_code_difference": maximum,
        "all_decisions_match": all(
            row["argmax_matches"] and row["free_decision_matches"] for row in rows
        ),
        "embedded_self_test_passed": self_test == ["0"],
        "strict_numerical_check_passed": failures == 0,
        "numerical_mismatch_count": sum(
            row["error"] > protocol["plan"]["maximum_output_code_difference"] for row in rows
        ),
        "memory": memory,
        "rows": rows,
        "physical_board_verified": False,
        "hardware_time_s": None,
        "energy_j": None,
        "energy_estimate_j": None,
    }


def inspect_uart(text: str, protocol: dict) -> dict:
    result = summarize_uart(text, protocol)
    if not result["strict_numerical_check_passed"]:
        raise ValueError("native numerical parity failed despite a completed emulation")
    return result
