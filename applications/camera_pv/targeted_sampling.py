"""Bounded reproducible training-only group/class oversampling, with explicit repeats."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

from edge_ai.utils.serialization import positive, validate_types


@dataclass(frozen=True)
class SamplingSpec:
    groups: dict[str, tuple[int, ...]]
    target_share: float = 0.2
    minimum_bucket_unique: int = 10
    max_extra_repeats: int = 8
    seed: int = 7

    def __post_init__(self) -> None:
        validate_types(self)
        if not self.groups or not 0 < self.target_share <= 0.5:
            raise ValueError("nonempty focused groups and bounded sampling share required")
        for camera, slots in self.groups.items():
            if camera not in ("UFPR05", "UFPR04") or not slots or len(set(slots)) != len(slots):
                raise ValueError("invalid focused camera/slots")
            for slot in slots:
                positive(slot, "focused slot")
        positive(self.minimum_bucket_unique, "bucket diversity")
        positive(self.max_extra_repeats, "repetition cap")
        positive(self.seed, "seed", zero=True)


def build_bank(rows: list[dict], spec: SamplingSpec) -> tuple[list[int], dict]:
    if not rows or any(r["role"] != "train" or r["label"] not in (0, 1) for r in rows):
        raise ValueError("sampling accepts labeled training rows only")
    keys = [(r["camera"], r["timestamp"], r["slot_id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("unique source pool must not contain duplicate targets")
    focused = {(c, s) for c, slots in spec.groups.items() for s in slots}
    hard_count = sum((r["camera"], r["slot_id"]) in focused for r in rows)
    extra = max(
        0, math.ceil((spec.target_share * len(rows) - hard_count) / (1 - spec.target_share))
    )
    buckets = [(c, s, label) for c, s in sorted(focused) for label in (0, 1)]
    indices = list(range(len(rows)))
    reports = []
    rng = random.Random(spec.seed)
    for number, (camera, slot, label) in enumerate(buckets):
        quota = extra // len(buckets) + (number < extra % len(buckets))
        full = [
            i
            for i, r in enumerate(rows)
            if (r["camera"], r["slot_id"], r["label"]) == (camera, slot, label)
        ]
        priority = [i for i in full if rows[i]["priority"]]
        needed = max(spec.minimum_bucket_unique, math.ceil(quota / spec.max_extra_repeats))
        chosen = priority if len(priority) >= needed else full
        if len(chosen) < needed:
            raise ValueError("insufficient group/class diversity under the repetition cap")
        shuffled = chosen.copy()
        rng.shuffle(shuffled)
        boost = [shuffled[i % len(shuffled)] for i in range(quota)]
        if boost and max(Counter(boost).values()) > spec.max_extra_repeats:
            raise ValueError("sampling repetition cap exceeded")
        indices.extend(boost)
        reports.append(
            {
                "camera": camera,
                "slot_id": slot,
                "label": label,
                "unique": len(full),
                "priority_unique": len(priority),
                "used_priority": chosen is priority,
                "boost": quota,
                "boost_unique": len(set(boost)),
            }
        )
    share = (hard_count + extra) / len(indices)
    if share + 1e-12 < spec.target_share:
        raise ValueError("focused mass does not meet the preregistered target")
    return indices, {
        "unique_source_count": len(rows),
        "effective_epoch_count": len(indices),
        "focused_unique_count": hard_count,
        "extra_draws": extra,
        "effective_focused_share": share,
        "buckets": reports,
        "all_unique_sources_retained": True,
    }
