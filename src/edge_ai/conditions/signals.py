"""Diagnostics from executed model outputs only; no labels or implicit inference."""

from math import exp, fsum, log

from edge_ai.conditions.observations import AdequacySignals, ModelSignal


def entropy_nats(scores) -> float:
    maximum = max(scores.logits)
    shifted = [value - maximum for value in scores.logits]
    weights = [exp(value) for value in shifted]
    total = fsum(weights)
    return max(0.0, fsum(weight / total * (log(total) - value)
                         for weight, value in zip(weights, shifted) if weight > 0))


def adequacy_signals(outputs, small_id: str, large_id: str) -> AdequacySignals:
    models = tuple(ModelSignal(key, scores.confidence, entropy_nats(scores), len(scores.logits))
                   for key, scores in outputs.items())
    roles = (("small", small_id), ("large", large_id))
    missing = [name for name, key in roles if key not in outputs]
    if missing:
        return AdequacySignals(models, None, "_and_".join(missing) + "_not_executed")
    differs = outputs[small_id].prediction != outputs[large_id].prediction
    return AdequacySignals(models, differs, None)
