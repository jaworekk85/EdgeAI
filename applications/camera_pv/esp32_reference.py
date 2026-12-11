"""Match native40-bit bias export: promote before rounding, not afterward."""

from __future__ import annotations


def promote_bias(value, bits: int):
    import torch

    if value is not None and bits == 40 and value.dtype == torch.float32:
        return value.double()
    return value


def native_executor(graph):
    """Keep grids/masters fixed; avoid float32 adding0.5 to a large integer."""
    from esp_ppq.executor import TorchExecutor

    class NativeReference(TorchExecutor):
        def quantize_function(self, tensor, config=None):
            if config is not None:
                tensor = promote_bias(tensor, config.num_of_bits)
            return super().quantize_function(tensor, config)

    return NativeReference(graph, device="cpu")
