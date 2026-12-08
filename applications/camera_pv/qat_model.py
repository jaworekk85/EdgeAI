"""Fixed-grid QAT of the verified ONNX graph; optional imports stay lazy.

Float master weights learn through 8-bit fake quantization. Export changes only
integer weight/bias initializers, retaining the source graph and its grids.
This interpreter supports the selected MobileNet, not arbitrary ONNX.
"""

from __future__ import annotations

import hashlib
from collections import Counter

from edge_ai.utils.artifacts import sha256_file


def parameter_hashes(model):
    return {
        n: hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for n, p in model.named_parameters()
    }


def grid_hashes(model):
    return {
        n: hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for n, p in model.named_buffers()
    }


def build_model(workspace, artifact):
    import numpy as np
    import onnx
    import torch
    import torch.nn.functional as functional
    from onnx import helper, numpy_helper

    path = workspace / artifact["path"]
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError("QAT source graph changed")
    raw = path.read_bytes()
    graph = onnx.load_model_from_string(raw).graph
    arrays = {t.name: numpy_helper.to_array(t).copy() for t in graph.initializer}
    allowed = {
        "QuantizeLinear",
        "DequantizeLinear",
        "Conv",
        "Gemm",
        "Add",
        "Mul",
        "HardSigmoid",
        "ReduceMean",
        "Relu",
        "Reshape",
    }
    if any(n.op_type not in allowed for n in graph.node):
        raise ValueError("unsupported operator in bounded QAT graph")
    nodes = [
        (
            n.op_type,
            tuple(n.input),
            tuple(n.output),
            {a.name: helper.get_attribute_value(a) for a in n.attribute},
        )
        for n in graph.node
    ]
    qoutputs = {o for op, _, outputs, _ in nodes if op == "QuantizeLinear" for o in outputs}
    for op, names, _, _ in nodes:
        if any(n in qoutputs for n in names) and op != "DequantizeLinear":
            raise ValueError("quantized dynamic values must feed DQ only")

    class FixedGridModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.masters = torch.nn.ParameterDict()
            self.constants = {}
            self.specs = {}
            for index, (name, value) in enumerate(arrays.items()):
                key = f"grid_{index}"
                self.register_buffer(key, torch.from_numpy(value))
                self.constants[name] = key
            for op, names, _, attrs in nodes:
                if op != "DequantizeLinear" or names[0] not in arrays:
                    continue
                name = names[0]
                value = arrays[name]
                if not ((value.dtype == np.int8 and value.ndim >= 2) or value.dtype == np.int32):
                    continue
                spec = (names[1], names[2], attrs.get("axis", 1))
                if name in self.specs:
                    if self.specs[name][1:] != spec:
                        raise ValueError("weight shared across incompatible grids")
                    continue
                key = f"p_{len(self.specs)}"
                self.specs[name] = (key, *spec)
                dtype = torch.float64 if value.dtype == np.int32 else torch.float32
                scale = self.constant(names[1]).to(dtype)
                zero = self.constant(names[2]).to(dtype)
                encoded = self.constant(name).to(dtype)
                scale = self.broadcast(scale, encoded, spec[2])
                zero = self.broadcast(zero, encoded, spec[2])
                self.masters[key] = torch.nn.Parameter((encoded - zero) * scale)

        def constant(self, name):
            return getattr(self, self.constants[name])

        @staticmethod
        def broadcast(value, tensor, axis):
            if value.numel() == 1:
                return value.reshape(())
            shape = [1] * tensor.ndim
            shape[axis] = -1
            return value.reshape(shape)

        def fake(self, value, scale, zero, axis):
            if zero.dtype == torch.int32:
                # Preserve INT32 bias codes in float64; identity STE through round/clamp.
                s = self.broadcast(scale.double(), value, axis)
                z = self.broadcast(zero.double(), value, axis)
                codes = (value.double() / s + z).round().clamp(-(2**31), 2**31 - 1)
                decoded = (
                    codes.float() - self.broadcast(zero.float(), value, axis)
                ) * self.broadcast(scale.float(), value, axis)
                return value.float() + (decoded - value.float()).detach()
            low, high = (0, 255) if zero.dtype == torch.uint8 else (-128, 127)
            if scale.numel() == 1:
                return torch.fake_quantize_per_tensor_affine(
                    value, float(scale), int(zero), low, high
                )
            return torch.fake_quantize_per_channel_affine(value, scale, zero.int(), axis, low, high)

        def forward(self, batch):
            values = {graph.input[0].name: batch}
            values.update({n: self.constant(n) for n in self.constants})
            for op, names, outputs, attrs in nodes:
                x = [values[n] for n in names]
                if op == "QuantizeLinear":
                    y = (x[0], x[1], x[2], attrs.get("axis", 1))
                elif op == "DequantizeLinear":
                    if names[0] in self.specs:
                        key, _, _, axis = self.specs[names[0]]
                        y = self.fake(self.masters[key], x[1], x[2], axis)
                    elif isinstance(x[0], tuple):
                        y = self.fake(*x[0])
                    else:
                        axis = attrs.get("axis", 1)
                        y = (
                            x[0].float() - self.broadcast(x[2].float(), x[0], axis)
                        ) * self.broadcast(x[1], x[0], axis)
                elif op == "Conv":
                    pads = attrs.get("pads", [0, 0, 0, 0])
                    if pads[:2] != pads[2:]:
                        raise ValueError("asymmetric Conv padding unsupported")
                    y = functional.conv2d(
                        x[0],
                        x[1],
                        x[2] if len(x) > 2 else None,
                        attrs.get("strides", [1, 1]),
                        pads[:2],
                        attrs.get("dilations", [1, 1]),
                        attrs.get("group", 1),
                    )
                elif op == "Gemm":
                    a = x[0].T if attrs.get("transA", 0) else x[0]
                    b = x[1].T if attrs.get("transB", 0) else x[1]
                    y = attrs.get("alpha", 1.0) * (a @ b)
                    if len(x) > 2:
                        y = y + attrs.get("beta", 1.0) * x[2]
                elif op == "Add":
                    y = x[0] + x[1]
                elif op == "Mul":
                    y = x[0] * x[1]
                elif op == "Relu":
                    y = x[0].relu()
                elif op == "HardSigmoid":
                    y = (x[0] * attrs.get("alpha", 0.2) + attrs.get("beta", 0.5)).clamp(0, 1)
                elif op == "ReduceMean":
                    axes = x[1].tolist() if len(x) > 1 else attrs["axes"]
                    if any(a % x[0].ndim == 0 for a in axes):
                        raise ValueError("QAT may not reduce batch axis")
                    y = x[0].mean(tuple(axes), keepdim=bool(attrs.get("keepdims", 1)))
                else:  # Lift only the source's final batch1 flatten for TRAIN.
                    shape = x[1].tolist()
                    if len(shape) != 2 or shape[0] != 1 or shape[1] not in (-1, x[0][0].numel()):
                        raise ValueError("unexpected source Reshape")
                    y = x[0].reshape(batch.shape[0], -1)
                if len(outputs) != 1:
                    raise ValueError("multi-output operator unsupported")
                values[outputs[0]] = y
            return values[graph.output[0].name]

        def export(self, target):
            saved = onnx.load_model_from_string(raw)
            replacements = {}
            for name, (key, scale_name, zero_name, axis) in self.specs.items():
                value = self.masters[key].detach().double()
                s = self.broadcast(self.constant(scale_name).double(), value, axis)
                z = self.broadcast(self.constant(zero_name).double(), value, axis)
                dtype = arrays[name].dtype
                limits = np.iinfo(dtype)
                encoded = (value / s + z).round().clamp(limits.min, limits.max)
                replacements[name] = encoded.cpu().numpy().astype(dtype)
            for tensor in saved.graph.initializer:
                if tensor.name in replacements:
                    tensor.CopyFrom(
                        numpy_helper.from_array(replacements[tensor.name], name=tensor.name)
                    )
            onnx.checker.check_model(saved)
            with target.open("xb") as stream:
                stream.write(saved.SerializeToString())
            return all(np.array_equal(arrays[n], v) for n, v in replacements.items())

    return FixedGridModel()


def integer_payload(path):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    tensors = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    weights = {
        n.input[0]
        for n in graph.node
        if n.op_type == "DequantizeLinear"
        and n.input[0] in tensors
        and tensors[n.input[0]].dtype == np.int8
        and tensors[n.input[0]].ndim >= 2
    }
    return {
        "file_bytes": path.stat().st_size,
        "weight_names": sorted(weights),
        "int8_weight_elements": sum(tensors[n].size for n in weights),
        "operators": dict(Counter(n.op_type for n in graph.node)),
    }


def export_integer(model, batches, path):
    import numpy as np
    import onnxruntime as ort
    import torch

    initial_codes_equal = model.export(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    integer = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    unfused = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    maximum, simulated, top1, sim_top1 = 0.0, 0.0, True, True
    with torch.inference_mode():
        for batch in batches:
            a = integer.run(None, {integer.get_inputs()[0].name: batch})[0]
            b = unfused.run(None, {unfused.get_inputs()[0].name: batch})[0]
            c = model(torch.from_numpy(batch.copy())).numpy()
            if not np.isfinite(a).all() or a.shape != c.shape:
                raise ValueError("invalid exported QAT logits")
            maximum = max(maximum, float(np.max(np.abs(a - b))))
            simulated = max(simulated, float(np.max(np.abs(b - c))))
            top1 &= bool(np.array_equal(a.argmax(1), b.argmax(1)))
            sim_top1 &= bool(np.array_equal(b.argmax(1), c.argmax(1)))
    if not top1 or maximum > 1e-4:
        raise ValueError("integer export differs from its unfused QDQ graph")
    return {
        "samples": len(batches),
        "initial_integer_codes_equal": initial_codes_equal,
        "max_abs_logit_difference": maximum,
        "top1_equal": top1,
        "qat_simulation_max_abs_error": simulated,
        "qat_simulation_top1_equal": sim_top1,
        "method": "Same source QDQ operators/grids; only integer weight/bias values replaced. "
        "Optimized/unfused parity guarded at 1e-4 with equal top1; "
        "Torch fake-quant forward difference reported separately.",
    }
