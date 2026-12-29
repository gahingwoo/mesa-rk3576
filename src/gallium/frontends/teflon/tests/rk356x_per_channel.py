#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare RK356x signed, per-channel Conv2D with the TFLite reference kernels.

Host (NumPy, flatbuffers==25.12.19, tflite==2.10.0):
    python3 rk356x_per_channel.py --generate models
Copy this script and models/ to the board (NumPy, tflite-runtime==2.14.0):
    python3 rk356x_per_channel.py --models models --delegate ./libteflon.so
Use --cpu-only in place of --delegate PATH to compare the two CPU kernels.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np


SHAPE = (1, 32, 32, 16)
CASES = (
    ("axis", (3,), "6aba40077395a472b38d395dbcb78b89358364a8d77f38e6964ddbee2d32ab39"),
    ("chainpc", (3, 1, 3), "b4fec5bd1c626d0245977325ec85fd2596f6b4265dfa9016f057a86624bc5ad0"),
)


def generate(kernels):
    import flatbuffers
    import tflite as t

    b = flatbuffers.Builder(32768)

    def offsets(items):
        b.StartVector(4, len(items), 4)
        for offset in reversed(items):
            b.PrependUOffsetTRelative(offset)
        return b.EndVector()

    def ints(values):
        return b.CreateNumpyVector(np.asarray(values, "<i4"))

    def buffer(array=None):
        data = b.CreateByteVector(array.tobytes()) if array is not None else None
        t.BufferStart(b)
        if data is not None:
            t.BufferAddData(b, data)
        return t.BufferEnd(b)

    def tensor(label, dims, dtype, scale, index=0):
        name = b.CreateString(label)
        shape = ints(dims)
        scales = b.CreateNumpyVector(np.array(scale, dtype="<f4").reshape(-1))
        zeros = b.CreateNumpyVector(np.zeros(np.size(scale), dtype="<i8"))
        t.QuantizationParametersStart(b)
        t.QuantizationParametersAddScale(b, scales)
        t.QuantizationParametersAddZeroPoint(b, zeros)
        t.QuantizationParametersAddQuantizedDimension(b, 0)
        quant = t.QuantizationParametersEnd(b)
        t.TensorStart(b)
        t.TensorAddName(b, name)
        t.TensorAddShape(b, shape)
        t.TensorAddType(b, dtype)
        t.TensorAddBuffer(b, index)
        t.TensorAddQuantization(b, quant)
        return t.TensorEnd(b)

    rng = np.random.default_rng(357100)
    sw = np.arange(16, 32, dtype=np.float32) / 16384
    i8 = t.TensorType.INT8
    buffers = [buffer()]
    tensors = [tensor("image", SHAPE, i8, [1 / 32])]
    ops = []
    for i, k in enumerate(kernels):
        w = rng.integers(-103, 104, (16, k, k, 16), dtype=np.int16).astype(np.int8)
        w[:, 0, 0, 0:2] = [-127, 127]
        bias = rng.integers(-1024, 1025, 16, dtype=np.int32).astype("<i4")

        x = len(tensors) - 1
        buffers.append(buffer(w))
        tensors.append(tensor(f"conv{i}/kernel", w.shape, i8, sw, len(buffers) - 1))
        buffers.append(buffer(bias))
        tensors.append(tensor(f"conv{i}/bias", [16], t.TensorType.INT32,
                              sw / 32, len(buffers) - 1))
        tensors.append(tensor(f"feature{i}", SHAPE, i8, [1 / 32]))

        t.Conv2DOptionsStart(b)
        t.Conv2DOptionsAddPadding(b, t.Padding.SAME)
        t.Conv2DOptionsAddStrideW(b, 1)
        t.Conv2DOptionsAddStrideH(b, 1)
        t.Conv2DOptionsAddDilationHFactor(b, 1)
        t.Conv2DOptionsAddDilationWFactor(b, 1)
        options = t.Conv2DOptionsEnd(b)
        inputs, outputs = ints([x, x + 1, x + 2]), ints([x + 3])
        t.OperatorStart(b)
        t.OperatorAddOpcodeIndex(b, 0)
        t.OperatorAddInputs(b, inputs)
        t.OperatorAddOutputs(b, outputs)
        t.OperatorAddBuiltinOptionsType(b, t.BuiltinOptions.Conv2DOptions)
        t.OperatorAddBuiltinOptions(b, options)
        ops.append(t.OperatorEnd(b))

    all_tensors = offsets(tensors)
    operators = offsets(ops)
    inputs, outputs = ints([0]), ints([len(tensors) - 1])
    name = b.CreateString("main")
    t.SubGraphStart(b)
    t.SubGraphAddTensors(b, all_tensors)
    t.SubGraphAddInputs(b, inputs)
    t.SubGraphAddOutputs(b, outputs)
    t.SubGraphAddOperators(b, operators)
    t.SubGraphAddName(b, name)
    graphs = offsets([t.SubGraphEnd(b)])
    t.OperatorCodeStart(b)
    t.OperatorCodeAddBuiltinCode(b, t.BuiltinOperator.CONV_2D)
    t.OperatorCodeAddDeprecatedBuiltinCode(b, t.BuiltinOperator.CONV_2D)
    t.OperatorCodeAddVersion(b, 3)
    codes = offsets([t.OperatorCodeEnd(b)])
    label = b.CreateString("S3 real channel scales")
    data = offsets(buffers)
    t.ModelStart(b)
    t.ModelAddVersion(b, 3)
    t.ModelAddOperatorCodes(b, codes)
    t.ModelAddSubgraphs(b, graphs)
    t.ModelAddDescription(b, label)
    t.ModelAddBuffers(b, data)
    b.Finish(t.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def vectors():
    rng = np.random.default_rng(20261226)
    yield "random", rng.integers(-128, 128, SHAPE, dtype=np.int32).astype(np.int8)
    ramp = (np.arange(np.prod(SHAPE)) * 71 + 19) % 251 - 125
    yield "ramp", ramp.reshape(SHAPE).astype(np.int8)
    yield "zero", np.zeros(SHAPE, dtype=np.int8)


def run(ip, x):
    ip.set_tensor(0, x)
    ip.invoke()
    y = ip.get_tensor(ip.get_output_details()[0]["index"])
    if y.shape != SHAPE or y.dtype != np.int8:
        raise ValueError("expected a 1x32x32x16 INT8 output")
    return y.astype(np.int16)


def check(name, model, library):
    try:
        import tflite_runtime.interpreter as ti
    except ImportError:
        from ai_edge_litert import interpreter as ti

    def interpreter(resolver, delegates):
        ip = ti.Interpreter(model_content=model, num_threads=1,
                            experimental_op_resolver_type=resolver,
                            experimental_delegates=delegates)
        ip.allocate_tensors()
        return ip

    ref = interpreter(ti.OpResolverType.BUILTIN_REF, [])
    delegates = [ti.load_delegate(str(library.resolve()))] if library else []
    test = interpreter(ti.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, delegates)
    if library:
        # Each graph is a linear chain. A single partition must span both ends.
        ops = [op for op in test._get_ops_details() if op["op_name"] == "DELEGATE"]
        out = test.get_output_details()[0]["index"]
        if len(ops) != 1 or 0 not in ops[0]["inputs"] or out not in ops[0]["outputs"]:
            raise RuntimeError(f"{name}: incomplete delegation or CPU fallback")

    for tag, x in vectors():
        diff = int(np.abs(run(ref, x) - run(test, x)).max())
        print(f"{name} {tag} delegated={int(bool(library))} max_diff={diff}")
        # Allow one rounding step, but the zero-input bias check must match exactly.
        if diff > (0 if tag == "zero" else 1):
            raise ValueError(f"{name} {tag}: excessive output error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--generate", type=Path)
    paths.add_argument("--models", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--delegate", type=Path)
    modes.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if bool(args.models) != bool(args.delegate or args.cpu_only):
        parser.error("--models requires either --delegate PATH or --cpu-only")
    if args.generate:
        args.generate.mkdir(parents=True, exist_ok=True)
    for name, kernels, expected in CASES:
        path = (args.generate or args.models) / f"{name}.tflite"
        model = generate(kernels) if args.generate else path.read_bytes()
        if hashlib.sha256(model).hexdigest() != expected:
            raise ValueError(f"{name}: unexpected fixture hash")
        if args.generate:
            with path.open("xb") as f:
                f.write(model)
            print(path, expected)
        else:
            check(name, model, args.delegate)


if __name__ == "__main__":
    main()
