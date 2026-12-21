"""Copy application resources and store selected ONNX weights in FP16."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def compact(source: Path, destination: Path) -> None:
    model = onnx.load(source)
    storage = []
    casts = []
    existing = {value.name for value in model.graph.initializer}
    convolution_weights = {node.input[1] for node in model.graph.node
                           if node.op_type == "Conv" and len(node.input) >= 2}
    for value in model.graph.initializer:
        if (value.name not in convolution_weights or value.data_type != TensorProto.FLOAT
                or np.prod(value.dims) < 256):
            storage.append(value)
            continue
        array = numpy_helper.to_array(value)
        if not np.isfinite(array).all() or np.abs(array).max() > np.finfo(np.float16).max:
            storage.append(value)
            continue
        name = value.name + "__packed_fp16"
        if name in existing:
            raise ValueError(f"Packed initializer would collide with {name}.")
        storage.append(numpy_helper.from_array(array.astype(np.float16), name))
        casts.append(helper.make_node("Cast", [name], [value.name], to=TensorProto.FLOAT))
    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + original)
    del model.graph.initializer[:]
    model.graph.initializer.extend(storage)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    print(f"{source.name}: {source.stat().st_size:,} -> {destination.stat().st_size:,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("The staging directory must differ from the original model directory.")
    args.destination.mkdir(parents=True, exist_ok=True)
    for source in sorted(args.source.iterdir()):
        if not source.is_file():
            continue
        target = args.destination / source.name
        if source.suffix == ".onnx":
            compact(source, target)
        else:
            shutil.copy2(source, target)


if __name__ == "__main__":
    main()
