# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx==1.24.0", "numpy==2.5.5"]
# ///
"""Prepare the pinned Nemotron ONNX export and mixed-precision CUDA weights."""

import fcntl
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
MODEL = ROOT / "hrr/models/llama-nemotron-rerank-1b-v2"
REVISION = "95ac12933280c08073233eccd72cb8f7c8c040de"
URL = f"https://huggingface.co/cstr/llama-nemotron-rerank-1b-v2-ONNX/resolve/{REVISION}"
FILES = {
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
    "model.onnx": "e3f6d7f51ee92909b209d2b9babbde85e348e815688ebd541211839638eae8e9",
    "model.onnx_data": "d57e4ec3204238d9848fec353dcc24b3850e39ae80c67fe844e88a9bc8efda1e",
}
CUDA_FILES = {
    "cuda.onnx": "65b91514de0144f199b7ba7862f0463bd207b6b174335c3df36dee8758c20ca7",
    "cuda.data": "8955811540e36aad6269351c92487703dc2c9181702b55df5a5e109f9acf5e69",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(stage):
    model = onnx.load(MODEL / "model.onnx", load_external_data=False)
    graph = model.graph
    half = set()

    # Stream tensors so conversion doesn't require two whole models in memory.
    with (MODEL / "model.onnx_data").open("rb") as source, (stage / "cuda.data").open("wb") as out:
        for weight in graph.initializer:
            fields = {entry.key: entry for entry in weight.external_data}
            source.seek(int(fields["offset"].value))
            count = int(fields["length"].value) // 4
            fields["offset"].value = str(out.tell())
            if count > 2048:
                half.add(weight.name)
                weight.data_type = TensorProto.FLOAT16
                fields["length"].value = str(count * 2)
            fields["location"].value = "cuda.data"

            while count:
                size = min(count, 1 << 22)
                values = np.fromfile(source, dtype="<f4", count=size)
                if values.size != size:
                    raise ValueError("Incomplete weight tensor")
                if weight.name in half:
                    values = values.astype("<f2")
                values.tofile(out)
                count -= size

    # Keep attention, normalization, pooling and the scoring head in FP32.
    nodes = []
    for node in graph.node:
        if not half.intersection(node.input):
            nodes.append(node)
            continue

        if node.op_type == "MatMul":
            value = node.input[0]
            node.input[0] = node.name + "_input16"
            nodes.append(helper.make_node("Cast", [value], [node.input[0]], to=TensorProto.FLOAT16))
        elif node.op_type != "Gather":
            raise ValueError(f"Unexpected weight consumer {node.name}")

        output = node.output[0]
        node.output[0] = output + "_fp16"
        nodes.extend([node, helper.make_node("Cast", [node.output[0]], [output], to=TensorProto.FLOAT)])

    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, stage / "cuda.onnx")
    onnx.checker.check_model(str(stage / "cuda.onnx"))


def main():
    MODEL.mkdir(parents=True, exist_ok=True)
    with (MODEL / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=MODEL) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(temp)
        for name, expected in FILES.items():
            if (MODEL / name).is_file() and digest(MODEL / name) == expected:
                continue
            subprocess.run(
                [
                    "curl", "-fL", "--retry", "5", "--retry-all-errors",
                    "--speed-limit", "16384", "--speed-time", "45",
                    "-C", "-", "-o", stage / name, f"{URL}/{name}",
                ],
                check=True,
            )
            if digest(stage / name) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            (stage / name).replace(MODEL / name)

        if any(
            not (MODEL / name).is_file() or digest(MODEL / name) != expected
            for name, expected in CUDA_FILES.items()
        ):
            convert(stage)
            for name, expected in CUDA_FILES.items():
                if digest(stage / name) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
            for name in ("cuda.data", "cuda.onnx"):
                (stage / name).replace(MODEL / name)
    print(MODEL)


if __name__ == "__main__":
    main()
