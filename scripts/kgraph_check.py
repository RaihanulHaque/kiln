#!/usr/bin/env python3
"""Check a kgraph GGUF against ONNX Runtime: the same input through both, every output compared.

    conda run -n ML pip install onnx onnxruntime numpy      # once
    cmake --build --preset host --target kgraph-run
    python scripts/kgraph_check.py model.gguf --onnx main=model.onnx [--shape main=1,3,224,224] [--tol 1e-5]

For each network named with --onnx, the input is pixel-like (whole numbers 0..255 mapped to
-1..1, as kiln's OCR feeds its networks, so an 8-bit FakeQuant meets the exact halves a real
image gives it) of the --shape given, or the ONNX input's shape with "N" = 2 and any other named
dimension = 160. The outputs compared are the ones in the GGUF's graph ("onnx": the ONNX tensor
each equals), read out of ONNX Runtime even when they are inner tensors.

ONNX Runtime runs with its graph optimizer off: optimizing, it turns QuantizeLinear /
DequantizeLinear pairs into integer kernels that round differently from the float graph.

A float network passes when, for every output, max |kiln - onnx| <= tol * max(1, max |onnx|).
A network with FakeQuant steps (8-bit activations) cannot be held to that. kiln and ONNX
Runtime add a convolution's products in a different order, so a value a hair from a rounding
boundary can land on the other side, and that one step then moves later layers too. Seen on
OCRia's Latin recognizer with random input: every difference a whole number of 8-bit steps,
up to 16% of the values moved, the top class at every position the same. Such a network passes
when the top class along --class-axis agrees everywhere; the share of values that moved is printed.
The numbers are printed either way; write them down with the model.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402


def graph_of(reader, net):
    for key in (f"kgraph.{net}.graph", f"ocria.{net}.graph"):
        f = reader.fields.get(key)
        if f is not None:
            return json.loads(f.contents())
    raise SystemExit(f"{net}: no graph in the GGUF")


def write_inputs(path, xs):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(xs)))
        for x in xs:
            f.write(struct.pack("<I", x.ndim))
            f.write(struct.pack(f"<{x.ndim}q", *x.shape))
            f.write(np.ascontiguousarray(x, dtype=np.float32).tobytes())


def read_outputs(path):
    outs = []
    with open(path, "rb") as f:
        (count,) = struct.unpack("<I", f.read(4))
        for _ in range(count):
            (rank,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{rank}q", f.read(8 * rank))
            n = int(np.prod(shape)) if rank else 1
            outs.append(np.frombuffer(f.read(4 * n), dtype=np.float32).reshape(shape))
    return outs


def onnx_session(path, names, optimize=False):
    """ONNX Runtime on the model, with `names` (inner tensors too) as its outputs."""
    m = onnx.load(path)
    inferred = onnx.shape_inference.infer_shapes(m)
    known = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    have = {o.name for o in m.graph.output}
    for n in names:
        if n not in have:
            m.graph.output.append(known.get(n) or onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if not optimize:
        # ONNX Runtime turns QuantizeLinear / DequantizeLinear pairs into integer kernels when it
        # optimises, which round differently from the float graph the file describes
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def default_shapes(specs):
    """Every input's shape, a named dimension the same size wherever it appears: "N" and "Q" 2, others 160."""
    return [[d if isinstance(d, int) else (2 if d in ("N", "Q") else 160) for d in sp["shape"]] for sp in specs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--onnx", action="append", required=True, metavar="NET=FILE.onnx")
    ap.add_argument("--shape", action="append", default=[], metavar="NET=1,3,224,224",
                    help="repeat for several shapes; a network with several inputs takes them joined by ':'")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--class-axis", type=int, default=1, help="for networks with FakeQuant: the axis whose top value must agree")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runner", default=os.path.join(ROOT, "build", "host", "kgraph-run"))
    a = ap.parse_args()
    if not os.path.exists(a.runner):
        raise SystemExit(f"no {a.runner}: cmake --build --preset host --target kgraph-run")

    reader = gguf.GGUFReader(a.gguf)
    shapes = {}
    for s in a.shape:
        k, v = s.split("=", 1)
        shapes.setdefault(k, []).append([[int(x) for x in part.split(",")] for part in v.split(":")])
    rng = np.random.default_rng(a.seed)
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for item in a.onnx:
            net, path = item.split("=", 1)
            g = graph_of(reader, net)
            outs = [(o["name"], o.get("onnx", o["name"])) if isinstance(o, dict) else (o, o) for o in g["outputs"]]
            quantized = any(nd["op"] == "FakeQuant" for nd in g["nodes"])
            sess = onnx_session(path, [o[1] for o in outs])
            specs = g.get("inputs") or [{"shape": [d if isinstance(d, int) else "N" if i == 0 else "H"
                                                    for i, d in enumerate(sess.get_inputs()[0].shape)]}]
            in_names = [i.name for i in sess.get_inputs()]
            for shape in shapes.get(net) or [default_shapes(specs)]:
                if len(shape) != len(in_names):
                    raise SystemExit(f"{net}: {len(in_names)} inputs, --shape gives {len(shape)}")
                xs = [(rng.integers(0, 256, size=sh) / 127.5 - 1.0).astype(np.float32) for sh in shape]
                ref = sess.run([o[1] for o in outs], dict(zip(in_names, xs)))
                fin, fout = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
                write_inputs(fin, xs)
                r = subprocess.run([a.runner, a.gguf, net, fin, fout, "-t", str(a.threads)], capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"{net} {shape}: kgraph-run failed: {r.stderr.strip()}")
                    failed += 1
                    continue
                got = read_outputs(fout)
                for (name, oname), want, have in zip(outs, ref, got):
                    want = np.asarray(want, dtype=np.float32)
                    if want.shape != have.shape:
                        print(f"{net} {shape} {oname}: shape {have.shape}, ONNX Runtime {want.shape}  FAIL")
                        failed += 1
                        continue
                    d = float(np.max(np.abs(have - want))) if want.size else 0.0
                    big = float(np.max(np.abs(want))) if want.size else 0.0
                    line = f"{net} {shape} {oname[-40:]}: max diff {d:.2e} (max |value| {big:.3g})"
                    if quantized and want.ndim > a.class_axis:
                        moved = float(np.mean(np.abs(have - want) > a.tol * max(1.0, big))) * 100
                        agree = float(np.mean(have.argmax(a.class_axis) == want.argmax(a.class_axis))) * 100
                        ok = agree == 100.0
                        line += f", {moved:.2f}% of values moved, top class agrees {agree:.2f}%"
                    else:
                        ok = d <= a.tol * max(1.0, big)
                    failed += not ok
                    print(f"{line}  {'ok' if ok else 'FAIL'}")
    print("all outputs match" if not failed else f"{failed} output(s) differ")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
