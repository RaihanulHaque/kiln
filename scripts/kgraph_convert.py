#!/usr/bin/env python3
"""Convert ONNX networks into one GGUF that kiln's graph engine reads (kgraph, docs/GRAPH_FORMAT.md).

    conda run -n ML pip install onnx numpy          # once
    python scripts/kgraph_convert.py out.gguf --arch mynet --net main=model.onnx
    python scripts/kgraph_convert.py out.gguf --arch ocria --net det=det.onnx --net router=router.onnx \\
        --output rec_latin=<tensor name>            # stop a network at an inner tensor

What goes in the file:
  - general.architecture = --arch (the kiln backend that owns the file checks it);
  - kgraph.version (uint32: 1, or 2 when the file holds F16 weights) and kgraph.nets (the network names, in order);
  - for each network, its weights as F32 tensors (with --f16, the matrices of plain convolutions
    and Gemm as F16) named "<net>.<n>" (ONNX names are longer than
    ggml allows), and its graph as JSON under "kgraph.<net>.graph":
        {"inputs":  [{"name", "dtype", "shape"}],     a shape may hold names: ["N", 3, "H", "W"]
         "outputs": [{"name", "onnx"}],               "onnx": the ONNX tensor it equals
         "nodes":   [{"op", "in", "out", "attrs"}]}   in ONNX's order, which runs top to bottom

The rewrites (all from the OCRia-nano port, docs/OCR_PERFORMANCE.md):
  - DequantizeLinear on an int8 weight is applied here, so the weight is stored as F32;
  - QuantizeLinear followed by DequantizeLinear on an activation becomes one "FakeQuant" node:
    round to the 8-bit grid and back, which is part of what a quantized model learned;
  - a 1-D convolution's weight is stored as 2-D with height 1;
  - small constants become node attributes ("const:<name>" inputs);
  - nodes no requested output depends on are dropped. With --output that cuts a network short,
    as OCRia's recognizers are cut before their CTC decode.
An op kiln does not run stops the conversion, with every such op named.
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402

VERSION = 1
VERSION_F16 = 2      # the first version whose files may hold F16 weights
# ops kiln's graph engine builds (src/graph/graph.cpp, is_supported_op); change both together
SUPPORTED = {"Conv", "Relu", "Sigmoid", "Add", "Sub", "Mul", "Resize", "Concat", "ReduceSum",
             "ReduceMean", "ReduceMax", "Squeeze", "Gemm", "FakeQuant", "Exp",
             "Gelu", "GroupNormalization", "Unsqueeze"}
DTYPES = {onnx.TensorProto.FLOAT: "f32", onnx.TensorProto.FLOAT16: "f16", onnx.TensorProto.INT64: "i64",
          onnx.TensorProto.INT32: "i32", onnx.TensorProto.INT8: "i8", onnx.TensorProto.UINT8: "u8"}


def attrs_of(node):
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, (list, tuple)):
            v = [x.decode() if isinstance(x, bytes) else x for x in v]
        elif hasattr(v, "dims"):          # a tensor attribute (Constant)
            v = numpy_helper.to_array(v).tolist()
        out[a.name] = v
    return out


def value_spec(v):
    t = v.type.tensor_type
    return {"name": v.name, "dtype": DTYPES.get(t.elem_type, str(t.elem_type)),
            "shape": [d.dim_param if d.dim_param else d.dim_value for d in t.shape.dim]}


def convert_net(path, name, writer, outputs=None, log=print, f16=False):
    """Add one network to `writer`. `outputs`: ONNX tensor names to stop at (default: the graph's own).
    f16: store the matrix weights in F16 (open the writer with f16=True too)."""
    m = onnx.load(path)
    g = m.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    consts = {}
    for n in g.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    # small non-float initializers (an exporter's axes lists, say) are constants too
    for k, v in init.items():
        if v.dtype != np.float32 and v.size <= 64 and v.dtype.kind in "iu":
            consts[k] = v

    def value(x):
        return init[x] if x in init else consts.get(x)

    producers = {o: n for n in g.node for o in n.output}
    want = list(outputs) if outputs else [o.name for o in g.output]
    for o in want:
        if o not in producers:
            raise SystemExit(f"{name}: no node makes the output {o}")

    # keep only the nodes the outputs depend on
    needed, todo = set(), list(want)
    while todo:
        t = todo.pop()
        p = producers.get(t)
        if p is None or id(p) in needed:
            continue
        needed.add(id(p))
        todo.extend(i for i in p.input if i)

    weights = {k: v for k, v in init.items() if v.dtype == np.float32 and v.ndim >= 1}
    nodes, alias = [], {}     # alias: an activation's DequantizeLinear output -> the FakeQuant output it equals

    def resolve(x):
        return alias.get(x, x)

    unsupported = set()
    for n in g.node:
        op = n.op_type
        if op == "Constant" or id(n) not in needed:
            continue
        if op == "DequantizeLinear":
            x, s = n.input[0], value(n.input[1])
            zp = value(n.input[2]) if len(n.input) > 2 and n.input[2] else np.array(0)
            if x in init:                       # a weight: dequantize now
                q = init[x].astype(np.float32)
                a = attrs_of(n).get("axis", 1)
                if s.ndim == 1 and s.size > 1:  # per channel
                    shape = [1] * q.ndim
                    shape[a] = -1
                    w = (q - zp.astype(np.float32).reshape(shape)) * s.astype(np.float32).reshape(shape)
                else:
                    w = (q - float(zp)) * float(s)
                weights[n.output[0]] = w.astype(np.float32)
                continue
            # an activation: the matching QuantizeLinear made the FakeQuant
            p = producers.get(x)
            if p is None or p.op_type != "QuantizeLinear":
                raise SystemExit(f"{name}: DequantizeLinear on {x} without a QuantizeLinear")
            alias[n.output[0]] = p.output[0]
            continue
        if op == "QuantizeLinear":
            s = float(value(n.input[1]))
            zp_arr = value(n.input[2])
            zp = int(zp_arr)
            lo, hi = (0, 255) if zp_arr.dtype == np.uint8 else (-128, 127)
            nodes.append({"op": "FakeQuant", "in": [resolve(n.input[0])], "out": [n.output[0]],
                          "attrs": {"scale": s, "zero_point": zp, "qmin": lo, "qmax": hi}})
            continue
        if op not in SUPPORTED:
            unsupported.add(op)
            continue
        ins, attrs = [], attrs_of(n)
        for i in n.input:
            if not i:
                ins.append("")
                continue
            i = resolve(i)
            if i in consts:                     # small constants become attributes
                attrs.setdefault("const", {})[i] = consts[i].tolist()
                ins.append("const:" + i)
            else:
                ins.append(i)
        if op == "Conv":
            w = weights[ins[1]]
            if w.ndim == 3:                     # 1-D conv: store as 2-D with height 1
                weights[ins[1]] = w.reshape(w.shape[0], w.shape[1], 1, w.shape[2])
        nodes.append({"op": op, "in": ins, "out": list(n.output), "attrs": attrs})
    if unsupported:
        raise SystemExit(f"{name}: ops kiln does not run: {', '.join(sorted(unsupported))}")

    # store every weight a node reads, under a short name; with f16, the matrices a plain
    # convolution or a Gemm multiplies by go in F16 (half the bytes) and everything else F32
    tensors = {}
    used = {i for nd in nodes for i in nd["in"] if i in weights}
    half = {i for i in used if f16 and all(f16_ok(nd, j, weights) for nd in nodes for j, x in enumerate(nd["in"]) if x == i)}
    for k in sorted(used):
        t = f"{name}.{len(tensors)}"
        tensors[k] = t
        writer.add_tensor(t, np.ascontiguousarray(weights[k], dtype=np.float16 if k in half else np.float32))
    for nd in nodes:
        nd["in"] = [("w:" + tensors[i]) if i in tensors else i for i in nd["in"]]

    inputs = [value_spec(i) for i in g.input if i.name not in init]
    graph = {"inputs": inputs,
             "outputs": [{"name": resolve(o), "onnx": o} for o in want],
             "nodes": nodes}
    writer.add_string(f"kgraph.{name}.graph", json.dumps(graph, separators=(",", ":")))
    ops = sorted({nd["op"] for nd in nodes})
    log(f"  {name}: {len(nodes)} nodes, {len(tensors)} tensors, "
        f"{sum(weights[k].size for k in used)} weights ({sum(weights[k].size for k in half)} in F16), "
        f"ops {ops}, outputs {want}")
    return graph


def f16_ok(nd, j, weights):
    """Whether input j of node nd may be F16: the weight of a convolution kiln runs as a matrix
    multiply (one group, more than one input channel) or of a Gemm. Depthwise and one-channel
    kernels are rearranged as floats at load, and biases and norm scales are added as floats."""
    if j != 1:
        return False
    if nd["op"] == "Gemm":
        return True
    if nd["op"] == "Conv":
        w = weights[nd["in"][1]]
        return nd["attrs"].get("group", 1) == 1 and w.ndim == 4 and w.shape[1] > 1
    return False


def open_writer(path, arch, nets, f16=False):
    """A GGUFWriter with the kgraph header keys; add the networks, then finish().
    f16: the file will hold F16 weights, which kgraph version 1 readers would misread."""
    w = gguf.GGUFWriter(path, arch)
    w.add_uint32("kgraph.version", VERSION_F16 if f16 else VERSION)
    w.add_array("kgraph.nets", list(nets))
    return w


def finish(w, path):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def pairs(items, what):
    out = {}
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"{what} takes <net>=<value>, got {s}")
        k, v = s.split("=", 1)
        out.setdefault(k, []).append(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="the GGUF to write")
    ap.add_argument("--arch", required=True, help="general.architecture (which kiln backend reads the file)")
    ap.add_argument("--net", action="append", required=True, metavar="NAME=FILE.onnx", help="a network; repeat for more")
    ap.add_argument("--output", action="append", metavar="NAME=TENSOR", help="stop NAME at this ONNX tensor; repeat for several")
    ap.add_argument("--name", help="general.name")
    ap.add_argument("--f16", action="store_true", help="matrix weights (plain convolutions, Gemm) in F16")
    a = ap.parse_args()
    nets = {k: v[-1] for k, v in pairs(a.net, "--net").items()}
    outs = pairs(a.output, "--output")
    for k in outs:
        if k not in nets:
            raise SystemExit(f"--output names {k}, which is not a --net")
    w = open_writer(a.out, a.arch, nets, a.f16)
    if a.name:
        w.add_name(a.name)
    for k, p in nets.items():
        convert_net(p, k, w, outs.get(k), f16=a.f16)
    finish(w, a.out)


if __name__ == "__main__":
    main()
