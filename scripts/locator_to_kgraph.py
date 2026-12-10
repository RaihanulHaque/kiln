#!/usr/bin/env python3
"""Turn a Dual-Tap box head (kiln_locate) into a kgraph GGUF: locator.version 3.

    conda run -n ML pip install torch onnx onnxscript numpy     # once
    python scripts/locator_to_kgraph.py models/locator-embeddinggemma-2-dualtap-v2-f16.gguf \\
        models/locator-embeddinggemma-2-dualtap-v3.gguf [--onnx head.onnx]

The input is a version-2 file from scripts/convert_locator.py (its weights by PyTorch name). The
head is rebuilt here as a PyTorch module that computes what locator.cpp's hand-written ggml graph
computes, filled with those weights, exported to ONNX (opset 21, PyTorch's dynamo exporter: one
GroupNormalization and one Gelu op each, not their decompositions) and converted by
scripts/kgraph_convert.py. Version 3 keeps every locator.* key; the graph is "kgraph.head.graph".

The network has two inputs. They are what locator.cpp prepares on the CPU before its graph:
    vis_in (1, d_pre + d_post, H, W)   the two patch grids, channels first
    q_ch   (Q, 8, H, W)                eight maps per query (grid x, y, cosine, ...)
and one output, (Q, 5, H, W): four box edges and a score per patch, before the sigmoid.

One rewrite: locator.cpp repeats the 64 compressed image channels once per query and convolves
the concatenation [image, query maps] (72 channels) with the stem. Here the stem's kernel is
split in two: the image part runs once on the one image, the query part on each query, and the
two add (the image result broadcasts over the queries). That is the same sum in another order,
and it avoids ONNX's Expand, whose target shape would be computed at run time (Shape, Gather,
Concat) and kgraph has no shape arithmetic.
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "llama.cpp", "gguf-py"))
sys.path.insert(0, HERE)
import gguf  # noqa: E402
import kgraph_convert as kg  # noqa: E402


class ConvGN(torch.nn.Module):
    def __init__(self, w, b, gw, gb, groups, pad=0, dil=1):
        super().__init__()
        self.w, self.b = torch.nn.Parameter(w), torch.nn.Parameter(b)
        self.gn = torch.nn.GroupNorm(groups, w.shape[0], eps=1e-5)
        self.gn.weight, self.gn.bias = torch.nn.Parameter(gw), torch.nn.Parameter(gb)
        self.pad, self.dil = pad, dil

    def forward(self, x):
        return self.gn(F.conv2d(x, self.w, self.b, padding=self.pad, dilation=self.dil))


class Res(torch.nn.Module):
    def __init__(self, t, p, pad1, dil1):
        super().__init__()
        self.c1 = ConvGN(t[f"{p}.0.weight"], t[f"{p}.0.bias"], t[f"{p}.1.weight"], t[f"{p}.1.bias"], 16, pad1, dil1)
        self.c2 = ConvGN(t[f"{p}.3.weight"], t[f"{p}.3.bias"], t[f"{p}.4.weight"], t[f"{p}.4.bias"], 16, 1, 1)

    def forward(self, x):
        return F.gelu(x + self.c2(F.gelu(self.c1(x))))


class Head(torch.nn.Module):
    def __init__(self, t, vis_ch):
        super().__init__()
        self.vis = ConvGN(t["vis_compress.0.weight"], t["vis_compress.0.bias"],
                          t["vis_compress.1.weight"], t["vis_compress.1.bias"], 8)
        w = t["stem.0.weight"]
        self.stem_v = torch.nn.Parameter(w[:, :vis_ch].contiguous())      # the image's 64 channels
        self.stem_q = torch.nn.Parameter(w[:, vis_ch:].contiguous())      # the 8 query maps
        self.stem_b = torch.nn.Parameter(t["stem.0.bias"])
        self.stem_gn = torch.nn.GroupNorm(16, w.shape[0], eps=1e-5)
        self.stem_gn.weight, self.stem_gn.bias = torch.nn.Parameter(t["stem.1.weight"]), torch.nn.Parameter(t["stem.1.bias"])
        self.res1, self.res2 = Res(t, "res1", 1, 1), Res(t, "res2", 2, 2)
        self.res3, self.res4 = Res(t, "res3", 1, 1), Res(t, "res4", 2, 2)
        self.g0 = torch.nn.Linear(128, 128)
        self.g0.weight, self.g0.bias = torch.nn.Parameter(t["glob_proj.0.weight"]), torch.nn.Parameter(t["glob_proj.0.bias"])
        self.g2 = torch.nn.Linear(128, 128)
        self.g2.weight, self.g2.bias = torch.nn.Parameter(t["glob_proj.2.weight"]), torch.nn.Parameter(t["glob_proj.2.bias"])
        self.out_w, self.out_b = torch.nn.Parameter(t["out_head.weight"]), torch.nn.Parameter(t["out_head.bias"])

    def forward(self, vis_in, q_ch):
        v = F.gelu(self.vis(vis_in))                                       # (1, 64, H, W)
        h = F.conv2d(v, self.stem_v, self.stem_b, padding=1) + F.conv2d(q_ch, self.stem_q, padding=1)
        h = F.gelu(self.stem_gn(h))                                        # (Q, 128, H, W)
        h = self.res2(self.res1(h))
        g = self.g2(F.gelu(self.g0(h.mean(dim=(2, 3)))))                   # (Q, 128)
        h = F.gelu(h + g[:, :, None, None])
        h = self.res4(self.res3(h))
        return F.conv2d(h, self.out_w, self.out_b)                         # (Q, 5, H, W)


def read_v2(path):
    r = gguf.GGUFReader(path)
    meta = {k: f.contents() for k, f in r.fields.items() if k.startswith("locator.") or k == "general.name"}
    arch = r.fields["general.architecture"].contents()
    if arch != "kiln-locator" or meta.get("locator.version") != 2:
        raise SystemExit(f"{path}: not a kiln-locator version 2 file (arch {arch}, version {meta.get('locator.version')})")
    t = {x.name: torch.from_numpy(np.array(x.data, dtype=np.float32)) for x in r.tensors}
    return t, meta


def export(head, onnx_path, d_in):
    vis = torch.randn(1, d_in, 12, 12)
    q = torch.randn(3, 8, 12, 12)
    H, W, Q = torch.export.Dim("H", min=2, max=256), torch.export.Dim("W", min=2, max=256), torch.export.Dim("Q", min=1, max=1024)
    p = torch.onnx.export(head, (vis, q), input_names=["vis_in", "q_ch"], output_names=["out"], opset_version=21, dynamo=True,
                          dynamic_shapes=({2: H, 3: W}, {0: Q, 2: H, 3: W}))
    p.optimize()
    p.save(onnx_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("v2_gguf")
    ap.add_argument("out_gguf")
    ap.add_argument("--onnx", help="also keep the ONNX file here (for scripts/kgraph_check.py)")
    ap.add_argument("--f32", action="store_true",
                    help="every weight F32 (kgraph version 1). By default the convolution matrices stay F16, "
                         "as in the version-2 file, which loses nothing and halves the file")
    a = ap.parse_args()
    t, meta = read_v2(a.v2_gguf)
    head = Head(t, int(meta["locator.vis_ch"])).eval()
    d_in = int(meta["locator.d_pre"]) + int(meta["locator.d_post"])
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = a.onnx or os.path.join(tmp, "head.onnx")
        with torch.no_grad():
            export(head, onnx_path, d_in)
        w = kg.open_writer(a.out_gguf, "kiln-locator", ["head"], f16=not a.f32)
        w.add_name(str(meta.get("general.name", "Dual-Tap locator")))
        w.add_uint32("locator.version", 3)
        for k in ("locator.d_pre", "locator.d_post", "locator.vis_ch", "locator.hidden"):
            w.add_uint32(k, int(meta[k]))
        kg.convert_net(onnx_path, "head", w, f16=not a.f32)
        kg.finish(w, a.out_gguf)


if __name__ == "__main__":
    main()
