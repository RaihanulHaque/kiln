#!/usr/bin/env python3
"""Turn the OCRia-nano-1 ONNX files into one GGUF that kiln reads (kiln_ocr).

    pip install onnx numpy
    python scripts/convert_ocria.py <dir with det.onnx, router.onnx, rec_*.onnx, *.json> ocria-nano-1.gguf

The models come from https://huggingface.co/llamaindex/OCRia-nano-1 under the OCRia-nano-1 Model
License (free for research, personal use and small organisations; read it before a product
uses it). The converted file is a derivative of the weights under the same license: convert
it yourself, do not publish it without those terms.

The six networks (det, router, rec_latin, rec_cjk, rec_rtl, rec_world) go through the general
ONNX converter, scripts/kgraph_convert.py (docs/GRAPH_FORMAT.md), which stores each one's weights
and graph and makes the 8-bit Latin recognizer's rounding one FakeQuant step. This script adds
what is OCRia's own:
  - the recognizers end in a CTC decode (ArgMax, ReduceMax, ReduceLogSumExp). Each is cut before
    it: kiln reads the per-step letter scores ("logits") and decodes them itself;
  - the character sets, the right-to-left flags and the detector threshold, as "ocria.*" metadata.
LayoutNet (tables) is not converted.
"""
import json
import os
import sys

import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kgraph_convert as kg  # noqa: E402

MODELS = ["det", "router", "rec_latin", "rec_cjk", "rec_rtl", "rec_world"]
GROUPS = ["latin", "cjk", "rtl", "world"]


def ctc_logits(path):
    """The input of the recognizer's ArgMax: where its CTC decode starts."""
    for n in onnx.load(path).graph.node:
        if n.op_type == "ArgMax":
            return n.input[0]
    return None


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    w = kg.open_writer(dst, "ocria", MODELS)
    w.add_name("OCRia-nano-1")
    w.add_string("ocria.license", "OCRia-nano-1 Model License (https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE)")
    for name in MODELS:
        path = os.path.join(src, name + ".onnx")
        logits = ctc_logits(path)
        kg.convert_net(path, name, w, [logits] if logits else None)
    for gname in GROUPS:
        with open(os.path.join(src, f"rec_{gname}.charset.json"), encoding="utf-8") as f:
            chars = json.load(f)
        w.add_array(f"ocria.rec_{gname}.charset", chars)
        meta = os.path.join(src, f"rec_{gname}.meta.json")
        rtl = False
        if os.path.exists(meta):
            with open(meta, encoding="utf-8") as f:
                rtl = bool(json.load(f).get("visual_rtl", False))
        w.add_bool(f"ocria.rec_{gname}.visual_rtl", rtl)
    det_meta = {}
    p = os.path.join(src, "det.meta.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            det_meta = json.load(f)
    w.add_float32("ocria.det.thresh", float(det_meta.get("thresh", 0.5)))
    w.add_float32("ocria.det.merge", float(det_meta.get("merge", 0.6)))
    kg.finish(w, dst)


if __name__ == "__main__":
    main()
