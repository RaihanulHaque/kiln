#!/usr/bin/env python3
"""Does the distilled Ettin-17M still decide well with 8-bit numbers? (ESP32 feasibility, step 1)

    conda run -n ML pip install torch "transformers>=4.48" numpy
    conda run -n ML python experiments/esp32/int8_check.py <student_dir> <ettin_eval.json> [--calib ettin_train.json]

The student is a saved ModernBERT from experiments/decide/modal_distill_ettin17m.py (on the Modal
volume kiln-way3-exp, under ettin_exp/). The eval file has, per task, the instruction, the
options and the rows; it is scored the way that script scores it: mean-pooled, normalised
vectors, the row compared with "<instruction>\\n<option description>", the closest option wins.

The 8-bit versions are simulated in PyTorch ("fake quantization"): a number is rounded to the
nearest of 255 steps and turned back into a float, so the result is what an int8 kernel would
compute, up to the order its additions are done in.

  fp32         the model as trained
  w8           weights 8-bit (one scale per output row), activations float: weights in flash
               at a quarter of the size, the arithmetic still float
  w8 emb4      as w8, the token table 4-bit (one scale per 32 numbers): 12.9 MB becomes 7.3 MB
  w8a8 dyn     weights 8-bit, and the input of every matrix multiply 8-bit with a scale taken
               from that token's own numbers at run time
  w8a8 static  as w8a8 dyn, but one fixed scale per layer input, measured beforehand on
               calibration texts (the way ESP-DL and TFLite Micro run): the cheapest on a chip
  ... @64      the same, the question cut to 64 tokens (the working memory an ESP32 can spare)

Not simulated: the attention products (query x key, weights x value) and the norms stay float.
A port would keep those float or give them their own scales; that is step 2's question.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def q_sym(x, scale, bits=8):
    lim = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(x / scale), -lim, lim) * scale


def quant_weights_rowwise(w, bits=8):
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / (2 ** (bits - 1) - 1)
    return q_sym(w, s, bits)


def quant_weights_grouped(w, bits=4, group=32):
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    s = g.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / (2 ** (bits - 1) - 1)
    return q_sym(g, s, bits).reshape(rows, cols)


class ActQuant:
    """A forward pre-hook on a Linear: 8-bit its input, per token (dynamic) or with a fixed scale."""

    def __init__(self, mode):
        self.mode, self.calibrating, self.maxabs = mode, False, 0.0

    def __call__(self, mod, args):
        x = args[0]
        if self.calibrating:
            self.maxabs = max(self.maxabs, float(x.abs().max()))
            return None
        if self.mode == "dyn":
            s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127
        else:
            s = max(self.maxabs, 1e-12) / 127
        return (q_sym(x, s),)


def load(student, variant):
    model = AutoModel.from_pretrained(student, attn_implementation="eager").eval()
    hooks = []
    if variant == "fp32":
        return model, hooks
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.weight.copy_(quant_weights_rowwise(m.weight))
                if variant.startswith("w8a8"):
                    h = ActQuant("dyn" if "dyn" in variant else "static")
                    m.register_forward_pre_hook(h)
                    hooks.append(h)
        emb = model.embeddings.tok_embeddings.weight
        emb.copy_(quant_weights_grouped(emb) if "emb4" in variant else quant_weights_rowwise(emb))
    return model, hooks


def encoder(model, tok):
    def encode(txts, max_len):
        enc = tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        return F.normalize((out * m).sum(1) / m.sum(1).clamp(min=1.0), p=2, dim=-1)
    return encode


@torch.no_grad()
def evaluate(encode, data, row_len):
    accs, preds = {}, {}
    for name, ed in data.items():
        opt_e = encode([f"{ed['instructions']}\n{d}" for _, d in ed["options"]], 64)
        rows, p = ed["rows"], []
        for i in range(0, len(rows), 64):
            p += (encode([x for x, _ in rows[i:i + 64]], row_len) @ opt_e.T).argmax(-1).tolist()
        accs[name] = 100.0 * np.mean([int(a == y) for a, (_, y) in zip(p, rows)])
        preds[name] = p
    return accs, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("student")
    ap.add_argument("eval_json")
    ap.add_argument("--calib", help="texts for the static scales (ettin_train.json); default: the options only")
    ap.add_argument("--calib-rows", type=int, default=64, help="rows per task taken from --calib")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = json.load(open(a.eval_json))
    tok = AutoTokenizer.from_pretrained(a.student)

    calib = []
    for ed in data.values():                       # the options are known on the device anyway
        calib += [f"{ed['instructions']}\n{d}" for _, d in ed["options"]]
    if a.calib:                                    # questions from the training split, never the eval rows
        for td in json.load(open(a.calib)).values():
            calib += [x for x, _ in td["rows"][:a.calib_rows]]

    runs = [("fp32", "fp32", 256), ("w8", "w8", 256), ("w8 emb4", "w8 emb4", 256),
            ("w8a8 dyn", "w8a8 dyn", 256), ("w8a8 static", "w8a8 static", 256),
            ("fp32 @64", "fp32", 64), ("w8a8 static @64", "w8a8 static", 64)]
    base = None
    names = list(data)
    print(f"{'version':18s} " + " ".join(f"{n:>7s}" for n in names) + "    mean  same answer as fp32")
    for label, variant, row_len in runs:
        t0 = time.time()
        model, hooks = load(a.student, variant)
        encode = encoder(model, tok)
        if variant == "w8a8 static":
            for h in hooks:
                h.calibrating = True
            with torch.no_grad():
                for i in range(0, len(calib), 64):
                    encode(calib[i:i + 64], 256)
            for h in hooks:
                h.calibrating = False
        accs, preds = evaluate(encode, data, row_len)
        if base is None:
            base = preds
        same = np.mean([a_ == b_ for n in names for a_, b_ in zip(preds[n], base[n])]) * 100
        print(f"{label:18s} " + " ".join(f"{accs[n]:7.2f}" for n in names) +
              f"  {np.mean(list(accs.values())):6.2f}  {same:6.2f}%   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
