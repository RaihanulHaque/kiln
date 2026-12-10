#!/usr/bin/env python3
"""Write a ModernBERT student (Ettin-17M) as one flat int8 file for the plain C forward pass (ettin.c).

    conda run -n ML python experiments/esp32/export_ettin.py <student_dir> <ettin_eval.json> <ettin_train.json> out.bin

The file is meant to be used where it lies (mapped from flash on a chip, read whole on a PC):
every array starts on a 4-byte boundary and ettin.c only points into it.

  header  "ETN1", then uint32: version 1, vocab, hidden, layers, heads, intermediate, window
          (half width of a local layer), global_every; float32: rope_theta, norm_eps
  table   int8 [vocab][hidden], float32 scale[vocab]          (one scale per token row)
          float32 emb_norm[hidden]
  layer   uint32 has_attn_norm, float32 attn_norm[hidden] when 1 (layer 0 has none)
          linear Wqkv, linear Wo (attention), float32 mlp_norm[hidden], linear Wi, linear Wo (MLP)
  end     float32 final_norm[hidden]
  linear  uint32 out, uint32 in, float32 act_scale, int8 w[out][in], float32 w_scale[out]

act_scale is the fixed step for the linear's input in 8-bit mode: its largest |input| on the
calibration texts / 127, measured as in int8_check.py (options + 64 training questions per task,
in batches of 64). 0 means the input stays float: an input whose largest value is over --outlier
times the median of all of them is kept float (layer 0's mlp.Wo, about 3300 against 25; README.md).
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int8_check as ic  # noqa: E402

MAGIC = b"ETN1"


def calib_texts(eval_json, train_json, rows=64):
    data = json.load(open(eval_json))
    texts = [f"{e['instructions']}\n{d}" for e in data.values() for _, d in e["options"]]
    texts += [x for t in json.load(open(train_json)).values() for x, _ in t["rows"][:rows]]
    return texts


def measure_scales(student, texts):
    """{linear name: max |input|} on the calibration texts, with 8-bit weights, as int8_check.py does."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(student)
    model, _ = ic.load(student, "w8")
    hooks = {}
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            h = ic.ActQuant("static")
            h.calibrating = True
            m.register_forward_pre_hook(h)
            hooks[n] = h
    enc = ic.encoder(model, tok)
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc(texts[i:i + 64], 256)
    return {n: h.maxabs for n, h in hooks.items()}


def act_scales(maxabs, outlier):
    med = float(np.median(list(maxabs.values())))
    return {n: (0.0 if v > outlier * med else float(np.float32(max(v, 1e-12) / 127))) for n, v in maxabs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("student")
    ap.add_argument("eval_json")
    ap.add_argument("train_json")
    ap.add_argument("out")
    ap.add_argument("--outlier", type=float, default=10.0)
    a = ap.parse_args()

    from transformers import AutoModel
    cfg = AutoModel.from_pretrained(a.student).config
    maxabs = measure_scales(a.student, calib_texts(a.eval_json, a.train_json))
    scales = act_scales(maxabs, a.outlier)
    for n, s in scales.items():
        if s == 0.0:
            print(f"kept float: {n} (max |input| {maxabs[n]:.1f})")

    sd = {k: v.float().numpy() for k, v in AutoModel.from_pretrained(a.student).state_dict().items()}
    with open(a.out, "wb") as f:
        def u32(*v): f.write(struct.pack(f"<{len(v)}I", *v))
        def f32(x): f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())

        def raw(q):                            # an int8 array, padded to a 4-byte boundary
            f.write(q.tobytes())
            f.write(b"\0" * (-q.size % 4))

        def rowwise(w):
            s = np.maximum(np.abs(w).max(axis=1), 1e-12).astype(np.float32) / np.float32(127)
            q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)   # np.round: half to even, like torch
            return q, s

        def linear(name):
            w = sd[name + ".weight"]
            q, s = rowwise(w)
            u32(*w.shape)                      # out, in
            f32(np.array([scales[name]]))
            raw(q)
            f32(s)

        f.write(MAGIC)
        global_every = cfg.global_attn_every_n_layers
        u32(1, cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
            cfg.intermediate_size, cfg.sliding_window, global_every)
        theta = cfg.rope_parameters["full_attention"]["rope_theta"]
        assert cfg.rope_parameters["sliding_attention"]["rope_theta"] == theta
        f32(np.array([theta, cfg.norm_eps]))
        q, s = rowwise(sd["embeddings.tok_embeddings.weight"])
        raw(q)
        f32(s)
        f32(sd["embeddings.norm.weight"])
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}."
            assert (cfg.layer_types[i] == "full_attention") == (i % global_every == 0)
            if p + "attn_norm.weight" in sd:
                u32(1)
                f32(sd[p + "attn_norm.weight"])
            else:
                u32(0)
            linear(p + "attn.Wqkv")
            linear(p + "attn.Wo")
            f32(sd[p + "mlp_norm.weight"])
            linear(p + "mlp.Wi")
            linear(p + "mlp.Wo")
        f32(sd["final_norm.weight"])
    json.dump({"act_maxabs": maxabs, "act_scale": scales}, open(a.out + ".scales.json", "w"), indent=1)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
