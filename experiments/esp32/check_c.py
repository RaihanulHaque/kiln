#!/usr/bin/env python3
"""Check the plain C forward pass (ettin/ettin.c) against PyTorch, on the desktop.

    cc -std=c99 -O3 -march=native -fPIC -shared ettin/ettin.c -o libettin.so -lm
    conda run -n ML python experiments/esp32/export_ettin.py <student> ettin_eval.json ettin_train.json ettin17m.bin
    conda run -n ML python experiments/esp32/check_c.py libettin.so ettin17m.bin <student> ettin_eval.json

Both sides embed one text at a time, unpadded, tokenized by the Python tokenizer.

1. Float mode (8-bit weights, float arithmetic) against PyTorch with the same 8-bit weights:
   the vectors should agree to float rounding (max difference ~1e-5).
2. 8-bit mode against PyTorch with the same fixed input scales (the file's, and the same input
   kept float). The C side sums exact integers and PyTorch sums rounded floats, so a value a
   hair from a rounding boundary can land on the other side; the vectors are compared, and then
   what matters: the decisions on all eval questions, and their accuracy.
"""
import argparse
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int8_check as ic  # noqa: E402

FLOAT, INT8 = 0, 1


class Ettin:
    """ettin.c through ctypes; ctypes lets go of the GIL during a call, so threads run in parallel."""

    def __init__(self, lib, model_path, max_tokens=512):
        self.lib = ctypes.CDLL(lib)
        self.blob = open(model_path, "rb").read()
        self.buf = ctypes.create_string_buffer(self.blob, len(self.blob))
        self.model = ctypes.create_string_buffer(64 * 1024)          # holds ettin_model, which is far smaller
        rc = self.lib.ettin_load(self.model, self.buf, ctypes.c_size_t(len(self.blob)))
        if rc != 0:
            raise SystemExit(f"ettin_load: {rc}")
        self.lib.ettin_scratch_bytes.restype = ctypes.c_size_t
        self.max_tokens = max_tokens
        self.scratch_bytes = self.lib.ettin_scratch_bytes(self.model, max_tokens)
        self.hidden = ctypes.c_int32.from_buffer(self.model, 4).value

    def embed(self, ids, mode):
        if len(ids) > self.max_tokens:
            raise ValueError("too many tokens")
        scratch = ctypes.create_string_buffer(self.scratch_bytes)
        arr = (ctypes.c_int32 * len(ids))(*ids)
        out = (ctypes.c_float * self.hidden)()
        rc = self.lib.ettin_embed(self.model, arr, len(ids), mode, scratch, out)
        if rc != 0:
            raise RuntimeError(f"ettin_embed: {rc}")
        return np.frombuffer(out, dtype=np.float32).copy()


class Fixed:
    """The reference's input rounding: a fixed scale from the file, or none (scale 0)."""

    def __init__(self, s):
        self.s = s

    def __call__(self, mod, args):
        if self.s <= 0:
            return None
        return (ic.q_sym(args[0], self.s),)


def torch_model(student, scales):
    model, _ = ic.load(student, "w8")
    if scales is not None:
        for n, m in model.named_modules():
            if isinstance(m, nn.Linear):
                m.register_forward_pre_hook(Fixed(scales[n]))
    return model


@torch.no_grad()
def torch_embed(model, ids):
    x = torch.tensor([ids])
    out = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0]
    v = out.mean(0)
    return (v / v.norm().clamp(min=1e-12)).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lib")
    ap.add_argument("model")
    ap.add_argument("student")
    ap.add_argument("eval_json")
    ap.add_argument("--float-texts", type=int, default=200, help="texts for the float-mode vector check")
    ap.add_argument("--row-len", type=int, default=256, help="tokens a question is cut to")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.student)
    data = json.load(open(a.eval_json))
    scales = json.load(open(a.model + ".scales.json"))["act_scale"]
    c = Ettin(a.lib, a.model, max(a.row_len, 64))
    print(f"scratch for {c.max_tokens} tokens: {c.scratch_bytes / 1024:.0f} KB; "
          f"for 64 tokens: {c.lib.ettin_scratch_bytes(c.model, 64) / 1024:.0f} KB")

    def ids_of(text, n):
        return tok(text, truncation=True, max_length=n)["input_ids"]

    def c_all(id_lists, mode):
        with ThreadPoolExecutor(a.threads) as ex:
            return np.stack(list(ex.map(lambda ids: c.embed(ids, mode), id_lists)))

    # 1. float mode, vectors
    rows = [x for ed in data.values() for x, _ in ed["rows"]]
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, a.float_texts).astype(int)]
    ids = [ids_of(t, a.row_len) for t in pick]
    ref = torch_model(a.student, None)
    want = np.stack([torch_embed(ref, i) for i in ids])
    got = c_all(ids, FLOAT)
    d = np.abs(got - want).max()
    print(f"float mode, {len(ids)} texts ({min(map(len, ids))}..{max(map(len, ids))} tokens): "
          f"max |C - PyTorch| {d:.2e}  {'ok' if d < 1e-4 else 'FAIL'}")

    # 2. 8-bit mode, decisions on every question
    ref8 = torch_model(a.student, scales)
    names = list(data)
    print(f"{'':28s}" + " ".join(f"{n:>7s}" for n in names) + "    mean")
    results = {}
    worst = 0.0
    t_c = t_ref = 0.0
    for label in ("PyTorch 8-bit", "C 8-bit", "C float"):
        accs, preds = {}, {}
        for n in names:
            ed = data[n]
            opt_ids = [ids_of(f"{ed['instructions']}\n{dsc}", 64) for _, dsc in ed["options"]]
            row_ids = [ids_of(x, a.row_len) for x, _ in ed["rows"]]
            t0 = time.time()
            if label == "PyTorch 8-bit":
                o = np.stack([torch_embed(ref8, i) for i in opt_ids])
                r = np.stack([torch_embed(ref8, i) for i in row_ids])
                t_ref += time.time() - t0
            else:
                mode = INT8 if label == "C 8-bit" else FLOAT
                o, r = c_all(opt_ids, mode), c_all(row_ids, mode)
                if mode == INT8:
                    t_c += time.time() - t0
                    worst = max(worst, float(np.abs(r - results["PyTorch 8-bit"][2][n]).max()))
            p = (r @ o.T).argmax(1)
            preds[n] = (p, r)
            accs[n] = 100.0 * np.mean(p == np.array([y for _, y in ed["rows"]]))
        results[label] = (accs, {n: preds[n][0] for n in names}, {n: preds[n][1] for n in names})
        print(f"{label:28s}" + " ".join(f"{accs[n]:7.2f}" for n in names) + f"  {np.mean(list(accs.values())):6.2f}")

    def agree(x, y):
        return 100.0 * np.mean(np.concatenate([results[x][1][n] == results[y][1][n] for n in names]))

    print(f"C 8-bit vs PyTorch 8-bit: same answer {agree('C 8-bit', 'PyTorch 8-bit'):.2f}%, "
          f"max vector difference {worst:.2e}")
    print(f"C 8-bit vs C float:       same answer {agree('C 8-bit', 'C float'):.2f}%")
    print(f"time, {sum(len(data[n]['rows']) for n in names)} questions: C 8-bit {t_c:.0f} s on {a.threads} threads, "
          f"PyTorch {t_ref:.0f} s")


if __name__ == "__main__":
    main()
