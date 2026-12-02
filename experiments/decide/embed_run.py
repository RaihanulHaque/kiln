"""Embed every context, option, few-shot example and the empty context once per prompt style; save to npz.

usage: python embed_run.py MODEL.gguf OUT_DIR [-t threads]
"""
import argparse
import os
import time
import numpy as np
import kiln_py as k
import tasks

from tasks import N_EVAL

# (context prefix, option prefix). EmbeddingGemma's card lists these task prompts.
PROMPTS = {
    "cls":    ("task: classification | query: ", "task: classification | query: "),
    "search": ("task: search result | query: ", "title: none | text: "),
    "sim":    ("task: sentence similarity | query: ", "task: sentence similarity | query: "),
}

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("-t", type=int, default=6)
ap.add_argument("--tasks", default="ag,sst2,b77,yelp")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
m = k.Model(a.model, threads=a.t, n_ctx=2048)

for name in a.tasks.split(","):
    ev, shots, q = tasks.load(name, N_EVAL[name])
    out = dict(y=np.array([y for _, y in ev]))
    for p, (cp, op) in PROMPTS.items():
        t0 = time.time()
        ctx, ms, ntok = [], [], []
        for x, _ in ev:
            v, st = m.embed(cp + x)
            ctx.append(v); ms.append(st.ms); ntok.append(st.tokens)
        out[p + "_ctx"] = np.stack(ctx)
        out[p + "_ms"] = np.array(ms)
        out[p + "_tok"] = np.array(ntok)
        out[p + "_opt"] = np.stack([m.embed(op + d)[0] for _, d in q["options"]])
        out[p + "_null"] = m.embed(cp)[0]
        shot = []
        for c in range(len(q["options"])):
            shot.append(np.stack([m.embed(cp + x)[0] for x in shots[c]]))
        out[p + "_shots"] = np.stack(shot)  # [n_options, k, dim]
        print("%s %s: %d contexts, %.1f ms median, %.0f tokens median, %.0f s" %
              (name, p, len(ev), np.median(ms), np.median(ntok), time.time() - t0), flush=True)
    np.savez(os.path.join(a.out, name + ".npz"), **out)
