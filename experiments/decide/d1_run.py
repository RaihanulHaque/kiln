"""The same questions through kiln_decide (LFM2 d1-omni), for comparison. Saves probabilities to npz.

usage: python d1_run.py MODEL.gguf OUT_DIR [-t threads] [--tasks ag,sst2,b77,yelp] [--limit N]
"""
import argparse
import os
import time
import numpy as np
import kiln_py as k
import tasks
from tasks import N_EVAL

TYPES = dict(choice=k.CHOICE, noul=k.NOUL, score=k.SCORE)

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("-t", type=int, default=6)
ap.add_argument("--tasks", default="ag,sst2,b77,yelp")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
m = k.Model(a.model, threads=a.t, n_ctx=8192)

for name in a.tasks.split(","):
    ev, _, q = tasks.load(name, N_EVAL[name])
    if a.limit:
        ev = ev[:a.limit]
    probs, ms, ntok = [], [], []
    t0 = time.time()
    for x, _ in ev:
        p, ans = m.decide(x, TYPES[q["type"]], q["instructions"], q["options"], qid=name)
        probs.append(p); ms.append(ans.ms); ntok.append(ans.prompt_tokens)
    np.savez(os.path.join(a.out, name + ".npz"), y=np.array([y for _, y in ev]), probs=np.stack(probs),
             ms=np.array(ms), tok=np.array(ntok))
    print("%s: %d, %.1f ms median, %.0f tokens median, %.0f s" %
          (name, len(ev), np.median(ms), np.median(ntok), time.time() - t0), flush=True)
