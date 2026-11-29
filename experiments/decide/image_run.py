"""Images as the context: Oxford-IIIT Pet (37 breeds, and cat or dog). Saves vectors to npz.

usage: python image_run.py MODEL.gguf MMPROJ.gguf OUT.npz [-t threads] [-n 400]
"""
import argparse
import os
import random
import time
import numpy as np
import pyarrow.parquet as pq
import json
import kiln_py as k
from tasks import DL

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("mmproj")
ap.add_argument("out")
ap.add_argument("-t", type=int, default=6)
ap.add_argument("-n", type=int, default=400)
ap.add_argument("--shots", type=int, default=8)
a = ap.parse_args()

f = os.path.join(DL, "pets.parquet")
names = json.loads(pq.read_schema(f).metadata[b"huggingface"])["info"]["features"]["label"]["names"]
t = pq.read_table(f, columns=["image", "label", "label_cat_dog"]).to_pydict()
rows = list(zip([im["bytes"] for im in t["image"]], t["label"], t["label_cat_dog"]))
r = random.Random(0)
idx = list(range(len(rows)))
r.shuffle(idx)
ev = [rows[i] for i in idx[:a.n]]
shots = {c: [] for c in range(len(names))}
for i in idx[a.n:]:
    if len(shots[rows[i][1]]) < a.shots:
        shots[rows[i][1]].append(rows[i][0])

m = k.Model(a.model, threads=a.t, n_ctx=2048)
m.load_projector(a.mmproj)

breed = [n.replace("_", " ").title() for n in names]
cat_breeds = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
              "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}
# option texts, one list per style; the image side never gets a prefix (kiln adds none with media)
styles = {
    "raw": lambda s: s,
    "query": lambda s: "task: search result | query: " + s,
    "doc": lambda s: "title: none | text: " + s,
}
opt_breed = ["A photo of a %s, a type of pet %s." % (b, "cat" if b in cat_breeds else "dog") for b in breed]
opt_cd = ["A photo of a cat.", "A photo of a dog."]

out = dict(y=np.array([y for _, y, _ in ev]), y_cd=np.array([c for _, _, c in ev]))
for s, fn in styles.items():
    out[s + "_opt"] = np.stack([m.embed(fn(x))[0] for x in opt_breed])
    out[s + "_opt_cd"] = np.stack([m.embed(fn(x))[0] for x in opt_cd])

t0 = time.time()
vec, ms, mms, tok = [], [], [], []
for b, _, _ in ev:
    v, st = m.embed_image(b)
    vec.append(v); ms.append(st.ms); mms.append(st.media_ms); tok.append(st.tokens)
out["img"] = np.stack(vec)
out["ms"], out["media_ms"], out["tok"] = np.array(ms), np.array(mms), np.array(tok)
print("%d images: %.0f ms median (%.0f ms in the image encoder), %.0f tokens median, %.0f s" %
      (len(ev), np.median(ms), np.median(mms), np.median(tok), time.time() - t0), flush=True)
out["shots"] = np.stack([np.stack([m.embed_image(b)[0] for b in shots[c]]) for c in range(len(names))])
np.savez(a.out, **out)
print("saved", a.out)
