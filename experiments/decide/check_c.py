"""kiln_decide / kiln_decide_media on an embedding model against the numpy recipe (score.py, score_image.py).

usage: python check_c.py MODEL.gguf [MMPROJ.gguf] [--limit N]
"""
import argparse, json, os, random
import numpy as np
import pyarrow.parquet as pq
import kiln_py as k
import tasks

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("mmproj", nargs="?")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tasks", default="ag,sst2,b77,yelp")
a = ap.parse_args()
TYPES = dict(choice=k.CHOICE, noul=k.NOUL, score=k.SCORE)
m = k.Model(a.model, threads=6, n_ctx=2048)
for name in a.tasks.split(","):
    ev, _, q = tasks.load(name, tasks.N_EVAL[name])
    if a.limit: ev = ev[:a.limit]
    opts = [("no" if key == "false" else "yes", d) for key, d in q["options"]] if q["type"] == "noul" else q["options"]
    ok, ms, first = 0, [], None
    for i, (x, y) in enumerate(ev):
        p, ans = m.decide(x, TYPES[q["type"]], q["instructions"], opts)
        ok += ans.best == y
        if i == 0: first = ans.ms
        else: ms.append(ans.ms)
    print("%s: %d, acc %.1f%%, first call %.0f ms (embeds the options), then %.1f ms median" %
          (name, len(ev), 100 * ok / len(ev), first, np.median(ms)), flush=True)

if a.mmproj:
    m.load_projector(a.mmproj)
    f = os.path.join(tasks.DL, "pets.parquet")
    names = json.loads(pq.read_schema(f).metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    t = pq.read_table(f, columns=["image", "label"]).to_pydict()
    idx = list(range(len(t["label"]))); random.Random(0).shuffle(idx)
    n = a.limit or 400
    cats = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian",
            "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}
    br = [x.replace("_", " ").title() for x in names]
    opts = [(b, "A photo of a %s, a type of pet %s." % (b, "cat" if b in cats else "dog")) for b in br]
    ok, ms = 0, []
    for i in idx[:n]:
        p, ans = m.decide_image(t["image"][i]["bytes"], k.CHOICE, "Which breed is this?", opts)
        ok += ans.best == t["label"][i]; ms.append(ans.ms)
    print("pets: %d, acc %.1f%%, %.0f ms median" % (n, 100 * ok / n, np.median(ms)))
