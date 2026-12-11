#!/usr/bin/env python3
"""Score kiln_locate's boxes on the COCO sample made by coco_pick.py.

    KILN_LIB=build/host/libkiln.so python experiments/locate/coco_score.py \\
        --model models/embeddinggemma-2-UD-Q4_K_XL.gguf \\
        --mmproj models/mmproj-embeddinggemma-2-vision-Q8_0.gguf \\
        --head models/locator-embeddinggemma-2-dualtap-v2-f16.gguf \\
        --coco models/coco --tokens 280 --out experiments/locate/runs/q8-280.json

Each photo is enlarged first (--upscale, see enlarge()) so the token limit applies as for a
phone photo. Each photo is asked for every category it contains ("a dog") plus one it does not contain,
picked at random with a fixed seed. All boxes with score >= 0.05 are kept (up to 10 per
query) and saved, so the metrics can be recomputed without the model (--rescore).

Metrics (IoU = overlap area / union area of two boxes; 0.5 is the usual "it found it" line):
  AP50        COCO-style average precision at IoU 0.5 per category, averaged over categories
  top1@0.5    share of (photo, present category) whose best box hits one of its objects
  top1 IoU    mean IoU of that best box with the nearest object of its category
  R@0.25      share of objects found by a box the app would see (score >= 0.25, the default)
  P@0.25      share of those boxes that hit an object of their category
  false alarm share of absent-category queries that still return a box at score >= 0.25
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

APP_SCORE = 0.25


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ioa(p, g):
    """Share of box p inside g (COCO ignores boxes that land on a crowd region)."""
    ix = max(0.0, min(p[2], g[2]) - max(p[0], g[0]))
    iy = max(0.0, min(p[3], g[3]) - max(p[1], g[1]))
    area = (p[2] - p[0]) * (p[3] - p[1])
    return ix * iy / area if area > 0 else 0.0


def enlarge(data, longest):
    """COCO photos are about 640 x 480, which mtmd encodes as 130 tokens whatever the limit.
    A phone photo is far larger and always hits the limit; enlarging the photo first makes
    each token limit really apply (the encoder then sees no more detail than the original)."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    f = longest / max(im.size)
    im = im.resize((round(im.width * f), round(im.height * f)), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def run(args, sample):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kiln_locate_py import Locator  # needs the library only when running the model

    loc = Locator(args.model, args.mmproj, args.head, image_tokens=args.tokens, threads=args.threads)
    rng = random.Random(1)
    out = []
    t0 = time.time()
    for i, im in enumerate(sample["images"]):
        present = sorted(im["boxes"])
        absent = rng.choice([c for c in sample["categories"] if c not in im["boxes"] and c not in im["crowd"]])
        cats = present + [absent]
        data = open(os.path.join(args.coco, "val2017", im["file"]), "rb").read()
        if args.upscale:
            data = enlarge(data, args.upscale)
        boxes, st = loc.locate(data, [article(c) for c in cats], min_score=0.05, max_boxes=10)
        out.append({"file": im["file"], "cats": cats, "absent": absent,
                    "boxes": [[cats[b[0]], b[1], b[2], b[3], b[4], b[5]] for b in boxes],
                    "grid": [st.grid_w, st.grid_h], "vision_ms": st.vision_ms, "encode_ms": st.encode_ms,
                    "head_ms": st.head_ms, "ms": st.ms})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(sample['images'])} photos, {time.time() - t0:.0f} s", file=sys.stderr)
    return out


def ap101(scores, hits, n_gt):
    if n_gt == 0:
        return None
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(hits, dtype=float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    for j in range(len(prec) - 2, -1, -1):
        prec[j] = max(prec[j], prec[j + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        ap += prec[k] if k < len(prec) else 0.0
    return ap / 101


def metrics(sample, preds):
    gt = {im["file"]: im for im in sample["images"]}
    per_cat = {}          # cat -> (scores, hits, n_gt)
    top1_hit, top1_iou = [], []
    app_found = app_total = app_boxes = app_good = 0
    alarms = []
    for p in preds:
        im = gt[p["file"]]
        for c in p["cats"]:
            g = im["boxes"].get(c, [])
            crowd = im["crowd"].get(c, [])
            bs = sorted([b for b in p["boxes"] if b[0] == c], key=lambda b: -b[5])
            if c == p["absent"]:
                alarms.append(any(b[5] >= APP_SCORE for b in bs))
                s, h, n = per_cat.setdefault(c, ([], [], 0))
                for b in bs:
                    s.append(b[5]); h.append(0)
                continue
            # greedy COCO matching, highest score first
            used = [False] * len(g)
            s, h, n = per_cat.get(c, ([], [], 0))
            for b in bs:
                box = b[1:5]
                best, bj = 0.5, -1
                for j, gb in enumerate(g):
                    v = iou(box, gb)
                    if not used[j] and v >= best:
                        best, bj = v, j
                if bj >= 0:
                    used[bj] = True
                    s.append(b[5]); h.append(1)
                elif any(ioa(box, cb) >= 0.5 for cb in crowd):
                    continue
                else:
                    s.append(b[5]); h.append(0)
            per_cat[c] = (s, h, n + len(g))
            if bs:
                bi = max(iou(bs[0][1:5], gb) for gb in g)
                top1_iou.append(bi); top1_hit.append(bi >= 0.5)
            else:
                top1_iou.append(0.0); top1_hit.append(False)
            # what an app sees: boxes at the default score
            shown = [b for b in bs if b[5] >= APP_SCORE]
            app_boxes += len(shown)
            app_good += sum(1 for b in shown if max(iou(b[1:5], gb) for gb in g) >= 0.5)
            app_total += len(g)
            app_found += sum(1 for gb in g if any(iou(b[1:5], gb) >= 0.5 for b in shown))
    aps = [a for a in (ap101(*v) for v in per_cat.values()) if a is not None]
    ms = [p["ms"] for p in preds]
    return {
        "photos": len(preds), "categories_scored": len(aps),
        "AP50": round(100 * float(np.mean(aps)), 1),
        "top1@0.5": round(100 * float(np.mean(top1_hit)), 1),
        "top1_IoU": round(float(np.mean(top1_iou)), 3),
        "R@0.25": round(100 * app_found / max(app_total, 1), 1),
        "P@0.25": round(100 * app_good / max(app_boxes, 1), 1),
        "false_alarm": round(100 * float(np.mean(alarms)), 1),
        "median_ms": round(float(np.median(ms)), 0),
        "median_tokens": int(np.median([p["grid"][0] * p["grid"][1] for p in preds])),
        "median_vision_ms": round(float(np.median([p["vision_ms"] for p in preds])), 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--mmproj")
    ap.add_argument("--head")
    ap.add_argument("--coco", default="models/coco")
    ap.add_argument("--tokens", type=int, default=280)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--upscale", type=int, default=2016,
                    help="enlarge each photo to this longest side first (0 = as is); see enlarge()")
    ap.add_argument("--out", help="where to save the raw boxes and metrics")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N photos (a quick check)")
    ap.add_argument("--rescore", help="recompute metrics from a saved run instead of running the model")
    args = ap.parse_args()

    sample = json.load(open(os.path.join(args.coco, "sample.json")))
    if args.limit:
        sample["images"] = sample["images"][:args.limit]
    if args.rescore:
        preds = json.load(open(args.rescore))["predictions"]
    else:
        preds = run(args, sample)
    m = metrics(sample, preds)
    print(json.dumps(m))
    if args.out and not args.rescore:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cfg = {k: getattr(args, k) for k in ("model", "mmproj", "head", "tokens", "threads", "upscale")}
        json.dump({"config": cfg, "metrics": m, "predictions": preds}, open(args.out, "w"))


if __name__ == "__main__":
    main()
