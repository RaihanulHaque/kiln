#!/usr/bin/env python3
"""Pick a fixed sample of COCO val2017 photos for scoring kiln_locate, and fetch them.

    python experiments/locate/coco_pick.py models/coco/instances_val2017.json models/coco --n 300

Writes <out>/sample.json (each photo's size and its non-crowd boxes per category) and the
photos to <out>/val2017/. A photo is eligible when it has at least one non-crowd object
covering 1% of the image or more, so that every query has something a 9 x 7 grid could see.
The seed is fixed: the same 300 photos every time.
"""
import argparse
import json
import os
import random
import urllib.request


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = json.load(open(args.annotations))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {i["id"]: i for i in d["images"]}
    anns: dict[int, list] = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    eligible = []
    for iid, img in imgs.items():
        area = img["width"] * img["height"]
        objs = [a for a in anns.get(iid, []) if not a["iscrowd"]]
        if any(a["area"] >= 0.01 * area for a in objs):
            eligible.append(iid)
    eligible.sort()
    rng = random.Random(args.seed)
    picked = rng.sample(eligible, args.n)

    os.makedirs(os.path.join(args.out, "val2017"), exist_ok=True)
    sample = []
    for iid in picked:
        img = imgs[iid]
        w, h = img["width"], img["height"]
        boxes: dict[str, list] = {}
        crowd: dict[str, list] = {}
        for a in anns.get(iid, []):
            x, y, bw, bh = a["bbox"]
            nb = [x / w, y / h, (x + bw) / w, (y + bh) / h]
            (crowd if a["iscrowd"] else boxes).setdefault(cats[a["category_id"]], []).append(nb)
        sample.append({"file": img["file_name"], "width": w, "height": h, "boxes": boxes, "crowd": crowd})
        dst = os.path.join(args.out, "val2017", img["file_name"])
        if not os.path.exists(dst):
            urllib.request.urlretrieve(img["coco_url"], dst)

    json.dump({"categories": sorted(cats.values()), "seed": args.seed, "images": sample},
              open(os.path.join(args.out, "sample.json"), "w"), indent=1)
    n_obj = sum(len(v) for s in sample for v in s["boxes"].values())
    print(f"{len(sample)} photos of {len(eligible)} eligible, {n_obj} objects")


if __name__ == "__main__":
    main()
