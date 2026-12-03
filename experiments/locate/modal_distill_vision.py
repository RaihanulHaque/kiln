"""Distill EmbeddingGemma 2's 16-layer vision encoder (gemma4v) into 6-, 8- and 10-layer students on Modal.

    conda run -n ML modal run experiments/locate/modal_distill_vision.py            # all three, in parallel
    conda run -n ML modal run experiments/locate/modal_distill_vision.py --layers 8  # one
    conda run -n ML modal volume get kiln-locate-distill students/ experiments/locate/students/
    # train a saved student further (here s8 -> s8b, 5000 more steps at a lower rate)
    conda run -n ML modal run experiments/locate/modal_distill_vision.py --layers 8 --resume s8 --out-name s8b --lr 5e-5

Then, locally, write each student back into a projector kiln can run and score it:

    python scripts/prune_projector.py models/mmproj-embeddinggemma-2-vision-Q8_0.gguf \\
        models/mmproj-embeddinggemma-2-vision-s8-Q8_0.gguf --student experiments/locate/students/s8.pt
    python experiments/locate/coco_score.py --mmproj models/mmproj-embeddinggemma-2-vision-s8-Q8_0.gguf ...

What is trained: only the transformer layers. The patch embedding, the position tables and the
connector (mm.input_projection) stay the teacher's, so the student's tokens land in the same space
and the box head and the language model need no change. Each student layer starts as a copy of a
teacher layer (evenly spaced, the last one always kept); the loss pulls
  - the output tokens (what mtmd hands to the language model, and kiln_locate's pre-LM tap) toward
    the teacher's: 1 - cosine, plus mean squared error relative to the teacher's token size;
  - each student layer's hidden state toward the teacher layer it started from (smaller weight).

Data: COCO train2017 photos (no labels used), cut to a random grid of 70 to 280 tokens per batch,
the same range kiln runs at. The checkpoint kept is the one with the best token cosine on 256 val2017
photos that are not in experiments/locate's 300-photo test sample, so the COCO score stays honest.
The teacher is the Q8_0 file kiln runs (dequantized), not the original F16 weights.
"""
import json
import math
import os
import random
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TEACHER = os.path.join(ROOT, "models", "mmproj-embeddinggemma-2-vision-Q8_0.gguf")
SAMPLE = os.path.join(ROOT, "models", "coco", "sample.json")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("unzip", "curl")
    .pip_install("torch", "numpy", "pyyaml", "pillow")
    .add_local_dir(os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py"), remote_path="/root/gguf-py")
    .add_local_file(os.path.join(HERE, "gemma4v.py"), remote_path="/root/locate/gemma4v.py")
    .add_local_file(TEACHER, remote_path="/root/teacher.gguf")
    .add_local_file(SAMPLE, remote_path="/root/sample.json")
)
app = modal.App("kiln-locate-distill", image=image)
vol = modal.Volume.from_name("kiln-locate-distill", create_if_missing=True)

N_TRAIN = 40000
# grids (columns x rows, in 48-px cells) a batch is cut to: 70 to 280 tokens, landscape and portrait
GRIDS = [(10, 7), (7, 10), (12, 9), (9, 12), (14, 10), (10, 14), (16, 12), (12, 16), (19, 14), (14, 19), (16, 16)]


@app.function(volumes={"/vol": vol}, timeout=3 * 3600, cpu=8)
def fetch_data():
    """COCO train2017 (18 GB zip) and val2017 into the volume, once."""
    os.makedirs("/vol/coco", exist_ok=True)
    for split in ("train2017", "val2017"):
        if os.path.isdir(f"/vol/coco/{split}") and len(os.listdir(f"/vol/coco/{split}")) > 1000:
            continue
        z = f"/tmp/{split}.zip"
        os.system(f"curl -sSL -o {z} http://images.cocodataset.org/zips/{split}.zip")
        os.system(f"unzip -q -o {z} -d /vol/coco && rm {z}")
        vol.commit()
    return {s: len(os.listdir(f"/vol/coco/{s}")) for s in ("train2017", "val2017")}


def spaced(n_teacher, n_student):
    """Evenly spaced teacher layers, first and last included: 16 -> 8 gives 0,2,4,6,9,11,13,15."""
    return sorted({round(i * (n_teacher - 1) / (n_student - 1)) for i in range(n_student)})


@app.function(gpu="A100", volumes={"/vol": vol}, timeout=4 * 3600, cpu=8)
def distill(n_layers: int, steps: int = 5000, batch: int = 0, lr: float = 1e-4, w_hidden: float = 0.25,
            resume: str = "", out_name: str = "") -> dict:
    # 16 photos at 280 tokens fit a 40 GB A100 for 6 and 8 layers; 10 layers ran out of memory
    batch = batch or (16 if n_layers <= 8 else 12)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import sys
    sys.path.insert(0, "/root/locate")
    sys.path.insert(0, "/root/gguf-py")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from gemma4v import Gemma4V

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    rng = random.Random(n_layers)
    keep = spaced(16, n_layers)
    teacher = Gemma4V.from_gguf("/root/teacher.gguf").to(dev).eval().requires_grad_(False)
    student = Gemma4V.from_gguf("/root/teacher.gguf", keep=keep).to(dev)
    prev_log = []
    if resume:  # continue a saved student (its layer layout must match n_layers)
        ck = torch.load(f"/vol/students/{resume}.pt", map_location="cpu")
        assert list(ck["keep"]) == keep, (ck["keep"], keep)
        student.load_gguf_state({k: v.to(dev) for k, v in ck["state"].items()})
        prev_log = ck.get("log", [])
    for p in (student.patch_embd, student.pos, student.proj.weight):
        p.requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    train = sorted(os.listdir("/vol/coco/train2017"))
    rng.shuffle(train)
    train = train[:N_TRAIN]
    test_files = {im["file"] for im in json.load(open("/root/sample.json"))["images"]}
    held = sorted(f for f in os.listdir("/vol/coco/val2017") if f not in test_files)
    random.Random(7).shuffle(held)
    held = held[:256]

    def load(path, gw, gh, train_aug):
        im = Image.open(path).convert("RGB")
        W, H = gw * 48, gh * 48
        if train_aug:  # random crop with the grid's shape, at least half the photo's side
            ar = W / H
            s = rng.uniform(0.5, 1.0)
            cw = min(im.width, im.height * ar) * s
            ch = cw / ar
            x0 = rng.uniform(0, im.width - cw)
            y0 = rng.uniform(0, im.height - ch)
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
            if rng.random() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
        im = im.resize((W, H), Image.BICUBIC)
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)

    pairs = [(i, keep[i]) for i in range(len(keep))]

    def losses(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = teacher(x, hidden=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = student(x, hidden=True)
        tt, st = t["tokens"].float(), s["tokens"].float()
        cos = F.cosine_similarity(st, tt, dim=-1).mean()
        mse = ((st - tt).pow(2).sum(-1) / tt.pow(2).sum(-1).clamp_min(1e-6)).mean()
        hid = sum(F.mse_loss(F.layer_norm(s["hidden"][i].float(), (768,)), F.layer_norm(t["hidden"][j].float(), (768,)))
                  for i, j in pairs) / len(pairs)
        return (1 - cos) + mse + w_hidden * hid, cos

    def evaluate():
        student.eval()
        cs = []
        with torch.no_grad():
            for k in range(0, len(held), 16):
                gw, gh = GRIDS[(k // 16) % len(GRIDS)]
                x = torch.stack([load(f"/vol/coco/val2017/{f}", gw, gh, False) for f in held[k:k + 16]]).to(dev)
                cs.append(losses(x)[1].item())
        student.train()
        return float(np.mean(cs))

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(16)
    t0 = time.time()
    base = evaluate()
    best, best_state, log = base, None, [{"step": 0, "val_cos": round(base, 5)}]
    print(f"[{n_layers}L keep={keep}] start: val token cosine {base:.4f}", flush=True)
    def batch_at(k):  # the k-th training batch, loaded on the thread pool
        gw, gh = GRIDS[hash((n_layers, k)) % len(GRIDS)]
        files = [train[(k * batch + i + (N_TRAIN // 2 if resume else 0)) % len(train)] for i in range(batch)]
        return [pool.submit(load, f"/vol/coco/train2017/{f}", gw, gh, True) for f in files]

    nxt = batch_at(0)
    t_wait = t_gpu = 0.0
    for step in range(1, steps + 1):
        tw = time.time()
        x = torch.stack([f.result() for f in nxt]).to(dev, non_blocking=True)
        nxt = batch_at(step)          # the next batch loads while the GPU works on this one
        t_wait += time.time() - tw
        tg = time.time()
        loss, cos = losses(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        t_gpu += time.time() - tg
        if step % 500 == 0 or step == steps or step == 20:
            v = evaluate()
            log.append({"step": step, "loss": round(loss.item(), 5), "train_cos": round(cos.item(), 5), "val_cos": round(v, 5)})
            print(f"[{n_layers}L] step {step}: loss {loss.item():.4f} train cos {cos.item():.4f} val cos {v:.4f} "
                  f"({time.time() - t0:.0f} s; per step: waiting for photos {t_wait / step:.2f} s, GPU {t_gpu / step:.2f} s)", flush=True)
            if v > best:
                best, best_state = v, student.gguf_state()
    os.makedirs("/vol/students", exist_ok=True)
    out = {"keep": keep, "state": best_state or student.gguf_state(), "val_cos": best, "log": log,
           "steps": steps, "batch": batch, "lr": lr, "w_hidden": w_hidden, "n_train": len(train),
           "resumed_from": resume, "prev_log": prev_log}
    torch.save(out, f"/vol/students/{out_name or f's{n_layers}'}.pt")
    vol.commit()
    return {"layers": n_layers, "keep": keep, "val_cos_start": round(base, 4), "val_cos_best": round(best, 4),
            "minutes": round((time.time() - t0) / 60, 1),
            "s_per_step_wait": round(t_wait / steps, 3), "s_per_step_gpu": round(t_gpu / steps, 3)}


@app.local_entrypoint()
def main(layers: str = "6,8,10", steps: int = 5000, fetch_only: bool = False,
         resume: str = "", out_name: str = "", lr: float = 1e-4):
    print("data:", fetch_data.remote())
    if fetch_only:
        return
    runs = [distill.spawn(int(n), steps, lr=lr, resume=resume, out_name=out_name) for n in layers.split(",")]
    for r in runs:
        print(r.get())
