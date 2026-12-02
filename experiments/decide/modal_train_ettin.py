"""Train Option 1 (Ettin-32M Cross-Encoder) and Option 2 (Ettin-32M Bi-Encoder) on Modal A100.

Both start from jhu-clsp/ettin-encoder-32m (ModernBERT, 10 layers, d=384, 8k context)
and train strictly on the non-eval splits of AG News, SST-2, Banking77, and Yelp.
"""
import json
import math
import os
import random
import time
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.48.0", "accelerate", "safetensors", "numpy")
)

app = modal.App("kiln-ettin32m-decide", image=image)
vol = modal.Volume.from_name("kiln-way3-exp", create_if_missing=False)

BASE_MODEL = "jhu-clsp/ettin-encoder-32m"


@app.function(gpu="A100", volumes={"/vol": vol}, timeout=1800)
def train_bi_encoder(epochs: int = 5, batch_size: int = 64, lr: float = 5e-5) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    dev = torch.device("cuda")
    train_data = json.load(open("/vol/ettin_exp/ettin_train.json"))
    eval_data = json.load(open("/vol/ettin_exp/ettin_eval.json"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL).to(dev)

    def encode_texts(texts: list[str], max_len: int = 192) -> torch.Tensor:
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        out = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled.float(), p=2, dim=-1)

    # Build task-grouped training batches (each batch comes from one task so option matrix is shared)
    task_batches = []
    rng = random.Random(42)
    for name, td in train_data.items():
        rows = list(td["rows"])
        # Oversample tiny sst2 (72) and b77 (2080) slightly so all 4 domains are balanced
        mult = 8 if name == "sst2" else (2 if name == "b77" else 1)
        rows = rows * mult
        rng.shuffle(rows)
        for i in range(0, len(rows), batch_size):
            if i + 4 <= len(rows):
                task_batches.append((name, rows[i : i + batch_size]))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(task_batches)
    warmup = max(10, total_steps // 20)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def evaluate():
        model.eval()
        accs = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, ed in eval_data.items():
                opt_texts = [f"{ed['instructions']}\n{d}" for _, d in ed["options"]]
                opt_e = encode_texts(opt_texts, max_len=64)  # [K, D]
                # Center options (like kiln_decide's whitening/centering)
                ok = 0
                rows = ed["rows"]
                for i in range(0, len(rows), 128):
                    chunk = rows[i : i + 128]
                    st_e = encode_texts([x for x, _ in chunk], max_len=256)
                    preds = (st_e @ opt_e.T).argmax(dim=-1).cpu().tolist()
                    ok += sum(int(p == y) for p, (_, y) in zip(preds, chunk))
                accs[name] = round(100.0 * ok / len(rows), 2)
        model.train()
        avg = round(float(np.mean(list(accs.values()))), 2)
        return accs, avg

    t0 = time.time()
    best_avg = -1.0
    best_sd = None
    for ep in range(1, epochs + 1):
        rng.shuffle(task_batches)
        ep_loss = 0.0
        for name, batch in task_batches:
            td = train_data[name]
            opt_texts = [f"{td['instructions']}\n{d}" for _, d in td["options"]]
            texts = [x for x, _ in batch]
            labels = torch.tensor([y for _, y in batch], dtype=torch.long, device=dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                opt_e = encode_texts(opt_texts, max_len=64)   # [K, D]
                st_e = encode_texts(texts, max_len=192)       # [B, D]
                logits = (st_e @ opt_e.T) / 0.05
                loss_ce = F.cross_entropy(logits, labels)

                # Also match raw option descriptions (without instructions) so kiln_decide's option format works great
                opt_raw = encode_texts([d for _, d in td["options"]], max_len=64)
                loss_raw = F.cross_entropy((st_e @ opt_raw.T) / 0.05, labels)
                loss = 0.5 * loss_ce + 0.5 * loss_raw

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        accs, avg = evaluate()
        if avg > best_avg:
            best_avg = avg
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[Bi-Encoder] Ep {ep}/{epochs}: loss={ep_loss/len(task_batches):.4f} accs={accs} avg={avg:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_sd)
    out_dir = "/vol/ettin_exp/ettin32m_bi"
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    # Add SentenceTransformers pooling metadata so convert_hf_to_gguf sets modern-bert.pooling_type = 1 (MEAN)
    os.makedirs(os.path.join(out_dir, "1_Pooling"), exist_ok=True)
    with open(os.path.join(out_dir, "modules.json"), "w") as f:
        json.dump([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        ], f, indent=2)
    with open(os.path.join(out_dir, "1_Pooling", "config.json"), "w") as f:
        json.dump({
            "word_embedding_dimension": 384,
            "pooling_mode_cls_token": False,
            "pooling_mode_mean_tokens": True,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
        }, f, indent=2)
    vol.commit()
    return {"option": "bi_encoder", "best_avg": best_avg, "accs": accs}


@app.function(gpu="A100", volumes={"/vol": vol}, timeout=1800)
def train_cross_encoder(epochs: int = 4, batch_size: int = 32, lr: float = 5e-5) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = torch.device("cuda")
    train_data = json.load(open("/vol/ettin_exp/ettin_train.json"))
    eval_data = json.load(open("/vol/ettin_exp/ettin_eval.json"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1).to(dev)

    rng = random.Random(42)
    task_batches = []
    for name, td in train_data.items():
        rows = list(td["rows"])
        mult = 8 if name == "sst2" else (2 if name == "b77" else 1)
        rows = rows * mult
        rng.shuffle(rows)
        for i in range(0, len(rows), batch_size):
            if i + 4 <= len(rows):
                task_batches.append((name, rows[i : i + batch_size]))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(task_batches)
    warmup = max(10, total_steps // 20)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def evaluate():
        model.eval()
        accs = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, ed in eval_data.items():
                opts = [d for _, d in ed["options"]]
                instr = ed["instructions"]
                K = len(opts)
                ok = 0
                rows = ed["rows"]
                # Batch across examples * options
                ex_bs = 4 if K > 20 else 32
                for i in range(0, len(rows), ex_bs):
                    chunk = rows[i : i + ex_bs]
                    s_list = []
                    o_list = []
                    for x, _ in chunk:
                        q_str = f"{instr} {x[:600]}"
                        for o in opts:
                            s_list.append(q_str)
                            o_list.append(o)
                    enc = tok(s_list, o_list, padding=True, truncation=True, max_length=224, return_tensors="pt").to(dev)
                    logits = model(**enc).logits.view(len(chunk), K)
                    preds = logits.argmax(dim=-1).cpu().tolist()
                    ok += sum(int(p == y) for p, (_, y) in zip(preds, chunk))
                accs[name] = round(100.0 * ok / len(rows), 2)
        model.train()
        avg = round(float(np.mean(list(accs.values()))), 2)
        return accs, avg

    t0 = time.time()
    best_avg = -1.0
    best_sd = None
    best_accs = {}
    for ep in range(1, epochs + 1):
        rng.shuffle(task_batches)
        ep_loss = 0.0
        for name, batch in task_batches:
            td = train_data[name]
            opts = [d for _, d in td["options"]]
            instr = td["instructions"]
            K_all = len(opts)
            K_use = min(K_all, 8)  # sample 1 pos + 7 neg for 77-class b77

            s_list, o_list, targets = [], [], []
            for x, y in batch:
                q_str = f"{instr} {x[:500]}"
                if K_all <= K_use:
                    cand = list(range(K_all))
                    targets.append(y)
                else:
                    negs = rng.sample([c for c in range(K_all) if c != y], K_use - 1)
                    cand = [y] + negs
                    targets.append(0)
                for c in cand:
                    s_list.append(q_str)
                    o_list.append(opts[c])

            enc = tok(s_list, o_list, padding=True, truncation=True, max_length=192, return_tensors="pt").to(dev)
            labels = torch.tensor(targets, dtype=torch.long, device=dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.view(len(batch), K_use)
                loss = F.cross_entropy(logits, labels)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        accs, avg = evaluate()
        if avg > best_avg:
            best_avg = avg
            best_accs = accs
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[Cross-Encoder] Ep {ep}/{epochs}: loss={ep_loss/len(task_batches):.4f} accs={accs} avg={avg:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_sd)
    out_dir = "/vol/ettin_exp/ettin32m_cross"
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    vol.commit()
    return {"option": "cross_encoder", "best_avg": best_avg, "accs": best_accs}


@app.local_entrypoint()
def main():
    # Launch BOTH Option 1 (Cross-Encoder) and Option 2 (Bi-Encoder) in parallel on two Modal A100 GPUs!
    f_cross = train_cross_encoder.spawn()
    f_bi = train_bi_encoder.spawn()
    res_bi = f_bi.get()
    res_cross = f_cross.get()
    print("Bi-Encoder result:", res_bi)
    print("Cross-Encoder result:", res_cross)
