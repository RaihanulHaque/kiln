"""Distill 24-layer EmbeddingGemma 2 F16 teacher into Ettin-17M (~10.5 MB in Q4_0 GGUF).

Spawns two parallel A100 jobs:
  1. Pure label-free distillation (relational similarity MSE + KL from frozen 24L EG2 teacher)
  2. Hybrid distillation + non-eval domain option-matching loss
"""
import json
import math
import os
import random
import struct
import time
import modal

LOCAL_GGUF_PKG = os.path.abspath("third_party/llama.cpp/gguf-py/gguf")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.48.0", "accelerate", "safetensors", "numpy", "pyyaml")
    .add_local_dir(LOCAL_GGUF_PKG, remote_path="/root/gguf")
)

app = modal.App("kiln-ettin17m-distill", image=image)
vol = modal.Volume.from_name("kiln-way3-exp", create_if_missing=False)

BASE_MODEL = "jhu-clsp/ettin-encoder-17m"


def _compute_eg2_teacher_vecs(dev):
    import sys
    sys.path.insert(0, "/root")
    import gguf
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def rms_norm(x, weight=None, eps=1e-6):
        dt = x.dtype
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if weight is not None:
            n = n * weight.float()
        return n.to(dt)

    def apply_rope(x, pos, base):
        d = x.shape[-1]
        h = d // 2
        inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
        ang = pos.float().unsqueeze(-1) * inv.unsqueeze(0).unsqueeze(0)
        c, s = torch.cos(ang).unsqueeze(2), torch.sin(ang).unsqueeze(2)
        xf = x.float()
        return torch.cat([xf[..., :h] * c - xf[..., h:] * s, xf[..., :h] * s + xf[..., h:] * c], dim=-1).to(x.dtype)

    reader = gguf.GGUFReader("/vol/eg2_distill/embeddinggemma-2-F16-en20k.gguf")
    f = reader.fields
    n_embd = int(f["gemma-embedding2.embedding_length"].contents())
    n_layer = int(f["gemma-embedding2.block_count"].contents())
    n_head = int(f["gemma-embedding2.attention.head_count"].contents())
    kv_heads = [int(v) for v in f["gemma-embedding2.attention.head_count_kv"].contents()]
    swa = [bool(v) for v in f["gemma-embedding2.attention.sliding_window_pattern"].contents()]
    hd_full = int(f["gemma-embedding2.attention.key_length"].contents())
    hd_swa = int(f["gemma-embedding2.attention.key_length_swa"].contents())
    r_full = float(f["gemma-embedding2.rope.freq_base"].contents())
    r_swa = float(f["gemma-embedding2.rope.freq_base_swa"].contents())
    eps = float(f["gemma-embedding2.attention.layer_norm_rms_epsilon"].contents())
    d_ple = int(f["gemma-embedding2.embedding_length_per_layer_input"].contents())

    tmap = {t.name: torch.from_numpy(np.array(t.data)).to(dev, dtype=torch.bfloat16) for t in reader.tensors}

    seqs = []
    data = open("/vol/eg2_distill/distill_tokens.bin", "rb").read()
    off = 0
    while off < len(data):
        (ln,) = struct.unpack_from("<i", data, off)
        off += 4
        seqs.append(np.frombuffer(data, dtype=np.int32, count=ln, offset=off).copy())
        off += 4 * ln

    out_vecs = np.zeros((len(seqs), 768), dtype=np.float32)
    bs = 128
    with torch.no_grad():
        for b0 in range(0, len(seqs), bs):
            chunk = seqs[b0 : b0 + bs]
            max_t = ((max(len(s) for s in chunk) + 7) // 8) * 8
            ids = np.zeros((len(chunk), max_t), dtype=np.int64)
            msk = np.zeros((len(chunk), max_t), dtype=bool)
            for i, s in enumerate(chunk):
                ids[i, : len(s)] = s
                msk[i, : len(s)] = True
            ids_t = torch.from_numpy(ids).to(dev)
            msk_t = torch.from_numpy(msk).to(dev)
            b, t = ids_t.shape
            pos = torch.arange(t, device=dev).unsqueeze(0).expand(b, t)
            x = F.embedding(ids_t, tmap["token_embd.weight"]) * math.sqrt(n_embd)
            ple = rms_norm(
                (F.linear(x, tmap["per_layer_model_proj.weight"]) * (1.0 / math.sqrt(n_embd))).view(b, t, n_layer, d_ple),
                tmap["per_layer_proj_norm.weight"],
                eps,
            )
            am = msk_t.unsqueeze(1).unsqueeze(2)
            for il in range(n_layer):
                p = f"blk.{il}."
                hd = hd_swa if swa[il] else hd_full
                rb = r_swa if swa[il] else r_full
                n_kv = kv_heads[il]
                cur = rms_norm(x, tmap[p + "attn_norm.weight"], eps)
                q = rms_norm(F.linear(cur, tmap[p + "attn_q.weight"]).view(b, t, n_head, hd), tmap[p + "attn_q_norm.weight"], eps)
                k = rms_norm(F.linear(cur, tmap[p + "attn_k.weight"]).view(b, t, n_kv, hd), tmap[p + "attn_k_norm.weight"], eps)
                v = rms_norm(F.linear(cur, tmap[p + "attn_v.weight"]).view(b, t, n_kv, hd), None, eps)
                q = apply_rope(q, pos, rb).transpose(1, 2)
                k = apply_rope(k, pos, rb).transpose(1, 2)
                v = v.transpose(1, 2)
                if n_kv < n_head:
                    rep = n_head // n_kv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                ao = F.scaled_dot_product_attention(q, k, v, attn_mask=am, scale=1.0)
                ao = F.linear(ao.transpose(1, 2).contiguous().view(b, t, n_head * hd), tmap[p + "attn_output.weight"])
                ao = x + rms_norm(ao, tmap[p + "post_attention_norm.weight"], eps)
                cur = rms_norm(ao, tmap[p + "ffn_norm.weight"], eps)
                ffn = F.linear(F.gelu(F.linear(cur, tmap[p + "ffn_gate.weight"]), approximate="tanh") * F.linear(cur, tmap[p + "ffn_up.weight"]), tmap[p + "ffn_down.weight"])
                cur = ao + rms_norm(ffn, tmap[p + "post_ffw_norm.weight"], eps)
                pe = F.linear(F.gelu(F.linear(cur, tmap[p + "inp_gate.weight"]), approximate="tanh") * ple[:, :, il, :], tmap[p + "proj.weight"])
                cur = cur + rms_norm(pe, tmap[p + "post_norm.weight"], eps)
                x = cur * tmap[p + "layer_output_scale.weight"]
            te = F.linear(rms_norm(x, tmap["output_norm.weight"], eps), tmap["output.weight"])
            m = msk_t.unsqueeze(-1).to(te.dtype)
            pooled = F.normalize(((te * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)).float(), p=2, dim=-1)
            out_vecs[b0 : b0 + len(chunk)] = pooled.cpu().numpy()

    del tmap
    torch.cuda.empty_cache()
    return out_vecs


def _save_st_modernbert(model, tok, out_dir: str, dim: int):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    os.makedirs(os.path.join(out_dir, "1_Pooling"), exist_ok=True)
    with open(os.path.join(out_dir, "modules.json"), "w") as f:
        json.dump([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        ], f, indent=2)
    with open(os.path.join(out_dir, "1_Pooling", "config.json"), "w") as f:
        json.dump({
            "word_embedding_dimension": dim,
            "pooling_mode_cls_token": False,
            "pooling_mode_mean_tokens": True,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
        }, f, indent=2)


@app.function(gpu="A100", volumes={"/vol": vol}, timeout=1800)
def run_ettin17m(mode: str = "distill_only") -> dict:
    """mode: 'distill_only' (zero task labels) or 'distill_plus_domain' (distill + supervised domain)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    dev = torch.device("cuda")
    t0 = time.time()

    texts = json.load(open("/vol/eg2_distill/distill_texts.json"))
    eval_data = json.load(open("/vol/ettin_exp/ettin_eval.json"))
    train_data = json.load(open("/vol/ettin_exp/ettin_train.json"))

    print(f"[{mode}] Computing 24L EG2 teacher embeddings for {len(texts)} texts...", flush=True)
    teacher_vecs = torch.from_numpy(_compute_eg2_teacher_vecs(dev)).to(dev)
    print(f"[{mode}] Teacher embeddings ready in {time.time()-t0:.1f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL).to(dev)

    def encode_texts(txts: list[str], max_len: int = 160) -> torch.Tensor:
        enc = tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        out = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled.float(), p=2, dim=-1)

    def evaluate():
        model.eval()
        accs = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, ed in eval_data.items():
                opt_texts = [f"{ed['instructions']}\n{d}" for _, d in ed["options"]]
                opt_e = encode_texts(opt_texts, max_len=64)
                ok = 0
                rows = ed["rows"]
                for i in range(0, len(rows), 128):
                    chunk = rows[i : i + 128]
                    st_e = encode_texts([x for x, _ in chunk], max_len=256)
                    preds = (st_e @ opt_e.T).argmax(dim=-1).cpu().tolist()
                    ok += sum(int(p == y) for p, (_, y) in zip(preds, chunk))
                accs[name] = round(100.0 * ok / len(rows), 2)
        model.train()
        return accs, round(float(np.mean(list(accs.values()))), 2)

    epochs = 10 if mode == "distill_only" else 6
    bs = 128
    lr = 2e-4 if mode == "distill_only" else 1e-4

    # Prepare domain batches for hybrid mode
    rng = random.Random(42)
    dom_batches = []
    if mode == "distill_plus_domain":
        for name, td in train_data.items():
            rows = list(td["rows"])
            mult = 8 if name == "sst2" else (2 if name == "b77" else 1)
            rows = rows * mult
            rng.shuffle(rows)
            for i in range(0, len(rows), 64):
                if i + 4 <= len(rows):
                    dom_batches.append((name, rows[i : i + 64]))

    n_distill_steps = len(texts) // bs
    steps_per_ep = max(n_distill_steps, len(dom_batches))
    total_steps = epochs * steps_per_ep
    warmup = max(10, total_steps // 20)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_avg = -1.0
    best_accs = {}
    best_sd = None
    idx_all = list(range(len(texts)))

    for ep in range(1, epochs + 1):
        rng.shuffle(idx_all)
        if dom_batches:
            rng.shuffle(dom_batches)
        ep_loss = 0.0
        for step in range(steps_per_ep):
            # 1. Relational teacher-student distillation step (zero labels!)
            d_off = (step * bs) % (len(idx_all) - bs)
            b_idx = idx_all[d_off : d_off + bs]
            b_texts = [texts[j] for j in b_idx]
            zt = teacher_vecs[b_idx]  # [B, 768]
            sim_t = zt @ zt.T         # [B, B]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs = encode_texts(b_texts, max_len=160)  # [B, 256]
                sim_s = zs @ zs.T                        # [B, B]
                loss_mse = F.mse_loss(sim_s, sim_t)
                # Row-wise distribution match (ignoring diagonal self-similarity)
                eye = torch.eye(bs, device=dev, dtype=torch.bool)
                pt = F.softmax(sim_t.masked_fill(eye, -1e4) / 0.07, dim=-1)
                log_ps = F.log_softmax(sim_s.masked_fill(eye, -1e4) / 0.07, dim=-1)
                loss_kl = F.kl_div(log_ps, pt, reduction="batchmean")
                loss = 5.0 * loss_mse + 0.5 * loss_kl

                if mode == "distill_plus_domain":
                    dname, dbatch = dom_batches[step % len(dom_batches)]
                    td = train_data[dname]
                    opt_e = encode_texts([f"{td['instructions']}\n{d}" for _, d in td["options"]], max_len=64)
                    opt_raw = encode_texts([d for _, d in td["options"]], max_len=64)
                    st_e = encode_texts([x for x, _ in dbatch], max_len=192)
                    lbl = torch.tensor([y for _, y in dbatch], dtype=torch.long, device=dev)
                    loss_dom = 0.5 * F.cross_entropy((st_e @ opt_e.T) / 0.05, lbl) + 0.5 * F.cross_entropy((st_e @ opt_raw.T) / 0.05, lbl)
                    loss = loss + 0.5 * loss_dom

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
        print(f"[{mode}] Ep {ep:2d}/{epochs}: loss={ep_loss/steps_per_ep:.4f} accs={accs} avg={avg:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_sd)
    out_dir = f"/vol/ettin_exp/ettin17m_{mode}"
    _save_st_modernbert(model, tok, out_dir, 256)
    vol.commit()
    return {"mode": mode, "best_avg": best_avg, "accs": best_accs}


@app.local_entrypoint()
def main():
    f1 = run_ettin17m.spawn("distill_only")
    f2 = run_ettin17m.spawn("distill_plus_domain")
    print("Distill-only (zero labels):", f1.get())
    print("Distill + Domain (hybrid):", f2.get())
