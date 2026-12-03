"""EmbeddingGemma 2's vision encoder (llama.cpp's gemma4v) in PyTorch, read from a projector GGUF.

A line-by-line port of tools/mtmd/models/gemma4v.cpp and mtmd_graph::build_vit, so a student
distilled here can be written back with scripts/prune_projector.py and run by kiln unchanged.
check_gemma4v.py compares it with llama-mtmd-debug.

    enc = Gemma4V.from_gguf("models/mmproj-embeddinggemma-2-vision-Q8_0.gguf")
    out = enc(pixels)          # pixels: [B, 3, H, W] in 0..1, H and W multiples of 48
    out["tokens"]              # [B, (H/48)*(W/48), 512]: what mtmd hands to the language model
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

EPS = 1e-6


def rms(x, w=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return y * w if w is not None else y


def rope_neox(x, pos, theta):
    """ggml_rope_ext, NEOX mode, over all of x's last dim: pairs (i, i + d/2)."""
    d = x.shape[-1]
    h = d // 2
    inv = theta ** (-torch.arange(0, h, device=x.device, dtype=torch.float32) * 2.0 / d)
    ang = pos.float()[:, None] * inv[None, :]                 # [n, h]
    c, s = torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


class Layer(nn.Module):
    def __init__(self, d=768, d_ff=3072, n_head=12):
        super().__init__()
        self.n_head, self.d_head = n_head, d // n_head
        self.ln1 = nn.Parameter(torch.ones(d))
        self.ln2 = nn.Parameter(torch.ones(d))
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.d_head))
        self.k_norm = nn.Parameter(torch.ones(self.d_head))
        self.attn_post_norm = nn.Parameter(torch.ones(d))
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)
        self.ffn_post_norm = nn.Parameter(torch.ones(d))

    # gguf names, relative to v.blk.N.
    NAMES = {"ln1": "ln1.weight", "ln2": "ln2.weight", "q": "attn_q.weight", "k": "attn_k.weight",
             "v": "attn_v.weight", "o": "attn_out.weight", "q_norm": "attn_q_norm.weight",
             "k_norm": "attn_k_norm.weight", "attn_post_norm": "attn_post_norm.weight",
             "gate": "ffn_gate.weight", "up": "ffn_up.weight", "down": "ffn_down.weight",
             "ffn_post_norm": "ffn_post_norm.weight"}

    def forward(self, x, pos_x, pos_y, theta):
        B, n, d = x.shape
        h = rms(x, self.ln1)
        q = self.q(h).view(B, n, self.n_head, self.d_head)
        k = self.k(h).view(B, n, self.n_head, self.d_head)
        v = self.v(h).view(B, n, self.n_head, self.d_head)
        q, k, v = rms(q, self.q_norm), rms(k, self.k_norm), rms(v)
        half = self.d_head // 2
        q = torch.cat([rope_neox(q[..., :half], pos_x, theta), rope_neox(q[..., half:], pos_y, theta)], -1)
        k = torch.cat([rope_neox(k[..., :half], pos_x, theta), rope_neox(k[..., half:], pos_y, theta)], -1)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=1.0)
        a = self.o(a.transpose(1, 2).reshape(B, n, d))
        x = x + rms(a, self.attn_post_norm)
        h = rms(x, self.ln2)
        f = self.down(F.gelu(self.gate(h), approximate="tanh") * self.up(h))
        return x + rms(f, self.ffn_post_norm)


class Gemma4V(nn.Module):
    def __init__(self, n_layer=16, d=768, d_out=512, patch=16, merge=3, theta=100.0, n_pos=10240):
        super().__init__()
        self.patch, self.merge, self.theta, self.d = patch, merge, theta, d
        self.patch_embd = nn.Parameter(torch.zeros(d, 3, patch, patch))
        self.pos = nn.Parameter(torch.zeros(2, n_pos, d))      # [x table, y table]
        self.layers = nn.ModuleList([Layer(d) for _ in range(n_layer)])
        self.proj = nn.Linear(d, d_out, bias=False)
        self.keep = list(range(n_layer))                        # teacher layer each one came from

    def forward(self, pixels, hidden=False):
        B, _, H, W = pixels.shape
        nx, ny = W // self.patch, H // self.patch
        x = F.conv2d(pixels * 2.0 - 1.0, self.patch_embd, stride=self.patch)   # [B, d, ny, nx]
        x = x.flatten(2).transpose(1, 2)                                        # [B, n, d], row-major
        i = torch.arange(nx * ny, device=x.device)
        pos_x, pos_y = i % nx, i // nx
        x = x + self.pos[0][pos_x] + self.pos[1][pos_y]
        hs = []
        for layer in self.layers:
            x = layer(x, pos_x, pos_y, self.theta)
            if hidden:
                hs.append(x)
        g = x.transpose(1, 2).reshape(B, self.d, ny, nx)
        g = F.avg_pool2d(g, self.merge)                                         # [B, d, ny/3, nx/3]
        g = g.flatten(2).transpose(1, 2) * math.sqrt(self.d)
        tokens = self.proj(rms(g))
        return {"tokens": tokens, "hidden": hs, "grid": (nx // self.merge, ny // self.merge)}

    @classmethod
    def from_gguf(cls, path, keep=None):
        r = gguf.GGUFReader(path)
        f = r.fields
        n_layer = int(f["clip.vision.block_count"].contents())
        keep = list(range(n_layer)) if keep is None else list(keep)
        t = {x.name: x for x in r.tensors}

        def get(name):
            x = t[name]
            a = x.data if x.tensor_type in (gguf.GGMLQuantizationType.F32,) else quants.dequantize(x.data, x.tensor_type)
            return torch.from_numpy(np.array(a, dtype=np.float32).reshape([int(s) for s in reversed(x.shape)]))

        m = cls(n_layer=len(keep), d=int(f["clip.vision.embedding_length"].contents()))
        with torch.no_grad():
            m.patch_embd.copy_(get("v.patch_embd.weight"))
            m.pos.copy_(get("v.position_embd.weight"))
            m.proj.weight.copy_(get("mm.input_projection.weight"))
            for new, old in enumerate(keep):
                layer = m.layers[new]
                for attr, gname in Layer.NAMES.items():
                    w = get(f"v.blk.{old}.{gname}")
                    p = getattr(layer, attr)
                    (p.weight if isinstance(p, nn.Linear) else p).copy_(w)
        m.keep = keep
        return m

    def gguf_state(self):
        """Layer weights under their gguf names (layers renumbered 0..n-1), for prune_projector.py."""
        out = {}
        for i, layer in enumerate(self.layers):
            for attr, gname in Layer.NAMES.items():
                p = getattr(layer, attr)
                out[f"v.blk.{i}.{gname}"] = (p.weight if isinstance(p, nn.Linear) else p).detach().cpu().float()
        return out

    def load_gguf_state(self, state):
        """The inverse of gguf_state: layer weights by gguf name, as distill.py saves them."""
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                for attr, gname in Layer.NAMES.items():
                    p = getattr(layer, attr)
                    (p.weight if isinstance(p, nn.Linear) else p).copy_(state[f"v.blk.{i}.{gname}"])
