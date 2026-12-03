#!/usr/bin/env python3
"""Check gemma4v.py against llama.cpp: the rainbow image of llama-mtmd-debug, the same numbers.

    cmake -S third_party/llama.cpp -B build/llama-ref -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
    cmake --build build/llama-ref -j --target llama-mtmd-debug
    build/llama-ref/bin/llama-mtmd-debug -m models/embeddinggemma-2-UD-Q4_K_XL.gguf \\
        --mmproj models/mmproj-embeddinggemma-2-vision-Q8_0.gguf -p encode -n 432 --image rainbow -t 6 \\
        2>&1 | python experiments/locate/check_gemma4v.py models/mmproj-embeddinggemma-2-vision-Q8_0.gguf 432

Passes when every printed row has cosine >= 0.999 with llama.cpp's (measured: 0.9994 to 0.9999).
Reads the debug tool's printout of the last node ("projected") from stdin: its first and last
three rows and their first and last three numbers, and the sum of all of them.
"""
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemma4v import Gemma4V  # noqa: E402


def rainbow(n):
    """tools/mtmd/debug/mtmd-debug.cpp, "rainbow", in float32 like the C++."""
    img = torch.zeros(1, 3, n, n)
    cx = cy = n / 2.0
    md = math.sqrt(cx * cx + cy * cy)
    for y in range(n):
        for x in range(n):
            dx, dy = x - cx, y - cy
            hue = math.atan2(dy, dx) / (2 * 3.14159265)
            if hue < 0:
                hue += 1
            sat = min(math.sqrt(dx * dx + dy * dy) / md, 1.0)
            h6 = hue * 6
            i6 = int(h6)
            f = h6 - i6
            p, q, t = 1 - sat, 1 - sat * f, 1 - sat * (1 - f)
            img[0, :, y, x] = torch.tensor([(1, t, p), (q, 1, p), (p, 1, t), (p, q, 1), (t, p, 1), (1, p, q)][i6 % 6])
    return img


def main():
    path, n = sys.argv[1], int(sys.argv[2])
    text = sys.stdin.read()
    block = text[text.rindex("projected ="):]
    rows = re.findall(r"\[\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+),\s*\.\.\.,\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\]", block)
    ref_sum = float(re.search(r"sum = ([-\d.]+)", block).group(1))
    ref = torch.tensor([[float(v) for v in r] for r in rows[:6]])

    enc = Gemma4V.from_gguf(path).eval()
    with torch.no_grad():
        tok = enc(rainbow(n))["tokens"][0]
    pick = torch.cat([tok[:3], tok[-3:]])
    ours = torch.cat([pick[:, :3], pick[:, -3:]], dim=1)
    diff = (ours - ref).abs().max().item()
    print(f"tokens {tuple(tok.shape)}; max difference on the 36 printed numbers {diff:.4f}; "
          f"sum {tok.sum().item():.2f} vs llama.cpp {ref_sum:.2f}")
    print("cosine of the printed rows:", [round(torch.cosine_similarity(a, b, dim=0).item(), 4) for a, b in zip(ours, ref)])
    # llama.cpp rounds activations to 8 bits before each Q8_0 matrix product and PyTorch does not,
    # which moves single numbers by a few hundredths; a wrong port gives cosines far below 0.99.
    cos = min(torch.cosine_similarity(a, b, dim=0).item() for a, b in zip(ours, ref))
    sys.exit(0 if cos >= 0.999 else 1)


if __name__ == "__main__":
    main()
