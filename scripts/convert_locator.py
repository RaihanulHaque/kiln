#!/usr/bin/env python3
"""Convert a trained Dual-Tap box head (.pt) into a compact GGUF for kiln_locate.

    python scripts/convert_locator.py dualtap_full_v2_head.pt models/locator-embeddinggemma-2-dualtap-v2-f16.gguf

Conv2d and Linear weights are stored in F16 (ggml_conv_2d takes F16 kernels directly,
giving ~2.64 MB on disk and ~2-4 ms CPU latency); biases and GroupNorm affine parameters
are stored in F32 for numerical accuracy.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402


EXPECTED_V2_KEYS = [
    "vis_compress.0.weight", "vis_compress.0.bias", "vis_compress.1.weight", "vis_compress.1.bias",
    "stem.0.weight", "stem.0.bias", "stem.1.weight", "stem.1.bias",
    "res1.0.weight", "res1.0.bias", "res1.1.weight", "res1.1.bias",
    "res1.3.weight", "res1.3.bias", "res1.4.weight", "res1.4.bias",
    "res2.0.weight", "res2.0.bias", "res2.1.weight", "res2.1.bias",
    "res2.3.weight", "res2.3.bias", "res2.4.weight", "res2.4.bias",
    "glob_proj.0.weight", "glob_proj.0.bias", "glob_proj.2.weight", "glob_proj.2.bias",
    "res3.0.weight", "res3.0.bias", "res3.1.weight", "res3.1.bias",
    "res3.3.weight", "res3.3.bias", "res3.4.weight", "res3.4.bias",
    "res4.0.weight", "res4.0.bias", "res4.1.weight", "res4.1.bias",
    "res4.3.weight", "res4.3.bias", "res4.4.weight", "res4.4.bias",
    "out_head.weight", "out_head.bias",
]


def main():
    ap = argparse.ArgumentParser(description="Convert a trained DualTapBoxHeadV2 .pt checkpoint to GGUF.")
    ap.add_argument("input_pt", help="Path to trained dualtap_full_v2_head.pt")
    ap.add_argument("output_gguf", help="Output .gguf path")
    ap.add_argument("--name", default="EmbeddingGemma-2 DualTap-V2 Locator", help="GGUF general.name")
    args = ap.parse_args()

    ckpt = torch.load(args.input_pt, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    missing = [k for k in EXPECTED_V2_KEYS if k not in sd]
    if missing:
        sys.exit(f"Checkpoint is missing DualTapBoxHeadV2 keys: {missing}")

    d_pre = int(ckpt.get("d_pre", 512))
    d_post = int(ckpt.get("d_post", 768))
    vis_ch = int(ckpt.get("vis_ch", 64))
    hidden = int(ckpt.get("hidden", 128))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_gguf)), exist_ok=True)
    writer = gguf.GGUFWriter(args.output_gguf, arch="kiln-locator")
    writer.add_name(args.name)
    writer.add_uint32("locator.version", 2)
    writer.add_uint32("locator.d_pre", d_pre)
    writer.add_uint32("locator.d_post", d_post)
    writer.add_uint32("locator.vis_ch", vis_ch)
    writer.add_uint32("locator.hidden", hidden)

    n_params = 0
    for key in EXPECTED_V2_KEYS:
        arr = sd[key].detach().cpu().float().numpy()
        n_params += int(arr.size)
        # Store Conv2d (4D) and Linear (2D) weights as F16; biases & GroupNorm affine (1D) as F32.
        if arr.ndim in (2, 4):
            arr = arr.astype(np.float16)
        else:
            arr = arr.astype(np.float32)
        writer.add_tensor(key, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = os.path.getsize(args.output_gguf) / (1024 * 1024)
    print(f"Wrote {args.output_gguf} ({size_mb:.2f} MB, {n_params:,} params, d_pre={d_pre}, d_post={d_post}, vis_ch={vis_ch}, hidden={hidden})")


if __name__ == "__main__":
    main()
