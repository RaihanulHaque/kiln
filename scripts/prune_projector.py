#!/usr/bin/env python3
"""Keep a subset of a projector's vision layers, or swap in distilled ones.

    # keep layers 0-7 and 15 of the 16 (renumbered 0..8), copying them byte for byte
    python scripts/prune_projector.py models/mmproj-embeddinggemma-2-vision-Q8_0.gguf out.gguf --keep 0-7,15

    # the same layout, with the weights of a distilled student (a .pt state dict from
    # experiments/locate/distill.py), quantized to q8_0
    python scripts/prune_projector.py models/mmproj-embeddinggemma-2-vision-Q8_0.gguf out.gguf \\
        --student experiments/locate/students/s8.pt --type q8_0

The vision encoder of EmbeddingGemma 2 (gemma4v) is 16 identical layers (v.blk.N.*); the patch
embedding, position tables and connector (mm.*) are shared and kept. mtmd reads the layer count
from clip.vision.block_count, so a file with fewer layers loads as is and runs that much less work.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

Q = gguf.GGMLQuantizationType


def parse_layers(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--keep", help="teacher layers to keep, e.g. 0-7,15 (default: from the student)")
    ap.add_argument("--student", help="a .pt file from distill.py: {'keep': [...], 'state': {gguf name: tensor}}")
    ap.add_argument("--type", choices=("q8_0", "q5_0", "q4_0"), default="q8_0",
                    help="type for the student's weight matrices (copied teacher layers keep theirs)")
    args = ap.parse_args()

    student = None
    if args.student:
        import torch
        student = torch.load(args.student, map_location="cpu")
        keep = list(student["keep"])
    else:
        keep = parse_layers(args.keep)

    reader = gguf.GGUFReader(args.input)
    n_old = int(reader.fields["clip.vision.block_count"].contents())
    if not keep or any(k < 0 or k >= n_old for k in keep) or len(set(keep)) != len(keep):
        sys.exit(f"--keep must name distinct layers in 0..{n_old - 1}")
    new_of = {old: new for new, old in enumerate(keep)}

    writer = gguf.GGUFWriter(args.output, arch=reader.fields["general.architecture"].contents())
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k == "clip.vision.block_count":
            writer.add_uint32(k, len(keep))
            continue
        sub = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(k, field.contents(), field.types[0], sub_type=sub)

    target = Q[args.type.upper()]
    for t in reader.tensors:
        name = t.name
        if name.startswith("v.blk."):
            il = int(name.split(".")[2])
            if il not in new_of:
                continue
            name = f"v.blk.{new_of[il]}." + ".".join(name.split(".")[3:])
        if student is not None and name in student["state"]:
            w = student["state"][name].float().numpy()
            # torch keeps [out, in]; gguf-py writes the numpy shape reversed into ggml's ne
            if w.ndim == 2 and t.tensor_type != Q.F32:
                writer.add_tensor(name, quants.quantize(w.astype(np.float32), target), raw_dtype=target)
            else:
                writer.add_tensor(name, w.astype(np.float32))
        else:
            writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.output}: {len(keep)} of {n_old} layers ({','.join(map(str, keep))}), "
          f"{os.path.getsize(args.output) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
