#!/usr/bin/env python3
"""Keep one encoder of a projector (mmproj) GGUF that holds both vision and audio.

    python scripts/strip_projector.py models/mmproj-embeddinggemma-2-Q8_0.gguf \\
        models/mmproj-embeddinggemma-2-vision-Q8_0.gguf --keep vision

EmbeddingGemma 2's projector carries an image encoder (v.*, 215 MB in Q8_0) and an audio
encoder (a.*, 312 MB). kiln_locate and image embeddings use only the first, so a phone
need not map the second. Tensors are copied byte for byte (no requantizing), so the kept
encoder gives the same numbers as before; the shared connector (mm.*) is kept.

--type q4_0 / q5_0 also requantizes the kept encoder's Q8_0 weight matrices (norms, biases and
F16/F32 tensors stay as they are). Starting from Q8_0 rather than F16 adds one more small rounding.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--keep", choices=("vision", "audio"), default="vision")
    ap.add_argument("--type", choices=("q8_0", "q5_0", "q4_0"), default="q8_0",
                    help="requantize the kept encoder's Q8_0 matrices to this type (default: copy)")
    args = ap.parse_args()

    drop = "audio" if args.keep == "vision" else "vision"
    drop_tensor = "a." if drop == "audio" else "v."
    drop_key = f"clip.{drop}."
    flag = f"clip.has_{drop}_encoder"

    reader = gguf.GGUFReader(args.input)
    if flag not in reader.fields or not reader.fields[flag].contents():
        sys.exit(f"{args.input} has no {drop} encoder to remove")

    writer = gguf.GGUFWriter(args.output, arch=reader.fields["general.architecture"].contents())
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k.startswith(drop_key):
            continue
        if k == flag:
            writer.add_bool(k, False)
            continue
        sub = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(k, field.contents(), field.types[0], sub_type=sub)

    kept = dropped = 0
    for t in reader.tensors:
        if t.name.startswith(drop_tensor):
            dropped += int(t.n_bytes)
            continue
        target = gguf.GGMLQuantizationType[args.type.upper()]
        if t.tensor_type == gguf.GGMLQuantizationType.Q8_0 and target != t.tensor_type:
            f32 = quants.dequantize(t.data, t.tensor_type)
            data = quants.quantize(f32, target)
            writer.add_tensor(t.name, data, raw_dtype=target)
            kept += data.nbytes
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            kept += int(t.n_bytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    mb = 1024 * 1024
    print(f"kept {kept / mb:.1f} MB of tensors, dropped {dropped / mb:.1f} MB ({drop} encoder)")
    print(f"{args.output}: {os.path.getsize(args.output) / mb:.1f} MB")


if __name__ == "__main__":
    main()
