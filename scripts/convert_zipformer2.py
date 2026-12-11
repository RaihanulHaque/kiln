#!/usr/bin/env python3
"""Convert a k2-fsa / sherpa-onnx / VoxNexus Streaming Zipformer2-Transducer ONNX trio
(encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt) into a single kiln GGUF file.

Usage:
    python scripts/convert_zipformer2.py \
        --encoder encoder.onnx --decoder decoder.onnx --joiner joiner.onnx \
        --tokens tokens.txt --out models/zipformer2-en-q8_0.gguf --type q8_0
"""
import argparse
import os
import sys
import numpy as np
import onnx
from onnx import numpy_helper

# Use llama.cpp's bundled gguf-py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def load_onnx_graph(path: str):
    m = onnx.load(path)
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    meta = {p.key: p.value for p in m.metadata_props}
    return m, m.graph, inits, meta


def extract_encoder_tensors(enc_path: str):
    """Extract all Zipformer2 encoder weights into clean canonical names.

    Because torch.onnx.export gives MatMul weights numeric names while keeping
    Add(bias) and Conv/Norm/Bypass weights named, we locate each Linear weight
    from the MatMul feeding its named bias Add node, and each linear_pos /
    chunkwise edge-scale tensor from its exact position in each layer block.
    """
    _, g, inits, meta = load_onnx_graph(enc_path)
    nodes = list(g.node)

    # Map output tensor name -> producer node index
    prod = {}
    for idx, n in enumerate(nodes):
        for o in n.output:
            prod[o] = idx

    def find_matmul_before_bias(bias_name: str):
        for idx, n in enumerate(nodes):
            if n.op_type == "Add" and bias_name in n.input:
                other = [x for x in n.input if x != bias_name][0]
                pidx = prod.get(other)
                if pidx is not None and nodes[pidx].op_type == "MatMul":
                    mn = nodes[pidx]
                    for x in mn.input:
                        if x in inits:
                            return idx, inits[x]  # shape (in_dim, out_dim)
        raise RuntimeError(f"Could not find MatMul feeding bias {bias_name}")

    tensors = {}

    # 0. Precomputed CompactRelPositionalEncoding table (2D constant [2*M+1, pos_emb_dim], e.g. [1999, 48])
    consts = {}
    for n in nodes:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    pos_table = None
    for arr in consts.values():
        if arr.ndim == 2 and arr.shape[0] >= 511 and arr.shape[0] % 2 == 1 and arr.shape[1] in (32, 48, 64):
            pos_table = arr.astype(np.float32)
            break
    if pos_table is None:
        raise RuntimeError("Could not find precomputed pos_emb constant table in encoder.onnx")
    tensors["pos_emb"] = pos_table

    # 1. Conv2dSubsampling (encoder_embed)
    for cname in ["conv.0", "conv.4", "conv.7"]:
        tensors[f"embed.{cname}.w"] = inits[f"encoder_embed.{cname}.weight"].astype(np.float32)
        tensors[f"embed.{cname}.b"] = inits[f"encoder_embed.{cname}.bias"].astype(np.float32)
    for cname in ["depthwise_conv", "pointwise_conv1", "pointwise_conv2"]:
        tensors[f"embed.convnext.{cname}.w"] = inits[f"encoder_embed.convnext.{cname}.weight"].astype(np.float32)
        tensors[f"embed.convnext.{cname}.b"] = inits[f"encoder_embed.convnext.{cname}.bias"].astype(np.float32)

    _, out_w = find_matmul_before_bias("encoder_embed.out.bias")
    tensors["embed.out.w"] = np.ascontiguousarray(out_w.T, dtype=np.float32)  # (out, in)
    tensors["embed.out.b"] = inits["encoder_embed.out.bias"].astype(np.float32)
    tensors["embed.out_norm.b"] = inits["encoder_embed.out_norm.bias"].astype(np.float32)
    tensors["embed.out_norm.log_scale"] = np.array([float(inits["encoder_embed.out_norm.log_scale"])], dtype=np.float32)

    # Parse stack metadata
    num_layers = parse_int_list(meta["num_encoder_layers"])
    encoder_dims = parse_int_list(meta["encoder_dims"])
    cnn_kernels = parse_int_list(meta["cnn_module_kernels"])
    left_ctx = parse_int_list(meta["left_context_len"])
    q_head_dims = parse_int_list(meta["query_head_dims"])
    v_head_dims = parse_int_list(meta["value_head_dims"])
    num_heads = parse_int_list(meta["num_heads"])
    n_stacks = len(num_layers)

    # Infer downsampling factors from downsample.bias (or constant-folded softmax weights in PyTorch 2.x ONNX exports)
    folded_ds = []
    for n in nodes:
        if n.op_type == "Mul":
            for x in n.input:
                if x in inits and inits[x].ndim == 3 and inits[x].shape[1:] == (1, 1) and inits[x].shape[0] in (2, 4, 8):
                    arr = inits[x].reshape(-1).astype(np.float32)
                    if np.all(arr >= 0) and abs(float(arr.sum()) - 1.0) < 1e-3:
                        folded_ds.append(np.log(np.clip(arr, 1e-12, 1.0)).astype(np.float32))

    ds_factors = [1]
    for s in range(1, n_stacks):
        key = f"encoder.encoders.{s}.downsample.bias"
        if key in inits:
            ds_b = inits[key].astype(np.float32)
        elif len(folded_ds) >= n_stacks:
            ds_b = folded_ds[s - 1]
        else:
            raise RuntimeError(f"Could not find {key} or folded softmax downsample weights")
        ds_factors.append(int(ds_b.shape[0]))
        tensors[f"s{s}.downsample.b"] = ds_b
        tensors[f"s{s}.out_combiner.scale"] = inits[f"encoder.encoders.{s}.out_combiner.bypass_scale"].astype(np.float32)

    # 2. Layers across all stacks
    ff1_dims, ff2_dims, ff3_dims = [], [], []
    pos_head_dims = []
    pos_emb_dim = None

    for s in range(n_stacks):
        for l in range(num_layers[s]):
            onnx_pref = f"encoder.encoders.{s}.layers.{l}" if s == 0 else f"encoder.encoders.{s}.encoder.layers.{l}"
            p = f"s{s}.l{l}"

            # Linear layers with named biases
            linear_specs = [
                ("self_attn_weights.in_proj", "attn_w.in"),
                ("feed_forward1.in_proj", "ff1.in"),
                ("feed_forward1.out_proj", "ff1.out"),
                ("nonlin_attention.in_proj", "nonlin.in"),
                ("nonlin_attention.out_proj", "nonlin.out"),
                ("self_attn1.in_proj", "attn1.in"),
                ("self_attn1.out_proj", "attn1.out"),
                ("conv_module1.in_proj", "conv1.in"),
                ("conv_module1.out_proj", "conv1.out"),
                ("feed_forward2.in_proj", "ff2.in"),
                ("feed_forward2.out_proj", "ff2.out"),
                ("self_attn2.in_proj", "attn2.in"),
                ("self_attn2.out_proj", "attn2.out"),
                ("conv_module2.in_proj", "conv2.in"),
                ("conv_module2.out_proj", "conv2.out"),
                ("feed_forward3.in_proj", "ff3.in"),
                ("feed_forward3.out_proj", "ff3.out"),
            ]
            node_pos = {}
            for onnx_sub, dst_sub in linear_specs:
                bname = f"{onnx_pref}.{onnx_sub}.bias"
                idx, w = find_matmul_before_bias(bname)
                node_pos[dst_sub] = idx
                tensors[f"{p}.{dst_sub}.w"] = np.ascontiguousarray(w.T, dtype=np.float32)  # (out, in)
                tensors[f"{p}.{dst_sub}.b"] = inits[bname].astype(np.float32)

            if l == 0:
                ff1_dims.append(int(tensors[f"{p}.ff1.in.b"].shape[0]))
                ff2_dims.append(int(tensors[f"{p}.ff2.in.b"].shape[0]))
                ff3_dims.append(int(tensors[f"{p}.ff3.in.b"].shape[0]))

            # linear_pos.weight: the sole MatMul with initializer between attn_w.in and ff1.in
            lp_found = None
            for idx in range(node_pos["attn_w.in"] + 1, node_pos["ff1.in"]):
                n = nodes[idx]
                if n.op_type == "MatMul":
                    for x in n.input:
                        if x in inits and inits[x].ndim == 2:
                            lp_found = inits[x]
                            break
                if lp_found is not None:
                    break
            if lp_found is None:
                raise RuntimeError(f"Could not find linear_pos weight for {onnx_pref}")
            tensors[f"{p}.attn_w.pos.w"] = np.ascontiguousarray(lp_found.T, dtype=np.float32)  # (H*pos_hd, pos_dim)
            if pos_emb_dim is None:
                pos_emb_dim = int(lp_found.shape[0])
            if l == 0:
                pos_head_dims.append(int(lp_found.shape[1]) // num_heads[s])

            # Conv modules 1 & 2: causal_conv, chunkwise_conv, and the two [d, k] edge-scale tensors
            for ci, csub in [(1, "conv_module1"), (2, "conv_module2")]:
                c_w = f"{onnx_pref}.{csub}.depthwise_conv.causal_conv.weight"
                c_b = f"{onnx_pref}.{csub}.depthwise_conv.causal_conv.bias"
                ch_w = f"{onnx_pref}.{csub}.depthwise_conv.chunkwise_conv.weight"
                ch_b = f"{onnx_pref}.{csub}.depthwise_conv.chunkwise_conv.bias"
                tensors[f"{p}.conv{ci}.causal.w"] = inits[c_w].squeeze(1).astype(np.float32)    # (d, k_causal)
                tensors[f"{p}.conv{ci}.causal.b"] = inits[c_b].astype(np.float32)
                tensors[f"{p}.conv{ci}.chunk.w"] = inits[ch_w].squeeze(1).astype(np.float32)    # (d, k)
                tensors[f"{p}.conv{ci}.chunk.b"] = inits[ch_b].astype(np.float32)

                # Locate the two Slice/Concat nodes with 2D [d, k] initializer between chunkwise_conv and conv.out
                ch_idx = next(i for i, n in enumerate(nodes) if ch_w in n.input)
                out_idx = node_pos[f"conv{ci}.out"]
                edges = []
                for idx in range(ch_idx + 1, out_idx):
                    n = nodes[idx]
                    if n.op_type in ("Slice", "Concat"):
                        for x in n.input:
                            if x in inits and inits[x].ndim == 2:
                                edges.append(inits[x].astype(np.float32))
                if len(edges) != 2:
                    raise RuntimeError(f"Expected 2 edge-scale tensors for {onnx_pref}.{csub}, found {len(edges)}")
                tensors[f"{p}.conv{ci}.edge_l"] = edges[0]  # (d, k)
                tensors[f"{p}.conv{ci}.edge_r"] = edges[1]  # (d, k)

            # Bypass & BiasNorm
            tensors[f"{p}.bypass_mid.scale"] = inits[f"{onnx_pref}.bypass_mid.bypass_scale"].astype(np.float32)
            tensors[f"{p}.bypass.scale"] = inits[f"{onnx_pref}.bypass.bypass_scale"].astype(np.float32)
            tensors[f"{p}.norm.b"] = inits[f"{onnx_pref}.norm.bias"].astype(np.float32)
            tensors[f"{p}.norm.log_scale"] = np.array([float(inits[f"{onnx_pref}.norm.log_scale"])], dtype=np.float32)

    # 3. Output downsample + encoder_proj
    if "encoder.downsample_output.bias" in inits:
        tensors["out.downsample.b"] = inits["encoder.downsample_output.bias"].astype(np.float32)
    elif len(folded_ds) >= n_stacks:
        tensors["out.downsample.b"] = folded_ds[n_stacks - 1]
    else:
        raise RuntimeError("Could not find encoder.downsample_output.bias or folded output downsample weights")
    _, ep_w = find_matmul_before_bias("encoder_proj.bias")
    tensors["out.proj.w"] = np.ascontiguousarray(ep_w.T, dtype=np.float32)  # (joiner_dim, max_enc_dim)
    tensors["out.proj.b"] = inits["encoder_proj.bias"].astype(np.float32)

    hparams = dict(
        decode_chunk_len=int(meta["decode_chunk_len"]),
        T=int(meta["T"]),
        n_stacks=n_stacks,
        num_layers=num_layers,
        encoder_dims=encoder_dims,
        ds_factors=ds_factors,
        cnn_kernels=cnn_kernels,
        left_ctx=left_ctx,
        q_head_dims=q_head_dims,
        v_head_dims=v_head_dims,
        pos_head_dims=pos_head_dims,
        pos_emb_dim=pos_emb_dim,
        num_heads=num_heads,
        ff1_dims=ff1_dims,
        ff2_dims=ff2_dims,
        ff3_dims=ff3_dims,
        out_ds=int(tensors["out.downsample.b"].shape[0]),
        joiner_dim=int(tensors["out.proj.b"].shape[0]),
    )
    return tensors, hparams


def extract_decoder_joiner(dec_path: str, joi_path: str):
    _, _, dinits, _ = load_onnx_graph(dec_path)
    _, _, jinits, _ = load_onnx_graph(joi_path)
    tensors = {}
    # Decoder: embedding (V, D), conv (D, 1 or groups, ctx_size), decoder_proj (J, D) + bias (J)
    tensors["dec.emb.w"] = dinits["decoder.embedding.weight"].astype(np.float32)
    # decoder.conv.weight has shape (512, 4, 2) -> depthwise/grouped conv over context_size=2
    tensors["dec.conv.w"] = dinits["decoder.conv.weight"].astype(np.float32)
    tensors["dec.proj.w"] = dinits["decoder_proj.weight"].astype(np.float32)
    tensors["dec.proj.b"] = dinits["decoder_proj.bias"].astype(np.float32)
    # Joiner: output_linear (V, J) + bias (V)
    tensors["joi.out.w"] = jinits["output_linear.weight"].astype(np.float32)
    tensors["joi.out.b"] = jinits["output_linear.bias"].astype(np.float32)
    d_meta = dict(
        vocab_size=int(tensors["dec.emb.w"].shape[0]),
        dec_dim=int(tensors["dec.emb.w"].shape[1]),
        context_size=int(tensors["dec.conv.w"].shape[2]),
        dec_conv_groups=int(tensors["dec.conv.w"].shape[0] // tensors["dec.conv.w"].shape[1]),
    )
    return tensors, d_meta


def load_tokens(tok_path: str, vocab_size: int) -> list[str]:
    toks = [""] * vocab_size
    with open(tok_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                piece, tid = parts[0], int(parts[1])
                if 0 <= tid < vocab_size:
                    toks[tid] = piece
    return toks


def should_quantize(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Only quantize 2D linear / embedding weight matrices whose inner dim is divisible by 32
    if arr.shape[1] % 32 != 0 or arr.size < 4096:
        return False
    if name.endswith(".edge_l") or name.endswith(".edge_r") or ".causal." in name or ".chunk." in name:
        return False
    return name.endswith(".w")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--joiner", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--type", default="q8_0", choices=["f32", "f16", "q8_0", "q4_0"])
    ap.add_argument("--name", default="zipformer2-streaming")
    args = ap.parse_args()

    enc_tensors, hp = extract_encoder_tensors(args.encoder)
    dj_tensors, d_meta = extract_decoder_joiner(args.decoder, args.joiner)
    tokens = load_tokens(args.tokens, d_meta["vocab_size"])

    all_tensors = {}
    all_tensors.update(enc_tensors)
    all_tensors.update(dj_tensors)

    qtype_map = {
        "f32": gguf.GGMLQuantizationType.F32,
        "f16": gguf.GGMLQuantizationType.F16,
        "q8_0": gguf.GGMLQuantizationType.Q8_0,
        "q4_0": gguf.GGMLQuantizationType.Q4_0,
    }
    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
        "q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,
    }
    qtype = qtype_map[args.type]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    w = gguf.GGUFWriter(args.out, "zipformer2")
    w.add_name(args.name)
    w.add_file_type(ftype_map[args.type])

    # Hyperparameters
    w.add_uint32("zipformer2.decode_chunk_len", hp["decode_chunk_len"])
    w.add_uint32("zipformer2.chunk_input_frames", hp["T"])
    w.add_uint32("zipformer2.n_stacks", hp["n_stacks"])
    w.add_array("zipformer2.num_layers", hp["num_layers"])
    w.add_array("zipformer2.encoder_dims", hp["encoder_dims"])
    w.add_array("zipformer2.ds_factors", hp["ds_factors"])
    w.add_array("zipformer2.cnn_kernels", hp["cnn_kernels"])
    w.add_array("zipformer2.left_ctx", hp["left_ctx"])
    w.add_array("zipformer2.q_head_dims", hp["q_head_dims"])
    w.add_array("zipformer2.v_head_dims", hp["v_head_dims"])
    w.add_array("zipformer2.pos_head_dims", hp["pos_head_dims"])
    w.add_uint32("zipformer2.pos_emb_dim", hp["pos_emb_dim"])
    w.add_array("zipformer2.num_heads", hp["num_heads"])
    w.add_array("zipformer2.ff1_dims", hp["ff1_dims"])
    w.add_array("zipformer2.ff2_dims", hp["ff2_dims"])
    w.add_array("zipformer2.ff3_dims", hp["ff3_dims"])
    w.add_uint32("zipformer2.out_ds", hp["out_ds"])
    w.add_uint32("zipformer2.joiner_dim", hp["joiner_dim"])
    w.add_uint32("zipformer2.vocab_size", d_meta["vocab_size"])
    w.add_uint32("zipformer2.dec_dim", d_meta["dec_dim"])
    w.add_uint32("zipformer2.context_size", d_meta["context_size"])
    w.add_uint32("zipformer2.dec_conv_groups", d_meta["dec_conv_groups"])
    w.add_array("zipformer2.tokens", tokens)

    n_quant, total_params = 0, 0
    for name, arr in all_tensors.items():
        total_params += arr.size
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if args.type != "f32" and should_quantize(name, arr):
            if args.type == "f16":
                w.add_tensor(name, arr.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            else:
                qdata = gguf.quants.quantize(arr, qtype)
                w.add_tensor(name, qdata, raw_dtype=qtype)
            n_quant += 1
        else:
            w.add_tensor(name, arr)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Wrote {args.out}: {mb:.2f} MB | {len(all_tensors)} tensors ({n_quant} quantized as {args.type}) | {total_params/1e6:.2f}M params")


if __name__ == "__main__":
    main()
