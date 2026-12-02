#!/usr/bin/env python3
"""Trim a GGUF model's vocabulary to an English-only subset without dequantizing.

    python scripts/trim_vocab.py \\
        models/embeddinggemma-2-UD-Q4_K_XL.gguf \\
        models/embeddinggemma-2-UD-Q4_K_XL-en36k.gguf \\
        --target-vocab 36000

Works directly on quantized GGUF tensors (e.g. Q4_K token_embd.weight) by slicing
raw quantized rows, so every kept token retains bit-for-bit identical weights.
Prioritizes genuine English words (filtering out mid-rank foreign-language ASCII words)
and includes each kept token's exact BPE greedy merge trace so kept words remain
100% reachable during BPE tokenization.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402


TOKEN_ID_KEYS = {
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.mask_token_id",
    "tokenizer.ggml.sep_token_id",
    "tokenizer.ggml.cls_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.fim_pre_token_id",
    "tokenizer.ggml.fim_suf_token_id",
    "tokenizer.ggml.fim_mid_token_id",
    "tokenizer.ggml.fim_pad_token_id",
    "tokenizer.ggml.fim_rep_token_id",
    "tokenizer.ggml.fim_sep_token_id",
}


def load_english_lexicon(dict_path: str = "/usr/share/dict/words") -> tuple[set[str], set[str]]:
    """Returns (expanded_english_forms, core_english_roots_ge_3_chars)."""
    forms: set[str] = set()
    roots: set[str] = set()
    if not os.path.exists(dict_path):
        return forms, roots

    with open(dict_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().lower()
            if len(w) < 2 or not w.isalpha():
                continue
            forms.add(w)
            if len(w) >= 3:
                roots.add(w)
            for suf in ("s", "es", "d", "ed", "ing", "ly", "er", "est", "less", "ness", "ment", "able", "ful"):
                forms.add(w + suf)
            if w.endswith("e") and len(w) >= 3:
                forms.add(w[:-1] + "ing")
                forms.add(w[:-1] + "ed")
                forms.add(w[:-1] + "er")
                forms.add(w[:-1] + "able")
            if w.endswith("y") and len(w) >= 3:
                forms.add(w[:-1] + "ies")
                forms.add(w[:-1] + "ied")
                forms.add(w[:-1] + "ier")
                forms.add(w[:-1] + "iest")
                forms.add(w[:-1] + "ily")
    return forms, roots


def is_english_word(tok: str, forms: set[str], roots: set[str]) -> bool:
    clean = tok.lstrip("\u2581").lower()
    if not clean or not clean.isalpha():
        return False
    if clean in forms:
        return True
    # Compound English words (e.g. contactless, passcode, chargeback, cardholder)
    if len(clean) >= 6:
        for k in range(3, len(clean) - 2):
            if clean[:k] in roots and clean[k:] in roots:
                return True
    return False


def is_ascii_token(tok: str, keep_latin_ext: bool) -> bool:
    if not tok or tok.startswith("<unused"):
        return False
    limit = 0x0250 if keep_latin_ext else 128
    return all(ord(c) < limit or c == "\u2581" for c in tok)


def build_bpe_ranks(merges: list[str] | None) -> dict[tuple[str, str], int]:
    ranks: dict[tuple[str, str], int] = {}
    if not merges:
        return ranks
    for idx, m in enumerate(merges):
        if not m:
            continue
        sep = m.find(" ", 1)
        if sep != -1:
            pair = (m[:sep], m[sep + 1 :])
            if pair not in ranks:
                ranks[pair] = idx
    return ranks


def bpe_trace_ids(tok: str, bpe_ranks: dict[tuple[str, str], int], tok2id: dict[str, int]) -> list[int]:
    """Simulate BPE merges from characters of `tok` and return all visited token IDs."""
    pieces = list(tok)
    visited: list[int] = []
    for ch in pieces:
        cid = tok2id.get(ch)
        if cid is not None:
            visited.append(cid)

    while len(pieces) > 1:
        best_rank = 1 << 60
        best_pos = -1
        for j in range(len(pieces) - 1):
            r = bpe_ranks.get((pieces[j], pieces[j + 1]))
            if r is not None and r < best_rank:
                best_rank = r
                best_pos = j
        if best_pos == -1:
            break
        merged = pieces[best_pos] + pieces[best_pos + 1]
        mid = tok2id.get(merged)
        if mid is not None:
            visited.append(mid)
        pieces[best_pos : best_pos + 2] = [merged]

    if len(pieces) == 1 and pieces[0] == tok:
        tid = tok2id.get(tok)
        if tid is not None:
            visited.append(tid)
    return visited


def select_kept_ids(
    tokens: list[str],
    token_types: list[int] | None,
    merges: list[str] | None,
    required_ids: set[int],
    target_vocab: int,
    keep_latin_ext: bool,
    dict_path: str,
) -> list[int]:
    tok2id = {t: i for i, t in enumerate(tokens)}
    bpe_ranks = build_bpe_ranks(merges)
    en_forms, en_roots = load_english_lexicon(dict_path)

    must_keep: set[int] = set(required_ids)
    for i, tok in enumerate(tokens):
        tt = token_types[i] if token_types is not None else 1
        if tt != 1:
            must_keep.add(i)
            continue
        if tok == "[multimodal]" or (tok.startswith("<|") and tok.endswith("|>")):
            must_keep.add(i)
            continue
        if len(tok) == 1 and (ord(tok) < 128 or tok == "\u2581"):
            must_keep.add(i)

    if len(must_keep) > target_vocab:
        sys.exit(f"target_vocab={target_vocab} is smaller than required tokens ({len(must_keep)})")

    kept = set(must_keep)

    def try_add_with_trace(i: int) -> None:
        if i in kept or len(kept) >= target_vocab:
            return
        tok = tokens[i]
        if bpe_ranks and len(tok) <= 32:
            trace = bpe_trace_ids(tok, bpe_ranks, tok2id)
            needed = [tid for tid in trace if tid not in kept]
            if i not in kept and i not in needed:
                needed.append(i)
            if len(kept) + len(needed) <= target_vocab:
                kept.update(needed)
        else:
            kept.add(i)

    # Pass 1: Core ultra-frequent ASCII subwords, contractions, digits, punctuation (IDs < 6000)
    core_cutoff = min(len(tokens), 6000)
    for i in range(core_cutoff):
        if len(kept) >= target_vocab:
            break
        tt = token_types[i] if token_types is not None else 1
        if tt == 1 and is_ascii_token(tokens[i], keep_latin_ext):
            try_add_with_trace(i)

    # Pass 2: Genuine English dictionary + compound words across the ENTIRE 262k vocab (by frequency/ID)
    if en_forms:
        for i, tok in enumerate(tokens):
            if len(kept) >= target_vocab:
                break
            if i in kept:
                continue
            tt = token_types[i] if token_types is not None else 1
            if tt == 1 and is_ascii_token(tok, keep_latin_ext) and is_english_word(tok, en_forms, en_roots):
                try_add_with_trace(i)

    # Pass 3: Fill any remaining budget with remaining ASCII subwords/numbers in ID order
    for i, tok in enumerate(tokens):
        if len(kept) >= target_vocab:
            break
        if i in kept:
            continue
        tt = token_types[i] if token_types is not None else 1
        if tt == 1 and is_ascii_token(tok, keep_latin_ext):
            try_add_with_trace(i)

    return sorted(kept)


def filter_merges(merges: list[str], kept_set: set[str]) -> list[str]:
    out: list[str] = []
    for m in merges:
        if not m:
            continue
        sep = m.find(" ", 1)
        if sep == -1:
            continue
        first = m[:sep]
        second = m[sep + 1 :]
        if first in kept_set and second in kept_set and (first + second) in kept_set:
            out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Trim a GGUF model's vocabulary to an English subset.")
    ap.add_argument("input_gguf", help="Source GGUF file")
    ap.add_argument("output_gguf", help="Output trimmed GGUF file")
    ap.add_argument("--target-vocab", type=int, default=36000, help="Target vocabulary size (default: 36000)")
    ap.add_argument("--keep-latin-ext", action="store_true", help="Also keep Latin-extended (accented) tokens")
    ap.add_argument("--dict", default="/usr/share/dict/words", help="English word list path")
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.input_gguf)
    arch = reader.fields["general.architecture"].contents()
    tokens: list[str] = reader.fields["tokenizer.ggml.tokens"].contents()
    old_vocab = len(tokens)

    scores_field = reader.fields.get("tokenizer.ggml.scores")
    scores = scores_field.contents() if scores_field is not None else None

    tt_field = reader.fields.get("tokenizer.ggml.token_type")
    token_types = tt_field.contents() if tt_field is not None else None

    merges_field = reader.fields.get("tokenizer.ggml.merges")
    merges = merges_field.contents() if merges_field is not None else None

    required_ids: set[int] = set()
    for k in TOKEN_ID_KEYS:
        f = reader.fields.get(k)
        if f is not None:
            val = int(f.contents())
            if 0 <= val < old_vocab:
                required_ids.add(val)

    kept_ids = select_kept_ids(
        tokens, token_types, merges, required_ids, args.target_vocab, args.keep_latin_ext, args.dict
    )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}
    new_vocab = len(kept_ids)

    new_tokens = [tokens[i] for i in kept_ids]
    kept_set = set(new_tokens)
    new_scores = [scores[i] for i in kept_ids] if scores is not None else None
    new_token_types = [token_types[i] for i in kept_ids] if token_types is not None else None
    new_merges = filter_merges(merges, kept_set) if merges is not None else None

    os.makedirs(os.path.dirname(os.path.abspath(args.output_gguf)), exist_ok=True)
    writer = gguf.GGUFWriter(args.output_gguf, arch=arch)

    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k == "tokenizer.ggml.tokens":
            writer.add_token_list(new_tokens)
        elif k == "tokenizer.ggml.scores":
            assert new_scores is not None
            writer.add_token_scores(new_scores)
        elif k == "tokenizer.ggml.token_type":
            assert new_token_types is not None
            writer.add_token_types(new_token_types)
        elif k == "tokenizer.ggml.merges":
            assert new_merges is not None
            writer.add_token_merges(new_merges)
        elif k in TOKEN_ID_KEYS:
            old_val = int(field.contents())
            new_val = old_to_new.get(old_val, old_val)
            writer.add_key_value(k, new_val, field.types[0])
        elif k == "general.languages":
            writer.add_array(k, ["en"])
        else:
            vtype = field.types[0]
            sub_type = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(k, field.contents(), vtype, sub_type=sub_type)

    kept_idx = np.array(kept_ids, dtype=np.int64)
    sliced_names: list[str] = []
    for t in reader.tensors:
        data = t.data
        if data.ndim >= 2 and data.shape[0] == old_vocab and (
            "token_embd" in t.name or t.name == "output.weight"
        ):
            sliced = np.ascontiguousarray(data[kept_idx])
            writer.add_tensor(t.name, sliced, raw_dtype=t.tensor_type)
            sliced_names.append(f"{t.name} ({data.shape} -> {sliced.shape}, {t.tensor_type.name})")
        else:
            writer.add_tensor(t.name, data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    old_mb = os.path.getsize(args.input_gguf) / (1024 * 1024)
    new_mb = os.path.getsize(args.output_gguf) / (1024 * 1024)
    print(f"Input:  {args.input_gguf} ({old_mb:.2f} MB, vocab={old_vocab:,}, merges={len(merges) if merges else 0:,})")
    print(f"Output: {args.output_gguf} ({new_mb:.2f} MB, vocab={new_vocab:,}, merges={len(new_merges) if new_merges else 0:,})")
    print(f"Saved:  {old_mb - new_mb:.2f} MB ({100.0 * (old_mb - new_mb) / old_mb:.1f}%)")
    for s in sliced_names:
        print(f"Sliced: {s}")


if __name__ == "__main__":
    main()
