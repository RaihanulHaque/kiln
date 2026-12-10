# Ettin-17M decisions on an ESP32

The question: can the distilled Ettin-17M student (`experiments/decide/modal_distill_ettin17m.py` on
`main`) run its decisions with 8-bit numbers, as an ESP32-S3 would have to, without losing accuracy?
Only the accuracy is checked here, on the desktop. Nothing has run on a chip.

Run on 2026-12-10, Linux x86 (Ryzen 5 8500G), PyTorch 2.14.1 CPU, transformers 5.27.0, conda env `ML`.

```bash
# the students and the eval / train sets are on the Modal volume kiln-way3-exp (profile raihanulhaque007)
modal volume get kiln-way3-exp ettin_exp/ettin17m_distill_plus_domain .
modal volume get kiln-way3-exp ettin_exp/ettin_eval.json .
modal volume get kiln-way3-exp ettin_exp/ettin_train.json .
conda run -n ML python experiments/esp32/int8_check.py ettin17m_distill_plus_domain ettin_eval.json --calib ettin_train.json
```

## How it is scored

Scored the same way as the training script: the row and each `"<instruction>\n<option description>"` are
mean-pooled and normalised, and the closest option wins. That's 3,300 questions in four tasks: AG News
1000, SST-2 800, Banking77 1000, Yelp 500. The 8-bit versions are simulated: each number is rounded to one
of 255 steps and turned back into a float. The static scales are measured on the option texts plus 64
questions per task from `ettin_train.json`, which shares no row with the eval set.

The training script kept the epoch with the best score on this same eval set, so the absolute numbers
are optimistic. The differences between versions are fair: every version starts from the same weights.

## Results

`distill_plus_domain` (the better student):

| version | AG | SST-2 | B77 | Yelp | mean | same answer as fp32 |
|---|---|---|---|---|---|---|
| fp32 | 89.10 | 74.88 | 81.10 | 56.60 | 75.42 | 100% |
| weights 8-bit, math float | 89.10 | 75.00 | 81.20 | 56.40 | 75.42 | 99.2% |
| ... token table 4-bit | 89.20 | 72.62 | 80.50 | 56.60 | 74.73 | 95.5% |
| weights and inputs 8-bit, scale per token | 88.90 | 74.12 | 81.50 | 56.80 | 75.33 | 98.0% |
| weights and inputs 8-bit, one fixed scale per layer | 83.90 | 72.25 | 68.20 | 46.40 | **67.69** | 79.3% |
| ... except layer 0's `mlp.Wo` input kept float | 89.60 | 75.62 | 80.20 | 56.60 | **75.51** | |
| ... same, the question cut to 64 tokens | 88.90 | 75.62 | 80.20 | 52.20 | 74.23 | |
| fp32, the question cut to 64 tokens | 88.90 | 74.88 | 81.10 | 52.20 | 74.27 | 95.9% |

`distill_only` (no task labels) is weaker to begin with: fp32 mean 62.04. It behaves the same way:
weights 8-bit 62.23, per-token 62.54, one fixed scale per layer 55.04.

## What it means

- **8-bit weights cost nothing.** The weights then take a quarter of the flash: 3.9 MB for the seven
  layers, 12.9 MB for the token table, or 7.3 MB with the table in 4 bits. A 4-bit table cost 0.7
  points on this student and gained 1 on the other, so it is within noise.
- **8-bit arithmetic costs nothing either, with one exception.** The cheapest scheme gives each layer
  one fixed scale measured in advance. ESP-DL and TFLite Micro run this way. It fails because of one
  number. In layer 0, the input to the MLP's output projection (`layers.0.mlp.Wo`) reaches about
  3,300 in channel 263, on the `[SEP]` token that ends every input. Every other layer input stays under
  90, and the typical channel peaks near 2. A fixed scale wide enough for 3,300 leaves the ordinary
  values with a handful of steps. Keeping that one input in float (or 16-bit), or giving it a
  per-token scale, brings the mean back to 75.5. A port must do this; step 2 has to plan for it.
- **64 tokens is enough except for Yelp.** Yelp reviews are long: 56.6 becomes 52.2 when cut to 64,
  in float as well, so the cut costs that, not the 8 bits. The other three tasks don't move.

## Not checked

- **The attention products and norms stayed float.** These are query × key, softmax × value and the
  LayerNorms. A C port either keeps them float (about a fifth of the work at 64 tokens) or quantizes
  them, and that would need its own check.
- **The trimmed English vocabulary (`scripts/trim_vocab.py`) was not applied.** It would shrink the
  table to about 5 MB at 8 bits. Words outside the kept list would then read as unknown.
- **Speed and memory on a chip:** that's step 3. The estimates in the conversation (0.3–1 s per
  decision with int8 SIMD on an ESP32-S3) are still estimates.
- **Comparison with kiln's EmbeddingGemma decisions.** kiln's recipe (whitened, minus a prior) is not
  the plain cosine used here, so the numbers above can't be set against `docs/DECISIONS.md`.

# Step 2: a plain C forward pass

`ettin/ettin.c` (about 300 lines, C99, `math.h` and `string.h` only) runs the encoder from one block of
bytes and one scratch buffer. It does no allocation, starts no threads and opens no files, so on a chip the
block can be mapped straight from flash. `export_ettin.py` writes the block: int8 weights with a scale
per row, the fixed input scales measured as in step 1, and scale 0 for the one input kept float, which
the exporter picks by itself (an input whose peak is over 10 times the median peak). `check_c.py` runs it
through ctypes against PyTorch. `ettin/bench.c` times it on one core.

Run on 2026-12-10, Linux x86 (Ryzen 5 8500G), gcc, conda env `ML`, student `distill_plus_domain`:

```bash
cc -std=c99 -O3 -march=native -fPIC -shared ettin/ettin.c -o libettin.so -lm
conda run -n ML python experiments/esp32/export_ettin.py ettin17m_distill_plus_domain ettin_eval.json ettin_train.json ettin17m.bin
conda run -n ML python experiments/esp32/check_c.py libettin.so ettin17m.bin ettin17m_distill_plus_domain ettin_eval.json
```

| check | result |
|---|---|
| float mode vs PyTorch (same 8-bit weights), 200 texts of 6 to 256 tokens | max difference 8.1e-7 |
| 8-bit mode, accuracy on the 3,300 questions (AG / SST-2 / B77 / Yelp) | C 89.60 / 76.00 / 80.20 / 57.00, mean **75.70** |
| the same with PyTorch's fake 8-bit | 89.60 / 75.62 / 80.20 / 56.60, mean 75.51 |
| C 8-bit and PyTorch 8-bit give the same answer | 99.03% of questions |

The float check also covers the local layers: texts over 129 tokens use the ±64 window.

**Why 1% of answers differ.** The C code adds exact integers; PyTorch adds rounded floats. When a value
sits a hair from an 8-bit rounding boundary, the two land on different sides of it, and the one-step
difference then travels through the later layers. On every fifth question, the vectors of C and PyTorch
agree to 1.8e-7 at the median, but 5% of texts differ by more than 0.024. PyTorch in float64 differs from
PyTorch in float32 by the same amount (95th percentile 0.022, max 0.081). So the spread belongs to the
8-bit scheme, not to the C code, and the accuracy is the same either way.

**Size and memory.** The file is 17.07 MB: 12.9 MB token table, 0.2 MB its scales, 3.9 MB layers. That's
over a 16 MB flash chip. The trimmed English vocabulary (`scripts/trim_vocab.py`, about 5 MB at 8 bits) or
a 4-bit table (step 1: within noise) brings it to 7–10 MB. Neither has been done yet. Scratch is 341 KB
for 64 tokens (5.3 KB per token, most of it q, k, v): too much for the S3's internal RAM next to
everything else, so it goes in PSRAM.

**Time on one desktop core** (64 tokens, 265 million multiply-adds; the machine was not quiet, load
average 4):

| build | float mode | 8-bit mode |
|---|---|---|
| `-O2 -fno-tree-vectorize` (one multiply-add at a time) | 154 ms | 104 ms |
| `-O2` | 138 ms | 24 ms |
| `-O3 -march=native` | 135 ms | 15 ms |

The 8-bit gain comes from the compiler packing many int8 products into one vector instruction. On an
ESP32-S3 at 240 MHz the plain loop would be roughly 20 to 40 times slower than this desktop's plain loop:
a guess of 2 to 4 s per decision. The S3's own int8 vector instructions (used by ESP-DL) are not
something gcc emits by itself; they need hand-written kernels for the inner dot product. That's step 3,
and every chip number above is still an estimate.

## Not done in step 2

- **The tokenizer.** Token ids come from the Python tokenizer. A chip needs the BPE tokenizer in C, with
  the trimmed vocabulary if that is used.
- **Option vectors stored ahead of time.** `check_c.py` computes them on the fly. On a chip they would be
  computed on the PC and stored, 1 KB per option.
- **Running on an ESP32.**

## Next (step 3)

On an ESP32-S3 with PSRAM, under ESP-IDF:
- the trimmed table;
- the block in a flash partition, mapped with `esp_partition_mmap`;
- the scratch buffer in PSRAM;
- `bench.c`'s timing first with the plain loop, then with the S3's vector instructions for the int8 dot
  product;
- the vectors checked against the desktop's on a few fixed id sequences.
