# EmbeddingGemma 2 as a decision model: feasibility (2026-11-29)

Question: can kiln answer typed questions (choice, yes/no, score) with an embedding model, the way
MediaPipe's Decision Maker does with EmbeddingGemma 2, instead of the d1-omni decision model?

Linux x86, Ryzen 5 8500G, 6 threads, CPU. `models/embeddinggemma-2-Q8_0.gguf` (310 MB) through
`kiln_embed`; `models/d1-omni-600M-Q8_0.gguf` through `kiln_decide`. Same samples, same option
descriptions (`tasks.py`, written before any run).

## How the embedding version decides

MediaPipe's page describes it as a bi-encoder:
1. Embed each option's description once, when the question is set up. MediaPipe calls this `prewarm`.
2. For each call, embed only the context.
3. Score each option by cosine similarity. MediaPipe adds two optional corrections:
   - **"whitened":** subtract the mean of the option vectors.
   - **"prior":** subtract the score of an empty context.
4. Softmax with temperature T. MediaPipe's automatic value is about 0.045.

`score.py` implements this in numpy on top of the vectors `kiln_embed` returns. kiln needed no changes.

## Accuracy (% correct)

| task | options | d1-omni | EG2 zero-shot, best prompt | EG2 zero-shot, `cls` + whitened + prior | EG2 + 8 examples per option |
|---|---|---|---|---|---|
| AG News (topic) | 4 | **88.0** | 79.3 (`sim`) | 71.8 | 83.8 (`sim`) |
| SST-2 (yes/no: positive?) | 2 | **89.1** | 83.6 (`cls`, w+p) | 83.6 | 82.6 |
| Banking77 (intent), first 300 | 77 | 85.3 | 91.3 (`search`) | 86.7 | **92.7** |
| Yelp (score 1-5) | 5 | 60.4 (MAE 0.54) | 61.4 | 61.4 (MAE 0.49 at T = 0.045) | **62.6** |

Notes on the table:
- **Prompts.** `cls`, `search` and `sim` are EmbeddingGemma's task prompts: `task: classification | query:`, `task: search result | query:` (with `title: none | text:` for the options) and `task: sentence similarity | query:`.
- **"Best prompt" is chosen on the test set,** so it is optimistic. No prompt and correction setting wins on every task.
  The `cls` + whitened + prior column, the recipe kiln uses, was also picked by comparing settings on these
  same sets (it had the best average), so it is somewhat optimistic too.
- **Banking77 here is its first 300 questions,** the ones d1-omni answered. On all 1000 the `cls` + whitened +
  prior column gives 88.3% and 8 examples (`cls`, with the description) 92.9%; `docs/DECISIONS.md` uses those.
- **Banking77 is part of MTEB.** Embedding models are often trained on its train split, so its numbers may be inflated.
- **"8 examples"** = 8 labelled texts per option, taken from rows outside the test sample. The option is the mean of their vectors plus the description's.
- **Full tables:** `python score.py ../../build/decide/res/eg2-q8 ../../build/decide/res/d1`.

## Speed (median per call, 6 threads)

| task | d1-omni | EmbeddingGemma 2 |
|---|---|---|
| AG News | 198 ms (145 tokens) | 37 ms (58 tokens) |
| SST-2 | 88 ms (66 tokens) | 22 ms (30 tokens) |
| Banking77 | 1783 ms (1135 tokens) | 15 ms (19 tokens) |
| Yelp | 360 ms (260 tokens) | 117 ms (147 tokens) |

d1-omni reads the question and every option on every call. The embedding model reads only the
context, because the options were embedded once beforehand. So its cost does not grow with the
number of options: 120x faster with 77 options.

## Calibration (are the probabilities honest?)

ECE is expected calibration error, lower is better:
- **d1-omni:** 2-6%.
- **EmbeddingGemma 2 at T = 0.045:** 5-59%, depending on the task and prompt. With kiln's recipe (`cls`,
  whitened, prior): 6.3% AG News, 9.4% SST-2, 6.8% Banking77, 24.0% Yelp.
- **EmbeddingGemma 2 with T fitted on the 8 examples per option:** 1-16%.

So one fixed temperature does not fit every question. A few labelled examples per question fix most of it.

## Verdict

**Feasible, and cheap to build.**
- **Engine:** none needed. `kiln_embed` already gives everything. The decision step is a few lines on top, plus storing the option vectors.
- **Accuracy, zero-shot:** behind d1-omni on general topic and sentiment questions (8-16 points on AG News, 5 on SST-2). Level on rating scales and on many-option intent questions.
- **Speed:** 3-120x faster.
- **Size:** smaller (310 MB Q8, 176 MB Q4 against 600M parameters).
- **Few examples:** with 8 labelled examples per option it closes part of the gap, which d1-omni cannot use at all.
- **Risk:** results depend on the prompt and on the whitening and prior settings, and the best choice differs per task.

**Not tested:**
- **MediaPipe's own `.litertlm` file:** it is not checked to be the same weights as this GGUF.
- **Phones.**

## Images (Oxford-IIIT Pet)

The context is a photo. Options are text, for example "A photo of a Beagle, a type of pet dog.".
- **Photos:** 400 from the test split, plus 8 more per breed as examples.
- **Model:** `embeddinggemma-2-Q8_0.gguf` plus `mmproj-embeddinggemma-2-Q8_0.gguf` (555 MB), through
  `kiln_embed_media` with the photo's file bytes. kiln adds no prefix to the photo.
- **Option text style:** `raw` (no prefix), `query` (`task: search result | query:`), `doc` (`title: none | text:`).
- **Run with:** `python image_run.py MODEL MMPROJ OUT.npz`, then `python score_image.py OUT.npz`.

| option text | method | breed, 37 options: acc % | ECE % at T=0.045 | ECE % with T fitted on the example photos | cat or dog: acc % |
|---|---|---|---|---|---|
| raw | zero-shot | 87.5 | 67.5 | 2.4 | 99.8 |
| query | zero-shot | 88.5 | 67.5 | 1.7 | 99.8 |
| doc | zero-shot | **90.0** | 75.1 | 2.5 | 99.8 |
| doc | zero-shot, whitened | 89.2 | 29.7 | 3.6 | 99.8 |
| query | 8 photos per breed + text | **93.0** | | | |
| - | 8 photos per breed, no text | 91.8 | | | |

**Speed:** 529 ms per photo (median, 6 threads), 466 ms of it in the image encoder; a photo is 76 tokens.
d1-omni cannot take images, so there is nothing in kiln to compare with.

What it shows:
- **Zero-shot is strong:** 90% on 37 breeds and 99.8% on cat or dog. Oxford Pets is a common
  benchmark and may have been in the model's training data, so treat this as an upper bound for
  photos of everyday things.
- **Whitening hurt here.** The option prefix mattered less than for text.
- **T = 0.045 is badly calibrated for images:** it puts too much probability on the winner (ECE 67-75%).
  A temperature fitted on 8 example photos per option brings that to 2%.
- **Almost all the time is in the image encoder.** The text side and the decision step are negligible.

## Through kiln_decide (2026-11-29)

The recipe chosen for the C code (`src/backends/llamacpp/embedding_decision.h`):
- **Text:** `cls` prompt, whitened, prior, T = 0.045.
- **Images:** `doc` prompt for the options, nothing else, T = 0.007.

`check_c.py` runs it through `kiln_decide` / `kiln_decide_media` on the full samples (AG News 1000,
SST-2 800, Banking77 1000, Yelp 500, Pets 400) and gets the numpy numbers for the same samples
exactly: AG News 71.8%, SST-2 83.6%, Banking77 88.3%, Yelp 61.4%, Pets 90.0%. (The Banking77 figure
in the accuracy table above, 86.7%, is the first 300 only.)

The image temperature 0.007 is the one with the lowest log loss on the 8 example photos per breed
(296 photos, none in the test set) with the `doc` prompt: `fit_T` in `score.py` gives 0.0065. At
0.007 the breed ECE on the 400 test photos is 2.8%, against 75.1% at 0.045.

Putting the question's instructions in front of each option was tried and left out. It helped
AG News (71.8 to 76.9%) and hurt the other three (SST-2 83.6 to 82.2%, Banking77 88.3 to 84.1%,
Yelp 61.4 to 59.4%).

---

## Universal Decision Model Comparison (2026-12-10 / 2026-12-11)

Measured on macOS arm64 (Apple M4 Pro) unless noted otherwise (`d1-omni` 4-task numbers are from
the Ryzen 5 8500G run above). GGUF models ran through `build/host/libkiln.dylib` (`kiln_decide`,
6 threads); PyTorch models (`OmniDeBERTa`, `GLiNER2.5-Decide`, `TinyCLIP-8M`, `YOLOS-Tiny`) ran in
conda env `ML` on MPS (`BF16`/`FP32`) with simulated `ggml` block-32 symmetric `Q8_0` / `Q4_0`
quantization where marked.

### 1. Standard 4-Task Suite (3,300 held-out questions)

Same `tasks.py` split (`AG News` 1000, `SST-2` 800, `Banking77` 1000, `Yelp` 500). `OmniDeBERTa`
uses `cls` plain cosine (prior subtraction drops its average to 65.2%).

| Model | Type | Size | AG (4) | SST-2 (2) | B77 (77) | Yelp (5) | **Avg** | CPU Latency | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `d1-omni-600M` (`Q8_0`) | Generative | 407 MB | **88.0%** | 89.1% | 85.3%\* | 60.4% | **80.7%** | 88–1783 ms *(Ryzen)* | \*B77 first 300; cost scales with options |
| `GLiNER2.5-Decide` (`FP32`) | Cross-Enc (486M) | 1.95 GB | 76.5% | **90.0%** | — | — | — | 20–66 ms *(MPS)* | 24L DeBERTa-v3-large; slow on 77 options |
| `EG2 UD-Q4_K_XL` (24L) | Bi-Enc | 167.5 MB | 73.3% | 83.0% | **84.8%** | 60.0% | **75.28%** | 15.2 ms *(`libkiln`)* | Baseline `kiln_decide` (`cls`, w+p) |
| `EG2 18L/20k Distill` (`Q4_0`) | Bi-Enc | 62.7 MB | 72.1% | 81.9% | 82.9% | 58.2% | **73.78%** | 11.1 ms *(`libkiln`)* | 0 task labels, 6 SWA layers pruned |
| `OmniDeBERTa-100M` (`BF16`, 4L) | Bi-Enc (62.7M text) | ~121 MB | 80.4% | 82.3% | 73.5% | **62.0%** | **74.54%** | 15.5 ms *(PyTorch)* | 0 task labels, 30M active |
| `OmniDeBERTa-100M` (`Q8_0`, 4L) | Bi-Enc (62.7M text) | ~65.0 MB | 80.4% | 82.5% | 73.4% | 61.6% | **74.48%** | — | Simulated block-32 `Q8_0` |
| `OmniDeBERTa-100M` (`Q4_0`, 4L) | Bi-Enc (62.7M text) | ~35.1 MB | 80.9% | 81.9% | 71.4% | 59.0% | **73.29%** | — | Simulated block-32 `Q4_0` |
| `OmniDeBERTa-170M` (`BF16`, 8L) | Bi-Enc (91.1M text) | ~175 MB | 78.2% | 79.4% | 74.0% | 59.8% | **72.84%** | 33.1 ms *(PyTorch)* | 58M active; 4L beats it here |
| `Ettin-32M Bi` (`Q8_0` / `Q4_0`) | Bi-Enc (domain) | 34.0 / 18.8 MB | — | — | — | — | **77.6 / 75.3%** | 2.0 ms *(`libkiln`)* | Trained on non-eval splits of these 4 tasks |
| `Ettin-17M Hybrid` (`Q8_0` / `Q4_0`) | Bi-Enc (domain) | 18.7 / **10.7 MB** | 87.3%\*\* | 72.6%\*\* | 78.6%\*\* | 54.6%\*\* | **75.2 / 73.3%** | **0.97 ms** *(`libkiln`)* | \*\*`Q4_0` row; domain-trained |
| `Ettin-17M Distill` (`Q8_0` / `Q4_0`) | Bi-Enc (0-label) | 18.7 / 10.7 MB | — | — | — | — | **59.5 / 58.8%** | 0.97 ms *(`libkiln`)* | 0 task labels; too small for general EG2 geometry |

Note on `OmniDeBERTa-100M` vocab trimming: trimming DeBERTa-v3's 128k English-heavy vocab to 36k or
20k dropped accuracy to 70.8% / 69.2% (`Q4_0`, ~22 / 20 MB). Keeping the full 128k factorized
(`128,100 x 256`) table only costs ~17.6 MB in `Q4_0`.

### 2. Unseen 47-Decision Golden Set (Out-of-Domain Smoke Test)

47 hand-authored unseen decisions across 6 groups: `noul` (3), `choice` (7), `score` (6),
context-grounded policy/math `g_noul` (13), grounded guardrails/NLI/tool-calling `g_choice` (9),
and reference-grounded grading `g_score` (9).

| Model | Size | **Total** | `noul` (3) | `choice` (7) | `score` (6) | `g_noul` (13) | `g_choice` (9) | `g_score` (9) | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EG2 UD-Q4_K_XL` (`libkiln`) | 167.5 MB | **32/47 (68.1%)** | 2/3 | 6/7 | **5/6** | 6/13 | **6/9** | **7/9** | 11.1 ms |
| `d1-omni-600M Q8_0` (`libkiln`) | 407 MB | **30/47 (63.8%)** | 2/3 | **7/7** | 3/6 | **9/13** | 5/9 | 4/9 | 18.0 ms |
| `GLiNER2.5-Decide` (`FP32`) | 1.95 GB | **30/47 (63.8%)** | 2/3 | 5/7 | 4/6 | 8/13 | 5/9 | 6/9 | 63.2 ms *(MPS)* |
| `OmniDeBERTa-100M BF16` | ~121 MB | **29/47 (61.7%)** | 2/3 | **7/7** | 3/6 | 8/13 | **6/9** | 3/9 | — |
| `OmniDeBERTa-100M Q8_0` | ~65 MB | **28/47 (59.6%)** | 2/3 | **7/7** | 3/6 | 8/13 | 5/9 | 3/9 | — |
| `OmniDeBERTa-170M BF16` | ~175 MB | **28/47 (59.6%)** | 2/3 | **7/7** | 3/6 | 7/13 | **6/9** | 3/9 | — |
| `OmniDeBERTa-100M Q4_0` | ~35 MB | **25/47 (53.2%)** | 2/3 | 6/7 | 3/6 | 7/13 | 4/9 | 3/9 | — |
| `EG2 18L/20k Q4_0` (`libkiln`) | 62.7 MB | **24/47 (51.1%)** | 2/3 | 6/7 | 0/6 | 8/13 | 5/9 | 3/9 | 8.7 ms |
| `Ettin-32M Bi Q4_0` (`libkiln`) | 18.8 MB | **22/47 (46.8%)** | 2/3 | 5/7 | 0/6 | 8/13 | 5/9 | 2/9 | 2.3 ms |
| `Ettin-17M Hybrid Q4_0` (`libkiln`) | **10.7 MB** | **21/47 (44.7%)** | 1/3 | 5/7 | 1/6 | 7/13 | 5/9 | 2/9 | **1.2 ms** |
| `Ettin-32M Bi Q8_0` (`libkiln`) | 34.0 MB | **19/47 (40.4%)** | 2/3 | 4/7 | 0/6 | 6/13 | 5/9 | 2/9 | 2.3 ms |
| `Ettin-17M Hybrid Q8_0` (`libkiln`) | 18.7 MB | **19/47 (40.4%)** | 2/3 | 6/7 | 1/6 | 5/13 | 3/9 | 2/9 | 1.3 ms |
| `Ettin-17M Distill Q8_0` (`libkiln`) | 18.7 MB | **17/47 (36.2%)** | 0/3 | 5/7 | 0/6 | 6/13 | 4/9 | 2/9 | 1.3 ms |

Key observations:
- `OmniDeBERTa-100M` (`Q8_0 ~65 MB`) reaches 59.6% unseen (7/7 on `choice`, 8/13 on `g_noul`),
  losing points mainly on 1-word `score` labels (`Wrong` / `Partly right` / `Correct`) where plain
  cosine always favored `Correct`. `EG2` avoided this via `kiln_decide`'s `whitened + prior` recipe.
- `Ettin-17M/32M` drop to 40–47% on unseen reasoning/grading tasks, confirming they are best suited
  for fine-tuned domain-specific edge classification rather than general zero-shot decisions.

### 3. Vision Decisions: Oxford-IIIT Pet (400 photos) & COCO VWW-300 (Human Presence)

VWW-300 is 300 balanced real COCO `val2017` photos (150 with a visible person ≥ 1% image area,
150 with zero people).

| Model | Image-Path Size | CPU Latency | Pet Cat/Dog (2) | Pet Breed (37) | VWW-300 Acc | VWW-300 F1 |
|---|---:|---:|---:|---:|---:|---:|
| `EG2` + `mmproj Q8_0` (`libkiln`) | 217–555 MB | 125–529 ms | **99.8%** | **90.0%** | 66.3% | 52.6% |
| `OmniDeBERTa-100M` `BF16` / `Q8_0` | ~58 / ~32 MB *(img-only)* | 24.1 ms *(PyTorch)* | **99.0%** *(Q8)* | 52.2% *(Q8)* | 75.0 / 74.0% | 78.9 / 78.3% |
| `OmniDeBERTa-100M` `Q4_0` | ~17 MB *(img-only)* | — | 98.2% | 38.0% | 63.7% | 73.0% |
| `TinyCLIP-ViT-8M` `Q8_0` / `Q4_0` | ~8.9 / ~4.7 MB *(8.3M vis)* | **10.5 ms** *(PyTorch)* | — | — | 75.3 / 74.3% | 73.9 / 71.6% |
| `YOLOS-Tiny` `Q8_0` / `Q4_0` (6.5M) | **~6.9 / ~3.7 MB** | 56.1 ms *(PyTorch)* | — | — | **98.3 / 98.0%** | **98.3 / 98.0%** |

Zero-shot bi-encoders struggle with binary presence/negation (`"no people"`), whereas a 3.7 MB `Q4_0`
dedicated object detector (`YOLOS-Tiny`) hits 98.0% accuracy (4 FP, 2 FN out of 300) while also
returning person counts and bounding boxes.

### Not Tested Here
- Running `OmniDeBERTa`, `TinyCLIP-8M`, or `YOLOS-Tiny` natively in C++ (`llama.cpp` does not
  implement DeBERTa-v2 disentangled attention; `Q8_0`/`Q4_0` rows for PyTorch models are simulated
  block-32 quantization, not native `ggml` kernels).
- Phone / SBC / ESP32-S3 hardware timings for these newer models.
