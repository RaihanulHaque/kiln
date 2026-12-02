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
