# Decisions with an embedding model

`kiln_decide` answers a typed question (yes / no, pick one, rate on a scale) about a state. Two
kinds of model can answer it:

- **A decision model (LFM2 d1-omni).** It reads the question, every option and the state together in one
  forward pass.
- **An embedding model (EmbeddingGemma 2), new in 0.7.0.** It turns each option's description into a
  vector once, then turns each state into a vector and picks the closest option. This is how
  MediaPipe's Decision Maker uses EmbeddingGemma (it calls it a bi-encoder). With the projector, the
  state can be a photo or an audio clip (`kiln_decide_media`); d1-omni reads text only.

The code is `src/backends/llamacpp/embedding_decision.h`. The measurements below come from
`experiments/decide/` (scripts, raw tables and the steps to repeat them).

## A worked example

```
question: "What does the customer want?"
options:  billing   "Refunds, invoices, or charges on the card."
          technical "The app crashes, login errors, or broken features."
state:    "Every time I open the app it closes straight away."
```

1. **First call with this question:** kiln embeds the two descriptions and keeps their vectors
   in the context, which holds the last 8 questions.
2. **Every call:** it embeds the state (15 tokens here, 15 ms on a Ryzen 5 8500G) and takes the
   dot product with each option vector. The scores might be 0.12 for billing and 0.31 for
   technical.
3. **Probabilities:** softmax(score / T) turns the scores into probabilities. With T = 0.045 the
   gap of 0.19 becomes 98.5% for technical.

For a text state, two corrections are applied before the softmax, as MediaPipe describes:
- **Whitening:** take the mean of the option vectors out of each option, so what all the options
  share ("about a bank") does not count.
- **Prior:** subtract the score an empty state gets, so an option that every text is close to does
  not win by default.

The prompt is EmbeddingGemma's classification prompt (`task: classification | query: `) on both
sides. For a media state the options get the document prompt (`title: none | text: `), with no
corrections and T = 0.007. Image and text vectors score closer together than two texts.

## What to write in a question

- **Options are matched by their description**, or by their key when there is none. Write each
  one as a full phrase about the state ("A lost or stolen card that must be blocked"), not as a
  label ("lost_card").
- **The instructions are not read.** Putting the question in front of each option helped on one
  data set of four and hurt the other three.
- **A yes / no question needs both meanings:** options `yes` and `no` with a description each. An
  embedding model cannot read "yes" off a question.

## How good it is

The tests ran on Linux x86 (Ryzen 5 8500G, 6 threads, CPU) on 2026-11-29, with `embeddinggemma-2-Q8_0.gguf`
(310 MB) and `d1-omni-600M-Q8_0.gguf`. Both models got the same samples and the same option
descriptions, written before any run. kiln's recipe (prompt, whitening, prior, T) was picked by
comparing twelve combinations on these same test sets, so the EmbeddingGemma column is somewhat
optimistic.

| task | options | d1-omni | EmbeddingGemma 2 through `kiln_decide` | time per call, d1 / EG2 |
|---|---|---|---|---|
| AG News, news topic | 4 | **88.0%** | 71.8% | 198 / 39 ms |
| SST-2, "is this review positive?" | 2 | **89.1%** | 83.6% | 88 / 22 ms |
| Banking77, customer intent, first 300 of 1000 | 77 | 85.3% | **86.7%** (88.3% on all 1000) | 1783 / 15 ms |
| Yelp, 1 to 5 stars | 5 | 60.4% | **61.4%** | 360 / 107 ms |
| Oxford-IIIT Pet, breed from a photo | 37 | cannot read images | **90.0%** | - / 538 ms |

Notes:
- **d1-omni is more accurate on general questions** (topic, sentiment).
- **The embedding model is level or better where there are many options, or a rating scale.**
  Banking77 and Oxford Pets are common benchmarks that embedding models may have been trained on,
  so treat those two rows as best cases.
- **It is 3x to 120x faster.** A call reads only the state, so 77 options cost the same as 2. The
  first call with a new question also embeds its options: 900 ms for the 77 Banking77 intents.
- **The probabilities are less well calibrated on text.** At T = 0.045 the expected calibration
  error (ECE) was 6-24% (6.3, 9.4, 6.8 and 24.0% on AG News, SST-2, Banking77 and Yelp, from
  `score.py`); d1-omni's was 2-6%. On photos, T = 0.007 gives 2.8% on Oxford Pets, but that
  temperature was fitted on example photos of the same 37 breeds, so expect worse on other pictures. The temperature that fits best differs per question (0.035 to 0.14
  on the four text sets). Labelled examples would fix most of this; kiln does not take examples yet.
- **No single setting won everywhere.** The default (classification prompt, whitened, prior) had
  the best average of the twelve combinations tried.
  - Other combinations did better on single tasks: the sentence-similarity prompt without
    corrections gave 79.3% on AG News, but 82.3% instead of 88.3% on Banking77.
  - On a text state, kiln uses the classification prompt for nomic-embed-text too
    (`classification: `). Other models get no prompt and no prior. Only EmbeddingGemma 2 was measured.

## Q4 against Q8

The same run through `kiln_decide` with `embeddinggemma-2-UD-Q4_K_XL.gguf` (176 MB) instead of Q8_0 (310 MB). The projector was Q8_0 in both.

| task | Q8_0 | Q4_K_XL |
|---|---|---|
| AG News | 71.8% | 73.5% |
| SST-2 | 83.6% | 83.1% |
| Banking77 | 88.3% | 86.3% |
| Yelp | 61.4% | 60.6% |
| Oxford-IIIT Pet (photos) | 90.0% | 86.8% |

On text the two are within about 2 points, which is within sampling error on test sets of 500 to 1000 questions. On photos, Q4 is 3 points lower. On the A17 Q4 takes 155 ms per question against 245 ms, and the process uses 344 MB of memory (RSS) against 533 MB.

## Examples per answer (tested, not in kiln yet)

In `experiments/decide/`, each option was also given 8 labelled examples, taken from outside the
test samples. The option's vector became `norm(norm(description) + norm(mean(examples)))`: the
unit-length description vector plus the unit-length mean of the example vectors, made unit length
again. Whitening and the prior were not applied to these. Same prompt as kiln, same test samples:

| task | descriptions only (kiln today) | + 8 examples per option, same prompt |
|---|---|---|
| Banking77, customer intent (all 1000) | 88.3% | 92.9% |
| AG News, news topic | 71.8% | 79.9% |
| Oxford-IIIT Pet, breed from a photo | 90.0% | 92.8% |
| Yelp, stars | 61.4% | 61.4% (no gain) |
| SST-2, positive? | 83.6% | 80.5% (worse) |

Other prompts did better on single sets with examples (AG News 83.8% with the sentence-similarity
prompt, Pets 93.0% with the search prompt), but those were chosen on the test set.

They helped on three sets of five. A temperature fitted on the same examples also fixed most of the calibration error. `kiln_decide` takes no examples yet. Adding them needs a new field in the question (an ABI change). It is the next step.

## On a phone (Galaxy A17 5G, 2 fast cores)

`kiln-bench --decide` with three short questions about one support ticket gives these times per question:
- **d1-omni Q8_0:** 470-490 ms on a cool phone, up to 690 ms warm.
- **EmbeddingGemma 2 Q8_0:** 240-300 ms.
- **EmbeddingGemma 2 Q4_K_XL:** 155-162 ms. The process used 344 MB of memory (RSS), against 533 MB
  for EmbeddingGemma 2 Q8_0 and 774 MB for d1-omni.

A question about a picture takes 6-7 s there (the image encoder), so on such a phone picture
decisions belong in the background. `docs/devices/galaxy-a17-5g.md` has the table.

## Where it was run

- **C tests:** `kiln-tests models` (647 passed) on Linux x86. They cover choice, yes / no, score,
  the option cache, the error cases and three pictures.
- **Bindings, on Linux x86:**
  - Rust: `cargo test`.
  - Kotlin: host tests through Gradle (JDK 17).
  - React Native: the JS layer, `npm test`.
- **Phone (Galaxy A17 5G):** speed with `kiln-bench --decide`, and the Flutter integration test's EmbeddingGemma group (7 passed: `decide` and `decideMedia` included). `kiln-tests` was not run there, and accuracy was not measured.
- **Not run:** the rest of the Flutter integration test with 0.7.0 (only the EmbeddingGemma group ran),
  the React Native module inside an app, the Pixel 8, macOS and iOS.
