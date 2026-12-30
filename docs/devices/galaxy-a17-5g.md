# Galaxy A17 5G (SM-A176B)

Samsung Exynos 1330. A mid-range phone with two fast cores and six little ones, run on
2026-11-25 with kiln 0.5.0 on llama.cpp `v1.0.0` (branch `feat/llama-cpp-1.0.0`). Everything
here was collected in one session over USB.

## Hardware, as the system reports it

| | |
|---|---|
| chip | Samsung s5e8535 (Exynos 1330) |
| Android | 16 (SDK 36), security patch 2026-09-05, 4 KB pages |
| RAM | 7.6 GB total, 3.1 to 4.2 GB available with the owner's apps running |
| cores 0 to 5 | Cortex-A55 (part 0xd05), top clock 2.0 GHz, `cpu_capacity` 252 |
| cores 6 and 7 | Cortex-A78 (part 0xd41), top clock 2.4 GHz, `cpu_capacity` 1024 |
| frequency governor | `energy_aware` |
| CPU features | fp16, dotprod (no i8mm, no SVE): the normal `libkiln.so` build fits |
| GPU | Mali (`libGLES_mali.so`, `/vendor/lib64/libOpenCL.so`); not tried |

## What kiln chose

2 fast cores (mask `0xc0`, cores 6 and 7), 2 threads. The little cores rate a quarter of a big
one, below the "at least half" rule in `src/probe/fast_cores.h`, so they are dropped.

## Tests

`kiln-tests models`: **568 passed, 0 failed** before OCR (603 with it, see below) (llama.cpp v1.0.0, whisper.cpp v1.9.6, with the
changes of #43 and #44). Times from that run, one call each:

| | A17 | Pixel 8, for comparison |
|---|---|---|
| Parakeet, 3.1 s clip | 0.76 s | 0.3 s |
| Qwen3-ASR, 3.1 s clip | 3.5 s (encoder 2.0 s) | 3.8 s |
| Whisper base, 3.1 s clip | 8.9 s (encoder 4.4 s) | 3.0 s |
| Pocket TTS, 2.7 s of speech | 11.7 s (voice reference 6.3 s) | 4.3 s |
| jina image (256 image tokens) | 14.2 s (encoder 13.4 s) | |
| EmbeddingGemma 2 audio clip | 1.4 s (encoder 1.1 s) | |

Parakeet is the only speech-to-text model fast enough for live voice on this phone. Pocket TTS
is about four times slower than real time here, most of it in reading the voice sample.

## llama.cpp 1.0.0 against the version before

The same phone, `main` (llama.cpp `781dbc5`, whisper.cpp `0c7be696`) and this branch, run
alternately (old, new, old, new). The phone warmed during the runs (LFM2.5 fell from about 50 to
37 tok/s in both builds), and since every new run came straight after an old one, the new build
always started on a slightly warmer phone: the order favours the old build. A fair re-check
would also run new before old (new, old, old, new).

| | old | new (v1.0.0) |
|---|---|---|
| LFM2.5 350M, prompt / generate tok/s, mean of 3 | 141 / 38.7 | 145 / 40.9 |
| Qwen3.5 0.8B, prompt / generate tok/s, mean of 3 | 54.4 / 14.5 | 54.4 / 13.3 |
| Whisper base, 3.1 s clip, 2 runs | 8.8 s, 7.4 s | 7.5 s, 7.6 s |
| Pocket TTS, same sentence, 2 runs | 8.8 s, 8.5 s | 9.6 s, 10.1 s |
| of which reading the voice | 4.9 s, 4.7 s | 5.2 s, 5.4 s |
| of which generating | 3.9 s, 3.8 s | 4.4 s, 4.6 s |

Chat and Whisper are the same within the noise. Pocket TTS was slower in both pairs (8.65 s
against 9.85 s on average, about 14%, in reading the voice and in generating alike); two pairs
in a warming phone, with the order above, are too few to be sure. Worth re-checking on a cool
phone before a release.

## OCR (0.6.0, branch `feat/ocr`)

`kiln-tests models` with OCRia-nano-1 added: 603 passed, 0 failed on 2026-11-25. Whole pages on
the two big cores, `kiln-cli --ocr`, the second of two calls (warm):

| page | first port | after the speed work | Ryzen 5 8500G, after |
|---|---|---|---|
| English test page, 1400 x 528, 9 lines | 0.70 s (detect 0.42, read 0.27) | 0.27 s (detect 0.15, read 0.11) | 0.06 s |
| Bengali test page, 1000 x 384, 4 lines | not measured | 0.13 s | 0.03 s |
| receipt photo, 600 x 600, 8 lines | not measured | 0.43 s (read 0.34: the second looks re-read every line with the CJK recognizer) | 0.08 s |

## Which cores to use: the sweep

A ~60-token prompt and 200 generated tokens, twice per setting, `kiln-cli`, `KILN_CPU_MASK`
picks the cores. Prompt / generate tok/s.

| cores | LFM2.5 350M | Qwen3.5 0.8B |
|---|---|---|
| **2 big (`c0`, the default)** | 173 / **48** | 56 / **14** |
| 2 big + 4 little (`cf`) | 186 / 35 | 64 / 11 |
| all 8 (`ff`) | **215** / 37 | **84** / 13 |
| the 6 little only (`3f`) | 135 / 34 | 49 / 9 |

- Generating text is fastest on the two big cores alone: adding little cores makes every step
  wait for the slowest thread. The default is right for chat.
- Reading the prompt gains 25 to 50% from all eight cores. A long prompt (a document to
  summarise, a long system prompt) would gain from using all cores for the prompt and the two
  big ones for the answer; kiln has one core set for both today.

## Decisions: d1-omni against EmbeddingGemma 2 (kiln 0.7.0, 2026-11-29)

`kiln-bench --decide` (branch `feat/decide-embedding`): 3 runs of 40 questions each, cycling
yes / no, choice (3 teams) and score (3 levels) about one short support ticket. kiln chose the
2 fast cores. The models ran in the order d1, EG2 Q8, EG2 Q4, d1, EG2 Q8, with 20 s between
them, so heat is visible in the second d1 and EG2 Q8 rows.

| model | ms per question, runs 1 / 2 / 3 | tokens read per call | RSS |
|---|---|---|---|
| d1-omni 600M Q8_0, first | 469 / 482 / 487 | 79 | 774 MB |
| EmbeddingGemma 2 Q8_0, first | 260 / 241 / 245 | 46 | 533 MB |
| EmbeddingGemma 2 Q4_K_XL | 162 / 154 / 155 | 46 | 344 MB |
| d1-omni 600M Q8_0, second | 504 / 582 / 691 | 79 | 774 MB |
| EmbeddingGemma 2 Q8_0, second | 301 / 250 / 250 | 46 | 533 MB |

What the table shows:
- **Speed:** with three options, EmbeddingGemma 2 is about 2x faster in Q8 and 3x faster in Q4. The
  gap grows with the number of options, because d1-omni reads every option on every call and
  EmbeddingGemma reads only the ticket.
- **Heat:** d1-omni slowed once the phone was warm (its second set): about a quarter on average
  (592 against 479 ms) and about 40% by its last run. EmbeddingGemma did not. The first
  EmbeddingGemma call of each set includes embedding the options: the slowest call of a set's first
  run was 320 to 690 ms (`max_ms` in the bench's per-run lines), against under 290 ms later.

**Pictures are slow here.** A question about a picture (`kiln_decide_media`, 85 tokens per image)
takes 5.8 to 7.2 s, almost all of it in the image encoder. The projector adds 564 MB.
A picture decision on this phone is something to run in the background, not while the user waits.

## Zipformer2 speech to text (0.8.0, branch `fix/zipformer-speed-cancel`, 2026-12-12)

`kiln-tests models`: 734 passed, 0 failed. VoxNexus 24M Q8_0 (28 MB) on 10 s of silence, the
build before the convolution change and the one after, run old, new, new, old:

| threads | before | after |
|---|---|---|
| 1 | 4.84 s, 4.79 s | 1.23 s, 1.22 s |
| 2 (the default) | 4.69 s, 5.88 s | 1.02 s, 1.05 s |

The 3.1 s test clip takes 0.52 s, against 0.65 s for Parakeet (669 MB) and 9.1 s for Whisper base
in the same test run (one call each). `kiln_cancel` sent 200 ms into silence returns after 0.23 to
0.30 s; before the change the call ran to its end. Three clips gave the same text before and after with the Q8_0 file.

## tinyasr, Bengali speech to text (not part of kiln, 2026-12-30)

[tinyasr](https://github.com/dkaraush/tinyasr) at `c2e03f2`, its `bn` model (40 MB) and its own
Rust library, run from adb and tied to the fast cores with `taskset`. Greedy search, unless it says beam 4;
[ASR_COMPARISON.md](../ASR_COMPARISON.md) §7 has why an app should run both. Parakeet (TDT 0.6B v3 Q8_0, 669 MB) ran in the same session through the
kiln 0.8.0 build of 2026-12-12 that was still on the phone.

| | tinyasr, 2 threads | tinyasr, 1 thread | Parakeet in kiln, 2 threads |
|---|---|---|---|
| 3.1 s clip | 0.27 s | 0.39 s | 0.55 to 0.56 s |
| 13.5 s clip | 1.16 s | 1.75 s | 2.52 to 2.60 s |
| peak memory (different clips, see below) | 120 MB | 98 MB | 732 MB |

The table compares speed only: Parakeet does not know Bengali. The 13.5 s clip is the same for
both; the 3.1 s ones are different recordings. Five runs per clip for tinyasr, three for
Parakeet. The memory figures are not from the same sound: tinyasr's are from the FLEURS clips below, and
Parakeet's from the two clips in the table. Most of Parakeet's is its 669 MB model file.

- **19 FLEURS clips (248 s), order 2, 1, 1, 2 threads:** 21.2, 32.7, 32.7, 22.1 s of work, so 11x to 12x
  real time on two threads and 7.6x on one. Beam 4 on two threads: 24.6 s.
- **98 FLEURS clips (1312 s) in one go, 2 threads:** 115 s, 11.4x. Between 11.1x and 11.6x from start
  to end; the battery went from 28.6 to 29.1 °C.
- **Accuracy:** 13.4% of words wrong, as on the Ryzen; the text is the same on 90 of the 98 clips.
- **Loading:** 0.6 s the first time, 0.3 s after.

Not tried: live transcription, an app, a noisy place.
