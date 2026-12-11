# Changelog

## 0.8.0 (unreleased)

Where it was run: `kiln-tests models` gives 734 passed on macOS (M4 Pro) and the Galaxy A17 5G on
2026-12-12. On Linux x86 (Ryzen 5 8500G) it was last run on 2026-12-10, before Zipformer2 was
added (703 passed); `cargo test` and the Kotlin host tests through Gradle (14) passed there on
2026-12-03. Not run on iOS; `kiln_locate` is not yet in the Flutter, Kotlin, Rust or React Native APIs
(the generated Flutter and Rust bindings have the C functions).

- **Open-vocabulary object localization (`kiln_locate`, `kiln_model_load_locator`).**
  Multimodal embedding models (EmbeddingGemma 2) with a loaded projector (`mmproj`) and a
  2.65 MB Dual-Tap F16 box head GGUF (`scripts/convert_locator.py`) now predict normalized
  bounding boxes for arbitrary text queries in pure `ggml` C++ (no PyTorch or ONNX runtime):
  - Taps both pre-LM `mtmd` vision features (512d) and post-LM unpooled patch embeddings (768d)
    in a single image pass, caching embedded query text vectors on the context.
  - Runs the Dual-Tap V2 Conv2D + global-context head and per-query NMS natively in `ggml`.
    On the Ryzen, 3 queries on a 448 x 448 image (9 x 9 patches): head 5.5 to 5.9 ms, image
    encode about 540 ms.
  - The patch grid is recovered from the token count (`locator_grid.h`, unit-tested): mtmd
    reports it only for M-RoPE projectors.
  - CLI support via `kiln-cli --locator <head.gguf> --locate <image> --query "a bottle,a person"`.
  - `kiln_locate_stats.vision_ms`: the image encoder's share of `encode_ms`. On the Ryzen, a
    4032 x 3024 photo: 2.35 s of 2.65 s at 280 tokens, 0.87 of 1.09 s at 140, 0.36 of 0.54 s at 70.
- `scripts/strip_projector.py` keeps one encoder of a projector that has two. EmbeddingGemma 2's
  becomes 217 MB instead of 555 MB with the vision encoder only (tensors copied, same boxes);
  `kiln-cli --locate` peaks at 774 MB instead of 1094 MB.
  `--type q4_0` / `q5_0` requantizes the kept encoder: 144 / 162 MB.
- `experiments/locate/`: box quality on 300 COCO val2017 photos (`RESULTS.md`). AP50 49.8 at 280
  image tokens, 41.4 at 140, 29.1 at 70; the Q4_0 and Q5_0 vision encoders within 0.8 of Q8_0 at
  each count. Ryzen only. The box head was trained on COCO train2017; these photos are val2017.
- Distilled vision encoders for EmbeddingGemma 2 (`experiments/locate/modal_distill_vision.py`,
  `scripts/prune_projector.py`): 6- and 8-layer students of the 16-layer encoder, run by kiln with
  no code change (the projector file has fewer layers). On the 300 COCO photos, 8 layers at 280 tokens
  (10000 training steps): AP50 47.3 with a 1.18 s encoder against 49.8 and 2.48 s; at about 0.45 s,
  38.8 (8 layers, 140 tokens) against 29.1 (16 layers, 70 tokens). The files are on Hugging Face
  (`ryuma007/embeddinggemma-2-vision-distilled-GGUF`), not in the repo.
- **Streaming Zipformer2 speech models** (`kiln_transcribe`, `src/backends/zipformer/`), converted from
  sherpa-onnx style ONNX files by `scripts/convert_zipformer2.py`. Run on macOS (M4 Pro) and the Galaxy A17 5G.
  - The first layers' convolutions run as ggml matrix multiplies instead of plain loops: 10 s of
    audio takes about 0.27 s instead of 1.26 s (VoxNexus 24M Q8_0, M4 Pro, 4 threads, CPU), and 1.0 s instead of 4.7 to 5.9 s on the A17.
  - `kiln_cancel` stops a call during silence too. It was looked at only when a word came out, so
    a silent clip ran to its end.

## 0.7.0 (unreleased)

Where it was run: `kiln-tests models` gives 647 passed on Linux x86 (Ryzen 5 8500G) on 2026-11-29,
and 656 with the SMT change below on 2026-12-02;
`cargo test` (12 model tests), the Kotlin host tests through Gradle (14) and the React Native JS
tests (9) pass there too. On the Galaxy A17 5G, `kiln-bench --decide` (new) measured speed only:
- **d1-omni:** 470-690 ms per question.
- **EmbeddingGemma 2:** 240-300 ms in Q8, 155 ms in Q4.
- **A picture decision:** 6-7 s.

The Flutter integration test's EmbeddingGemma group (7 tests, `KILN_MEDIA` on, the new decide and
decideMedia among them) passed on the A17 too. Not run at 0.7.0: the full Flutter suite, `kiln-tests` on a
phone, macOS, iOS.

- **Embedding models answer `kiln_decide`.** EmbeddingGemma 2 (and other embedding models)
  now answer typed questions the way MediaPipe's Decision Maker does. Each option's description
  is embedded once per question and kept in the context (the last 8 questions); each call embeds
  only the state and picks the closest option. Two corrections are applied for a text state:
  whitening and an empty-state prior. Against d1-omni on four public sets (`docs/DECISIONS.md`):
  - **Accuracy:** lower on topic and sentiment (AG News 71.8 vs 88.0%, SST-2 83.6 vs 89.1%),
    level or better on many options and on ratings (Banking77 86.7 vs 85.3% on the same 300 questions, Yelp 61.4 vs 60.4%).
  - **Speed:** 3x to 120x faster, since a call reads the state only (15 ms with 77 options against
    1.8 s).
  - **Probabilities:** less well calibrated.
  - **Options:** matched by their description (the instructions are not read), so a yes / no
    question needs a description for both answers.
- **`kiln_decide_media`: decisions about images and audio.** With the projector loaded, the state
  can be a photo or a clip, with optional text. 90.0% on the 37 breeds of Oxford-IIIT Pet, 0.54 s
  per photo on the Ryzen. d1-omni returns `KILN_ERR_NOT_SUPPORTED` (it reads text only).
  ABI change (a new function): version 0.7.0.
  - **Bindings:** regenerated for Rust and Flutter.
  - **`decide_media` / `decideMedia`:** added to Rust, Flutter, Kotlin and React Native.
  - **`kiln-bench --decide`:** runs the decision questions on an embedding model, and with
    `--mmproj`, `--media-calls` questions about each `--media` file per run (default 5).
  - **CLI:** `kiln-cli -m embeddinggemma-2.gguf --mmproj mmproj.gguf --media photo.jpg --ask choice "..." -o key=description`.
- **One thread per physical core on Linux with SMT.** The probe counted hardware threads as cores,
  so on the Ryzen 5 8500G (6 cores, 12 threads) kiln started 8 threads and two cores ran two each.
  On Linux it now reads which cpus share a core (`thread_siblings_list`) and counts one thread per
  core (6 there); a chip with a fast-core mask keeps one cpu per core in it. Cores that are all
  alike are still not pinned: pinning six threads to six cpus made Parakeet's decoder 30% slower.
  On that machine Parakeet runs 20% faster (90x to 108x real time on 400 LibriSpeech clips) and
  chat stays at the memory wall (Qwen3.5 0.8B 36.5-47.0 tok/s before, 46.3-48.6 after; LFM2.5
  350M level). Run on Linux x86 only. Phones and Apple silicon have no SMT, so the probe should
  give the same answer there; that was checked with unit tests of their layouts, not on the
  devices. No ABI change. `docs/CPU.md` §8 has the numbers.

## 0.6.0 (2026-11-25)

Released as `kiln_flutter` 0.6.0 on pub.dev. Where it was run: `kiln-tests models` gives 603
passed on Linux x86 (Ryzen 5 8500G), the Galaxy A17 5G and macOS (M4 Pro, Metal); the Flutter
integration test gives 31 passed and 3 skipped (the speed group) on the Galaxy A17 5G with
`KILN_MEDIA` and `KILN_SPEECH` on. Not run at 0.6.0: the Pixel 8, Linux arm64, iOS.

- **Flutter: `KilnContext.ocr`** wraps `kiln_ocr` (lines, boxes, corners, confidence, stats).
  The Hishab app uses it to scan shop receipts.

- **Text recognition: `kiln_ocr` with OCRia-nano-1.** A new call reads the printed text in an
  image (jpg, png, bmp, gif; a path or the bytes) and hands over each line with its box, its four
  corners, a confidence and the script that read it. The model is LlamaIndex's OCRia-nano-1: a line
  detector, a router and four recognizers (Latin; CJK; Arabic and Hebrew; about 17 more scripts,
  Bengali among them), 3.9 M parameters for the OCR part. It is not a language model and llama.cpp
  does not run it: a third backend (`src/backends/ocr/`) runs its graphs on ggml directly, with the
  steps around them ported from LiteParse (Apache 2.0). `scripts/convert_ocria.py` turns the ONNX
  files into one 16 MB GGUF (`scripts/fetch_models.sh --ocr` downloads and converts a pinned
  revision); LayoutNet (tables and layout) is not converted. Each of the six graphs matches ONNX
  Runtime to 1e-6 on the same input; a line cropped with OpenCV at kiln's box and read by ONNX
  Runtime gives kiln's text and confidence. Not ported yet: sideways pages, column gutters, faint
  single characters, look-alike letter folding and right-to-left reordering. **The model's license
  is not open** (free for research, personal use and organisations under $2M of revenue and of
  funding, not for a competing OCR product); kiln ships no weights.
  ABI change: `kiln_ocr`, `kiln_ocr_options`, `kiln_ocr_line`, `kiln_ocr_stats`, `kiln_ocr_cb`,
  `kiln_ocr_options_default`, and `kiln_model_info.is_ocr_model` (the struct grew). Version 0.6.0;
  the Rust and Flutter bindings are regenerated and carry `is_ocr_model`, without an `ocr` call yet.
  Kotlin (Android) has `KilnContext.ocr` / `ocrCollect`. `kiln-cli -m models/ocria-nano-1.gguf --ocr page.jpg [--boxes]`.
  Speed: the first port ran 4 to 20 times slower than ONNX Runtime per network, nearly all of it
  in ggml's convolution kernels. Four changes, each checked against ONNX Runtime (still within
  1e-6): image tensors are kept channels-first, so a 1x1 convolution is one matrix multiply and a
  depthwise one takes ggml's SIMD path; a convolution's bias, ReLU and 8-bit rounding run as one
  vectorised pass (a custom ggml op); the first layer (3x3 over one channel) has a small kernel of
  its own, and the detector's grey conversion is done while the page is copied in; the graph's
  memory is kept between runs. Per network on the Ryzen 5 8500G (8 threads), ONNX Runtime / kiln
  before / kiln now: detector 24 / 110 / 37 ms, Latin recognizer 6.4 / 75 / 16 ms, world
  recognizer 7.8 / 21 / 5.9 ms, CJK recognizer 2.7 / - / 3.8 ms, router 0.4 / 6.5 / 1.5 ms. A whole
  page: the 1400 x 528 English test page in 0.06 s on the Ryzen (0.18 s before) and 0.27 s on a
  Galaxy A17 5G (0.70 s before), all nine lines right; the Bengali page right but for one joined
  letter (মূল্য read as "মূলয", the model's own reading). `kiln-tests models`: 603 passed on Linux
  x86 (35 of them OCR) and on the Galaxy A17 5G (Exynos 1330); Kotlin host tests 14 passed,
  Rust 17. Also 603 passed on macOS (M4 Pro, Metal for llama.cpp and whisper.cpp; OCR runs on
  the CPU) on 2026-11-25, and `kiln-cli --ocr` read the English test page in 39 to 46 ms there
  (detect about 22 ms, read about 20 ms), all nine lines right.
  Not yet verified: iOS, Flutter and Rust calls, the Kotlin binding on a phone.

- **llama.cpp 1.0.0.** llama.cpp moved to the `v1.0.0` tag (b1b770d, 2026-11-13) and
  whisper.cpp to `v1.9.6` (96ec4d98); both pin ggml 1.0.0 and their `ggml/` folders match, so
  libkiln still holds one ggml. v1.0.0 removed 35 deprecated functions, `llama_set_warmup`,
  `defrag_thold` and `clip.h`; kiln used none of them. One change did matter: the text to speech
  input (`mtmd_helper_gen_audio_inp`) gained `temp`, where 0 means "no sampling noise". kiln
  zeroed the struct, so Pocket TTS would have lost its noise and sounded different; it now
  starts from `mtmd_helper_gen_audio_inp_default()` (temp = model default, stream off). No
  `kiln.h` change. `kiln-tests models`: 568 passed on Linux x86 (Ryzen 5 8500G, CPU) on
  2026-11-25, Pocket TTS round trip included (2.8 s of audio in 0.6 s, Parakeet read it back).
  Also 568 passed on a Galaxy A17 5G (Exynos 1330, Android 16) on 2026-11-25; there, old and
  new builds run alternately chat and transcribe at the same speed, and Pocket TTS was about 14%
  slower in two pairs of runs, where the run order put the new build on a warmer phone (see
  `docs/devices/galaxy-a17-5g.md`). The bindings on Linux x86: Rust 17 tests (cargo builds
  llama.cpp 1.0.0 itself), Kotlin 13 host tests, React Native codegen, typecheck and 9 tests;
  the Flutter example app builds, its integration test was not run.
  macOS (M4 Pro, Metal): 603 passed on 2026-11-25 with the OCR entry above, which includes these
  checks. Not yet verified: the Pixel 8, Linux arm64, iOS.
- **LFM3 chat models load.** llama.cpp moved to 1b4554ef (2026-10-27, LFM3 support) and
  whisper.cpp to 21ba6d26; both pin ggml 0.27.0. llama.cpp now returns a rendered chat prompt
  as parts (template text and user input) instead of one string; kiln joins them into the
  same string as before (see the next entry for how they are tokenized). LFM3-1.7B (QAD Q4_0) chats on the
  M4 Pro: 137 tok/s on Metal, 157 tok/s on the CPU. It is a hybrid model (short convolutions
  plus attention) and the checkpoints work: a greedy three-turn chat gives the same answers in
  one context (75 and 105 prompt tokens reused) as with a reset before every turn. 526 checks
  pass on the M4 Pro. Not yet verified: the Pixel 8, Linux, the LFM3 VL, Audio and Omni
  models. The decision model d1-2B (`lfm3-d1`) loads but `kiln_decide` answers "not
  supported": llama.cpp's server code for it is still an open PR (ggml-org/llama.cpp#31275).
- **A chat message can no longer write control tokens (prompt injection).** kiln tokenized the
  whole rendered prompt with control tokens recognised everywhere, so a user message holding
  `<|im_end|>\n<|im_start|>assistant` closed its own turn and opened the assistant's. Now the
  prompt's parts are kept (`RenderedPrompt::parts`): template text is tokenized with control
  tokens, the text of the messages as plain text. This covers every message, system and
  assistant ones too, because llama.cpp marks every string that came from the messages as
  input. The system and history prefixes used for cache reuse are tokenized with the same parts.
  Speech to text (Qwen3-ASR) gives the parts to mtmd (`mtmd_tokenize_from_parts`), so a
  caller's `kiln_transcribe_options.prompt` is plain text as well. `kiln_generate`, `kiln_tokenize`
  and the embedding calls take raw text and still recognise control tokens, as before.
  A new test per chat model checks that a message with the end-of-turn text does not make
  that token, that the old one-string tokenizing did, and that ordinary prompts give the same
  tokens as before. 568 checks pass on the M4 Pro (526 before). Not yet verified: the Pixel 8,
  Linux, iOS, and LFM3 (not in `kiln-tests`).
- **`kiln-cli` frees the model when it stops on an error.** Metal aborts at exit while a model
  is alive, so a failed `--ask` printed an assertion and a backtrace after its message.

- **Flutter on Android: phones without the dot-product instruction no longer crash.** The
  plugin's `libkiln.so` is built for `armv8.2-a+dotprod+fp16`, so a phone whose processor is
  plain Armv8.0 (Snapdragon 680, the OPPO CPH2819 in testing) died with SIGILL on the first
  matrix multiply, about 14 s after start. The plugin now also builds `libkiln_armv8.so` with
  the plain `armv8-a` baseline, and `native.dart` loads it when `/proc/cpuinfo` lacks
  `asimddp`, `asimdhp` or `fphp`. Phones with those flags load the same library as before.
  Verified on an OPPO CPH2819 (Snapdragon 680, 3.76 GB RAM): the CLI loads the Hishab Qwen3.5
  0.8B Q4_K_M and generates at about 10 tok/s; the example app and the Hishab app (built from
  hishab-offline against this plugin) load `libkiln_armv8.so` and answer. The fast
  `libkiln.so` still loads and answers on a Pixel 8 (Hishab app, kiln_flutter 0.5.2). Not yet
  verified: the S26, and Kotlin and Rust bindings (still baseline only).
- **Hybrid models reuse the system prompt.** An app that sends the same system prompt with a
  new user message each time (extraction, classification) got no reuse on Qwen3.5 and LFM2:
  their only checkpoint sat at the end of the whole history. kiln now also checkpoints after
  the system prompt. Qwen3.5 0.8B reuses 25 of the second question's 41 prompt tokens (0
  before), the same through C, Rust, Kotlin, Flutter and React Native, on the M4 Pro and the
  Pixel 8 (Android 17); 520 checks on both. With the Hishab Qwen3.5 extractor on the Pixel 8:
  146 of 167 prompt tokens reused, prompt eval 2.9 s to 0.8 s.
- **`kiln_cancel` counts from the start of a call.** Each backend cleared its cancel flag when
  its work began, so a cancel that arrived while `kiln_chat` rendered the chat template (or
  `kiln_transcribe` its instruction) was lost and the call ran to the end. Every call now
  numbers itself before any work and a cancel marks the running call; a cancel with no call
  running is dropped and cannot stop a later call. No change to the C ABI (the header text
  says what was meant). 511 checks on the M4 Pro; 526 with the system-prompt checkpoint.
- **Cancel right after starting, in Flutter and React Native.** Both run calls on a worker, so a
  cancel sent right after starting a call reached kiln before the call did and was dropped
  (React Native stopped 1 of 5 such calls on the Pixel 8). Flutter now gives each call a cancel
  flag in native memory that the worker checks before starting and at every piece; React
  Native's `ctx.cancel()` covers every call on the context made before it, queued or running
  (5 of 5 on the Pixel 8).
- **Any Android CMake build gets kiln's ARM baseline** (`armv8.2-a+dotprod+fp16`) unless it
  picks another; the preset, the Kotlin library and the Flutter plugin already set it.
- **Rust bindings** in `rust/`: `kiln-sys` (raw functions generated from `kiln.h` by bindgen;
  `scripts/gen_rust_bindings.sh` regenerates them) and `kiln`, a safe API (`Model`, `Context`,
  `CancelHandle`, streamed text to a closure in whole UTF-8 characters, errors as `Result`).
  The build script compiles libkiln with CMake and links it statically, or links a prebuilt one
  from `KILN_LIB_DIR`. No change to the C ABI. Run on Linux x86_64 (Ryzen 5 8500G, Rust 1.99)
  and macOS (M4 Pro, Metal, Rust 1.94) on 2026-10-15: 11 tests over the C suite's models pass
  on both, and on Linux the decision and embedding numbers match `kiln-cli`. Cargo also
  builds for Android (arm64, NDK; the static C++ runtime and OpenMP are linked in): the model
  tests pass on the Pixel 8 (Android 17), at kiln-cli's speed. Windows stops with a message:
  not tried. Not on crates.io yet.
- **Kotlin / Android library** in `android/`: one `libkiln_jni.so` (JNI glue with the core linked in
  statically, c++_static) and a Kotlin API (`KilnModel`, `KilnContext`, `chatFlow` as a coroutine
  Flow, `KilnException`). Strings cross JNI as UTF-8 byte arrays, not `jstring`. No change to the
  C ABI. The Kotlin code and the glue were run on the desktop JVM against a desktop build of the
  same `.so` (Ryzen 5 8500G, 2026-10-15): 12 tests pass, also under `-Xcheck:jni`, which found a
  JNI call made after a callback threw (fixed). On the M4 Pro the same 12 pass through Gradle, the
  `.aar` builds with the NDK (its `.so` needs neither `libomp.so` nor `libc++_shared.so`), and the
  device test passes on the Pixel 8 (Android 17): load, probe and a chat with LFM2.5 350M.
- **React Native module** in `react-native/` (Android): a TurboModule (`src/NativeKiln.ts`) whose
  Kotlin side calls the Kotlin library above, and a TypeScript API (`Kiln.loadModel`, `KilnModel`,
  `KilnContext` with `chat` streaming to `onPiece`, `AbortSignal` cancelling, `transcribe`,
  `embed`, `decide`, `speak` to a wav file). A new React Native 0.87.1 app with this package added
  by path ran on the Pixel 8 (Android 17): chat, cache reuse, stop, abort, Parakeet speech to text
  and Pocket TTS text to speech all worked; the app needs a Metro setting for the linked folder
  (in `react-native/README.md`). 9 tests of the JS layer pass against a fake native module. A
  stop that reaches the module after its call ended is dropped instead of kept.
  Builds only inside this repository (not on npm).

## 0.5.0

Text to speech. The C ABI changed: two new functions (`kiln_speak`, `kiln_speak_options_default`),
two new structs (`kiln_speak_options`, `kiln_speak_stats`), a new callback type
(`kiln_audio_cb`), and two fields at the end of `kiln_projector_info` (`generates_audio`,
`sample_rate`), so that struct grew. Submodules unchanged (llama.cpp 781dbc5ac, whisper.cpp 0c7be696).

- **`kiln_speak` turns text into audio**, in the voice of a short reference clip. A text-to-speech
  model is a small text model plus a projector, loaded like Qwen3-ASR (`kiln_model_load`, then
  `kiln_model_load_projector`; `kiln_projector_info.generates_audio` reads true). The audio
  comes to a callback in pieces of about a second as it is made (mono floats, 24 kHz), so
  playback can start before the sentence is finished. Each call uses a voice context of its
  own, so the conversation in the context is kept. `kiln_speak_stats` gives the length, the
  time reading the text and the voice, the time generating, and whether the model ended the
  sentence itself; a fixed `seed` makes the same text give the same audio. This is llama.cpp's
  audio-generation helper (the path of `llama-tts`), which llama.cpp marks experimental.
- Tested with **Pocket TTS** (Kyutai, English, CC-BY-4.0; 159 MB backbone and 60 MB projector in
  llama.cpp's format from EryriLabs/pocket-tts-GGUF) and, on the desktop, with **Qwen3-TTS 1.7B**
  (ggml-org, Q4_K_M, 1.5 GB for both files).
- `kiln-cli --speak "text" --voice clip.wav --wav out.wav`; `kiln-bench` speaks a stock
  sentence when the projector generates audio (series `speak`, the tokens column holds the
  audio length in ms); `scripts/fetch_models.sh --speech` fetches Pocket TTS; `scripts/bench.sh`
  pairs it with its projector and the train clip as the voice.
- The test suite checks the result the honest way: the generated audio is written down again
  with Parakeet and the words compared.

Speeds for "The train to London leaves at nine in the morning." (2.7 s of speech), voice from
the 3-second test clip, whole call:

| model | M4 Pro (Metal) | Pixel 8 (CPU, 5 threads pinned) |
|---|---|---|
| Pocket TTS, English | 0.22 s (12x real time) | 3.4 to 4.1 s (0.7 to 0.9x real time) |
| Qwen3-TTS 1.7B, Q4_K_M | 2.0 s (1.6x) | not tried: 1.5 GB of weights |

On the Pixel 8 that is a little slower than the speaker, so an app should let the first
piece or two arrive before playing, or keep sentences short. Of the 3.4 s, about 0.8 to 0.95 s
is encoding the 3-second voice reference (counted in `prompt_ms`; a cache per voice would
remove it) and 1.5 to 2.4 s is the frames. Without OpenMP and pinning (llama.cpp's own
`llama-tts` built the old way) the Pixel took 5 to 15 s for the same sentence, getting slower
each run: the flow decoder is many small graphs, the same trap the Parakeet decoder fell into
in 0.4.0.

Verified with `kiln-tests` on 2026-10-13: 505 checks on macOS (M4 Pro, Metal), Android
(Pixel 8) and Linux arm64 (Ubuntu 24.04 in Docker on the M4 Pro); 26 integration tests (4 skipped) on the Pixel 8 through the Flutter plugin.

Added after the release, 2026-10-14: 505 checks on Linux x86_64 (Ryzen 5 8500G, CPU), the
first run there with the whisper.cpp backend. On that desktop Parakeet writes down the 3-second
clip in 0.16 s and a 17-second clip in 0.9 s, and Pocket TTS speaks the sentence above
(2.7 s of speech) in 0.6 s.

Not run: iOS. Known gaps: one language per Pocket TTS file (English is the one
fetched; French, German, Italian, Portuguese, Spanish exist); no streaming playback in the
example app (it collects the pieces, then plays); Qwen3-TTS not run on a phone; the voice
reference is re-encoded on every call (about 0.75 s on the Pixel 8), a cache per voice
would remove that.


## 0.4.0

Speech to text, with three model families: Whisper, Parakeet and Qwen3-ASR. The C ABI changed:
two new functions (`kiln_transcribe`, `kiln_transcribe_options_default`), two new structs
(`kiln_transcribe_options`, `kiln_transcribe_stats`), and one new field at the end of
`kiln_model_info` (`is_speech_model`), so that struct grew: code built against 0.3.x headers
must be rebuilt. The llama.cpp submodule is unchanged (781dbc5ac); whisper.cpp (0c7be696) is a
new submodule.

- **A second engine, whisper.cpp, runs Whisper and Parakeet.** `kiln_model_load` takes their
  files (`ggml-base-q5_1.bin`, `ggml-parakeet-tdt-0.6b-v3-q8_0.bin`: whisper.cpp's own format,
  not GGUF) like any model; the audio encoder is built in, so no projector, and
  `kiln_model_info.is_speech_model` reads true. Everything but `kiln_transcribe` answers
  `KILN_ERR_NOT_SUPPORTED` on them. whisper.cpp pins the same ggml as llama.cpp (0.26.0) and
  builds against the copy already in libkiln, so there is one ggml. The backend is
  `src/backends/whispercpp/`; backends now say which file formats they read (`Backend::can_load`),
  so a file in another format fails with one clear message instead of one try per backend.
  Parakeet is the most accurate of the three on English and the fastest (`docs/ASR_COMPARISON.md`);
  Whisper base is the smallest file (60 MB) and knows 99 languages. Both always take the most
  likely word. Whisper reports the language it heard; Parakeet does not. Whisper reads a
  language hint and refuses one it does not know (`KILN_ERR_INVALID_ARG`); Parakeet ignores it,
  as it ignores `prompt` and `max_tokens`. Whisper works in 30-second windows, so a long
  recording needs no cutting; Parakeet takes the clip whole.

- **`kiln_transcribe` writes down what is said in an audio clip.** A speech model is two
  files: a small text model and an audio encoder (its `mmproj`). Load the model, load the
  encoder with `kiln_model_load_projector`, and call `kiln_transcribe` with a wav, mp3 or flac
  file (a path, or the bytes). The words are streamed to the same callback `kiln_chat` uses.
  `kiln_transcribe_stats` gives the length of the clip, the time in the encoder, in reading
  and in writing, and the language the model heard. `kiln_transcribe_options` takes a language
  hint, another instruction, and a token limit.
- Tested with **Qwen3-ASR 0.6B** (Q8_0, 805 MB, with its 214 MB encoder; Apache 2.0). On the
  Linux desktop (Ryzen 5 8500G, CPU, 8 threads) a 3-second clip takes 0.6 to 0.8 s and a
  17-second clip 3.0 to 3.4 s, about 5 times faster than real time, with 1.5 GB of memory in
  use. The desktop was in normal use during these runs; they are not a quiet-machine
  benchmark. A clip with no speech in it gives an empty text.
- The text is what llama.cpp's `llama-server` returns from `/v1/audio/transcriptions` for the
  same file, when both run with the same number of threads (compared on four clips at 6
  threads and on the 17-second one at 8; the token counts of the prompts match too). Between 6 and 8 threads one headline in that clip
  changes from "Men Walk on Moon" to "Men walk on moon", in the server and in kiln alike:
  processors round differently with a different split of the work, and two near-equal
  spellings can swap. The words do not change.
- Qwen3-ASR starts its answer with `language English<asr_text>`. kiln removes that header and
  reports the language in the stats.
- `kiln_model_load_projector` now also works on a chat-style model (before: embedding models
  only). It still returns `KILN_ERR_NOT_SUPPORTED` on a decision model.
- A transcription clears the context: a conversation held in it is forgotten, and the audio
  leaves nothing behind for the next `kiln_chat`.
- Fix: a context smaller than 512 tokens kept a batch size of 512 where llama.cpp had lowered
  it. Harmless for chat, where the prompt has to fit in the context anyway; it would have
  aborted on audio.
- `kiln-cli`: `--transcribe clip.wav` (repeatable) and `--language`. `kiln-bench`: a chat-style
  model given `--mmproj` and `--media` is benchmarked as a speech model (series
  `transcribe-<file>`); `scripts/bench.sh` does that for Qwen3-ASR.
- `scripts/fetch_models.sh --speech` downloads the speech model and its encoder (1.0 GB).
- Internal: the projector code moved from `embedding.h` to `media.h`, shared by embeddings and
  speech; the sampling loop of `generate` is now a method that `transcribe` also uses.

Verified with `kiln-tests` on 2026-10-13: 476 checks on macOS (M4 Pro, Metal; whisper.cpp uses
Metal there too) and on Android (Pixel 8, CPU); 398 on Linux x86_64 (Ryzen 5 8500G, CPU)
before the whisper.cpp backend and its 78 checks were added. Without the speech models the
count is 349 (334 before, plus 8 for the transcript header and 7 for the new error paths).

Speeds for the 3.1-second test clip, whole call including reading the file:

| model | M4 Pro (Metal) | Pixel 8 (CPU) |
|---|---|---|
| Parakeet TDT 0.6B v3, q8_0 (669 MB) | 53 to 68 ms | 0.24 to 0.37 s |
| Whisper base, q5_1 (60 MB) | 84 ms | 3.0 s |
| Qwen3-ASR 0.6B, Q8_0 (805 MB + 214 MB encoder) | 130 ms | 3.8 s, slower than the clip |

Two things were needed to get there on the phone. The engine's threads inherit the calling
thread's core set, so the call runs under `AffinityScope` (as the mtmd encoders do): pinned,
Parakeet's encoder is a steady 0.3 s; unpinned it swung between 0.4 and 7 s. And the Android
build now uses OpenMP (the NDK's `libomp.a`, linked statically): without it ggml starts fresh
threads for every graph, and Parakeet's decoder computes dozens of tiny graphs per clip,
which took 1 to 13 s on the Pixel 8 with no two runs alike; with OpenMP's persistent workers
the decoder takes 25 to 35 ms. whisper.cpp's own `parakeet-cli` and `whisper-cli`, built for
Android without OpenMP, showed the same swings, so this is not a kiln bug but a build choice
that matters on phones. Chat is unchanged by the switch: LFM2.5 350M, three runs alternating the two builds on
the same phone, 97.0 / 89.5 / 85.1 tok/s without OpenMP and 96.5 / 88.5 / 85.7 with
(`-DKILN_ANDROID_OPENMP=OFF` builds the old way). Qwen3-ASR spends 2.5 s of its 3.8 s in the audio encoder. So on a Pixel 8: Parakeet
keeps up with the speaker with room to spare, Whisper base only just, Qwen3-ASR does not.

Sustained use (`KILN_BENCH_ONLY=ggml scripts/bench.sh`, bursts of 5 calls back to back,
`docs/bench/pixel8_ggml-*`): Parakeet averaged 0.28 s per 3-second clip for the first three
bursts and 0.8 to 1.5 s once the phone reached 82 °C; Whisper base 3.5 to 7.5 s throughout.

The Flutter plugin has `transcribe` (see its CHANGELOG), run on the Pixel 8.

Not run: iOS. Linux x86 has not been re-run since the whisper.cpp backend was added (Linux
arm64 in Docker: see the README's status table).

Known gaps: one clip per call; files or file bytes only (no raw microphone samples, so an app
records to a wav first); nothing is streamed in while the person is still speaking; a
recording longer than the context has to be cut by the app; only the Q8_0 file was tried.

## 0.3.1

No ABI change: code built against 0.3.0 headers keeps working.

First run on a Snapdragon: Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5), 2026-10-12. 319 C
checks, 26 Flutter integration tests, the example app and the benchmarks. See
`docs/devices/galaxy-s26-ultra.md`.

- **Core selection on chips with no little cores.** kiln dropped "the slowest group of cores",
  which on a 2 + 6 chip like the Snapdragon 8 Elite Gen 5 left 2 threads and six strong cores
  idle. The slowest group is now kept when the kernel rates it at half the strongest core or
  more (`cpu_capacity`), and where every core is fast kiln runs on all but two. On the S26 Ultra
  that is 6 threads instead of 2. Under sustained load LFM2.5 and Qwen3.5 chat are 18 to 24%
  faster, Gemma 3 270M is about level (4% slower), and a decision or an embedding takes 35 to
  45% less time. `kiln_device_info.cpu_big_cores` and `cpu_fast_mask` report
  the new choice. Chips with little cores are not affected: the Pixel 8 was re-run on
  2026-10-13 and still gets 5 threads on the same cores (its little cores are rated 182 of
  1024), with 334 checks passing. No ABI change.
- `kiln-bench` takes temperatures from Android's thermal service first; the S26 Ultra has a raw
  sensor stuck at 105 °C.
- `scripts/bench.sh`: `KILN_BENCH_SKIP_HOST`, `KILN_BENCH_DEVICE_TAG`, `KILN_BENCH_DEVICE_ENV`.
- A trial of the OpenCL backend on the Adreno 840 is written up in the device profile; it is
  not a supported build.

- `kiln-bench` measures decision and embedding models as well as chat models. It reads the kind
  from the model: questions per burst for a decision model, notes per burst for an embedding
  model, and with `--mmproj` / `--media` an image and an audio clip. One line per run goes to
  `<out>.runs.csv`, and the charts get a speed-per-run panel.
- `scripts/bench.sh` runs every model in `models/` that way, skips projector files, and waits
  for the phone's cores to be uncapped before each model.
- Benchmarks re-run on the Pixel 8 at v0.3.0 for all model kinds; see `docs/bench`.
- `kiln-bench` fixes: it exits non-zero when a call fails, stops its sampler before any early
  exit (a failed projector load used to abort the process), refuses to run when it cannot write
  the per-run file, and adds `sample_run` to that file. `bench.sh`: `KILN_BENCH_ONLY` ignores
  case, and paths with spaces work.

Verified with `kiln-tests` (334 checks: 319 plus 15 for core selection) on macOS (M4 Pro,
Metal) and Android (Pixel 8); the Galaxy S26 Ultra ran the 319 before the unit checks existed
and the 15 afterwards. Flutter integration test: 26 tests on the Galaxy S26 Ultra with the
core-selection fix, and 26 on the Pixel 8 at 0.3.1. The Pixel 8 run was done on 2026-10-13,
after the release (the phone was locked before it), together with a fresh app that installed
0.3.1 from pub.dev and ran an embedding search on that phone. Not run on Linux or iOS.

## 0.3.0

The C ABI changed: `kiln_model_info` has two new fields at the end (its size is unchanged),
and there are four new functions (`kiln_embed`, `kiln_embed_media`, `kiln_model_load_projector`,
and the `kiln_*_default` helpers for their options) with their structs and the
`kiln_embed_kind` enum.

- Embedding models: `kiln_embed` turns a text into a vector, and
  `kiln_model_info.is_embedding_model` / `n_embd` say when to use it and how long the vector
  is. `kiln_embed_options.kind` (query or document) adds the task prefix the model was trained
  with, `dimensions` shortens the vector, `normalize` scales it to length 1.
  A text longer than the context returns `KILN_ERR_CONTEXT_FULL`; nothing is cut silently.
- Images and audio: `kiln_model_load_projector` loads a model's image / audio encoders (its
  `mmproj` file) and `kiln_embed_media` embeds an image, an audio clip, or text mixed with
  them, into the same space as text. A text query can then find a photo or a voice note.
  Images: jpg, png, bmp, gif. Audio: wav, mp3, flac. No video.
  `kiln_projector_params.image_max_tokens` (default 280) scales large photos down: a
  2000-pixel screenshot took 21.7 s at the model's own limit and 3.2 s at 280.
- The library now includes llama.cpp's `mtmd` (libkiln.so on Linux: 10.7 MB to 12.5 MB).
- `kiln_chat` and `kiln_generate` on an embedding model return `KILN_ERR_NOT_SUPPORTED`.
  Before, kiln ran such a model as a chat model and printed unused tokens.
- `kiln-cli`: `--embed`, `--query`, `--dim`, and `--mmproj`, `--media`, `--image-tokens`.
- `scripts/fetch_models.sh` downloads the two text embedding test models (176 MB and 84 MB);
  `--media` adds the encoders for the image and audio tests (0.9 GB). `tests/media` holds
  small generated test images and speech clips.

Tested models:

| model | inputs | files |
|---|---|---|
| nomic-embed-text v1.5 | text | 84 MB (`Q4_K_M`) |
| EmbeddingGemma 2 | text, images, audio | 176 MB (`UD-Q4_K_XL`) + 555 MB projector (`Q8_0`) |
| jina-embeddings-v5-omni-nano | text, images | 157 MB (`Q4_K_M`) + 203 MB vision projector (`F16`) |

For all three the vectors are identical to the ones llama.cpp gives at the same commit
(`llama-embedding` for text, `llama-server` for images, audio and mixed input). On a
16-question search test the 4-bit EmbeddingGemma 2 file picked the same answers as the
full-precision one (15 of 16). Text queries found the right one of ten images and audio clips
in 8 of 8 tries with EmbeddingGemma 2, and the right one of six images in 5 of 5 with Jina.

Limits to know: Jina's card says exact agreement with its PyTorch version needs Jina's fork
of llama.cpp; kiln matches upstream llama.cpp and was not compared with PyTorch. Jina's audio
projector (1.3 GB) was not tried. Jina v5 omni is licensed CC BY-NC 4.0 (non-commercial);
EmbeddingGemma 2 and nomic are Apache 2.0.

Fixed before release: on Android the image and audio encoders ran on a single core. kiln pins
the thread that calls it to one core, and the encoder's own threads inherited that. A small
image took 14.3 s on a Pixel 8 and now takes about 2.5 s; a 3-second audio clip went from 9.6 s
to about 0.5 s. Text was not affected.

Verified with `kiln-tests`: 319 checks on macOS (M4 Pro, Metal) and on Android (Pixel 8, CPU);
319 on Linux arm64 (Ubuntu 24.04 in Docker, GCC 13, OpenMP), also with `KILN_CPU_MASK=3`, and
319 on Linux x86_64 in the same container emulated on the Mac (AVX2);
317 on Linux x86 (Ryzen 5 8500G, CPU) before two checks were added, not re-run there since.
The Flutter plugin has `embed`, `embedMedia` and `loadProjector` with regenerated bindings:
23 integration tests on the Pixel 8, including images and audio. Not run on iOS.

Speed with EmbeddingGemma 2 at 4 bits:

| input | Ryzen 5 8500G | Pixel 8 | M4 Pro (Metal) |
|---|---|---|---|
| short sentence | 15 ms | 30 to 80 ms | 13 ms |
| small image (81 media tokens) | 0.7 s | about 2.5 s | 0.2 s |
| 3-second audio clip | 0.2 s | about 0.5 s | 0.15 s |

## 0.2.0

The C ABI changed: `kiln_chat_options`, `kiln_gen_stats` and `kiln_model_info` grew, so code
built against 0.1.0 headers must be rebuilt.

- Hybrid models (Qwen3.5, LFM2) reuse the KV cache across turns through state checkpoints.
  On a 6-turn Qwen3.5 0.8B chat, prompt time went from 3232 ms to 1251 ms in total.
- Thinking budget: `kiln_chat_options.max_reasoning_tokens` closes the think block after N
  reasoning tokens so the model answers; `kiln_gen_stats.reasoning_truncated` reports it.
- Decision models: `kiln_decide` and `kiln_model_info.is_decision_model`. LFM2 d1-omni with a
  text state; no images or audio. In the Flutter plugin as `KilnContext.decide`.
- Fixed a crash when `KILN_CPU_MASK` had fewer CPUs than the default thread count (OpenMP builds).
- Build: the llama.cpp submodule is initialised at configure time if it is missing; Android
  scripts find the NDK on Linux; `scripts/fetch_models.sh` downloads the test models.
- `kiln-cli`: `--think-budget`, and `--state` / `--ask` / `-o` for decision models.
- `tools/barrier-lab`: a small experiment showing how ggml's per-op barrier behaves.

Verified with `kiln-tests` (154 checks) on Linux x86 (Ryzen 5 8500G, CPU), macOS (M4 Pro,
Metal) and Android (Pixel 8, CPU). The Flutter plugin was run on the Pixel 8: 16 integration
tests, including `maxReasoningTokens` / `reasoningTruncated` and `decide`; its bindings are regenerated
with ffigen. Not re-run on iOS. Benchmarks were not repeated; a back-to-back run of the 0.1.0
and 0.2.0 builds on a warm Pixel 8 gave the same speed (50 to 57 tok/s, LFM2.5 350M).

Also fixed after the version bump: `scripts/android-test.sh` and `android-run.sh` exited
silently on macOS (the Linux NDK path did not exist, and `pipefail` ended the script); the
Flutter integration test downloads models to a `.part` file with retries.

llama.cpp submodule is initialised at configure time if it is missing; Android
  scripts find the NDK on Linux; `scripts/fetch_models.sh` downloads the test models.
- `kiln-cli`: `--think-budget`, and `--state` / `--ask` / `-o` for decision models.
- `tools/barrier-lab`: a small experiment showing how ggml's per-op barrier behaves.

Verified on Linux x86 (Ryzen 5 8500G, CPU) only: 154 checks in `kiln-tests`. Not re-run on
Android, iOS or macOS. The Flutter changes (`maxReasoningTokens`, `reasoningTruncated`) are
untested and the generated bindings were edited by hand.

llama.cpp submodule: b11548 (781dbc5ac).

## 0.1.0

First release. C core, llama.cpp backend, device probe, streaming chat with a reasoning
channel, KV prefix reuse, cancel, CLI and benchmark tools, Flutter plugin.
