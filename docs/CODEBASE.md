# Codebase walkthrough

What each file does and what happens during one chat call. Pair with
[CONCEPTS.md](CONCEPTS.md) for the ideas and [ARCHITECTURE.md](ARCHITECTURE.md) for the rules.

## Layout

```
include/kiln/kiln.h                 the public C API. The only header bindings see.
src/core/internal.h                 C++ interfaces Backend / Model / Context that backends implement
src/core/kiln.cpp                   C API functions: validate args, pick a backend, forward
src/core/error.cpp                  thread-local last-error string, logging
src/core/registry.cpp               ordered list of backends: OCR, llama.cpp, whisper.cpp; each reads its own file format
src/probe/probe.cpp                 device probe: SoC, cores, clocks -> fast-core mask, RAM, ISA bits
src/backends/llamacpp/
    llamacpp_backend.cpp            the main backend: load, template, generate, threadpool pinning
    reasoning_splitter.h            splits streamed text into answer / reasoning by think tags
    decision.h                      decision models: render the systemone template, one pass, scores -> probabilities
    decision_answer.h               softmax and answer fields shared by the two kinds of decision
    embedding_decision.h            kiln_decide / kiln_decide_media on an embedding model: option vectors cached per question
    embedding.h                     embedding models: detect, add the task prefix, one pass, shorten and normalise the vector;
                                    images and audio mixed with text in one batch
    media.h                         the projector (llama.cpp's mtmd): load it, decode image / audio files, AffinityScope;
                                    shared by embedding models and speech models
    transcript_filter.h             speech models: removes the "language English<asr_text>" header from the streamed text
    locator.h / locator.cpp         kiln_locate: the Dual-Tap box head (a GGUF with architecture "kiln-locator") as a
                                    ggml graph, then per-query NMS; the image pass itself is in llamacpp_backend.cpp
    locator_grid.h                  the patch grid (columns x rows) of an encoded image, recovered from its token count
src/backends/whispercpp/
    whispercpp_backend.cpp          Whisper and Parakeet through whisper.cpp's two libraries: sniff the file, load, decode
                                    the audio (its own static miniaudio), stream the segments, timings
src/backends/ocr/                   OCRia-nano-1 text recognition on ggml (no llama.cpp): a GGUF with architecture "ocria"
    ocr_backend.cpp                 Backend / Model / Context, and the page pipeline: detect boxes, route, read, filter
    ocr_image.cpp                   resize, grey, perspective crop, components, rotated rectangles, to OpenCV's definitions
src/graph/graph.cpp                 kgraph: runs one network converted from ONNX as a ggml graph (the OCR networks today; docs/GRAPH_FORMAT.md)
scripts/kgraph_convert.py           ONNX networks -> one GGUF: weights, each graph as JSON under kgraph.<net>.graph
scripts/kgraph_check.py             a kgraph GGUF against ONNX Runtime, every output (needs kgraph-run)
scripts/convert_ocria.py            OCRia-nano-1's ONNX files -> one GGUF, through kgraph_convert.py, plus charsets and thresholds
scripts/convert_locator.py          a trained Dual-Tap V2 checkpoint -> the box head GGUF (F16, about 2.7 MB)
scripts/locator_to_kgraph.py        a version-2 box head GGUF -> PyTorch -> ONNX -> a kgraph GGUF (locator.version 3)
tools/kgraph-run/main.cpp           one network of a kgraph GGUF on inputs from a file; for kgraph_check.py
tools/kiln-cli/main.cpp             command-line harness; --chat, --think, --think-budget, --ask (decision models, and embedding models; with --media a decision about an image), --embed / --query / --mmproj / --media (embedding models), --transcribe (speech models), --speak / --voice (text to speech), --ocr / --boxes / --quads (OCR), --locator / --locate / --min-score (object boxes)
tools/kiln-bench/main.cpp           resource sampler + repeated-run benchmark for chat, decision, embedding and speech models
tools/barrier-lab/main.cpp          standalone experiment (not in the CMake build): split work + ggml-style barrier
tests/test_core.cpp                 the C test suite (host and device)
flutter/kiln_flutter/
    src/CMakeLists.txt              Gradle entry: builds the core from src/core (vendored) or the repo root
    ffigen.yaml                     generates lib/src/kiln_bindings_generated.dart from kiln.h
    lib/src/native.dart             loads libkiln for the platform (process() on iOS)
    lib/src/types.dart              Dart mirrors of the C structs, map <-> native
    lib/src/worker.dart             background isolate that owns handles and runs blocking calls
    lib/src/kiln.dart               public API: Kiln, KilnModel, KilnContext, KilnGeneration
    ios/kiln_flutter.podspec        vendors ios/Frameworks/kiln.xcframework with -force_load
    example/lib/main.dart           the demo chat app
    example/integration_test/       on-device test suite (+ KILN_SPEED speed group)
rust/
    kiln-sys/build.rs               builds libkiln with CMake (static) or links KILN_LIB_DIR; links every .a it finds
    kiln-sys/src/bindings.rs        generated from kiln.h by scripts/gen_rust_bindings.sh; do not edit by hand
    kiln/src/                       safe API: model.rs, context.rs (calls, CancelHandle), types.rs (struct mirrors),
                                    callback.rs (C callbacks -> closures, whole UTF-8 characters, panics caught)
    kiln/tests/models.rs            the C suite's models through the Rust API
android/
    kiln/src/main/cpp/kiln_jni.cpp  JNI glue: flat arguments (numbers, arrays, UTF-8 byte arrays), callbacks, KilnException
    kiln/src/main/cpp/CMakeLists.txt  libkiln_jni.so with the core linked in statically; also built for the desktop JVM tests
    kiln/src/main/kotlin/dev/kiln/  Native.kt (external funs, Utf8Carry), Types.kt, KilnModel.kt, KilnContext.kt (calls, chatFlow)
    kiln/src/test/                  host tests on the desktop JVM against the C suite's models
    kiln/src/androidTest/           on-device smoke test (loads, probes, optional chat)
react-native/
    src/NativeKiln.ts               TurboModule spec (codegen input); src/kiln.ts the TS API, testable with a fake native module
    android/build.gradle            compiles ../android/kiln's Kotlin sources and JNI glue into the RN module
    android/src/main/java/dev/kiln/reactnative/   KilnModule.kt (handles by number, background threads, piece events), KilnPackage.kt
    test/kiln.test.ts               the JS layer against a fake native module (`npm test` compiles it, then runs node --test)
scripts/
    fetch_models.sh                 download the six test GGUFs into models/; --media and --speech add the encoders and the speech model
    android-run.sh, android-test.sh push the CLI / C tests to a phone over adb
    bench.sh, bench_plot.py, bench_compare.py   resource benchmarks and charts
    vendor_flutter.sh               copy the core into the plugin for pub.dev
    build_ios.sh                    static libs + xcframework for iOS
    brand.py, export_brand.py, make_promo.py    logo, assets, promo video
third_party/llama.cpp               git submodule, pinned to a tag
third_party/whisper.cpp             git submodule, pinned; built without its own ggml, against llama.cpp's
```

## The three objects

- **Model** (`kiln_model`): the weights, tokenizer, chat template, and the device decision
  (backend, thread count, pin mask). Created by `kiln_model_load`. Expensive. Share it.
- **Context** (`kiln_context`): one conversation's KV cache plus a pinned ggml threadpool.
  Created from a model. Cheap-ish. One per chat; a context runs one generation at a time.
- **Generation**: not an object in C (a blocking call), but in Dart it is `KilnGeneration`:
  a stream of pieces, a future of stats, and `cancel()`.

## One `kiln_chat` call, top to bottom

```mermaid
sequenceDiagram
    participant UI as Flutter UI (main isolate)
    participant W as worker isolate
    participant C as kiln.cpp (C API)
    participant M as LlamaModel
    participant X as LlamaContext
    participant G as llama.cpp / ggml

    UI->>W: chat {messages, enableThinking, sampling, piecePort}
    Note over UI: returns KilnGeneration immediately
    W->>C: kiln_chat(ctx, msgs, opts, params, cb, stats)
    C->>M: render_chat(msgs, opts)
    M->>G: common_chat_templates_apply (minja jinja)
    G-->>M: prompt text (+ think block open?)
    M-->>C: RenderedPrompt
    C->>X: generate(rendered, params, cb)
    X->>G: llama_tokenize
    X->>X: longest common prefix vs KV cache
    X->>G: llama_memory_seq_rm (or clear if refused)
    loop prompt eval, batches of n_batch
        X->>G: llama_decode(batch)
    end
    loop until EOS / max_tokens / cancel / context full
        X->>G: llama_sampler_sample
        X->>G: llama_token_to_piece
        X->>X: ReasoningSplitter.feed(piece)
        X-->>W: cb(channel, text)  (same thread)
        W-->>UI: piecePort.send([channel, text])
        X->>G: llama_decode(token)
    end
    X-->>C: status + kiln_gen_stats
    C-->>W: return
    W-->>UI: reply {stats}
    Note over UI: stream closes, stats future completes
    UI->>C: kiln_cancel(ctx) (any time, any thread)
```

1. **Dart** `KilnContext.chat(history)` sends a message to the worker isolate with the
   message list, options, sampling params, and a port for pieces. Returns immediately with a
   `KilnGeneration` wrapping that port's stream.
2. **Worker isolate** (`worker.dart`) marshals the messages into C structs, creates a
   `NativeCallable.isolateLocal` for the token callback, and calls `kiln_chat`. The isolate
   is now blocked inside C until generation ends.
3. **C API** (`kiln.cpp`) validates handles and asks the model to **render** the chat:
   `Model::render_chat` in the backend.
4. **Template** (`llamacpp_backend.cpp`, `render_chat`): builds a `common_chat_templates_inputs`
   with the messages and `enable_thinking`, runs the model's jinja template through
   llama.cpp's minja. Output: the prompt string, its parts (template text, and input text
   that came from the messages), plus whether the prompt already opened a think block (so
   the splitter starts in reasoning mode).
5. **Prefix reuse** (`LlamaContext::generate`): tokenizes the prompt part by part
   (`tokenize_prompt`: control tokens such as `<|im_end|>` are recognised in template text
   only, so a message cannot end its own turn), compares with the token
   list currently in the KV cache, keeps the common prefix. Tries `llama_memory_seq_rm` to drop
   the rest. If the model refuses (recurrent state), restores the newest checkpoint inside
   the common prefix, or clears everything and starts from zero if there is none.
6. **Prompt eval**: decodes the non-cached tokens in batches of `n_batch` on the pinned
   threadpool. Hybrid / recurrent models end one batch exactly where the history stops
   (`RenderedPrompt::stable_prefix`) and save a checkpoint of their recurrent state there
   (`llama_state_seq_get_data_ext`, `PARTIAL_ONLY`); the last two are kept. The abort callback checks the cancel flag between graph nodes.
7. **Sampling loop**: sample a token (penalties, top-k, top-p, min-p, temperature, or greedy),
   stop on end-of-generation, otherwise turn the token into text and feed it to the
   `ReasoningSplitter`, which emits answer/reasoning pieces to the callback, holding back any
   partial think tag until it can decide. Decode the token into the KV cache and repeat.
   With a thinking budget (`max_reasoning_tokens`), once that many reasoning tokens have been
   produced the loop decodes the end tag (`\n</think>\n\n`) into the context itself, feeds it
   to the splitter, sets `reasoning_truncated`, and carries on: the model now writes the answer.
8. **Callback** fires on the worker isolate's thread; it posts `[channel, text]` to the Dart
   port. Returning `false` from the callback stops generation.
9. **End**: the EOG token is decoded too (so next turn's history is a pure prefix), stats are
   filled, the sampler is freed, `kiln_chat` returns. The worker sends the stats back; Dart
   completes the future and closes the stream.

`kiln_cancel` can be called from any thread at any point in 6 or 7; it flips an atomic that
both the abort callback and the loop check.

## One `kiln_decide` call

A decision model shares none of the loop above: there is no sampling and no KV reuse.

1. **C API** (`kiln.cpp`) validates the question and forwards to `Context::decide`.
2. **`DecisionHead::decide`** (`decision.h`) builds the option list (noul is always
   `[false, true]`; score levels are numbered from 0), then renders the model's `systemone`
   template with the state, question and options. The template marks its pieces with
   `<<d1omni:...>>` separators.
3. The pieces are tokenized one by one: the question and each option are cut to a token budget,
   the state gets whatever room is left. Each option ends in the vocab's mask token.
4. **One `llama_decode`** over the whole prompt. The context was created in embeddings mode
   with `n_batch = n_ubatch = n_ctx`, because the model is not causal and must see the prompt
   in a single batch (`DecisionHead::configure`).
5. The score of option *i* is read from `llama_get_embeddings_ith` at its mask token, in the
   column for the question type (choice, score, noul). A softmax with the calibration
   temperature from the GGUF metadata turns scores into probabilities.

`kiln_chat` on a decision model, and `kiln_decide` on a chat model, return
`KILN_ERR_NOT_SUPPORTED`.

On an **embedding model** `LlamaContext::decide` goes to `EmbeddingDecider::decide`
(`embedding_decision.h`) instead:
1. It builds one text per option from its description (or its key); noul needs both.
2. It looks the option texts up in the context's `EmbeddingDecisionCache` (the last 8 questions).
   On a miss it embeds them through `EmbeddingHead::vector_of`.
   - Text state: classification prompt, whitened, with the empty prompt's scores kept as a prior.
   - Media state: document prompt, no corrections.
3. It embeds the state and takes a dot product per option, minus the prior.
4. A softmax with a fixed temperature (0.045 for text, 0.007 for media) gives the probabilities.
   `fill_decision_answer` (`decision_answer.h`) fills the answer as for d1-omni.

`kiln_decide_media` takes this path only; a decision model returns `KILN_ERR_NOT_SUPPORTED`.
`docs/DECISIONS.md` has the measurements behind each choice.

## One `kiln_embed` call

An embedding model also skips the generation loop. It has no sampling, no KV reuse and no
template.

1. **Load.** `EmbeddingHead::init` (`embedding.h`) reads `<arch>.pooling_type` from the GGUF.
   Mean, cls or last means "embedding model"; chat models have none. It also picks the task
   prefixes by architecture (`gemma-embedding*`, `nomic-bert*`); unknown families get none.
2. **Context.** `EmbeddingHead::configure` turns on embeddings output and sets
   `n_batch = n_ubatch = n_ctx`. These models are not causal: every token looks at every
   other one, so a text cannot be fed in pieces. `n_ctx` is therefore the longest text
   accepted (default 2048, never above the model's training context).
3. **C API** (`kiln.cpp`) fills in default options and forwards to `Context::embed`.
4. **`EmbeddingHead::embed`** puts the prefix in front of the text (`task: search result |
   query: ` for an EmbeddingGemma query), tokenizes, and returns `KILN_ERR_CONTEXT_FULL` if
   it does not fit. Then it clears the memory, decodes the whole text in one batch with every
   token marked as an output, and reads the pooled vector with `llama_get_embeddings_seq`.
5. **Shorten and normalise.** With `dimensions = 256` only the first 256 numbers are kept.
   Unless `normalize` is switched off, the result is divided by its length so that a dot
   product of two vectors is their cosine similarity. With `normalize = false` the vector keeps
   the model's own length and a dot product is no longer a cosine.

**With images or audio** (`kiln_embed_media`) step 4 changes. The projector is a second
model file holding an image encoder, an audio encoder, or both. llama.cpp's `mtmd` library
(`third_party/llama.cpp/tools/mtmd`, linked into libkiln) runs it:

1. `kiln_model_load_projector` creates the `mtmd_context` once per model.
2. Each file is decoded (stb_image for pictures, miniaudio for sound) into pixels or samples.
3. `mtmd_tokenize` splits the input at each `<__media__>` marker into chunks: runs of text
   tokens, and one chunk per media item, wrapped in the model's own begin / end tokens.
4. `mtmd_encode_chunk` runs the encoder on a media chunk. Out come vectors of the same size
   the model uses for a text token. How many vectors depends on the input: 81 of them for a
   small image, 25 for each second of audio (EmbeddingGemma 2). Each one takes a place in the
   context, like a token.
5. Everything goes into one `llama_batch_ext` that mixes token ids and those vectors, and
   one `llama_process` call. This follows `add_prompt_mixed` in llama.cpp's server, which is
   how the server handles a non-causal model. Pooling and normalising are the same as for text.

`kiln_chat` on an embedding model, and `kiln_embed` on any other model, return
`KILN_ERR_NOT_SUPPORTED`. To check a change, compare with llama.cpp's own tool built from the
submodule: `llama-embedding -m model.gguf -p "text" --embd-output-format json --embd-normalize 2`
gives the same numbers as `kiln-cli --embed "text"`. For images and audio, start
`llama-server -m model.gguf --mmproj projector.gguf --embeddings -c 2048 -b 2048 -ub 2048`,
read `media_marker` from `/props`, and POST `{"content": {"prompt_string": "<marker>",
"multimodal_data": ["<base64 of the file>"]}}` to `/embedding`.

## One `kiln_speak` call

`LlamaContext::speak` in `llamacpp_backend.cpp`. The model is a chat-style backbone whose
projector generates audio (`MediaProjector::generates_audio`, from `mtmd_gen_audio_get_info`).

1. **A voice context.** The backbone must return hidden states, which the chat context does
   not, so the first call makes `tts_ctx_` (`embeddings = true`, same threadpool) and every
   call clears it. The chat context is untouched.
2. **Input.** llama.cpp's helper (`mtmd_helper_gen_audio_init` once, then `reset` per call,
   and `set_input`) takes the text, the voice reference (decoded by `MediaProjector::read`)
   and, for Qwen3-TTS, the language.
3. **Prompt.** `step_prompt` until it returns 0, under `AffinityScope` (the voice encoder
   starts threads of its own).
4. **Frames.** A sampler chain (top-k, top-p, dist with the caller's seed) picks each semantic
   code from the backbone's logits; `step_gen` turns the code and the hidden state into audio
   codes and then samples, and returns the next hidden state, until the model signals the end
   or `max_frames`.
5. **Pieces.** Every 12 frames (about a second) `get_output` is called with the PCM output type
   and the samples beyond what was already handed over go to `kiln_audio_cb`; a false stops
   the loop. The stats count frames, prompt tokens and the two phases.

To check a change: `llama-tts` from the submodule with the same model, voice and seed, then
Parakeet on both outputs; the words must match (`test_speak` does the round trip).

## One `kiln_ocr` call

`OcrContext::ocr` in `src/backends/ocr/ocr_backend.cpp`. The model is OCRia-nano-1 (LlamaIndex),
not a language model: six small networks, converted from ONNX by `scripts/convert_ocria.py`. The
steps around the networks are a port of LiteParse's `ocria` engine (Apache 2.0), with the same
constants.

1. **Image.** stb_image (compiled static, so it does not meet mtmd's copy) decodes the file to
   RGB. EXIF orientation is not applied.
2. **Detect.** The page is shrunk (OpenCV's INTER_AREA, `ocr_image.cpp`) so its long side is at
   most `long_side` and both sides are multiples of 32, scaled to -1..1, and run through the
   detector. Its output is a probability map at half size; cells above the threshold (0.55, from
   `det.meta.json`) form 4-connected regions; each region with a mean probability of 0.6 becomes a
   rotated rectangle, grown back to the full line height (the targets were shrunk by 0.3), then
   collinear boxes are merged and sorted in rows of 8 pixels.
3. **Crop.** Each box is cut out with a perspective warp (bicubic, OpenCV's fixed-point table).
4. **Route.** Each crop, grey and 32 pixels high, tiled to 512 wide, goes through the router:
   four script scores and an upside-down score. Lines take the page's script unless confidently
   another; a page whose width votes "upside down" is turned half a turn.
5. **Read.** Each script's lines, sorted by width and batched 32 at a time padded to a multiple of
   128 pixels, go through that script's recognizer; per step of 4 pixels (8 for CJK) the best
   character wins, repeats and blanks are dropped (CTC). Then two second looks: "rescue" re-reads
   a weak Latin page with the script the router saw, and lines routed off the page's script are
   also read by the page's recognizer.
6. **Filter and hand over.** Empty readings and junk (no letter or digit, or two unsure ones) are
   dropped; each line goes to `kiln_ocr_cb` with its box, quad, confidence and script, in reading
   order (reversed on an upside-down page).

`src/graph/graph.cpp` turns each graph's JSON (op, inputs, outputs, attributes) into ggml calls. Image
tensors are kept **channels-first** (ggml ne = C, W, H, N): a 1x1 convolution is then one
`ggml_mul_mat` over every pixel, and a depthwise one takes `conv_2d_dw_direct`'s SIMD path, with
its kernel rearranged once at load (the plain layout's depthwise loop was four times slower). A
convolution's bias, ReLU and FakeQuant (the 8-bit Latin recognizer's rounding: divide by the scale,
round half to even with the 1.5 x 2^23 float trick, as ONNX does) run as one custom op when each is
the only reader of the one before. The first layer (3x3 over one channel) is a custom op too, and
the detector's RGB-to-grey step is done on the host while the input is copied in. The allocator is
kept per graph, so its memory is reused between runs. A recognizer's scores come back as stored,
one step's scores side by side, which is the order the CTC decoder reads them in.

To check a change: run each graph on the same input through ONNX Runtime (`pip install onnx
onnxruntime`) and through kiln; on 2026-11-25 every output matched to 1e-6 (the Latin recognizer
only after the rounding and division above). For the pipeline, crop a line with OpenCV
(`cv2.warpPerspective`, INTER_CUBIC, BORDER_REPLICATE) at the quad `kiln-cli --quads` prints and
read it with ONNX Runtime: the text and confidence must match kiln's.

## One `kiln_transcribe` call

Two paths, chosen by the model that was loaded.

**Whisper or Parakeet** (`whispercpp_backend.cpp`): `kiln_model_load` reads the first twelve
bytes of the file: ggml's old magic says "whisper.cpp format", and the vocabulary size tells
Whisper (51864 to 51866) from Parakeet (1024 or 8192). `SpeechContext::transcribe` decodes
the file to 16 kHz samples, then calls `whisper_full` or `parakeet_full` with greedy sampling
and a segment callback that hands each finished sentence to the caller; `kiln_cancel` and a
callback that returns false both end the run through the engine's abort callback. The stats
come from the engine's own timings. The model's one working state is shared by all contexts
under a mutex.

**Qwen3-ASR** (`llamacpp_backend.cpp`): a chat model with an audio encoder in front. So this
call is `kiln_chat` with the question written by kiln and an audio clip attached.

1. **Load.** `kiln_model_load` for the text model, then `kiln_model_load_projector` for the
   encoder (`MediaProjector::load` in `media.h`). Nothing in the GGUF marks a speech model:
   it is a chat-style model whose projector takes audio.
2. **The instruction.** `LlamaModel::render_transcribe` builds one user message,
   `Transcribe audio to text<__media__>`, and renders it with the model's own chat template.
   The words come from llama.cpp (`common_chat_get_asr_prompt`), the same ones its server
   uses. A language hint adds ` (language: English)`.
3. **The audio.** `LlamaContext::transcribe` decodes the file to samples (miniaudio, 16 kHz).
   `mtmd_tokenize` cuts the prompt at the marker into three chunks: text, audio, text. If the
   total does not fit in the context the call returns `KILN_ERR_CONTEXT_FULL` here.
4. **Encode.** `mtmd_encode_chunk` turns the samples into vectors, 13 per started second of
   sound for Qwen3-ASR (52 for a 3.1-second clip). Audio longer than 8 seconds is cut into 8-second
   windows by `mtmd` and encoded window by window. This step runs under `AffinityScope`.
5. **Read.** The text chunks and the audio vectors are decoded into a cleared context, in
   order (`mtmd_helper_eval_chunk_single`, `mtmd_helper_decode_image_chunk`).
6. **Write.** The same loop as chat (`LlamaContext::sample_loop`), always taking the most
   likely token, with no repeat penalty.
7. **Clean up the text.** Qwen3-ASR writes `language English<asr_text>The train leaves at
   nine.` `TranscriptFilter` holds the first pieces back until it has seen the header, keeps
   the language for the stats and passes on only the words.
8. **Reset.** The context is cleared again, so the audio is not part of any later chat.

To check a change, start `llama-server -m model.gguf --mmproj projector.gguf -t <threads>`
from the submodule and send the file:
`curl localhost:8080/v1/audio/transcriptions -F file=@clip.wav -F temperature=0`. The text
after `<asr_text>` should be what `kiln-cli --transcribe clip.wav -t <threads>` prints. Use
the same thread count on both sides: with a different one, near-equal spellings can swap.
`llama-mtmd-cli` is not the reference: it puts the audio before the instruction, the server
puts it after.

## The generation loop as a state machine

```mermaid
stateDiagram-v2
    [*] --> Tokenize
    Tokenize --> PrefixMatch
    PrefixMatch --> PromptEval: evaluate only the non-cached suffix
    PromptEval --> Sample
    Sample --> Done_EOS: token is end-of-generation
    Sample --> Split: otherwise
    Split --> Emit_Answer: not inside think tags
    Split --> Emit_Reasoning: inside think tags
    Split --> Hold: piece may be a partial tag
    Emit_Answer --> Decode
    Emit_Reasoning --> Decode
    Hold --> Decode
    Decode --> Sample: n_past < n_ctx
    Decode --> Done_Full: context full
    Sample --> Done_Max: max_tokens reached
    Sample --> Done_Cancel: cancel flag set
    Emit_Answer --> Done_Stop: callback returned false
    Done_EOS --> [*]
    Done_Full --> [*]
    Done_Max --> [*]
    Done_Cancel --> [*]
    Done_Stop --> [*]
```

## Two Dart pitfalls that bit us

- `StreamController.close()` returns a future that completes only after a listener has
  drained the stream. Awaiting it in `KilnContext.chat`'s cleanup deadlocked any caller who
  ignored `pieces` and awaited `stats` alone; on Android that surfaced as an ANR. Never await
  that close.
- Mirroring a failure onto the pieces stream must happen *before* the controller is closed,
  so the error handler sits before `whenComplete` in the chain and checks `isClosed`.

## Threading model in one paragraph

Everything blocking runs on the worker isolate (Dart) or on whatever thread calls the C API.
Inside the C call, ggml's threadpool does the math on N pinned workers. The only cross-thread
interaction the library allows is `kiln_cancel`. Pieces are delivered synchronously on the
calling thread; the Dart layer turns that into an async stream.

## Where to change things

| want to | touch |
|---|---|
| add an API call | `kiln.h`, `kiln.cpp`, then the backend; re-run ffigen; add to `kiln.dart` |
| change thread/pin policy | `probe.cpp` (which cores are "fast") and `create_context` in the backend |
| support a new engine | implement `Backend/Model/Context` from `internal.h` (`whispercpp_backend.cpp` is the small example), register in `registry.cpp` |
| run another small ONNX model on ggml | `scripts/kgraph_convert.py`; a missing op goes into `src/graph/graph.cpp` (and `is_supported_op`) and `SUPPORTED` in the script; then `scripts/kgraph_check.py` against ONNX Runtime |
| change how thinking is detected | `LlamaModel` constructor (empirical on/off render) |
| change the thinking budget behaviour | the end of the sampling loop, `LlamaContext::sample_loop` |
| support a speech model that writes another header | `transcript_filter.h`, and a case in `test_transcript_filter` with the pieces it writes |
| change cache checkpoints for hybrid models | `save_checkpoint` / `restore_checkpoint` in `LlamaContext`; `stable_prefix` in `render_chat` |
| add the task prefix of another embedding model | `EmbeddingHead::init` in `embedding.h`; take the strings from the model card and add it to `test_embedding` |
| support another decision model family | `decision.h`; port its path from llama.cpp `tools/server/server-decision.cpp` and compare with `llama-server` |
| change sampling defaults | `kiln_sampling_params_default` in `kiln.cpp` |
| change the example app | `flutter/kiln_flutter/example/lib/main.dart` |

## Build matrix

| preset | output | used by |
|---|---|---|
| `host` | `build/host/libkiln.dylib` (`.so` on Linux), `kiln-cli`, `kiln-tests`, `kiln-bench` | dev loop, host tests, desktop Flutter |
| `android-arm64` | `build/android-arm64/libkiln.so` + the same tools | adb scripts, benchmarks |
| Gradle via plugin | `libkiln.so` inside the APK | the Flutter app on Android |
| `scripts/build_ios.sh` | `kiln.xcframework` (static, Metal) | the Flutter app on iOS via CocoaPods |
| Gradle in `android/` | `libkiln_jni.so` (core linked in, c++_static) inside `kiln-release.aar` | Kotlin apps on Android |
| `cargo build` in `rust/` | static libkiln inside the Rust program (`rust/target/`) | Rust users, `cargo test` |

All of these compile the same sources; the Gradle and Cargo paths just point CMake at the repo
root. ISA baseline for Android is `armv8.2-a+dotprod+fp16`.
